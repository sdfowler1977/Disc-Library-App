//! File transport for continuous-scale upscaling. Only the decoded source
//! picture, the current video access unit and a bounded set of rows are live.
use super::{field, frame_index, integer, number, paths, R};
use crate::footage::{PrecisionFrame, PrecisionVideoReader};
use crate::media_pipeline::{
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer, PcmDepth, PcmOrder, SubtitleTrackSpec},
    source::{detect, SourceKind},
    types::MediaTags,
};
use crate::memory_budget::{self, BudgetPolicy, DispatchLease};
use disc_library::continuous_scale::{AcceleratorMode, ExecutionReceipt, Pixel, Plan, Settings};
use disc_library::png_encoder::crc32;
use disc_library::preview_media_io;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

fn is_still_source(source: &Path) -> bool {
    source.extension().is_none_or(|ext| {
        matches!(
            ext.to_ascii_lowercase().to_str(),
            Some(
                "png"
                    | "ppm"
                    | "pam"
                    | "pnm"
                    | "pbm"
                    | "pgm"
                    | "pfm"
                    | "bmp"
                    | "jpeg"
                    | "jpg"
                    | "tif"
                    | "tiff"
                    | "tga"
                    | "qoi"
                    | "pcx"
                    | "webp"
                    | "dpx"
            )
        )
    })
}

pub(crate) fn output_extension(source: &Path) -> &'static str {
    if is_still_source(source) {
        "png"
    } else {
        "mov"
    }
}

fn check(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) {
        return Err("Continuous-scale upscaling cancelled".into());
    }
    Ok(())
}

struct Stage(PathBuf);

impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn reserve(policy: &BudgetPolicy, bytes: u128) -> R<DispatchLease> {
    memory_budget::reserve_dispatch(
        policy,
        u64::try_from(bytes).map_err(|_| "Picture storage overflow")?,
        None,
    )
}

pub(crate) fn operation(request: &Value, stop: &AtomicBool) -> R<Value> {
    check(stop)?;
    let (source, output) = paths(request)?;
    let boolean = |key: &str, default| {
        request
            .get(key)
            .map_or(Some(default), Value::as_bool)
            .ok_or_else(|| format!("Invalid {key}"))
    };
    let accelerator = match request.get("accelerator") {
        None | Some(Value::Null) => AcceleratorMode::Auto,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| format!("Invalid accelerator {value}"))?;
            AcceleratorMode::parse(text)?
        }
    };
    let settings = Settings {
        width: integer(request, "width", 0)?,
        height: integer(request, "height", 0)?,
        detail_strength: number(request, "detail_strength", 0.5)?,
        antialiasing: boolean("antialiasing", true)?,
        workers: frame_index(request, "workers", 0)?,
        accelerator,
    };
    settings.validate()?;
    let overwrite = boolean("overwrite", false)?;
    let source_meta = fs::metadata(source)
        .map_err(|e| format!("Cannot open source {}: {e}", source.display()))?;
    if !source_meta.is_file() {
        return Err("Source must be an image or video file".into());
    }
    match fs::symlink_metadata(output) {
        Ok(meta) if !meta.is_file() || !overwrite => {
            return Err(format!("Output already exists: {}", output.display()));
        }
        Ok(meta) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                if meta.ino() == source_meta.ino() && meta.dev() == source_meta.dev() {
                    return Err("Source and output refer to the same file".into());
                }
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.to_string()),
    }
    let format = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let still = is_still_source(source);
    if still && !matches!(format.as_str(), "png" | "ppm") {
        return Err("Choose PNG or PPM for an image".into());
    }
    if !still && !matches!(format.as_str(), "mov" | "mp4") {
        return Err("Choose MOV or MP4 for a movie".into());
    }
    if format == "png" && (settings.width > i32::MAX as u32 || settings.height > i32::MAX as u32) {
        return Err("PNG dimensions must fit the 31-bit image header".into());
    }
    let policy = memory_budget::shared_system_policy();
    let (path, file) = mp4::open_unique_scratch_file(output, &format)?;
    let stage = Stage(path);
    let mut report = if still {
        still_image(source, file, settings, format == "png", &policy, stop)?
    } else {
        movie(source, &stage.0, file, settings, &policy, stop)?
    };
    report["operation"] = json!("continuous_scale_upscaling");
    report["output"] = json!(field(request, "output")?);
    report["format"] = json!(format);
    report["width"] = json!(settings.width);
    report["height"] = json!(settings.height);
    report["detail_strength"] = json!(settings.detail_strength);
    report["antialiasing"] = json!(settings.antialiasing);
    report["requested_workers"] = json!(settings.workers);
    report["accelerator"] = json!(settings.accelerator.key());
    report["resource_mode"] = json!(policy.mode.label());
    // Both publication operations are atomic. In particular, a competing
    // writer that won the race cannot be overwritten without consent.
    check(stop)?;
    if overwrite {
        fs::rename(&stage.0, output)
    } else {
        fs::hard_link(&stage.0, output)
    }
    .map_err(|e| format!("Cannot publish {}: {e}", output.display()))?;
    Ok(report)
}

// Retain colour and display information only. Text and private chunks never
// cross the export boundary. The decoder checks CRCs before rendering starts.
fn display_chunks(mut bytes: &[u8], out: &mut Vec<u8>) -> R<()> {
    if !bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Ok(());
    }
    bytes = &bytes[8..];
    while bytes.len() >= 12 {
        let n = u32::from_be_bytes(bytes[..4].try_into().unwrap()) as usize;
        let chunk = bytes.get(..n + 12).ok_or("Truncated PNG chunk")?;
        match &chunk[4..8] {
            b"IDAT" => break,
            b"cICP" | b"cHRM" | b"gAMA" | b"sRGB" | b"iCCP" | b"pHYs" | b"mDCV" | b"cLLI"
            | b"mDCv" | b"cLLi" => {
                out.try_reserve_exact(chunk.len())
                    .map_err(|e| e.to_string())?;
                out.extend_from_slice(chunk);
            }
            _ => {}
        }
        bytes = &bytes[chunk.len()..];
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Raster {
    width: u32,
    height: u32,
    depth: u8,
    alpha: bool,
}

impl Raster {
    fn new(settings: Settings, depth: u8, alpha: bool) -> Self {
        Self {
            width: settings.width,
            height: settings.height,
            depth: if depth > 8 { 16 } else { 8 },
            alpha,
        }
    }

    fn row_bytes(self) -> usize {
        1 + self.width as usize * (3 + usize::from(self.alpha)) * usize::from(self.depth / 8)
    }

    fn png_size(self) -> u128 {
        let row = self.row_bytes() as u128;
        // Signature, IHDR, IEND, zlib header and checksum, plus each IDAT
        // carrying one stored DEFLATE block of at most 65535 bytes.
        51 + u128::from(self.height) * (row + 17 * row.div_ceil(65535))
    }

    fn write(
        self,
        out: &mut impl Write,
        png: bool,
        metadata: &[u8],
        plan: &Plan,
        get: impl Fn(usize) -> Pixel + Sync,
        stop: &AtomicBool,
    ) -> R<ExecutionReceipt> {
        let write = |out: &mut dyn Write, b: &[u8]| out.write_all(b).map_err(|e| e.to_string());
        let chunk = |out: &mut dyn Write, body: &[u8]| -> R<()> {
            write(out, &((body.len() - 4) as u32).to_be_bytes())?;
            write(out, body)?;
            write(out, &crc32(body).to_be_bytes())
        };
        if png {
            write(out, b"\x89PNG\r\n\x1a\n")?;
            let mut header = b"IHDR".to_vec();
            header.extend_from_slice(&self.width.to_be_bytes());
            header.extend_from_slice(&self.height.to_be_bytes());
            header.extend_from_slice(&[self.depth, if self.alpha { 6 } else { 2 }, 0, 0, 0]);
            chunk(out, &header)?;
            write(out, metadata)?;
        } else {
            let peak = if self.depth == 16 { 65535 } else { 255 };
            write!(out, "P6\n{} {}\n{peak}\n", self.width, self.height)
                .map_err(|e| e.to_string())?;
        }
        let mut row = Vec::new();
        row.try_reserve_exact(self.row_bytes())
            .map_err(|e| e.to_string())?;
        let mut block = Vec::new();
        block
            .try_reserve_exact(65535 + 15)
            .map_err(|e| e.to_string())?;
        let (mut a, mut b) = (1u32, 0u32);
        let receipt = plan.render_measured(get, stop, |y, pixels| {
            row.clear();
            if png {
                row.push(0);
            }
            for pixel in pixels {
                for &v in &pixel[..3 + usize::from(self.alpha)] {
                    if self.depth == 16 {
                        row.extend_from_slice(&v.to_be_bytes());
                    } else {
                        row.push(((u32::from(v) + 128) / 257) as u8);
                    }
                }
            }
            if !png {
                return write(out, &row);
            }
            let mut blocks = row.chunks(65535).enumerate().peekable();
            while let Some((index, payload)) = blocks.next() {
                check(stop)?;
                let last = y + 1 == self.height as usize && blocks.peek().is_none();
                block.clear();
                block.extend_from_slice(b"IDAT");
                if y == 0 && index == 0 {
                    block.extend_from_slice(&[0x78, 0x01]);
                }
                let n = payload.len() as u16;
                block.push(u8::from(last));
                block.extend_from_slice(&n.to_le_bytes());
                block.extend_from_slice(&(!n).to_le_bytes());
                block.extend_from_slice(payload);
                for &v in payload {
                    a = (a + u32::from(v)) % 65521;
                    b = (b + a) % 65521;
                }
                if last {
                    block.extend_from_slice(&((b << 16) | a).to_be_bytes());
                }
                chunk(out, &block)?;
            }
            Ok(())
        })?;
        if png {
            chunk(out, b"IEND")?;
        }
        Ok(receipt)
    }
}

fn still_image(
    source: &Path,
    file: File,
    settings: Settings,
    png: bool,
    policy: &BudgetPolicy,
    stop: &AtomicBool,
) -> R<Value> {
    let mut chunks = Vec::new();
    let frame = if source
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"))
    {
        let data = preview_media_io::reserve_file_within_budget(source, 0)?;
        display_chunks(&data, &mut chunks)?;
        preview_media_io::read_png_buffer(source, chunks.len(), data)?
    } else {
        preview_media_io::read_source_frame(source, &Default::default(), 0)?
    };
    if frame.media.kind == "video" || frame.media.frame_count > 1 {
        return Err("Choose a movie output to retain the whole video".into());
    }
    let alpha = frame.has_alpha;
    if !png && alpha {
        return Err("Choose PNG to keep the source alpha channel".into());
    }
    let raster = Raster::new(settings, frame.bit_depth, alpha);
    let _workspace = reserve(
        policy,
        chunks.len() as u128 + raster.row_bytes() as u128 + 65550,
    )?;
    let transfer = match frame.color.transfer.as_str() {
        "pq" => 16,
        "hlg" => 18,
        "linear" => 8,
        "bt709" | "bt601" => 1,
        _ => 13,
    };
    let plan = Plan::new(
        (frame.width as usize, frame.height as usize),
        Some(transfer),
        settings,
        policy,
        stop,
    )?;
    let mut out = BufWriter::new(file);
    let execution = raster.write(
        &mut out,
        png,
        &chunks,
        &plan,
        |i| frame.rgba16[i * 4..i * 4 + 4].try_into().unwrap(),
        stop,
    )?;
    out.flush()
        .and_then(|_| out.get_ref().sync_all())
        .map_err(|e| e.to_string())?;
    Ok(
        json!({"source_width":frame.width,"source_height":frame.height,"frames":1,
        "workers":plan.workers(),"bit_depth":raster.depth,"alpha":alpha,"audio_tracks":0,
        "execution":execution.to_json()}),
    )
}

fn sound_spec(track: &Mp4Track) -> R<AudioTrackSpec> {
    let (name, lang, rate, channels) = (
        &track.name,
        track.language,
        track.sample_rate,
        track.channels,
    );
    if rate == 0 || rate != track.timescale || channels == 0 {
        return Err("Cannot retain the source audio clock".into());
    }
    Ok(match track.codec.as_str() {
        "mp4a" => {
            let (hz, count) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            if (hz, count) != (rate, channels) {
                return Err("Inconsistent AAC track format".into());
            }
            AudioTrackSpec::aac(name, lang, rate, channels, track.audio_specific_config)
        }
        "ac-3" => AudioTrackSpec::ac3(name, lang, rate, channels),
        "alac" if !track.alac_cookie.is_empty() => {
            AudioTrackSpec::alac(name, lang, rate, channels, track.alac_cookie.clone())
        }
        _ if track.pcm.is_some() => {
            AudioTrackSpec::pcm(name, lang, rate, channels, track.pcm.unwrap().depth)
        }
        other => {
            return Err(format!(
                "Cannot preserve {other} sound in the selected container"
            ))
        }
    })
}

// Forward each compressed access unit without an audio decode/re-encode.
// PCM samples may only need a byte swap to match the writer's sample entry.
fn copy_tracks(
    source: &Path,
    tracks: &[Mp4Track],
    writer: &mut Mp4Writer,
    policy: &BudgetPolicy,
    stop: &AtomicBool,
) -> R<()> {
    let mut file = File::open(source).map_err(|e| e.to_string())?;
    let mut packet = Vec::new();
    let max = tracks
        .iter()
        .filter(|t| t.is_audio() || t.is_subtitle())
        .flat_map(|t| t.sizes.iter())
        .max()
        .copied()
        .unwrap_or(0);
    let _packet = reserve(policy, u128::from(max))?;
    packet
        .try_reserve_exact(max as usize)
        .map_err(|e| e.to_string())?;
    for track in tracks.iter().filter(|t| t.is_audio() || t.is_subtitle()) {
        check(stop)?;
        if track.sizes.len() != track.sample_durations.len() || track.timescale == 0 {
            return Err(format!("Invalid {} track clock", track.codec));
        }
        if track.is_audio() {
            let index = writer.add_audio(sound_spec(track)?);
            writer.set_audio_default(index, track.enabled);
            writer.set_audio_lead_ms(index, track.start_delay_ms);
            writer.set_audio_media_start(index, track.media_start)?;
            for (i, &ticks) in track.sample_durations.iter().enumerate() {
                check(stop)?;
                mp4::read_sample_into(&mut file, track, i, &mut packet)?;
                if let Some(pcm) = track.pcm {
                    let bytes = usize::from(pcm.depth.bits() / 8);
                    if packet.len() != ticks as usize * usize::from(track.channels) * bytes {
                        return Err("PCM payload and sample duration disagree".into());
                    }
                    if (pcm.order == PcmOrder::Little) != (pcm.depth == PcmDepth::Bits16) {
                        for sample in packet.chunks_exact_mut(bytes) {
                            sample.reverse();
                        }
                    }
                }
                writer.write_audio_sample_with_duration(index, &packet, ticks)?;
            }
        } else {
            let mut spec = SubtitleTrackSpec {
                name: track.name.clone(),
                language_iso639_2: track.language,
                width: track.width,
                height: track.height,
                palette_yuv: [0; 64],
                enabled: track.enabled,
            };
            let index = match track.codec.as_str() {
                "tx3g" => writer.add_text_subtitle(spec),
                "mp4s" => {
                    if let Some(palette) = track.audio_specific_config_raw.get(..64) {
                        spec.palette_yuv.copy_from_slice(palette);
                    }
                    writer.add_subtitle(spec)
                }
                other => return Err(format!("Cannot preserve {other} subtitles")),
            };
            let ms = |ticks: u64| (u128::from(ticks) * 1000 / u128::from(track.timescale)) as u64;
            let mut cursor = 0u64;
            for (i, &duration) in track.sample_durations.iter().enumerate() {
                check(stop)?;
                mp4::read_sample_into(&mut file, track, i, &mut packet)?;
                let next = cursor + u64::from(duration);
                writer.write_subtitle_sample(
                    index,
                    track.start_delay_ms + ms(cursor),
                    ms(next) - ms(cursor),
                    &packet,
                )?;
                cursor = next;
            }
        }
    }
    Ok(())
}

fn matroska_sound(
    source: &Path,
    writer: &mut Mp4Writer,
    policy: &BudgetPolicy,
    stop: &AtomicBool,
) -> R<u64> {
    use crate::legacy_footage::matroska_stream::Stream;
    let mut stream = Stream::open(source, policy.mode.is_yolo())?;
    let mut routes = Vec::new();
    for track in stream.audio() {
        let channels = u16::try_from(track.channels).map_err(|_| "Invalid audio channel count")?;
        let spec = match track.codec.as_str() {
            "A_AAC" | "A_AAC/MPEG4/LC" | "A_AAC/MPEG2/LC" => {
                let config = &track.private;
                if crate::media_pipeline::aac_lc::validate_aac_lc_config(config)?
                    != (track.rate, channels)
                {
                    return Err("Inconsistent Matroska AAC track format".into());
                }
                AudioTrackSpec::aac(
                    &track.name,
                    track.language,
                    track.rate,
                    channels,
                    [config[0], config[1]],
                )
            }
            "A_AC3" => AudioTrackSpec::ac3(&track.name, track.language, track.rate, channels),
            other => {
                return Err(format!(
                    "Cannot preserve {other} sound in the selected container"
                ))
            }
        };
        let index = writer.add_audio(spec);
        writer.set_audio_default(index, track.default_track);
        routes.push((
            track.number,
            index,
            if track.codec == "A_AC3" { 1536 } else { 1024 },
            false,
        ));
    }
    let millis = |ns: i128| {
        u64::try_from((ns.max(0) + 500_000) / 1_000_000).map_err(|_| "Audio timestamp overflow")
    };
    let mut first = Stream::open(source, policy.mode.is_yolo())?;
    let delay = millis(
        first
            .next_video()?
            .ok_or("Missing first video packet")?
            .pts_ns,
    )?;
    if !routes.is_empty() {
        while let Some(packet) = stream.next_audio()? {
            check(stop)?;
            let (_, index, ticks, started) = routes
                .iter_mut()
                .find(|r| r.0 == packet.track)
                .ok_or("Unknown audio track")?;
            if !*started {
                writer.set_audio_lead_ms(*index, millis(packet.pts_ns)?);
                *started = true;
            }
            writer.write_audio_sample_with_duration(*index, stream.read(packet)?, *ticks)?;
        }
        if routes.iter().any(|route| !route.3) {
            return Err("Audio track has no packets".into());
        }
    }
    Ok(delay)
}

fn movie(
    source: &Path,
    stage: &Path,
    file: File,
    settings: Settings,
    policy: &BudgetPolicy,
    stop: &AtomicBool,
) -> R<Value> {
    if settings.width > u16::MAX.into() || settings.height > u16::MAX.into() {
        return Err("MOV and MP4 sample entry dimensions must fit 16 bits".into());
    }
    let kind = detect(source)?;
    if !matches!(
        kind,
        SourceKind::Mp4 | SourceKind::Matroska | SourceKind::Avi
    ) {
        return Err("Choose an MP4, MOV, MKV or AVI movie".into());
    }
    let mut reader = PrecisionVideoReader::open(source, 2)?;
    let header = reader.header().clone();
    let (sw, sh) = (header.width, header.height);
    let (num, den) = header.fps;
    if !reader.is_streaming() || num == 0 || den == 0 || header.frame_count == 0 {
        return Err("The source has no streamable timed pictures".into());
    }
    let raster = Raster::new(settings, header.bit_depth, header.has_alpha);
    let size =
        u32::try_from(raster.png_size()).map_err(|_| "Movie sample exceeds 32-bit sample size")?;
    let _frames = reserve(
        policy,
        u128::from(reader.decode_group_bytes()?)
            + sw as u128 * sh as u128 * 8 * (reader.cache_capacity() as u128 + 2)
            + u128::from(size)
            + raster.row_bytes() as u128
            + 65550
            + header.frame_count as u128 * (size_of::<mp4::PresentedSample>() + 40) as u128,
    )?;
    let plan = Plan::new(
        (sw, sh),
        Some(header.color.transfer_characteristics),
        settings,
        policy,
        stop,
    )?;
    let yolo = policy.mode.is_yolo();
    let chapters = match kind {
        SourceKind::Mp4 => mp4::read_chapters(source)?,
        SourceKind::Matroska => crate::media_pipeline::containers::read_matroska_chapters(source)?,
        _ => vec![],
    };
    let mut writer = Mp4Writer::create_with_file(
        stage,
        file,
        settings.width,
        settings.height,
        ((u64::from(num) + u64::from(den) / 2) / u64::from(den)).max(1) as u32,
        &MediaTags::default(),
        &chapters,
    )?;
    writer.set_yolo(yolo)?;
    writer.set_video_codec(*b"png ", [0; 4], vec![]);
    writer.set_video_sample_depth(u16::from(raster.depth) * if raster.alpha { 4 } else { 3 });
    // Pixels are full-range RGB now, even when the source was limited YUV.
    writer.set_color_info(
        header.color.primaries,
        header.color.transfer_characteristics,
        0,
        true,
    );
    if let Some(icc) = header.icc_profile {
        writer.set_color_icc(icc);
    }

    let mut durations = Vec::new();
    durations
        .try_reserve_exact(header.frame_count)
        .map_err(|e| e.to_string())?;
    let mut delay_ticks = None;
    let (clock, delta, delay) = match kind {
        SourceKind::Mp4 => {
            let moov = mp4::top_level_box_budgeted(source, b"moov", yolo)?;
            let index = mp4::tracks_from_header_budgeted(moov.as_slice(), yolo)?;
            writer.retain_video_display(moov.as_slice())?;
            drop(moov);
            let tracks = index.tracks();
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("Missing picture track")?;
            writer.set_hdr_boxes(
                video
                    .hdr_boxes
                    .iter()
                    .filter(|(code, _)| matches!(code, b"mdcv" | b"clli"))
                    .cloned()
                    .collect(),
            );
            for sample in video.presentation_timeline()?.samples {
                durations
                    .push(u32::try_from(sample.duration).map_err(|_| "Picture duration overflow")?);
            }
            copy_tracks(source, tracks, &mut writer, policy, stop)?;
            if video.start_delay_timescale == video.timescale {
                delay_ticks = u32::try_from(video.start_delay_ticks).ok();
            }
            (video.timescale, video.sample_delta, video.start_delay_ms)
        }
        SourceKind::Matroska => {
            let delay = matroska_sound(source, &mut writer, policy, stop)?;
            let times = header
                .presentation_ns
                .as_ref()
                .ok_or("Missing Matroska timing")?;
            for pair in times.windows(2) {
                let ns = pair[1]
                    .checked_sub(pair[0])
                    .ok_or("Reversed video timestamps")?;
                durations.push(u32::try_from(ns).map_err(|_| "Picture duration overflow")?);
            }
            (
                1_000_000_000,
                durations.first().copied().unwrap_or(0),
                delay,
            )
        }
        _ => {
            // The AVI demuxer supplies one admitted PCM track at a time.
            for i in 0..header.audio_tracks {
                check(stop)?;
                let peak = header.audio_track_decode_peak_bytes[i];
                let _sound = reserve(policy, u128::from(peak))?;
                let (audio, _) = reader.read_audio_track(i, Some(peak))?;
                let channels =
                    u16::try_from(audio.channels).map_err(|_| "Audio channel count overflow")?;
                if channels == 0 || audio.samples.is_empty() {
                    return Err("Empty soundtrack".into());
                }
                let track = writer.add_audio(AudioTrackSpec::pcm(
                    audio.name,
                    audio.language,
                    audio.sample_rate,
                    channels,
                    PcmDepth::Float32,
                ));
                writer.write_pcm_samples(track, &audio.samples)?;
            }
            durations.resize(header.frame_count, den);
            (num, den, 0)
        }
    };
    if durations.len() != header.frame_count || durations.contains(&0) {
        return Err("Picture presentation intervals do not cover all frames".into());
    }
    writer.set_picture_rate(clock, delta)?;
    let adjusted = if let Some(ticks) = delay_ticks {
        writer.set_video_delay_ticks(ticks)?;
        clock
    } else {
        writer.set_video_delay_ms(delay)?;
        mp4::delayed_rate(clock, delta, delay)?.0
    };
    let factor = adjusted / clock;
    for ticks in &mut durations {
        *ticks = ticks
            .checked_mul(factor)
            .ok_or("Delayed picture interval overflow")?;
    }
    let mut packet = Vec::new();
    packet
        .try_reserve_exact(size as usize)
        .map_err(|e| e.to_string())?;
    let mut execution = ExecutionReceipt::default();
    for index in 0..header.frame_count {
        check(stop)?;
        let frame = match reader.load_frame(index)? {
            PrecisionFrame::Rgb16(rgb) => rgb,
            PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
        };
        if (frame.width() as usize, frame.height() as usize) != (sw, sh)
            || (!raster.alpha && frame.alpha().is_some_and(|a| a.iter().any(|&v| v != 65535)))
        {
            return Err("Source geometry or alpha changed within the video".into());
        }
        packet.clear();
        let frame_receipt = raster.write(
            &mut packet,
            true,
            &[],
            &plan,
            |i| {
                let c = frame.pixels()[i];
                [c.r, c.g, c.b, frame.alpha().map_or(65535, |a| a[i])]
            },
            stop,
        )?;
        execution.merge(&frame_receipt);
        writer.write_video_sample(&packet, true)?;
    }
    writer.set_video_durations(&durations)?;
    check(stop)?;
    writer.finish()?;
    check(stop)?;
    let index = mp4::read_tracks_budgeted(stage, yolo)?;
    let tracks = index.tracks();
    let out = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing output video")?;
    let audio = tracks.iter().filter(|t| t.is_audio()).count();
    if audio != header.audio_tracks
        || out.sample_durations != durations
        || out.start_delay_ms != delay
        || delay_ticks.is_some_and(|t| u64::from(t) != out.start_delay_ticks)
        || out.timescale != adjusted
        || out.width != settings.width
        || out.height != settings.height
    {
        return Err("Output movie track geometry or timing changed during export".into());
    }
    Ok(
        json!({"source_width":sw,"source_height":sh,"frames":out.sizes.len(),"workers":plan.workers(),
        "bit_depth":raster.depth,"alpha":raster.alpha,"video_codec":"png","audio_tracks":audio,
        "audio_preserved":audio>0,"timescale":out.timescale,"duration_ticks":out.duration_ticks,
        "fps_numerator":num,"fps_denominator":den,"execution":execution.to_json()}),
    )
}

#[cfg(test)]
#[test]
fn continuous_scale_streams_avi_with_alpha_and_pcm() {
    use crate::legacy_footage::{write_avi, AviVideoCodec};
    let _lock = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("scale-avi");
    let source = dir.path.join("coverage.avi");
    let output = dir.path.join("coverage.mov");
    let sound = crate::audio_mastering::Soundtrack::new(
        48000,
        1,
        (0..4800)
            .map(|i| if i % 40 < 20 { 0.25 } else { -0.25 })
            .collect(),
    );
    let pictures = [[35, 75, 105, 128], [64, 100, 200, 239], [78, 99, 188, 255]]
        .map(|pixel| pixel.repeat(16 * 12));
    write_avi(
        &source,
        16,
        12,
        (30, 1),
        AviVideoCodec::Rgba32,
        &pictures,
        &[(&sound, 24)],
    )
    .unwrap();
    let request = json!({"source":source,"output":output,"width":29,"height":21,"workers":3});
    let result =
        crate::engine_cli::operation("continuous_scale_upscaling", &request.to_string()).unwrap();
    assert_eq!(result["audio_tracks"], 1);
    assert_eq!(result["frames"], 3);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.timescale, 30);
    assert_eq!(video.sample_durations, [1, 1, 1]);
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    let samples = audio
        .read_pcm_samples(&mut File::open(&output).unwrap())
        .unwrap();
    assert_eq!(samples.len(), sound.samples.len());
    assert!(samples
        .iter()
        .zip(sound.samples)
        .all(|(a, b)| (a - b).abs() < 0.000001));
    for (index, picture) in pictures.iter().enumerate() {
        let selector = preview_media_io::FrameSelector {
            frame: Some(index as u64),
            ..Default::default()
        };
        let frame = preview_media_io::read_source_frame(&output, &selector, 0).unwrap();
        assert_eq!((frame.width, frame.height, frame.has_alpha), (29, 21, true));
        let rgba = [2, 1, 0, 3].map(|i| u16::from(picture[i]) * 257);
        assert!(frame.rgba16.chunks_exact(4).all(|p| p == rgba));
    }
}
