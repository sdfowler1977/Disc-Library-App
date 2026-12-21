//! Shared file inspection and MP4 delivery for the command, UI and served tools.
use crate::media_pipeline::{
    legacy::Legacy,
    mp4,
    source::{self, SourceKind},
    transport,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

fn codec(code: u32) -> String {
    let tag = code.to_le_bytes();
    match source::codec_name(code) {
        "" if tag.iter().all(u8::is_ascii_graphic) => String::from_utf8_lossy(&tag).into_owned(),
        "" => "unknown".into(),
        name => name.into(),
    }
}

pub fn file_decoder(path: &Path) -> Result<bool, String> {
    Ok(match source::detect(path) {
        Ok(SourceKind::Mp4) => mp4::read_tracks(path)?.iter().any(|track| {
            track.is_video()
                && (matches!(track.codec.as_str(), "hvc1" | "hev1")
                    || matches!(track.avcc_record.get(1), Some(77 | 100)))
        }),
        Ok(SourceKind::Avi) => source::codec_name(source::probe(path)?.video) == "mpeg4",
        Ok(SourceKind::Asf | SourceKind::Legacy(Legacy::Bink2)) => true,
        Ok(SourceKind::TransportStream) => source::probe(path)?.video == source::VIDEO_H264,
        _ => false,
    })
}

pub fn probe(path: &Path) -> Result<Value, String> {
    let kind = match source::detect(path) {
        Ok(kind) => kind,
        Err(_) if crate::footage::looks_like_hevc_annexb(path)? => {
            let data = fs::read(path).map_err(|e| e.to_string())?;
            let stream = crate::hevc_av1::parse_hevc_stream(&data)?;
            let sequence = stream
                .sequence_parameter_set
                .ok_or("Missing HEVC sequence header")?;
            let (width, height) = sequence.display_size();
            return Ok(json!({"container":"annexb","codec":"hevc","width":width,"height":height}));
        }
        Err(e) => return Err(e),
    };
    if kind == SourceKind::Mp4 {
        let tracks = mp4::read_tracks(path)?;
        let video = tracks
            .iter()
            .find(|t| t.is_video())
            .ok_or("No movie picture track")?;
        let name = match video.codec.as_str() {
            "avc1" | "avc3" => "h264",
            "hvc1" | "hev1" => "hevc",
            other => other,
        };
        let mut info = json!({"container":"mp4","codec":name,"sample_entry":video.codec,
            "width":video.width,"height":video.height,"samples":video.sizes.len(),
            "audio":audio_info(&tracks)});
        if name == "h264" {
            info["profile"] = json!(match video.avcc_record.get(1) {
                Some(100) => "High",
                Some(77) => "Main",
                Some(66) => "Baseline",
                _ => "Other",
            });
        }
        return Ok(info);
    }
    if matches!(kind, SourceKind::Legacy(Legacy::Bink1 | Legacy::Bink2)) {
        let mut file = fs::File::open(path).map_err(|e| format!("Cannot open Bink source: {e}"))?;
        let file_len = file.metadata().map_err(|e| format!("Cannot measure Bink source: {e}"))?.len();
        let mut header = [0u8; 44];
        if file_len >= 44 {
            file.read_exact(&mut header).map_err(|e| format!("Truncated Bink movie header: {e}"))?;
            let tracks = u32::from_le_bytes(header[40..44].try_into().unwrap()) as usize;
            let prefix_len = 44usize.checked_add(tracks.checked_mul(12).ok_or("Bink track table overflow")?)
                .ok_or("Bink track table overflow")?;
            if u64::try_from(prefix_len).map_err(|_| "Bink header exceeds file address space")? > file_len {
                return Err("Truncated Bink track or frame index".into());
            }
            let mut prefix = Vec::new();
            prefix.try_reserve_exact(prefix_len).map_err(|_| "Cannot allocate Bink header")?;
            prefix.extend_from_slice(&header);
            prefix.resize(prefix_len, 0);
            file.read_exact(&mut prefix[44..]).map_err(|e| format!("Truncated Bink track or frame index: {e}"))?;
            let description = crate::legacy_footage::describe_bink(&prefix, file_len)?;
            let audio: Vec<_> = description.audio.iter().map(|track| json!({
                "codec": if track.flags & 0x1000 != 0 { "bink-dct" } else { "bink-rdft" },
                "channels": if track.flags & 0x2000 != 0 { 2 } else { 1 },
                "sample_rate": track.rate, "flags": track.flags, "id": track.id
            })).collect();
            return Ok(json!({"container":"bink", "codec":String::from_utf8_lossy(&header[..4]),
                "width":description.width,"height":description.height,"samples":description.frame_count,
                "fps":description.fps,"audio_track_count":audio.len(),"audio":audio}));
        }
        if kind == SourceKind::Legacy(Legacy::Bink2) {
            return Err("Truncated Bink movie header".into());
        }
    }
    let info = source::probe(path)?;
    let mut header = [0; 576];
    let n = fs::File::open(path)
        .and_then(|mut f| f.read(&mut header))
        .map_err(|e| e.to_string())?;
    let container = match kind {
        SourceKind::Avi => "avi",
        SourceKind::Asf => "asf",
        SourceKind::TransportStream if transport::packet_layout(&header[..n]) == Some((192, 4)) => {
            "m2ts"
        }
        SourceKind::TransportStream => "mpegts",
        SourceKind::Legacy(Legacy::Bink1 | Legacy::Bink2) => "bink",
        SourceKind::Legacy(Legacy::Smacker) => "smacker",
        SourceKind::Legacy(Legacy::Flv) => "flv",
        SourceKind::Legacy(Legacy::Dv) => "dv",
        SourceKind::Matroska => "matroska",
        SourceKind::ProgramStream => "mpegps",
        _ => "elementary",
    };
    let mut result = json!({"container":container,"codec":codec(info.video),
        "width":info.size.0,"height":info.size.1});
    if container == "bink" && n >= 12 {
        result["codec"] = json!(String::from_utf8_lossy(&header[..4]));
        result["samples"] = json!(u32::from_le_bytes(header[8..12].try_into().unwrap()));
    }
    Ok(result)
}

fn audio_info(tracks: &[mp4::Mp4Track]) -> Value {
    Value::Array(
        tracks
            .iter()
            .filter(|t| t.handler == *b"soun")
            .map(|t| {
                json!({"codec":t.codec,"language":String::from_utf8_lossy(&t.language),
            "default":t.enabled,"samples":t.sizes.len()})
            })
            .collect(),
    )
}

// Each delivery owns a private staging directory on the destination volume.
// A failed encode cannot expose an incomplete destination or remove a prior file.
struct Stage(PathBuf);
impl Drop for Stage {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

pub fn convert(source: &Path, output: &Path, bitrate: Option<u32>) -> Result<Value, String> {
    deliver(source, output, bitrate, |_| Ok(()))
}

/// Queue imports apply the selected picture adjustments to decoded pictures
/// before the shared MP4 publication step.
pub fn import(
    source: &Path,
    output: &Path,
    target: (u32, u32),
    quality: crate::quality::Quality,
    detail: bool,
    mut progress: impl FnMut(f32) -> Result<(), String>,
) -> Result<String, String> {
    use crate::media_pipeline::{
        self as pipeline, cleanup::Cleanup, color, compute::ComputeTopology, scale::Resampler,
        types::MemoryPolicy, PictureState,
    };
    let rate = quality.kbps(target.1, false);
    let (w, h) = (target.0 as usize, target.1 as usize);
    let receipt = deliver(source, output, Some(rate), |clip| {
        if !detail && !quality.cleanup() && (clip.width, clip.height) == (w, h) {
            return progress(0.5);
        }
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut state = PictureState::new(detail && !quality.grain(), None, None);
        let mut cleanup = Cleanup::default();
        let count = clip.frames.len();
        for (index, rgb) in clip.frames.iter_mut().enumerate() {
            progress(index as f32 / count as f32)?;
            let (y, u, v) = color::rgb24_to_yuv420p(rgb, clip.width, clip.height)?;
            if index == 0 && quality.cleanup() {
                let mut samples = Vec::new();
                pipeline::measure_block(&mut samples, &y, clip.width, clip.height);
                cleanup = Cleanup::from_settings(
                    quality.texture(),
                    crate::restoration::pick_block(&samples),
                );
                if quality.grain() {
                    cleanup.sharpen = 0.0;
                }
            }
            state.grain = quality.grain().then(crate::grain_dither::Settings::default);
            let (y, u, v) = pipeline::prepare(
                &y,
                &u,
                &v,
                clip.width,
                clip.height,
                w,
                h,
                None,
                &topology,
                &cleanup,
                Resampler::Bicubic,
                &mut state,
            )?;
            *rgb = color::yuv420p_to_rgb24(&y, &u, &v, w, h)?;
        }
        clip.width = w;
        clip.height = h;
        Ok(())
    })?;
    Ok(format!("{w} × {h} · {} pictures · MP4", receipt["frames"]))
}

fn deliver(
    source: &Path,
    output: &Path,
    bitrate: Option<u32>,
    prepare: impl FnOnce(&mut crate::footage::Clip) -> Result<(), String>,
) -> Result<Value, String> {
    if !output
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
    {
        return Err("Movie output must be MP4".into());
    }
    if output.try_exists().map_err(|e| e.to_string())? {
        return Err("The output already exists".into());
    }
    let rate = match bitrate {
        Some(0) => return Err("Movie bitrate must be positive".into()),
        Some(rate) => rate,
        None => disc_library::movie_bitrate(&crate::engine_cli::runtime_settings()?)?,
    };
    let mut result = probe(source)?;
    let (mut clip, compressed, timing) = match result["container"].as_str() {
        Some("mp4") => match crate::footage::mp4_compressed_audio(source)? {
            Some(audio) => {
                let (clip, timing) = crate::footage::read_mp4_timed(source, false)?;
                (clip, Some(audio), timing)
            },
            None => {
                let (clip, timing) = crate::footage::read_mp4_timed(source, true)?;
                (clip, None, timing)
            },
        },
        Some("m2ts" | "mpegts") => crate::footage::transport_movie_timed(source)?,
        _ => (crate::footage::read(source)?, None, None),
    };
    if clip.frames.is_empty() {
        return Err("No decoded movie pictures".into());
    }
    prepare(&mut clip)?;
    clip.audio
        .sort_by_key(|a| !a.language.eq_ignore_ascii_case(b"eng"));
    let languages: Vec<_> = match &compressed {
        Some(tracks) => tracks.iter().map(|t| t.spec.language_iso639_2).collect(),
        None => clip.audio.iter().map(|t| t.language).collect(),
    };
    let dir = output.with_file_name(format!(".movie-{}", crate::queue::id()));
    fs::create_dir(&dir).map_err(|e| format!("Cannot stage movie: {e}"))?;
    let stage = Stage(dir);
    let part = stage.0.join("movie.mp4");
    crate::footage::write_with_audio_timed(
        &part,
        &clip,
        rate,
        &Default::default(),
        compressed.as_deref(),
        timing.as_ref(),
    )?;
    let tracks = mp4::read_tracks(&part)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Missing output picture track")?;
    let audio: Vec<_> = tracks.iter().filter(|t| t.handler == *b"soun").collect();
    if video.sizes.len() != clip.frames.len()
        || video.width as usize != clip.width
        || video.height as usize != clip.height
        || video.sizes.contains(&0)
        || audio.len() != languages.len()
        || audio
            .iter()
            .enumerate()
            .any(|(i, t)| t.sizes.is_empty() || t.language != languages[i] || t.enabled != (i == 0))
    {
        return Err("Incomplete movie or incorrect soundtrack order".into());
    }
    result["frames"] = json!(clip.frames.len());
    result["fps"] = json!(clip.fps);
    result["output"] = json!(output);
    result["output_container"] = json!("mp4");
    result["output_audio"] = audio_info(&tracks);
    result["bitrate_kbps"] = json!(rate);
    crate::queue::publish(&part, output)?;
    Ok(result)
}
