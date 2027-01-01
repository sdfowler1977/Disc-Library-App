//! Replace one presented waveform while retaining the original video clock,
//! composition order, sample descriptions, references and alternative tracks.
use super::*;
use disc_library::{
    audio_codecs::{alac::AlacStreamEncoder, flac},
    media_pipeline::{
        aac::{AacEncoder, AacPcmStream},
        ac3::Ac3StreamEncoder,
    },
};

fn io(err: std::io::Error) -> String {
    format!("Movie storage: {err}")
}

/// Requested output audio codec for timing-corrected soundtracks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputCodec {
    #[default]
    Auto,
    Pcm,
    Alac,
    Flac,
    Aac,
    Ac3,
    Opus,
    Vorbis,
}

impl OutputCodec {
    pub fn parse(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "pcm" => Ok(Self::Pcm),
            "alac" => Ok(Self::Alac),
            "flac" => Ok(Self::Flac),
            "aac" => Ok(Self::Aac),
            "ac3" | "ac-3" => Ok(Self::Ac3),
            "opus" => Ok(Self::Opus),
            "vorbis" => Ok(Self::Vorbis),
            other => Err(format!(
                "Unsupported audio_codec {other:?}; choose auto, pcm, alac, flac, aac, ac3, opus, or vorbis"
            )),
        }
    }
}

/// Requested output sample bit depth / format for PCM or lossless audio codecs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputBitDepth {
    #[default]
    Auto,
    Int16,
    Int24,
    Int32,
    Float32,
    Float64,
}

impl OutputBitDepth {
    pub fn parse(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "16" => Ok(Self::Int16),
            "24" => Ok(Self::Int24),
            "32" => Ok(Self::Int32),
            "32f" => Ok(Self::Float32),
            "64f" => Ok(Self::Float64),
            other => Err(format!(
                "Unsupported audio_bit_depth {other:?}; choose auto, 16, 24, 32, 32f, or 64f"
            )),
        }
    }

    pub fn label(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Int16 => Some("16"),
            Self::Int24 => Some("24"),
            Self::Int32 => Some("32"),
            Self::Float32 => Some("32f"),
            Self::Float64 => Some("64f"),
        }
    }

    pub fn from_pcm_depth(depth: PcmDepth) -> Self {
        match depth {
            PcmDepth::Bits16 => Self::Int16,
            PcmDepth::Bits24 => Self::Int24,
            PcmDepth::Bits32 => Self::Int32,
            PcmDepth::Float32 => Self::Float32,
            PcmDepth::Float64 => Self::Float64,
        }
    }
}

/// Runtime-configurable audio output format and precision.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AudioOutputSpec {
    pub codec: OutputCodec,
    pub bit_depth: OutputBitDepth,
    pub bitrate_kbps: u32,
}

/// Return the movie-time interval actually selected by a linear edit list.
/// Do not align hidden encoder priming samples or a discarded trailing edit.
pub fn presentation_span(moov: &[u8], index: usize, track: &Mp4Track) -> R<(f64, Option<f64>)> {
    let (_, (a, b)) = iter_boxes(moov)
        .filter(|(id, _)| id == b"trak")
        .nth(index)
        .ok_or("Missing movie track")?;
    let body = &moov[a..b];
    validate_source_elst(body)?;
    if track.movie_timescale == 0 || track.timescale == 0 {
        return Err("Invalid movie clock".into());
    }
    let scale = 1000. / track.movie_timescale as f64;
    let start = track.edit_delay_ticks as f64 * scale;
    let list = find_box(body, b"edts").and_then(|e| find_box(e, b"elst"));
    let end = if let Some(bytes) = list {
        let count = u32::from_be_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let width = if bytes[0] == 1 { 20 } else { 12 };
        bytes[8..]
            .chunks_exact(width)
            .take(count)
            .last()
            .and_then(|edit| {
                let duration = if width == 20 {
                    u64::from_be_bytes(edit[..8].try_into().unwrap())
                } else {
                    u32::from_be_bytes(edit[..4].try_into().unwrap()) as u64
                };
                (duration != 0).then_some(start + duration as f64 * scale)
            })
    } else {
        None
    };
    Ok((start, end))
}

fn clock_header(id: &[u8; 4], original: &[u8]) -> R<Vec<u8>> {
    let mut body = original.to_vec();
    let end = if body.first() == Some(&1) { 20 } else { 12 };
    body.get_mut(4..end)
        .ok_or("Truncated movie clock header")?
        .fill(0);
    Ok(box_wrap(id, &body))
}

fn replace_child(
    original: &[u8],
    tag: &[u8; 4],
    field: &[u8; 4],
    value: &[u8],
    flatten: bool,
    track: &Mp4Track,
    frames: u64,
) -> R<Vec<u8>> {
    let mut body = Vec::new();
    for (id, (a, b)) in iter_boxes(original) {
        let part = &original[a..b];
        if &id == field {
            body.extend(value);
        } else if is_provenance_box(&id) || (flatten && &id == b"edts") {
            continue;
        } else if &id == b"hdlr" {
            body.extend(sanitize_hdlr(part));
        } else if &id == b"mdhd" && flatten {
            let mut header = part.to_vec();
            let pos = if part.first() == Some(&1) { 20 } else { 12 };
            header
                .get_mut(pos..pos + 4)
                .ok_or("Truncated sound header")?
                .copy_from_slice(&track.sample_rate.to_be_bytes());
            body.extend(timed_header(&id, &header, frames)?);
        } else if matches!(&id, b"mdhd" | b"tkhd") {
            body.extend(clock_header(&id, part)?);
        } else {
            body.extend(box_wrap(&id, part));
        }
    }
    Ok(box_wrap(tag, &body))
}

fn sound_entry_stsd(fourcc: &[u8; 4], t: &Mp4Track, sample_bits: u16, cfg: &[u8]) -> Vec<u8> {
    let mut entry = vec![0; 28];
    entry[6..8].copy_from_slice(&1u16.to_be_bytes());
    entry[16..18].copy_from_slice(&t.channels.to_be_bytes());
    entry[18..20].copy_from_slice(&sample_bits.to_be_bytes());
    // ISO/IEC 14496-12 Section 12.2.3 (AudioSampleEntry): samplerate is an unsigned
    // 16.16 fixed-point field whose integer part fits in u16 (max 65535); higher rates
    // are carried in mdhd timescale and codec configuration.
    entry[24..28].copy_from_slice(&(t.sample_rate.min(65535) << 16).to_be_bytes());
    entry.extend_from_slice(cfg);
    let mut sd = 1u32.to_be_bytes().to_vec();
    sd.extend(box_wrap(fourcc, &entry));
    full_box(b"stsd", 0, 0, &sd)
}

fn alac_description(t: &Mp4Track, cookie: &[u8], bit_depth: u8) -> Vec<u8> {
    sound_entry_stsd(
        b"alac",
        t,
        u16::from(bit_depth),
        &full_box(b"alac", 0, 0, cookie),
    )
}

fn flac_description(t: &Mp4Track, flac_header: &[u8], bit_depth: u8) -> Vec<u8> {
    let blocks = flac_header.strip_prefix(b"fLaC").unwrap_or(flac_header);
    sound_entry_stsd(
        b"fLaC",
        t,
        u16::from(bit_depth),
        &full_box(b"dfLa", 0, 0, blocks),
    )
}

fn pcm_description(t: &Mp4Track, format: PcmFormat) -> Vec<u8> {
    let cfg = if matches!(
        format.depth,
        PcmDepth::Bits24 | PcmDepth::Bits32 | PcmDepth::Float32 | PcmDepth::Float64
    ) {
        let flag = u16::from(format.order == PcmOrder::Little);
        box_wrap(b"enda", &flag.to_be_bytes())
    } else {
        Vec::new()
    };
    sound_entry_stsd(format.entry, t, format.depth.bits(), &cfg)
}

fn source_alac_bit_depth(cookie: &[u8]) -> Option<u8> {
    let cfg = if cookie.len() >= 28 && cookie[..4] == [0, 0, 0, 0] {
        &cookie[4..28]
    } else if cookie.len() >= 24 {
        &cookie[..24]
    } else {
        return None;
    };
    let bits = cfg[5];
    matches!(bits, 16 | 24 | 32).then_some(bits)
}

fn source_flac_bit_depth(header: &[u8]) -> Option<u8> {
    let info = if header.len() >= 42 && &header[..4] == b"fLaC" {
        &header[8..42]
    } else if header.len() >= 34 {
        &header[..34]
    } else {
        return None;
    };
    let packed = u64::from_be_bytes(info[10..18].try_into().ok()?);
    let bps = (((packed >> 36) & 0x1F) as u8) + 1;
    matches!(bps, 8 | 16 | 24).then_some(bps)
}

fn sound_tables(
    out: &mut BufWriter<File>,
    t: &Mp4Track,
    stsd: &[u8],
    pcm: &[f64],
    offset: u64,
    spec: AudioOutputSpec,
    check: &dyn Fn() -> R<()>,
) -> R<(Vec<u8>, Option<&'static str>)> {
    let channels = t.channels as usize;
    if channels == 0 || t.sample_rate == 0 || pcm.is_empty() || pcm.len() % channels != 0 {
        return Err("Invalid replacement soundtrack".into());
    }
    let total_frames = pcm.len() / channels;
    let codec = match spec.codec {
        OutputCodec::Auto => {
            if t.pcm.is_some() {
                OutputCodec::Pcm
            } else if t.codec == "fLaC" {
                OutputCodec::Flac
            } else {
                OutputCodec::Alac
            }
        }
        other => other,
    };

    let mut sizes = Vec::new();
    let mut durations = Vec::new();
    let mut total_bytes = 0u64;
    let mut packet = |bytes: &[u8], frames: u32| -> R<()> {
        sizes.push(u32::try_from(bytes.len()).map_err(|_| "Audio packet too large")?);
        durations.push(frames);
        total_bytes = total_bytes.saturating_add(bytes.len() as u64);
        out.write_all(bytes).map_err(io)
    };

    let (mut tables, reported_depth) = match codec {
        OutputCodec::Pcm => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let format = match spec.bit_depth {
                OutputBitDepth::Auto => t
                    .pcm
                    .unwrap_or_else(|| PcmFormat::output(PcmDepth::Bits24)),
                OutputBitDepth::Int16 => PcmFormat::output(PcmDepth::Bits16),
                OutputBitDepth::Int24 => PcmFormat::output(PcmDepth::Bits24),
                OutputBitDepth::Int32 => PcmFormat::output(PcmDepth::Bits32),
                OutputBitDepth::Float32 => PcmFormat::output(PcmDepth::Float32),
                OutputBitDepth::Float64 => PcmFormat::output(PcmDepth::Float64),
            };
            let mut bytes = Vec::new();
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                bytes.clear();
                format.encode_f64(chunk, &mut bytes);
                packet(&bytes, (chunk.len() / channels) as u32)?;
            }
            let stsd_box = if t.pcm == Some(format) {
                box_wrap(b"stsd", stsd)
            } else {
                pcm_description(t, format)
            };
            (stsd_box, OutputBitDepth::from_pcm_depth(format.depth).label())
        }
        OutputCodec::Alac => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let depth = match spec.bit_depth {
                OutputBitDepth::Auto => source_alac_bit_depth(&t.alac_cookie).unwrap_or(24),
                OutputBitDepth::Int16 => 16,
                OutputBitDepth::Int24 => 24,
                OutputBitDepth::Int32 => 32,
                OutputBitDepth::Float32 | OutputBitDepth::Float64 => {
                    return Err(
                        "ALAC supports 16, 24, or 32-bit integer samples; select PCM for float output"
                            .into(),
                    );
                }
            };
            let mut encoder = AlacStreamEncoder::new_with_bit_depth(t.sample_rate, channels, depth)?;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                for (bytes, n) in encoder.push_f64(chunk)? {
                    packet(&bytes, n)?;
                }
            }
            if let Some((bytes, n)) = encoder.finish()? {
                packet(&bytes, n)?;
            }
            let label = match depth {
                16 => Some("16"),
                24 => Some("24"),
                32 => Some("32"),
                _ => None,
            };
            (alac_description(t, &encoder.magic_cookie(), depth), label)
        }
        OutputCodec::Flac => {
            if spec.bitrate_kbps != 0 {
                return Err("audio_bitrate_kbps applies only to lossy audio codecs".into());
            }
            let depth = match spec.bit_depth {
                OutputBitDepth::Auto => source_flac_bit_depth(&t.avcc_record)
                    .filter(|&b| matches!(b, 16 | 24))
                    .unwrap_or(24),
                OutputBitDepth::Int16 => 16,
                OutputBitDepth::Int24 => 24,
                OutputBitDepth::Int32 | OutputBitDepth::Float32 | OutputBitDepth::Float64 => {
                    return Err("FLAC supports 16 or 24-bit integer samples".into());
                }
            };
            check()?;
            let (header, frames) =
                flac::encode_flac_packets_f64(pcm, t.sample_rate, channels, depth)?;
            for (bytes, n) in frames {
                check()?;
                packet(&bytes, n)?;
            }
            let label = if depth == 16 { Some("16") } else { Some("24") };
            (flac_description(t, &header, depth), label)
        }
        OutputCodec::Aac => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for AAC"
                        .into(),
                );
            }
            // ISO/IEC 14496-3 Table 1.19 channelConfiguration 1..=7 maps to 1, 2, 3, 4, 5, 6, or 8 channels.
            if !matches!(channels, 1 | 2 | 3 | 4 | 5 | 6 | 8) {
                return Err(format!("AAC-LC does not support {channels} channels"));
            }
            if AacEncoder::nearest_sample_rate(t.sample_rate) != t.sample_rate {
                return Err(format!(
                    "AAC-LC does not support {} Hz without changing the sample rate",
                    t.sample_rate
                ));
            }
            // Match AacEncoder default per-channel rate (96 kbps/ch, src/media_pipeline/aac.rs).
            let bitrate_kbps = if spec.bitrate_kbps == 0 {
                96 * channels as u32
            } else {
                spec.bitrate_kbps
            };
            let encoder = AacEncoder::new(t.sample_rate, t.channels, bitrate_kbps);
            let asc = encoder.audio_specific_config();
            let mut stream = AacPcmStream::new(encoder);
            let mut f32_buf = Vec::new();
            let mut encoded_frames = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                f32_buf.clear();
                f32_buf.extend(chunk.iter().map(|&s| s as f32));
                for frame in stream.push_f32(&f32_buf) {
                    let rem = total_frames.saturating_sub(encoded_frames);
                    if rem == 0 {
                        break;
                    }
                    let take = 1024usize.min(rem);
                    packet(&frame.data, take as u32)?;
                    encoded_frames += take;
                }
            }
            for frame in stream.finish() {
                let rem = total_frames.saturating_sub(encoded_frames);
                if rem == 0 {
                    break;
                }
                let take = 1024usize.min(rem);
                packet(&frame.data, take as u32)?;
                encoded_frames += take;
            }
            // ISO/IEC 14496-1 DecoderConfigDescriptor.avgBitrate is an unsigned 32-bit bits/s field.
            let dur_secs = total_frames as f64 / f64::from(t.sample_rate);
            let avg_bps = ((total_bytes as f64 * 8.0) / dur_secs)
                .round()
                .clamp(0.0, f64::from(u32::MAX)) as u32;
            (
                sound_entry_stsd(b"mp4a", t, 16, &write_esds_aac(&asc, avg_bps)),
                None,
            )
        }
        OutputCodec::Ac3 => {
            if spec.bit_depth != OutputBitDepth::Auto {
                return Err(
                    "audio_bit_depth applies only to PCM, ALAC, or FLAC; use audio_bitrate_kbps for AC-3"
                        .into(),
                );
            }
            // ATSC A/52 Section 5.4.1: AC-3 supports 32/44.1/48 kHz (`fscod`) and 1..=6 channels (`acmod` + `lfeon`).
            if !matches!(t.sample_rate, 32_000 | 44_100 | 48_000) {
                return Err(format!(
                    "AC-3 requires 32000, 44100, or 48000 Hz audio, got {} Hz",
                    t.sample_rate
                ));
            }
            if !(1..=6).contains(&channels) {
                return Err(format!("AC-3 supports 1 to 6 channels, got {channels}"));
            }
            let mut encoder = Ac3StreamEncoder::new(t.sample_rate, channels, spec.bitrate_kbps)?;
            let header = encoder.header_syncframe();
            let mut f32_buf = Vec::new();
            let mut encoded_frames = 0usize;
            for chunk in pcm.chunks(4096 * channels) {
                check()?;
                f32_buf.clear();
                f32_buf.extend(chunk.iter().map(|&s| s as f32));
                for (bytes, n) in encoder.push_f32(&f32_buf)? {
                    let rem = total_frames.saturating_sub(encoded_frames);
                    if rem == 0 {
                        break;
                    }
                    let take = (n as usize).min(rem);
                    packet(&bytes, take as u32)?;
                    encoded_frames += take;
                }
            }
            for (bytes, n) in encoder.flush()? {
                let rem = total_frames.saturating_sub(encoded_frames);
                if rem == 0 {
                    break;
                }
                let take = (n as usize).min(rem);
                packet(&bytes, take as u32)?;
                encoded_frames += take;
            }
            (sound_entry_stsd(b"ac-3", t, 16, &write_dac3(&header)), None)
        }
        OutputCodec::Opus | OutputCodec::Vorbis => {
            return Err(
                "Opus and Vorbis output require an MKV or WebM container; select pcm, alac, flac, aac, or ac3 for MP4/MOV"
                    .into(),
            );
        }
        OutputCodec::Auto => unreachable!(),
    };
    let count =
        u32::try_from(sizes.len()).map_err(|_| "Audio sample count exceeds container range")?;
    tables.extend(timing(b"stts", 0, durations.into_iter()));
    tables.extend(write_stsc_single_chunk(count));
    tables.extend(write_stsz(&sizes));
    tables.extend(write_stco_or_co64(offset, true));
    Ok((tables, reported_depth))
}

/// The caller owns the exclusive staging file. Rebuild media offsets and
/// sizes from the bytes written. Preserve every unrelated track in order,
/// including signed composition offsets, edit lists, keyframes and captions.
pub fn replace_soundtrack(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    selected: usize,
    pcm: &[f64],
    check: &dyn Fn() -> R<()>,
) -> R<()> {
    replace_soundtrack_with_spec(
        source,
        output,
        tracks,
        selected,
        pcm,
        AudioOutputSpec::default(),
        check,
    )
    .map(|_| ())
}

/// Replace the selected audio track using the caller-requested output codec,
/// bit depth, and bitrate, returning the written sample bit-depth label when
/// applicable.
pub fn replace_soundtrack_with_spec(
    source: &Path,
    output: File,
    tracks: &[Mp4Track],
    selected: usize,
    pcm: &[f64],
    spec: AudioOutputSpec,
    check: &dyn Fn() -> R<()>,
) -> R<Option<&'static str>> {
    let moov = top_level_box_budgeted(source, b"moov", false)?;
    let raw: Vec<_> = iter_boxes(&moov).filter(|(id, _)| id == b"trak").collect();
    if raw.len() != tracks.len()
        || !tracks.get(selected).is_some_and(Mp4Track::is_audio)
        || find_box(&moov, b"mvex").is_some()
    {
        return Err("A finalized movie with complete tracks is required".into());
    }
    let mut input = File::open(source).map_err(io)?;
    let mut out = BufWriter::new(output);
    let ftyp = box_wrap(b"ftyp", &top_level_box(source, b"ftyp")?);
    out.write_all(&ftyp).map_err(io)?;
    out.write_all(b"\0\0\0\x01mdat\0\0\0\0\0\0\0\0")
        .map_err(io)?;
    let mut header = clock_header(b"mvhd", required(&moov, b"mvhd")?)?;
    let mut sample = Vec::new();
    let mut written_depth = None;
    for (index, (t, (_, (a, b)))) in tracks.iter().zip(raw).enumerate() {
        check()?;
        let track = &moov[a..b];
        let mdia = required(track, b"mdia")?;
        let minf = required(mdia, b"minf")?;
        let stbl = required(minf, b"stbl")?;
        let stsd = required(stbl, b"stsd")?;
        if stsd.get(4..8) != Some(&1u32.to_be_bytes()) || find_box(stbl, b"senc").is_some() {
            return Err("Audio correction requires one clear description per track".into());
        }
        let offset = out.stream_position().map_err(io)?;
        let is_selected = index == selected;
        let frames = (pcm.len() / usize::from(t.channels.max(1))) as u64;
        let tables = if is_selected {
            let (tables, depth) = sound_tables(&mut out, t, stsd, pcm, offset, spec, check)?;
            written_depth = depth;
            tables
        } else {
            let mut sizes = Vec::with_capacity(t.sizes.len());
            for i in 0..t.sizes.len() {
                if i % 128 == 0 {
                    check()?;
                }
                read_sample_into(&mut input, t, i, &mut sample)?;
                sanitize_track_sample(t, &mut sample, t.sizes.len() == 1)?;
                sizes.push(u32::try_from(sample.len()).map_err(|_| "Packet size overflow")?);
                out.write_all(&sample).map_err(io)?;
            }
            let mut tables = sanitize_stsd(stsd, t.is_video())?;
            for (id, (a, b)) in iter_boxes(stbl) {
                if !matches!(
                    &id,
                    b"stsd" | b"stsz" | b"stz2" | b"stco" | b"co64" | b"stsc"
                ) && !is_provenance_box(&id)
                {
                    tables.extend(box_wrap(&id, &stbl[a..b]));
                }
            }
            tables.extend(write_stsc_single_chunk(sizes.len() as u32));
            tables.extend(write_stsz(&sizes));
            tables.extend(write_stco_or_co64(offset, true));
            tables
        };
        let info = replace_child(
            minf,
            b"minf",
            b"stbl",
            &box_wrap(b"stbl", &tables),
            is_selected,
            t,
            frames,
        )?;
        let media = replace_child(mdia, b"mdia", b"minf", &info, is_selected, t, frames)?;
        header.extend(replace_child(
            track, b"trak", b"mdia", &media, is_selected, t, frames,
        )?);
    }
    let title = read_mp4_title(source)?
        .filter(|s| !looks_like_provenance(s))
        .unwrap_or_default();
    let chapters = find_box(&moov, b"udta")
        .and_then(|v| find_box(v, b"chpl"))
        .map(|c| box_wrap(b"chpl", c));
    if !title.is_empty() || chapters.is_some() {
        header.extend(rebuild_udta_with_title(chapters.as_deref(), &title, 0, 0));
    }
    let end = out.stream_position().map_err(io)?;
    let movie = box_wrap(b"moov", &header);
    verify_clean_metadata(&[ftyp.as_slice(), movie.as_slice()].concat())?;
    out.write_all(&movie).map_err(io)?;
    out.seek(SeekFrom::Start(ftyp.len() as u64 + 8))
        .map_err(io)?;
    out.write_all(&(end - ftyp.len() as u64).to_be_bytes())
        .map_err(io)?;
    out.flush().map_err(io)?;
    out.get_ref().sync_all().map_err(io)?;
    Ok(written_depth)
}
