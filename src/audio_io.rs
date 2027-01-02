//! Unified pure-Rust multi-format audio and media container I/O.
//!
//! Reads and writes the full supported audio and container union (WAV, FLAC,
//! ALAC, M4A, MP3, MP2, AAC, AC-3, AIFF/AIFC, IRCAM .sf, OGG Vorbis, Opus,
//! MP4, MKV, MOV, plus legacy video/audio containers via `footage::read`),
//! preserves all audio tracks with English ordered first and default,
//! preserves video streams intact across MP4/MKV/MOV outputs, and verifies
//! every written output's real container and codec bytes against its
//! requested format and extension.

use std::fs;
use std::path::Path;

use disc_library::audio_codecs::{
    aiff, alac, au, caf, flac, ircam, mpeg_audio, ogg, opus, order_english_first, pvf,
    resample_f32, AudioFormat, PcmTrack,
};
use disc_library::media_organizer::{probe_magic, MediaSignature};

use crate::audio_mastering::{decode_wave, write_wave, Soundtrack, WaveFormat};
use crate::media_pipeline::{
    aac::{encode_adts_aac, AacEncoder},
    aac_lc, ac3, active_topology, color,
    containers,
    h264::{strip_non_playback_sei, RealH264Encoder},
    metadata,
    mkv::{
        self, strip_hevc_non_playback_sei, MkvAudioTrack, MkvPacket, MkvSubtitleTrack,
        MkvVideoTrack,
    },
    mp4::{self, AudioTrackSpec, Mp4Brand, Mp4Writer},
    types::MediaTags,
};

/// The indexed picture reader also supports raw timed streams and tape
/// recordings outside the general container reader. Only tape carries PCM.
pub(crate) fn indexed_sound(source: &Path) -> Result<Option<Vec<Soundtrack>>, String> {
    use std::io::Read;
    let mut signature = [0; 9];
    let mut file = fs::File::open(source).map_err(|e| e.to_string())?;
    if file.read_exact(&mut signature).is_err() {
        return Ok(None);
    }
    if &signature == b"DISCTAPE1" {
        let tape = crate::vhs_restore::read_container(source)?;
        let mut tracks = Vec::new();
        if !tape.samples.is_empty() {
            tracks.push(Soundtrack::new(tape.sample_rate, tape.channels, tape.samples));
        }
        return Ok(Some(tracks));
    }
    Ok((&signature == b"YUV4MPEG2" || &signature[..4] == b"DKIF").then(Vec::new))
}

fn picture_range(
    start: u64,
    end: u64,
    fps: (u32, u32),
    count: usize,
) -> Result<std::ops::Range<usize>, String> {
    let (num, den) = fps;
    if num == 0 || den == 0 {
        return Err("The loop source has no picture cadence".into());
    }
    let ticks = u128::from(den) * 1000;
    let frame = |ms: u64| u128::from(ms) * u128::from(num);
    let first = usize::try_from(frame(start) / ticks).map_err(|_| "Loop start exceeds the picture clock")?;
    let last = usize::try_from(frame(end).div_ceil(ticks))
        .map_err(|_| "Loop end exceeds the picture clock")?
        .min(count);
    if first >= last {
        return Err("The loop span holds no pictures".into());
    }
    Ok(first..last)
}

/// Render a loop when packet copying cannot represent the requested format.
/// This also covers sources with no audio and elementary or legacy video.
pub(crate) fn render_loop(
    source: &Path,
    start: u64,
    end: u64,
    output: &Path,
) -> Result<crate::playback_loops::Exported, String> {
    use crate::media_pipeline::source::{detect, SourceKind};
    use crate::playback_loops::{frame_at, Exported};
    let avi = output.extension().is_some_and(|e| e.eq_ignore_ascii_case("avi"));
    let format = if avi {
        None
    } else {
        Some(AudioFormat::resolve_output(output, None)?)
    };
    let movie = avi
        || format.is_some_and(AudioFormat::supports_video)
            && !output.extension().is_some_and(|e| e.eq_ignore_ascii_case("mka"));
    let mut video = None;
    let mut _picture_memory = None;
    let mut _audio_memory: Vec<disc_library::memory_budget::HostMemoryLease> = Vec::new();
    let mut audio_cropped = false;
    let mut audio = match detect(source) {
        Ok(SourceKind::Mp4) => {
            let yolo = crate::memory_budget::effective_config().mode.is_yolo();
            let tracks = mp4::read_tracks_budgeted(source, yolo)?;
            let has_video = tracks.iter().any(|t| t.is_video());
            if !movie || !has_video {
                let (decoded, leases) = crate::footage::read_mp4_audio_span_from_tracks(
                    source, &tracks, start, end, false,
                )?;
                drop(tracks);
                _audio_memory = leases;
                audio_cropped = true;
                decoded
            } else {
                drop(tracks);
                // Read the selected pictures only, even for a short loop near
                // the end of a long recording.
                use crate::footage::{PrecisionFrame, PrecisionVideoReader};
                let mut reader = PrecisionVideoReader::open(source, 2)?;
                let header = reader.header();
                let range = picture_range(start, end, header.fps, header.frame_count)?;
                let bytes = header
                    .width
                    .checked_mul(header.height)
                    .and_then(|n| n.checked_mul(3))
                    .and_then(|n| n.checked_mul(range.len()))
                    .ok_or("Loop picture size overflow")?;
                _picture_memory =
                    Some(disc_library::preview_media_io::reserve_preview_memory(bytes, 0)?);
                let mut pictures = DecodedVideo {
                    width: header.width,
                    height: header.height,
                    fps: header.fps,
                    frames: Vec::new(),
                };
                for index in range {
                    pictures.frames.push(match reader.load_frame(index)? {
                        PrecisionFrame::Yuv(frame) => frame.to_rgb24(),
                        PrecisionFrame::Rgb16(frame) => frame.to_rgb24(),
                    });
                }
                video = Some(pictures);
                drop(reader);
                let tracks = mp4::read_tracks_budgeted(source, yolo)?;
                let (decoded, leases) = crate::footage::read_mp4_audio_span_from_tracks(
                    source, &tracks, start, end, true,
                )?;
                drop(tracks);
                _audio_memory = leases;
                audio_cropped = true;
                decoded
            }
        }
        Ok(SourceKind::Matroska)
            if !movie
                || !mkv::read_mkv_metadata(source)?
                    .tracks
                    .iter()
                    .any(|t| t.track_type == 1) =>
        {
            crate::legacy_footage::read_matroska_audio_only(source)?
        }
        Ok(SourceKind::Avi) if !movie => crate::legacy_footage::read_avi_audio_only(source)?,
        Ok(SourceKind::Avi | SourceKind::Matroska) => {
            // Read the selected pictures only, even for a short loop near
            // the end of a long recording.
            use crate::footage::{PrecisionFrame, PrecisionVideoReader};
            let mut reader = PrecisionVideoReader::open(source, 2)?;
            let header = reader.header();
            let range = picture_range(start, end, header.fps, header.frame_count)?;
            let bytes = header
                .width
                .checked_mul(header.height)
                .and_then(|n| n.checked_mul(3))
                .and_then(|n| n.checked_mul(range.len()))
                .ok_or("Loop picture size overflow")?;
            _picture_memory = Some(disc_library::preview_media_io::reserve_preview_memory(bytes, 0)?);
            let mut pictures = DecodedVideo {
                width: header.width,
                height: header.height,
                fps: header.fps,
                frames: Vec::new(),
            };
            for index in range {
                pictures.frames.push(match reader.load_frame(index)? {
                    PrecisionFrame::Yuv(frame) => frame.to_rgb24(),
                    PrecisionFrame::Rgb16(frame) => frame.to_rgb24(),
                });
            }
            video = Some(pictures);
            reader.read_audio_tracks()?
        }
        Ok(kind) if kind != SourceKind::Ac3Elementary => {
            let mut clip = crate::footage::read(source)?;
            if movie && !clip.frames.is_empty() {
                let range = picture_range(start, end, clip.fps, clip.frames.len())?;
                clip.frames.truncate(range.end);
                clip.frames.drain(..range.start);
                video = Some(DecodedVideo {
                    width: clip.width,
                    height: clip.height,
                    frames: clip.frames,
                    fps: clip.fps,
                });
            }
            clip.audio
        }
        _ => {
            if let Some(sound) = indexed_sound(source)? {
                use disc_library::preview_media_io::{read_source_frame, FrameSelector};
                if movie {
                    let mut frame = read_source_frame(source, &FrameSelector::default(), 0)?;
                    let range = picture_range(start, end, frame.media.fps, frame.media.frame_count as usize)?;
                    let bytes = frame
                        .rgb
                        .len()
                        .checked_mul(range.len())
                        .ok_or("Loop picture size overflow")?;
                    _picture_memory = Some(disc_library::preview_media_io::reserve_preview_memory(bytes, 0)?);
                    let mut pictures = DecodedVideo {
                        width: frame.width as usize,
                        height: frame.height as usize,
                        fps: frame.media.fps,
                        frames: Vec::new(),
                    };
                    for i in range {
                        if i != 0 {
                            frame = read_source_frame(
                                source,
                                &FrameSelector {
                                    frame: Some(i as u64),
                                    ..Default::default()
                                },
                                0,
                            )?;
                        }
                        pictures.frames.push(std::mem::take(&mut frame.rgb));
                    }
                    video = Some(pictures);
                }
                sound
            } else {
                read_media(source)
                    .map_err(|e| format!("Cannot decode loop source: {e}"))?
                    .audio
            }
        }
    };
    let mut duration_ms = 0;
    if audio_cropped {
        for track in &audio {
            duration_ms =
                duration_ms.max(track.frames() as u64 * 1000 / u64::from(track.sample_rate));
        }
    } else {
        for track in &mut audio {
            let first = frame_at(start, track.sample_rate);
            if video.is_none() && frame_at(end, track.sample_rate) > track.frames() {
                return Err("The loop end sits past the end of the audio track".into());
            }
            let last = frame_at(end, track.sample_rate).min(track.frames());
            if first >= last {
                return Err("The loop span holds no samples on a sound track".into());
            }
            let range = first * track.channels..last * track.channels;
            track.samples.truncate(range.end);
            track.samples.drain(..range.start);
            if let Some(precise) = &mut track.source_f64_samples {
                precise.truncate(range.end);
                precise.drain(..range.start);
            }
            duration_ms =
                duration_ms.max((last - first) as u64 * 1000 / u64::from(track.sample_rate));
        }
    }
    let Some(mut pictures) = video else {
        if avi || audio.is_empty() {
            return Err("The requested loop span or output needs more media than the source contains".into());
        }
        let result = write_media(output, &MediaProgram::audio_only(audio), None, 0)?;
        return Ok(Exported {
            duration_ms,
            tracks: result.audio_tracks,
        });
    };
    let (num, den) = pictures.fps;
    let ticks = u128::from(den) * 1000;
    let frame_count = pictures.frames.len();
    if avi {
        // The uncompressed writer expects top-down, four-byte aligned BGR rows.
        let row = pictures.width * 3;
        let stride = row.next_multiple_of(4);
        for frame in &mut pictures.frames {
            let mut bytes = vec![0; stride * pictures.height];
            for (rgb, bgr) in frame.chunks_exact(row).zip(bytes.chunks_exact_mut(stride)) {
                for (from, to) in rgb.chunks_exact(3).zip(bgr.chunks_exact_mut(3)) {
                    to.copy_from_slice(&[from[2], from[1], from[0]]);
                }
            }
            *frame = bytes;
        }
        let tracks = audio.iter().map(|t| (t, 24)).collect::<Vec<_>>();
        crate::legacy_footage::write_avi(
            output,
            pictures.width,
            pictures.height,
            pictures.fps,
            crate::legacy_footage::AviVideoCodec::Rgb24,
            &pictures.frames,
            &tracks,
        )?;
    } else {
        let mut encoded = encode_decoded_video(&pictures)?;
        encoded.fps = pictures.fps;
        encoded.timescale = num;
        encoded.durations.fill(den);
        match format {
            Some(AudioFormat::Mp4) => {
                write_isobmff(output, Mp4Brand::Isom, false, Some(&encoded), &audio, None, 0, None)?
            }
            Some(AudioFormat::Mov) => {
                write_isobmff(
                    output,
                    Mp4Brand::QuickTime,
                    true,
                    Some(&encoded),
                    &audio,
                    None,
                    0,
                    None,
                )?
            }
            Some(AudioFormat::Mkv) => write_matroska(output, Some(&encoded), &audio, None, None)?,
            _ => return Err("Select a movie container for the clip".into()),
        }
    }
    let checked = crate::footage::probe_precision_header(output)?;
    if checked.frame_count != frame_count || checked.audio_tracks != audio.len() {
        return Err("The exported clip has incomplete picture or sound tracks".into());
    }
    let picture_ms = (frame_count as u128 * ticks).div_ceil(u128::from(num)) as u64;
    Ok(Exported {
        duration_ms: duration_ms.max(picture_ms),
        tracks: 1 + checked.audio_tracks,
    })
}

/// Compressed H.264 / HEVC video stream extracted from an MP4, MOV, or MKV
/// source so video can be carried through without re-encoding.
#[derive(Debug, Clone)]
pub struct CompressedVideo {
    pub sample_fourcc: [u8; 4], // b"avc1" or b"hvc1"
    pub config_fourcc: [u8; 4], // b"avcC" or b"hvcC"
    pub mkv_codec_id: String,   // "V_MPEG4/ISO/AVC" or "V_MPEGH/ISO/HEVC"
    pub config_record: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub fps: (u32, u32),
    pub samples: Vec<Vec<u8>>,
    pub durations: Vec<u32>,
    pub keyframes: Vec<bool>,
    pub composition_offsets: Vec<i32>,
    pub pts_ms: Option<Vec<u64>>,
}

/// Decoded RGB24 video frames from a legacy container (AVI, WMV, MPEG-PS, TS,
/// etc.) so video can be re-encoded into MP4/MKV/MOV when requested.
#[derive(Debug, Clone)]
pub struct DecodedVideo {
    pub width: usize,
    pub height: usize,
    pub fps: (u32, u32),
    pub frames: Vec<Vec<u8>>,
}

/// One loaded audio or audio+video program ready for processing and export.
#[derive(Debug, Clone)]
pub struct MediaProgram {
    pub video_compressed: Option<CompressedVideo>,
    pub video_decoded: Option<DecodedVideo>,
    pub audio: Vec<Soundtrack>,
}

impl MediaProgram {
    pub fn audio_only(audio: Vec<Soundtrack>) -> Self {
        Self {
            video_compressed: None,
            video_decoded: None,
            audio,
        }
    }

    pub fn has_video(&self) -> bool {
        self.video_compressed.is_some() || self.video_decoded.is_some()
    }
}

fn pcm_to_soundtrack(tr: PcmTrack) -> Soundtrack {
    let mut s = Soundtrack::new(tr.sample_rate, tr.channels, tr.samples);
    s.language = tr.language;
    s.name = tr.name;
    s
}

fn soundtrack_to_pcm(s: &Soundtrack) -> PcmTrack {
    PcmTrack {
        sample_rate: s.sample_rate,
        channels: s.channels,
        samples: s.samples.clone(),
        language: s.language,
        name: clean_track_name(&s.name),
    }
}

pub(crate) fn clean_track_name(name: &str) -> String {
    let filtered: String = name.chars().filter(|c| !c.is_control()).collect();
    let trimmed = filtered.trim();
    if trimmed.is_empty()
        || mp4::is_generic_mp4_handler_name(trimmed)
        || metadata::looks_like_provenance(trimmed)
    {
        String::new()
    } else {
        trimmed.to_owned()
    }
}

fn validate_soundtracks_in_order(tracks: &mut Vec<Soundtrack>) -> Result<(), String> {
    if tracks.is_empty() {
        return Err("Source carries no decodable audio tracks".into());
    }
    for (idx, tr) in tracks.iter_mut().enumerate() {
        if tr.frames() == 0 || tr.channels == 0 || tr.sample_rate == 0 {
            return Err(format!("Audio track {} is empty", idx + 1));
        }
        if tr.samples.iter().any(|v| !v.is_finite())
            || tr.source_f64_samples.as_ref().is_some_and(|s| {
                s.len() != tr.samples.len() || s.iter().any(|v| !v.is_finite())
            })
        {
            return Err(format!("Audio track {} contains nonfinite samples", idx + 1));
        }
        tr.name = clean_track_name(&tr.name);
    }
    Ok(())
}

fn validate_soundtracks(tracks: &mut Vec<Soundtrack>) -> Result<(), String> {
    validate_soundtracks_in_order(tracks)?;
    order_english_first(
        tracks,
        |t| t.language,
        |t| t.channels,
        |t| t.name.as_str(),
    );
    Ok(())
}

/// Read an MP4/M4A/ALAC/MOV source, extracting compressed video (if any) for
/// lossless passthrough and decoding every audio track.
fn read_isobmff(path: &Path) -> Result<MediaProgram, String> {
    let (program, _) = read_isobmff_inner(path, true)?;
    Ok(program)
}

fn read_isobmff_inner(
    path: &Path,
    reorder_english_first: bool,
) -> Result<(MediaProgram, Vec<bool>), String> {
    let tracks = mp4::read_tracks(path)?;
    let mut file =
        fs::File::open(path).map_err(|e| format!("Cannot open {}: {e}", path.display()))?;

    let video_compressed =
        if let Some(v) = tracks.iter().find(|t| t.is_video() && !t.sizes.is_empty()) {
            if matches!(v.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1") {
                let is_hevc = matches!(v.codec.as_str(), "hvc1" | "hev1");
                let (sample_fourcc, config_fourcc, mkv_codec_id) = if is_hevc {
                    (*b"hvc1", *b"hvcC", "V_MPEGH/ISO/HEVC".to_owned())
                } else {
                    (*b"avc1", *b"avcC", "V_MPEG4/ISO/AVC".to_owned())
                };
                let mut samples = Vec::with_capacity(v.sizes.len());
                mp4::visit_samples(path, (0..v.sizes.len()).map(|i| (v, i, ())), |(), raw| {
                    let cleaned = if is_hevc {
                        strip_hevc_non_playback_sei(&raw)
                    } else {
                        strip_non_playback_sei(&raw)
                    };
                    samples.push(cleaned);
                    Ok(())
                })?;
                let durations = if v.sample_durations.len() == samples.len() {
                    v.sample_durations.clone()
                } else {
                    vec![v.sample_delta.max(1); samples.len()]
                };
                let keyframes: Vec<bool> = if v.sync_samples.is_empty() {
                    (0..samples.len()).map(|i| i == 0).collect()
                } else {
                    (0..samples.len())
                        .map(|i| v.sync_samples.binary_search(&((i + 1) as u32)).is_ok())
                        .collect()
                };
                let composition_offsets: Vec<i32> = (0..samples.len())
                    .map(|i| v.composition_offset_frames(i))
                    .collect();
                let fps = if v.timescale > 0 && v.sample_delta > 0 {
                    (v.timescale, v.sample_delta)
                } else {
                    (25, 1)
                };
                Some(CompressedVideo {
                    sample_fourcc,
                    config_fourcc,
                    mkv_codec_id,
                    config_record: v.avcc_record.clone(),
                    width: v.width,
                    height: v.height,
                    timescale: v.timescale.max(1),
                    fps,
                    samples,
                    durations,
                    keyframes,
                    composition_offsets,
                    pts_ms: None,
                })
            } else {
                None
            }
        } else {
            None
        };

    let mut sound_tracks: Vec<&mp4::Mp4Track> =
        tracks.iter().filter(|t| &t.handler == b"soun").collect();
    if reorder_english_first {
        order_english_first(
            &mut sound_tracks,
            |t| t.language,
            |t| usize::from(t.channels),
            |t| t.name.as_str(),
        );
    }
    let defaults: Vec<bool> = if sound_tracks.iter().any(|t| t.enabled)
        && sound_tracks.iter().any(|t| !t.enabled)
    {
        sound_tracks.iter().map(|t| t.enabled).collect()
    } else {
        (0..sound_tracks.len()).map(|idx| idx == 0).collect()
    };

    let mut audio = decode_movie_audio(path, &mut file, sound_tracks)?;
    if reorder_english_first {
        validate_soundtracks(&mut audio)?;
    } else {
        validate_soundtracks_in_order(&mut audio)?;
    }
    Ok((
        MediaProgram {
            video_compressed,
            video_decoded: None,
            audio,
        },
        defaults,
    ))
}

/// Decode in the supplied order. Channel routing uses physical track order,
/// while the mastering workflow orders tracks by language before decoding.
pub(crate) fn decode_movie_audio(
    path: &Path,
    mut file: &mut fs::File,
    sound_tracks: Vec<&mp4::Mp4Track>,
) -> Result<Vec<Soundtrack>, String> {
    let mut audio = Vec::with_capacity(sound_tracks.len());
    for track in sound_tracks {
        let packets = (0..track.sizes.len()).map(|i| (track, i, ()));
        let mut sound = if track.is_ac3 {
            let mut raw = Vec::new();
            mp4::visit_samples(path, packets, |(), frame| {
                raw.extend(frame);
                Ok(())
            })?;
            crate::footage::pcm_from_ac3(&raw)?
        } else if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let raw = crate::footage::read_mp4_track_contiguous(&mut file, track)?;
            crate::footage::pcm_from_mp2(&raw)?
        } else if track.codec == "mp4a" {
            let (rate, channels) = aac_lc::validate_aac_lc_config(track.aac_config())?;
            let ch = if channels > 0 {
                usize::from(channels)
            } else {
                usize::from(track.channels.max(1))
            };
            let mut pkts = Vec::with_capacity(track.sizes.len());
            mp4::visit_samples(path, packets, |(), frame| {
                pkts.push(frame);
                Ok(())
            })?;
            let pcm = aac_lc::decode_audio_with_rate(&pkts, ch, rate)?;
            Soundtrack::new(rate, ch, pcm)
        } else if track.codec == "alac" {
            let mut pkts = Vec::with_capacity(track.sizes.len());
            mp4::visit_samples(path, packets, |(), frame| {
                pkts.push(frame);
                Ok(())
            })?;
            pcm_to_soundtrack(alac::decode_alac_packets(&track.alac_cookie, &pkts)?)
        } else if matches!(
            track.codec.as_str(),
            "sowt" | "twos" | "fl32" | "fl64" | "in24" | "in32" | "lpcm"
        ) {
            let raw = crate::footage::read_mp4_track_contiguous(&mut file, track)?;
            let ch = usize::from(track.channels.max(1));
            let rate = track.sample_rate.max(1);
            let mut f64_samples: Option<Vec<f64>> = None;
            let pcm: Vec<f32> = match track.codec.as_str() {
                "sowt" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "twos" | "lpcm" => raw
                    .chunks_exact(2)
                    .map(|c| f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0)
                    .collect(),
                "in24" => raw
                    .chunks_exact(3)
                    .map(|c| {
                        let v = if track.pcm_little_endian {
                            i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8
                        } else {
                            i32::from_be_bytes([c[0], c[1], c[2], 0]) >> 8
                        };
                        (f64::from(v) / 8_388_608.0) as f32
                    })
                    .collect(),
                "in32" | "fl64" => {
                    let mut exact = Vec::new();
                    track
                        .pcm
                        .ok_or("Invalid wide PCM descriptor")?
                        .decode_f64(&raw, ch, &mut exact)?;
                    let narrowed = exact.iter().map(|&v| v as f32).collect();
                    f64_samples = Some(exact);
                    narrowed
                }
                _ => raw
                    .chunks_exact(4)
                    .map(|c| {
                        if track.pcm_little_endian {
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                        } else {
                            f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                        }
                    })
                    .collect(),
            };
            let mut sound = Soundtrack::new(rate, ch, pcm);
            if let Some(format) = track.pcm {
                sound.source_pcm_float = matches!(track.codec.as_str(), "fl32" | "fl64");
                sound.source_pcm_bits = Some(format.depth.bits());
                sound.source_f64_samples = f64_samples;
            }
            sound
        } else {
            return Err(format!("Unsupported MP4 audio codec {}", track.codec));
        };
        sound.language = track.language;
        if !track.name.is_empty() && !metadata::looks_like_provenance(&track.name) {
            sound.name = track.name.clone();
        }
        audio.push(sound);
    }

    Ok(audio)
}

/// Read a Matroska source, extracting compressed video (if present) without
/// re-encoding and decoding every audio track.
fn read_mkv(path: &Path) -> Result<MediaProgram, String> {
    let (program, _) = read_mkv_inner(path, true)?;
    Ok(program)
}

fn read_mkv_inner(
    path: &Path,
    reorder_english_first: bool,
) -> Result<(MediaProgram, Vec<bool>), String> {
    let mkv_vid = mkv::extract_mkv_video(path)?;
    let video_compressed = mkv_vid.map(|v| {
        let (sample_fourcc, config_fourcc) = if v.codec_id == "V_MPEGH/ISO/HEVC" {
            (*b"hvc1", *b"hvcC")
        } else {
            (*b"avc1", *b"avcC")
        };
        let samples: Vec<Vec<u8>> = v.packets.iter().map(|p| p.data.clone()).collect();
        let durations: Vec<u32> = v
            .packets
            .iter()
            .map(|p| p.duration_ms.max(1).min(u64::from(u32::MAX)) as u32)
            .collect();
        let keyframes: Vec<bool> = v.packets.iter().map(|p| p.keyframe).collect();
        let pts_list: Vec<u64> = v.packets.iter().map(|p| p.timestamp_ms).collect();
        let step_ms = v
            .packets
            .first()
            .map(|p| p.duration_ms.max(1))
            .unwrap_or(40) as i64;
        let mut dts_ms = 0i64;
        let mut composition_offsets = Vec::with_capacity(samples.len());
        for p in &v.packets {
            let delta_frames = ((p.timestamp_ms as i64 - dts_ms) + if p.timestamp_ms as i64 >= dts_ms {
                step_ms / 2
            } else {
                -(step_ms / 2)
            }) / step_ms;
            composition_offsets.push(delta_frames as i32);
            dts_ms += p.duration_ms.max(1) as i64;
        }
        CompressedVideo {
            sample_fourcc,
            config_fourcc,
            mkv_codec_id: v.codec_id,
            config_record: v.codec_private,
            width: v.width,
            height: v.height,
            timescale: 1000,
            fps: v.fps,
            samples,
            durations,
            keyframes,
            composition_offsets,
            pts_ms: Some(pts_list),
        }
    });

    let (mut audio, defaults) = if reorder_english_first {
        let mut audio = crate::legacy_footage::read_matroska_audio_only(path)?;
        for tr in &mut audio {
            if metadata::looks_like_provenance(&tr.name) {
                tr.name.clear();
            }
        }
        validate_soundtracks(&mut audio)?;
        let defaults = (0..audio.len()).map(|idx| idx == 0).collect();
        (audio, defaults)
    } else {
        let pairs = crate::legacy_footage::read_matroska_audio_tracks_in_order(path)?;
        let mut audio = Vec::with_capacity(pairs.len());
        let mut defaults = Vec::with_capacity(pairs.len());
        for (mut tr, is_default) in pairs {
            if metadata::looks_like_provenance(&tr.name) {
                tr.name.clear();
            }
            audio.push(tr);
            defaults.push(is_default);
        }
        validate_soundtracks_in_order(&mut audio)?;
        (audio, defaults)
    };
    Ok((
        MediaProgram {
            video_compressed,
            video_decoded: None,
            audio,
        },
        defaults,
    ))
}

/// Refuse any path containing `..` (`ParentDir`) segments before reading or
/// writing media files.
pub(crate) fn refuse_parent_dir_segments(path: &Path, ctx: &str) -> Result<(), String> {
    if path
        .components()
        .any(|comp| matches!(comp, std::path::Component::ParentDir))
    {
        return Err(format!(
            "Invalid {ctx} path {}: '..' segments are not accepted",
            path.display()
        ));
    }
    Ok(())
}

/// Read any supported audio or container file into a `MediaProgram` with all
/// audio tracks ordered English-first and video preserved when present.
pub fn read_media(path: &Path) -> Result<MediaProgram, String> {
    let (program, _) = read_media_inner(path, true)?;
    Ok(program)
}

/// Read any supported audio or container file in exact physical container track
/// order alongside each track's real container default flag, without
/// re-sorting tracks English-first.
pub fn read_media_container_order(path: &Path) -> Result<(MediaProgram, Vec<bool>), String> {
    read_media_inner(path, false)
}

fn read_media_inner(
    path: &Path,
    reorder_english_first: bool,
) -> Result<(MediaProgram, Vec<bool>), String> {
    use std::io::Read;
    refuse_parent_dir_segments(path, "source")?;
    // File-backed readers need only a signature here. Holding another
    // complete movie or waveform during decode wastes the capture budget.
    let mut file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = [0u8; 16];
    let mut head_len = 0usize;
    while head_len < head.len() {
        let n = file
            .read(&mut head[head_len..])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        head_len += n;
    }
    drop(file);
    if head_len < 4 {
        return Err(format!("{}: file is empty or truncated", path.display()));
    }
    let prefix = &head[..head_len];
    let finish_audio = |mut audio: Vec<Soundtrack>| -> Result<(MediaProgram, Vec<bool>), String> {
        if reorder_english_first {
            validate_soundtracks(&mut audio)?;
        } else {
            validate_soundtracks_in_order(&mut audio)?;
        }
        let defaults = (0..audio.len()).map(|idx| idx == 0).collect();
        Ok((MediaProgram::audio_only(audio), defaults))
    };

    // 1. WAV (RIFF....WAVE or EBU Tech 3306 RF64....WAVE)
    if prefix.len() >= 12
        && (&prefix[..4] == b"RIFF" || &prefix[..4] == b"RF64")
        && &prefix[8..12] == b"WAVE"
    {
        return finish_audio(vec![decode_wave(&crate::conversion_resources::read(path)?)?]);
    }

    // 2. AIFF / AIFF-C (FORM....AIFF / AIFC)
    if prefix.len() >= 12
        && &prefix[..4] == b"FORM"
        && (&prefix[8..12] == b"AIFF" || &prefix[8..12] == b"AIFC")
    {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![pcm_to_soundtrack(aiff::decode_aiff(&bytes)?)]);
    }

    // 3. FLAC (fLaC)
    if &prefix[..4] == b"fLaC" {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![pcm_to_soundtrack(flac::decode_flac(&bytes)?)]);
    }

    // 4. Ogg (Vorbis, Opus, Ogg FLAC — multi-track supported)
    if &prefix[..4] == b"OggS" {
        let bytes = crate::conversion_resources::read(path)?;
        let audio: Vec<Soundtrack> = ogg::decode_ogg(&bytes)?
            .into_iter()
            .map(pcm_to_soundtrack)
            .collect();
        return finish_audio(audio);
    }

    // 5. ISO Base Media / QuickTime (MP4, M4A, M4B, M4V, ALAC, MOV — with or without leading ftyp)
    if prefix.len() >= 12
        && (&prefix[4..8] == b"ftyp"
            || (matches!(
                &prefix[4..8],
                b"moov" | b"mdat" | b"wide" | b"free" | b"skip"
            ) && mp4::read_tracks(path).is_ok()))
    {
        return read_isobmff_inner(path, reorder_english_first);
    }

    // 6. Matroska (MKV / MKA)
    if prefix[..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return read_mkv_inner(path, reorder_english_first);
    }

    // 7. AC-3 elementary stream (0x0B77)
    if prefix.len() >= 7 && prefix[0] == 0x0B && prefix[1] == 0x77 {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![crate::footage::pcm_from_ac3(&bytes)?]);
    }

    // 8. ID3v2-prefixed ADTS AAC or MPEG Audio Layer I / II / III
    if prefix.starts_with(b"ID3") {
        let bytes = crate::conversion_resources::read(path)?;
        let off = crate::footage::skip_id3v2_prefix(&bytes);
        if bytes.len() >= off + 7
            && bytes[off] == 0xFF
            && (bytes[off + 1] & 0xF0) == 0xF0
            && (bytes[off + 1] & 0x06) == 0
        {
            return finish_audio(vec![crate::footage::decode_adts(&bytes)?]);
        }
        return finish_audio(vec![crate::footage::pcm_from_mp2(&bytes)?]);
    }

    // 9. Raw ADTS AAC (0xFFFx with layer bits == 0)
    if prefix.len() >= 7
        && prefix[0] == 0xFF
        && (prefix[1] & 0xF0) == 0xF0
        && (prefix[1] & 0x06) == 0
    {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![crate::footage::decode_adts(&bytes)?]);
    }

    // 10. Raw MPEG Audio Layer I / II / III (MPEG sync with layer != 0)
    if prefix[0] == 0xFF && (prefix[1] & 0xE0) == 0xE0 && (prefix[1] & 0x06) != 0 {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![crate::footage::pcm_from_mp2(&bytes)?]);
    }

    // 11. IRCAM sound file (masked marker pair, big- or little-endian)
    if ircam::looks_like_ircam(prefix) {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![pcm_to_soundtrack(ircam::decode_ircam(&bytes)?)]);
    }

    // 12. Apple Core Audio Format: linear PCM, G.711, ALAC, MPEG and
    // AAC-LC through the in-house CAF decoder.
    if caf::looks_like_caf(prefix) {
        let bytes = crate::conversion_resources::read(path)?;
        let (track, file) = caf::decode_with_header(&bytes)?;
        let mut sound = pcm_to_soundtrack(track);
        let (bits, float) = caf::encoding_fidelity(&file);
        sound.source_pcm_bits = bits;
        sound.source_pcm_float = float;
        if let Some(samples) = caf::decode_f64(&bytes)? {
            sound.source_f64_samples = Some(samples);
        }
        return finish_audio(vec![sound]);
    }

    // 12. Portable Voice Format (PVF1 binary or PVF2 ASCII text header)
    if pvf::looks_like_pvf(prefix) {
        let bytes = crate::conversion_resources::read(path)?;
        return finish_audio(vec![pcm_to_soundtrack(pvf::decode_pvf(&bytes)?)]);
    }

    // 12. Sun/NeXT AU (.au / .snd) — mu-law, A-law and big-endian PCM/float
    if au::looks_like_au(prefix) {
        let bytes = crate::conversion_resources::read(path)?;
        let header = au::parse(&bytes)?;
        let mut sound = pcm_to_soundtrack(au::decode(&bytes)?);
        let (bits, float) = au::encoding_fidelity(header.encoding);
        sound.source_pcm_bits = bits;
        sound.source_pcm_float = float;
        if header.encoding == au::ENCODING_FLOAT64 {
            sound.source_f64_samples = au::decode_f64(&bytes)?;
        }
        return finish_audio(vec![sound]);
    }

    // 13. Legacy video/audio containers (AVI, WMV/ASF, MPEG-PS/VOB, MPEG-TS, FLV, Bink, Smacker, DV, etc.)
    let clip = crate::footage::read(path)?;
    let video_decoded = if !clip.frames.is_empty() && clip.width > 0 && clip.height > 0 {
        Some(DecodedVideo {
            width: clip.width,
            height: clip.height,
            fps: clip.fps,
            frames: clip.frames,
        })
    } else {
        None
    };
    let mut audio = clip.audio;
    if reorder_english_first {
        validate_soundtracks(&mut audio)?;
    } else {
        validate_soundtracks_in_order(&mut audio)?;
    }
    let defaults = (0..audio.len()).map(|idx| idx == 0).collect();
    Ok((
        MediaProgram {
            video_compressed: None,
            video_decoded,
            audio,
        },
        defaults,
    ))
}

/// Encode decoded RGB24 frames into a `CompressedVideo` (H.264 AVCC) for
/// muxing into MP4, MOV, or MKV.
fn encode_decoded_video(vid: &DecodedVideo) -> Result<CompressedVideo, String> {
    let fps_f = (f64::from(vid.fps.0.max(1)) / f64::from(vid.fps.1.max(1)))
        .round()
        .clamp(1.0, 120.0) as u32;
    let mut encoder = RealH264Encoder::new(vid.width, vid.height, fps_f, 4000);
    let topology = active_topology(crate::overrides::accelerators_enabled());
    let mut samples = Vec::with_capacity(vid.frames.len());
    let mut keyframes = Vec::with_capacity(vid.frames.len());
    for (idx, rgb) in vid.frames.iter().enumerate() {
        let (y, u, v) = color::rgb24_to_yuv420p(rgb, vid.width, vid.height)?;
        let time_us = (idx as u64).saturating_mul(1_000_000) / u64::from(fps_f.max(1));
        let (encoded, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_us, idx == 0);
        samples.push(encoded.avcc_sample);
        keyframes.push(encoded.keyframe);
    }
    let timescale = fps_f.saturating_mul(1000);
    let durations = vec![1000u32; samples.len()];
    let composition_offsets = vec![0i32; samples.len()];
    Ok(CompressedVideo {
        sample_fourcc: *b"avc1",
        config_fourcc: *b"avcC",
        mkv_codec_id: "V_MPEG4/ISO/AVC".to_owned(),
        config_record: encoder.avcc_record(),
        width: vid.width as u32,
        height: vid.height as u32,
        timescale,
        fps: (fps_f, 1),
        samples,
        durations,
        keyframes,
        composition_offsets,
        pts_ms: None,
    })
}

fn write_isobmff(
    path: &Path,
    brand: Mp4Brand,
    prefer_alac: bool,
    video: Option<&CompressedVideo>,
    tracks: &[Soundtrack],
    default_flags: Option<&[bool]>,
    bitrate_kbps: u32,
    subtitle: SubtitleTrack<'_>,
) -> Result<(), String> {
    let (w, h, fps_int) = match video {
        Some(v) => {
            let f = (f64::from(v.fps.0.max(1)) / f64::from(v.fps.1.max(1)))
                .round()
                .clamp(1.0, 240.0) as u32;
            (v.width.max(2), v.height.max(2), f)
        }
        None => (0, 0, 1),
    };
    let mut writer = Mp4Writer::create(path, w, h, fps_int, &MediaTags::default(), &[])?;
    writer.set_brand(brand);

    if let Some(v) = video {
        writer.set_video_codec(v.sample_fourcc, v.config_fourcc, v.config_record.clone());
        let avg_delta = v.durations.first().copied().unwrap_or(1000).max(1);
        let _ = writer.set_picture_rate(v.timescale.max(1), avg_delta);
        for (i, sample) in v.samples.iter().enumerate() {
            let kf = v.keyframes.get(i).copied().unwrap_or(i == 0);
            let cto = v.composition_offsets.get(i).copied().unwrap_or(0);
            writer.write_video_sample_at(sample, kf, cto)?;
        }
        if !v.durations.is_empty() {
            writer.set_video_durations(&v.durations)?;
        }
    }

    for (track_pos, tr) in tracks.iter().enumerate() {
        let track_name = clean_track_name(&tr.name);
        let use_alac = prefer_alac || !matches!(tr.channels, 1 | 2 | 3 | 4 | 5 | 6 | 8);
        let explicit_default = default_flags.and_then(|flags| flags.get(track_pos).copied());
        if use_alac {
            let pcm = soundtrack_to_pcm(tr);
            let (cookie, packets) = alac::encode_alac_packets(&pcm)?;
            let idx = writer.add_audio(AudioTrackSpec::alac(
                &track_name,
                tr.language,
                tr.sample_rate,
                tr.channels as u16,
                cookie,
            ));
            if let Some(is_default) = explicit_default {
                writer.set_audio_default(idx, is_default);
            }
            for (pkt, frame_samples) in packets {
                writer.write_audio_sample_with_duration(idx, &pkt, frame_samples.max(1))?;
            }
        } else {
            let rate = AacEncoder::nearest_sample_rate(tr.sample_rate);
            let pcm = if rate != tr.sample_rate {
                resample_f32(&tr.samples, tr.channels, tr.sample_rate, rate)
            } else {
                tr.samples.clone()
            };
            let br = if bitrate_kbps == 0 {
                (tr.channels as u32 * 96).max(128)
            } else {
                bitrate_kbps
            };
            let enc = AacEncoder::new(rate, tr.channels as u16, br);
            let asc = enc.audio_specific_config();
            let idx = writer.add_audio(AudioTrackSpec::aac(
                &track_name,
                tr.language,
                rate,
                tr.channels as u16,
                asc,
            ));
            if let Some(is_default) = explicit_default {
                writer.set_audio_default(idx, is_default);
            }
            writer.set_audio_frame_samples(idx, 1024);
            for frame in enc.encode_pcm_f32(&pcm, 0) {
                writer.write_audio_sample(idx, &frame.data)?;
            }
        }
    }

    if let Some((name, cues)) = subtitle {
        let language = tracks.first().map(|track| track.language).unwrap_or(*b"und");
        let idx = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
            name: name.to_owned(),
            language_iso639_2: language,
            width: w,
            height: h,
            palette_yuv: [0u8; 64],
            enabled: true,
        });
        for (start_ms, end_ms, text) in cues {
            // 3GPP TS 26.245 §5.17 tx3g timed-text sample begins with a 16-bit big-endian byte length.
            let length = u16::try_from(text.len()).map_err(|_| {
                format!(
                    "The subtitle line at {start_ms} ms is wider than the timed-text record carries"
                )
            })?;
            let mut sample = Vec::with_capacity(2 + text.len());
            sample.extend_from_slice(&length.to_be_bytes());
            sample.extend_from_slice(text.as_bytes());
            // ISO/IEC 14496-12 stts requires a positive sample duration (>= 1 tick at 1000 Hz timescale).
            let duration = end_ms.saturating_sub(*start_ms).max(1);
            writer.write_subtitle_sample(idx, *start_ms, duration, &sample)?;
        }
    }

    writer.finish()
}

fn write_matroska(
    path: &Path,
    video: Option<&CompressedVideo>,
    tracks: &[Soundtrack],
    default_flags: Option<&[bool]>,
    subtitle: SubtitleTrack<'_>,
) -> Result<(), String> {
    let mkv_video = video.map(|v| {
        let mut ts_ticks = 0u64;
        let ts_scale = u64::from(v.timescale.max(1));
        let min_cto = v
            .composition_offsets
            .iter()
            .copied()
            .min()
            .unwrap_or(0)
            .min(0);
        let cto_shift = i64::from(-min_cto);
        let mut packets = Vec::with_capacity(v.samples.len());
        for (i, data) in v.samples.iter().enumerate() {
            let dur_ticks = u64::from(v.durations.get(i).copied().unwrap_or(1000).max(1));
            let ts_ms = if let Some(pts_list) = v.pts_ms.as_ref().and_then(|l| l.get(i)).copied() {
                pts_list
            } else {
                let cto_frames = i64::from(v.composition_offsets.get(i).copied().unwrap_or(0))
                    + cto_shift;
                let pts_ticks = (ts_ticks as i128
                    + i128::from(cto_frames) * i128::from(dur_ticks))
                .max(0) as u64;
                (pts_ticks.saturating_mul(1000)) / ts_scale
            };
            let dur_ms = ((dur_ticks.saturating_mul(1000)) / ts_scale).max(1);
            ts_ticks = ts_ticks.saturating_add(dur_ticks);
            packets.push(MkvPacket {
                timestamp_ms: ts_ms,
                duration_ms: dur_ms,
                keyframe: v.keyframes.get(i).copied().unwrap_or(i == 0),
                data: data.clone(),
            });
        }
        MkvVideoTrack {
            codec_id: v.mkv_codec_id.clone(),
            codec_private: v.config_record.clone(),
            width: v.width,
            height: v.height,
            fps: v.fps,
            packets,
        }
    });

    let mut mkv_audio = Vec::with_capacity(tracks.len());
    for (idx, tr) in tracks.iter().enumerate() {
        let pcm = soundtrack_to_pcm(tr);
        let (codec_private, frames) = flac::encode_flac_packets(&pcm)?;
        let rate = u64::from(tr.sample_rate.max(1));
        let mut sample_pos = 0u64;
        let mut packets = Vec::with_capacity(frames.len());
        for (frame_bytes, frame_samples) in frames {
            let ts_ms = (sample_pos.saturating_mul(1000)) / rate;
            let dur_ms = ((u64::from(frame_samples).saturating_mul(1000)) / rate).max(1);
            sample_pos = sample_pos.saturating_add(u64::from(frame_samples));
            packets.push(MkvPacket {
                timestamp_ms: ts_ms,
                duration_ms: dur_ms,
                keyframe: true,
                data: frame_bytes,
            });
        }
        mkv_audio.push(MkvAudioTrack {
            codec_id: "A_FLAC".to_owned(),
            codec_private,
            sample_rate: tr.sample_rate,
            channels: tr.channels,
            bit_depth: 24,
            language: tr.language,
            name: clean_track_name(&tr.name),
            default_track: default_flags
                .and_then(|flags| flags.get(idx).copied())
                .unwrap_or(idx == 0),
            codec_delay_ns: 0,
            packets,
        });
    }

    let mut mkv_subtitles = Vec::new();
    if let Some((sub_name, cues)) = subtitle {
        let mut packets = Vec::with_capacity(cues.len());
        for (start_ms, end_ms, text) in cues {
            // RFC 9559 §5.1.4.1.24 Matroska BlockDuration is positive (>= 1 tick at 1 ms TimestampScale).
            let duration_ms = end_ms.saturating_sub(*start_ms).max(1);
            packets.push(MkvPacket {
                timestamp_ms: *start_ms,
                duration_ms,
                keyframe: true,
                data: text.as_bytes().to_vec(),
            });
        }
        mkv_subtitles.push(MkvSubtitleTrack {
            codec_id: "S_TEXT/UTF8".to_owned(),
            codec_private: Vec::new(),
            language: *b"und",
            name: clean_track_name(sub_name),
            default_track: true,
            packets,
        });
    }

    mkv::write_mkv_with_subtitles(path, mkv_video.as_ref(), &mkv_audio, &mkv_subtitles)
}

/// Verified receipt returned after writing and re-probing an output media file on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteReceipt {
    pub format: AudioFormat,
    pub audio_tracks: usize,
    pub video_preserved: bool,
}

/// Strictly verify that the written file on disk carries the genuine container
/// and codec bytes promised by `format` and the exact expected audio stream
/// count, refusing any disguised, truncated, or stream-mismatched output.
pub fn verify_output_file(
    path: &Path,
    format: AudioFormat,
    expect_video: bool,
    expected_audio_tracks: usize,
) -> Result<usize, String> {
    let bytes = crate::conversion_resources::read(path).map_err(|e| format!("Verification cannot read output: {e}"))?;
    if bytes.is_empty() {
        return Err("Output verification failed: file is empty".into());
    }
    let sig = probe_magic(&bytes);
    let actual_tracks = match format {
        AudioFormat::Wav => {
            if sig != Some(MediaSignature::Wave) {
                return Err(format!(
                    "WAV output verification failed: detected signature {sig:?}"
                ));
            }
            let decoded = decode_wave(&bytes)?;
            if decoded.frames() == 0 {
                return Err("WAV output verification failed: zero audio frames".into());
            }
            1
        }
        AudioFormat::Aiff | AudioFormat::Aifc => {
            if sig != Some(MediaSignature::Aiff) {
                return Err(format!(
                    "AIFF output verification failed: detected signature {sig:?}"
                ));
            }
            aiff::verify_aiff(&bytes, matches!(format, AudioFormat::Aifc))?;
            1
        }
        AudioFormat::Flac => {
            if sig != Some(MediaSignature::Flac) {
                return Err(format!(
                    "FLAC output verification failed: detected signature {sig:?}"
                ));
            }
            flac::verify_flac(&bytes)?;
            1
        }
        AudioFormat::Alac => {
            if sig != Some(MediaSignature::IsoBaseMedia) {
                return Err(format!(
                    "ALAC output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let audio_tracks: Vec<_> = tracks.iter().filter(|t| &t.handler == b"soun").collect();
            if audio_tracks.is_empty() || audio_tracks.iter().any(|t| t.codec != "alac") {
                return Err("ALAC output verification failed: missing ALAC sample entry".into());
            }
            let count = audio_tracks.len();
            let receipt = crate::output_audit::audit_file(path)?;
            if !receipt.clean {
                return Err(format!(
                    "ALAC container audit failed: {}",
                    receipt.findings.join("; ")
                ));
            }
            count
        }
        AudioFormat::M4a => {
            if sig != Some(MediaSignature::IsoBaseMedia) {
                return Err(format!(
                    "M4A output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let count = tracks.iter().filter(|t| &t.handler == b"soun").count();
            if count == 0 {
                return Err("M4A output verification failed: missing audio track".into());
            }
            let receipt = crate::output_audit::audit_file(path)?;
            if !receipt.clean {
                return Err(format!(
                    "M4A container audit failed: {}",
                    receipt.findings.join("; ")
                ));
            }
            count
        }
        AudioFormat::Mp3 => {
            if sig != Some(MediaSignature::Mp3) {
                return Err(format!(
                    "MP3 output verification failed: detected signature {sig:?}"
                ));
            }
            mpeg_audio::verify_mpeg_audio(&bytes, 3)?;
            1
        }
        AudioFormat::Mp2 => {
            mpeg_audio::verify_mpeg_audio(&bytes, 2)?;
            1
        }
        AudioFormat::Aac => {
            if sig != Some(MediaSignature::AacAdts) {
                return Err(format!(
                    "AAC output verification failed: detected signature {sig:?}"
                ));
            }
            let decoded = crate::footage::decode_adts(&bytes)?;
            if decoded.frames() == 0 {
                return Err("AAC output verification failed: zero decoded frames".into());
            }
            1
        }
        AudioFormat::Ac3 => {
            let check = ac3::validate_stream(&bytes)?;
            if check.frames == 0 || check.crc_errors != 0 {
                return Err(
                    "AC-3 output verification failed: invalid syncframes or CRC error".into(),
                );
            }
            1
        }
        AudioFormat::Ogg => {
            if sig != Some(MediaSignature::Ogg) {
                return Err(format!(
                    "OGG output verification failed: detected signature {sig:?}"
                ));
            }
            ogg::verify_ogg_vorbis(&bytes)?;
            ogg::decode_ogg(&bytes)?.len()
        }
        AudioFormat::Opus => {
            if sig != Some(MediaSignature::Ogg) {
                return Err(format!(
                    "Opus output verification failed: detected signature {sig:?}"
                ));
            }
            opus::verify_ogg_opus(&bytes)?;
            ogg::decode_ogg(&bytes)?.len()
        }
        AudioFormat::Mp4 => {
            if sig != Some(MediaSignature::IsoBaseMedia) {
                return Err(format!(
                    "MP4 output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let count = tracks.iter().filter(|t| &t.handler == b"soun").count();
            if count == 0 {
                return Err("MP4 output verification failed: missing audio track".into());
            }
            if expect_video && !tracks.iter().any(|t| t.is_video()) {
                return Err(
                    "MP4 output verification failed: source video track was not preserved".into(),
                );
            }
            let receipt = crate::output_audit::audit_file(path)?;
            if !receipt.clean {
                return Err(format!(
                    "MP4 container audit failed: {}",
                    receipt.findings.join("; ")
                ));
            }
            count
        }
        AudioFormat::Mov => {
            if sig != Some(MediaSignature::QuickTime) {
                return Err(format!(
                    "MOV output verification failed: detected signature {sig:?}"
                ));
            }
            let tracks = mp4::read_tracks(path)?;
            let count = tracks.iter().filter(|t| &t.handler == b"soun").count();
            if count == 0 {
                return Err("MOV output verification failed: missing audio track".into());
            }
            if expect_video && !tracks.iter().any(|t| t.is_video()) {
                return Err(
                    "MOV output verification failed: source video track was not preserved".into(),
                );
            }
            let receipt = crate::output_audit::audit_file(path)?;
            if !receipt.clean {
                return Err(format!(
                    "MOV container audit failed: {}",
                    receipt.findings.join("; ")
                ));
            }
            count
        }
        AudioFormat::Mkv => {
            if sig != Some(MediaSignature::Matroska) {
                return Err(format!(
                    "MKV output verification failed: detected signature {sig:?}"
                ));
            }
            let info = containers::probe_matroska(path)?;
            if info.audio == 0 {
                return Err("MKV output verification failed: missing audio track".into());
            }
            if expect_video && info.video == 0 {
                return Err(
                    "MKV output verification failed: source video track was not preserved".into(),
                );
            }
            let receipt = crate::output_audit::audit_file(path)?;
            if !receipt.clean {
                return Err(format!(
                    "MKV container audit failed: {}",
                    receipt.findings.join("; ")
                ));
            }
            let decoded_audio = crate::legacy_footage::read_matroska_audio_only(path)?;
            if decoded_audio.is_empty() || decoded_audio.iter().any(|t| t.frames() == 0) {
                return Err(
                    "MKV output verification failed: audio track decoded zero frames".into(),
                );
            }
            decoded_audio.len()
        }
    };
    if actual_tracks != expected_audio_tracks {
        return Err(format!(
            "{} output verification failed: expected {} audio stream(s) on disk, found {}",
            format.extension().to_ascii_uppercase(),
            expected_audio_tracks,
            actual_tracks
        ));
    }
    Ok(actual_tracks)
}

fn write_new_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::fs::OpenOptions;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    crate::conversion_resources::write(&mut file, bytes)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

/// Write a `MediaProgram` to `path` in the requested format (validated against
/// `path`'s extension), refusing multi-track inputs on single-stream formats
/// and out-of-range bitrates before touching disk, then verifying the written
/// bytes and actual audio stream count on disk before returning `Ok`.
pub fn write_media(
    path: &Path,
    program: &MediaProgram,
    format_opt: Option<&str>,
    bitrate_kbps: u32,
) -> Result<WriteReceipt, String> {
    write_media_scheduled(path, program, true, None, format_opt, bitrate_kbps, None)
}

/// Write a `MediaProgram` with one embedded timed-text subtitle track.
///
/// The subtitle track muxes as MP4/MOV `sbtl`/`tx3g` timed text or Matroska
/// `S_TEXT/UTF8`; every other format refuses it. `subtitle` names the track
/// and carries `(start_ms, end_ms, text)` triples in presentation order.
pub fn write_media_with_subtitles(
    path: &Path,
    program: &MediaProgram,
    subtitle_name: &str,
    subtitle: &[(u64, u64, String)],
    format_opt: Option<&str>,
) -> Result<WriteReceipt, String> {
    let format = AudioFormat::resolve_output(path, format_opt)?;
    if !matches!(
        format,
        AudioFormat::Mp4 | AudioFormat::Mov | AudioFormat::Mkv
    ) {
        return Err(format!(
            "A timed-text subtitle track muxes into MP4, MOV, or MKV, but {} resolves to {}",
            path.display(),
            format.extension()
        ));
    }
    write_media_scheduled(
        path,
        program,
        true,
        None,
        format_opt,
        0,
        Some((subtitle_name, subtitle)),
    )
}

/// Write a `MediaProgram` while preserving the caller's exact track order and
/// explicit per-track default flags (used by derivations that append an extra
/// non-default track beside existing source tracks).
pub fn write_media_preserving_order(
    path: &Path,
    program: &MediaProgram,
    default_flags: &[bool],
    format_opt: Option<&str>,
    bitrate_kbps: u32,
) -> Result<WriteReceipt, String> {
    write_media_scheduled(
        path,
        program,
        false,
        Some(default_flags),
        format_opt,
        bitrate_kbps,
        None,
    )
}

/// The optional timed-text subtitle track: its name and its
/// `(start_ms, end_ms, text)` samples in presentation order.
type SubtitleTrack<'a> = Option<(&'a str, &'a [(u64, u64, String)])>;

fn write_media_scheduled(
    path: &Path,
    program: &MediaProgram,
    reorder_english_first: bool,
    default_flags: Option<&[bool]>,
    format_opt: Option<&str>,
    bitrate_kbps: u32,
    subtitle: SubtitleTrack<'_>,
) -> Result<WriteReceipt, String> {
    if crate::media_pipeline::compute::ConversionSchedule::current().is_none() {
        let bytes = program
            .audio
            .iter()
            .map(|tr| std::mem::size_of_val(&tr.samples[..]) as u64)
            .fold(0u64, u64::saturating_add);
        let profile =
            crate::conversion_resources::Profile::current(crate::memory_budget::effective_config());
        let job = profile.admit(bytes.saturating_mul(4), usize::MAX, bytes)?;
        return job.schedule.run(|| {
            write_media_inner(
                path,
                program,
                reorder_english_first,
                default_flags,
                format_opt,
                bitrate_kbps,
                subtitle,
            )
        });
    }
    write_media_inner(
        path,
        program,
        reorder_english_first,
        default_flags,
        format_opt,
        bitrate_kbps,
        subtitle,
    )
}

fn write_media_inner(
    path: &Path,
    program: &MediaProgram,
    reorder_english_first: bool,
    default_flags: Option<&[bool]>,
    format_opt: Option<&str>,
    bitrate_kbps: u32,
    subtitle: SubtitleTrack<'_>,
) -> Result<WriteReceipt, String> {
    refuse_parent_dir_segments(path, "output")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "Output must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    let fmt = AudioFormat::resolve_output(path, format_opt)?;
    let mut tracks = program.audio.clone();
    if reorder_english_first {
        validate_soundtracks(&mut tracks)?;
    } else {
        validate_soundtracks_in_order(&mut tracks)?;
    }

    if !fmt.supports_multi_track() && tracks.len() > 1 {
        return Err(format!(
            "Output format '{}' supports only 1 audio stream, but input has {} audio tracks; choose a multi-track container (mkv, mp4, mov, m4a, alac, ogg, opus), select a single track (`track`), or set `downmix` to true",
            fmt.extension(),
            tracks.len()
        ));
    }

    if bitrate_kbps != 0 {
        for tr in &tracks {
            fmt.validate_bitrate_kbps(bitrate_kbps, Some(tr.channels), false)?;
            if matches!(fmt, AudioFormat::M4a | AudioFormat::Mp4)
                && !matches!(tr.channels, 1 | 2 | 3 | 4 | 5 | 6 | 8)
            {
                return Err(format!(
                    "Output format '{}' encodes {}-channel audio as lossless ALAC and cannot apply bitrate_kbps {bitrate_kbps}",
                    fmt.extension(),
                    tr.channels
                ));
            }
        }
    }

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create output directory: {e}"))?;
        }
    }

    let encoded_video: Option<CompressedVideo> = if fmt.supports_video() {
        if let Some(ref cv) = program.video_compressed {
            Some(cv.clone())
        } else if let Some(ref dv) = program.video_decoded {
            Some(encode_decoded_video(dv)?)
        } else {
            None
        }
    } else {
        None
    };
    let expect_video = encoded_video.is_some();

    let primary = &tracks[0];
    let write_res: Result<(), String> = match fmt {
        AudioFormat::Wav => write_wave(path, primary, WaveFormat::Float32),
        AudioFormat::Aiff => {
            let bytes = aiff::encode_aiff(&soundtrack_to_pcm(primary), false)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Aifc => {
            let bytes = aiff::encode_aiff(&soundtrack_to_pcm(primary), true)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Flac => {
            let bytes = flac::encode_flac(&soundtrack_to_pcm(primary))?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Alac => write_isobmff(
            path,
            Mp4Brand::M4a,
            true,
            None,
            &tracks,
            default_flags,
            bitrate_kbps,
            subtitle,
        ),
        AudioFormat::M4a => write_isobmff(
            path,
            Mp4Brand::M4a,
            false,
            None,
            &tracks,
            default_flags,
            bitrate_kbps,
            subtitle,
        ),
        AudioFormat::Mp3 => {
            let bytes = mpeg_audio::encode_mp3(&soundtrack_to_pcm(primary), bitrate_kbps)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Mp2 => {
            let bytes = mpeg_audio::encode_mp2(&soundtrack_to_pcm(primary), bitrate_kbps)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Aac => {
            let bytes = encode_adts_aac(
                &primary.samples,
                primary.channels,
                primary.sample_rate,
                bitrate_kbps,
            )?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Ac3 => {
            let bytes = ac3::encode_pcm(
                &primary.samples,
                primary.channels,
                primary.sample_rate,
                bitrate_kbps,
            )?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Ogg => {
            let pcm_tracks: Vec<PcmTrack> = tracks.iter().map(soundtrack_to_pcm).collect();
            let bytes = ogg::encode_ogg_vorbis(&pcm_tracks, bitrate_kbps)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Opus => {
            let pcm_tracks: Vec<PcmTrack> = tracks.iter().map(soundtrack_to_pcm).collect();
            let bytes = opus::encode_ogg_opus(&pcm_tracks, bitrate_kbps)?;
            write_new_bytes(path, &bytes)
        }
        AudioFormat::Mp4 => write_isobmff(
            path,
            Mp4Brand::Isom,
            false,
            encoded_video.as_ref(),
            &tracks,
            default_flags,
            bitrate_kbps,
            subtitle,
        ),
        AudioFormat::Mov => write_isobmff(
            path,
            Mp4Brand::QuickTime,
            true,
            encoded_video.as_ref(),
            &tracks,
            default_flags,
            bitrate_kbps,
            subtitle,
        ),
        AudioFormat::Mkv => write_matroska(
            path,
            encoded_video.as_ref(),
            &tracks,
            default_flags,
            subtitle,
        ),
    };

    if let Err(err) = write_res {
        let _ = fs::remove_file(path);
        return Err(err);
    }
    let verified_tracks = match verify_output_file(path, fmt, expect_video, tracks.len()) {
        Ok(count) => count,
        Err(err) => {
            let _ = fs::remove_file(path);
            return Err(err);
        }
    };
    if subtitle.is_some() && fmt == AudioFormat::Mkv {
        let detail = match containers::probe_matroska_detail(path) {
            Ok(detail) => detail,
            Err(err) => {
                let _ = fs::remove_file(path);
                return Err(err);
            }
        };
        if detail.subtitles == 0 {
            let _ = fs::remove_file(path);
            return Err("MKV output verification failed: missing timed-text subtitle track".into());
        }
    }
    Ok(WriteReceipt {
        format: fmt,
        audio_tracks: verified_tracks,
        video_preserved: expect_video,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_track(freq: f64, lang: [u8; 3], name: &str) -> Soundtrack {
        let rate = 48_000u32;
        let frames = 12_000usize;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let v =
                    (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() as f32 * 0.2;
                [v, v * 0.9]
            })
            .collect();
        let mut s = Soundtrack::new(rate, 2, samples);
        s.language = lang;
        s.name = name.to_owned();
        s
    }

    #[test]
    fn write_media_rejects_multitrack_on_single_stream_formats_and_verifies_written_stream_count() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("audio-io-multitrack-and-bitrate");
        let three_tracks = MediaProgram::audio_only(vec![
            make_track(440.0, *b"eng", "English"),
            make_track(550.0, *b"spa", "Spanish"),
            make_track(660.0, *b"fra", "French"),
        ]);

        // Every single-stream format must reject a 3-track program and write no file.
        for ext in ["wav", "aiff", "aifc", "flac", "mp3", "mp2", "aac", "ac3"] {
            let out = dir.path.join(format!("rejected_multi.{ext}"));
            let err = write_media(&out, &three_tracks, None, 0)
                .expect_err(&format!("{ext} must reject 3-track input"));
            assert!(
                err.contains("supports only 1 audio stream") && err.contains("3 audio tracks"),
                "{ext}: unexpected error {err}"
            );
            assert!(
                !out.exists(),
                "{ext}: rejected multi-track write must not create {}",
                out.display()
            );
        }

        // Multi-track formats write all 3 streams and return verified audio_tracks == 3.
        for ext in ["mkv", "mp4", "mov", "m4a", "alac", "ogg", "opus"] {
            let out = dir.path.join(format!("valid_multi.{ext}"));
            let receipt = write_media(&out, &three_tracks, None, 0)
                .unwrap_or_else(|e| panic!("{ext} failed: {e}"));
            assert_eq!(receipt.audio_tracks, 3, "{ext}");
            assert!(out.is_file(), "{ext}");
            let reloaded = read_media(&out).unwrap();
            assert_eq!(reloaded.audio.len(), 3, "{ext}");
        }

        // Out-of-range bitrates are rejected before writing any file across all lossy formats.
        let one_track = MediaProgram::audio_only(vec![make_track(440.0, *b"eng", "English")]);
        for (ext, bad_low, bad_high) in [
            ("mp3", 5u32, 99_999u32),
            ("mp2", 48, 385),
            ("opus", 16, 511),
            ("ac3", 32, 641),
            ("aac", 16, 577),
            ("m4a", 16, 577),
            ("mp4", 16, 577),
            ("ogg", 16, 501),
        ] {
            for bad in [bad_low, bad_high] {
                let out = dir.path.join(format!("bad_br_{ext}_{bad}.{ext}"));
                let err = write_media(&out, &one_track, None, bad)
                    .expect_err(&format!("{ext} must reject bitrate_kbps={bad}"));
                assert!(
                    err.contains("bitrate_kbps"),
                    "{ext}/{bad}: expected bitrate_kbps diagnostic, got {err}"
                );
                assert!(!out.exists(), "{ext}/{bad} must not create file");
            }
        }
    }

    #[test]
    fn read_and_write_media_reject_parent_dir_traversal() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("audio-io-parent-dir-guard");
        let sub = dir.path.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let valid_wav = dir.path.join("valid.wav");
        let track = make_track(440.0, *b"eng", "English");
        let prog = MediaProgram::audio_only(vec![track]);
        write_media(&valid_wav, &prog, Some("wav"), 0).unwrap();

        let trav_read = sub.join("..").join("valid.wav");
        let err = read_media(&trav_read).expect_err("read_media must reject '..'");
        assert!(err.contains("'..'"), "unexpected read error: {err}");

        let trav_write = sub.join("..").join("escaped.wav");
        let err = write_media(&trav_write, &prog, Some("wav"), 0)
            .expect_err("write_media must reject '..'");
        assert!(err.contains("'..'"), "unexpected write error: {err}");
        assert!(!dir.path.join("escaped.wav").exists());
    }

    fn make_long_track(seconds: usize, freq: f64, lang: [u8; 3], name: &str) -> Soundtrack {
        let rate = 48_000u32;
        let frames = seconds * rate as usize;
        let samples: Vec<f32> = (0..frames)
            .flat_map(|i| {
                let t = i as f64 / rate as f64;
                let v = ((2.0 * std::f64::consts::PI * freq * t).sin() * 0.25) as f32;
                [v, -v * 0.8]
            })
            .collect();
        let mut s = Soundtrack::new(rate, 2, samples);
        s.language = lang;
        s.name = name.to_owned();
        s
    }

    #[test]
    fn mp4_audio_span_decode_is_duration_independent_and_matches_full_crop() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("mp4-audio-span-decode");
        let long = make_long_track(6, 440.0, *b"eng", "English");
        let prog = MediaProgram::audio_only(vec![long.clone()]);

        // 1. AAC-LC MP4 (~2.30 MB full decoded PCM)
        let aac_path = dir.path.join("long_aac.mp4");
        write_media(&aac_path, &prog, None, 0).unwrap();

        // 2. ALAC M4A (~2.30 MB full decoded PCM)
        let alac_path = dir.path.join("long_alac.alac");
        write_media(&alac_path, &prog, None, 0).unwrap();

        // 3. Uncompressed PCM MOV (sowt 16-bit, ~2.30 MB full decoded PCM)
        let pcm_path = dir.path.join("long_pcm.mov");
        {
            let mut writer =
                Mp4Writer::create(&pcm_path, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
            writer.set_brand(Mp4Brand::QuickTime);
            let tid = writer.add_audio(AudioTrackSpec::pcm(
                "English",
                *b"eng",
                48_000,
                2,
                mp4::PcmDepth::Bits16,
            ));
            let raw: Vec<u8> = long
                .samples
                .iter()
                .flat_map(|&v| ((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
                .collect();
            for chunk in raw.chunks(4096 * 4) {
                writer
                    .write_audio_sample_with_duration(tid, chunk, (chunk.len() / 4) as u32)
                    .unwrap();
            }
            writer.finish().unwrap();
        }

        // 4. AC-3 MP4 (~2.30 MB full decoded PCM)
        let ac3_path = dir.path.join("long_ac3.mp4");
        {
            let mut writer =
                Mp4Writer::create(&ac3_path, 0, 0, 1, &MediaTags::default(), &[]).unwrap();
            let tid = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, 2));
            let mut enc = ac3::Ac3StreamEncoder::new(48_000, 2, 192).unwrap();
            for (pkt, frames) in enc.push_f32(&long.samples).unwrap() {
                writer
                    .write_audio_sample_with_duration(tid, &pkt, frames)
                    .unwrap();
            }
            for (pkt, frames) in enc.flush().unwrap() {
                writer
                    .write_audio_sample_with_duration(tid, &pkt, frames)
                    .unwrap();
            }
            writer.finish().unwrap();
        }

        let span_budget = 512 * 1024u64;
        for (label, path, tolerance) in [
            ("aac", &aac_path, 1e-4f32),
            ("alac", &alac_path, 0.0f32),
            ("pcm", &pcm_path, 0.0f32),
            ("ac3", &ac3_path, 1e-4f32),
        ] {
            // Full-track decode exceeds 512 KiB and must refuse before allocating.
            let full_err = crate::footage::read_mp4_audio_track(path, 0, Some(span_budget))
                .expect_err(&format!("{label}: full decode should exceed 512 KiB ceiling"));
            assert!(
                full_err.contains("memory budget"),
                "{label}: expected memory budget refusal, got {full_err}"
            );

            // Unbounded full decode for reference crop comparison.
            let (full_sound, full_bytes, full_peak) =
                crate::footage::read_mp4_audio_track(path, 0, None).unwrap();
            let first = crate::playback_loops::frame_at(4500, full_sound.sample_rate);
            let last = crate::playback_loops::frame_at(5000, full_sound.sample_rate);
            let expected =
                &full_sound.samples[first * full_sound.channels..last * full_sound.channels];

            // Span-aware decode of [4500, 5000) ms must succeed within 512 KiB.
            let (span_sound, span_bytes, span_peak) = crate::footage::read_mp4_audio_track_span(
                path,
                0,
                4500,
                5000,
                false,
                Some(span_budget),
            )
            .unwrap_or_else(|e| panic!("{label}: span decode failed under 512 KiB: {e}"));

            assert_eq!(
                span_sound.samples.len(),
                expected.len(),
                "{label}: span sample count mismatch"
            );
            assert!(
                span_bytes < full_bytes / 3,
                "{label}: expected span decode to read far less than full track ({span_bytes} vs {full_bytes})"
            );
            assert!(
                span_peak <= span_budget && span_peak < full_peak / 2,
                "{label}: expected span peak ({span_peak}) <= {span_budget} and < full/2 ({full_peak})"
            );
            let max_diff = span_sound
                .samples
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= tolerance,
                "{label}: span samples differed from full-track crop by {max_diff} (tol {tolerance})"
            );

            // Tight budget smaller than the 192 KiB span must refuse before decoding.
            let tight_err = crate::footage::read_mp4_audio_track_span(
                path,
                0,
                4500,
                5000,
                false,
                Some(64 * 1024),
            )
            .expect_err(&format!("{label}: 64 KiB budget must reject 192 KiB span"));
            assert!(
                tight_err.contains("memory budget"),
                "{label}: expected memory budget refusal, got {tight_err}"
            );
        }
    }

    #[test]
    fn mp4_audio_only_loop_render_enforces_r16_budget_across_tracks_and_yolo() {
        use disc_library::memory_budget::{
            apply_shared_config, BudgetConfig, Ceiling, ResourceMode, SharedBudgetTestGuard,
        };

        let _env = crate::overrides::test_env_lock();
        let _budget = SharedBudgetTestGuard::lock();
        let dir = crate::overrides::TestDataDir::new("mp4-loop-r16-budget");

        // Build an 8-second single-track AAC MP4 (~3.07 MB full decoded PCM)
        // and a 4-second two-track AAC MP4 (~1.54 MB full decoded PCM per track).
        let single_mp4 = dir.path.join("eight_sec.mp4");
        let single_prog =
            MediaProgram::audio_only(vec![make_long_track(8, 440.0, *b"eng", "English")]);
        write_media(&single_mp4, &single_prog, None, 0).unwrap();

        let multi_mp4 = dir.path.join("two_track.mp4");
        let multi_prog = MediaProgram::audio_only(vec![
            make_long_track(4, 440.0, *b"eng", "English"),
            make_long_track(4, 660.0, *b"spa", "Spanish"),
        ]);
        write_media(&multi_mp4, &multi_prog, None, 0).unwrap();

        // 1. Standard mode with 1-byte ceiling refuses before decode or writer.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let out_one = dir.path.join("refused_one_byte.wav");
        let err = render_loop(&single_mp4, 7000, 7500, &out_one)
            .err()
            .expect("1-byte Standard ceiling must refuse MP4 audio loop render");
        assert!(
            err.contains("memory budget") && !err.contains("Standard conversion needs"),
            "expected early MP4 reader/decode budget refusal, got: {err}"
        );
        assert!(!out_one.exists());

        // 2. Standard mode ceiling large enough for moov (~100 KiB) but smaller
        //    than the 500 ms span PCM (~192 KiB) refuses at MP4 audio decode.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(100 * 1024),
            reserve: None,
        });
        let out_mid = dir.path.join("refused_span_decode.wav");
        let err = render_loop(&single_mp4, 7000, 7500, &out_mid)
            .err()
            .expect("100 KiB Standard ceiling must refuse 192 KiB audio span decode");
        assert!(
            err.contains("MP4 AAC audio track exceeds the current memory budget"),
            "expected MP4 AAC decode budget refusal before output writer, got: {err}"
        );
        assert!(!out_mid.exists());

        // 3. Standard mode ceiling (1.8 MiB) smaller than the 3.07 MB full track
        //    yet large enough for the 500 ms span (~192 KiB) + WAV output writer
        //    succeeds because decode is span-aware.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(1_800_000),
            reserve: None,
        });
        let out_span = dir.path.join("span_within_ceiling.wav");
        let exported = render_loop(&single_mp4, 7000, 7500, &out_span)
            .unwrap_or_else(|e| panic!("span-aware MP4->WAV should fit 1.8 MiB ceiling: {e}"));
        assert_eq!(exported.tracks, 1);
        assert_eq!(exported.duration_ms, 500);
        assert!(out_span.is_file());

        // 4. Multi-track cumulative R16 enforcement: ceiling of 320 KiB fits
        //    track 0's 500 ms span (~192 KiB) but NOT both tracks (~384 KiB).
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(320 * 1024),
            reserve: None,
        });
        let tracks = mp4::read_tracks_budgeted(&multi_mp4, false).unwrap();
        let err = crate::footage::read_mp4_audio_span_from_tracks(
            &multi_mp4, &tracks, 2000, 2500, false,
        )
        .expect_err("cumulative 2-track span decode must refuse under 320 KiB ceiling");
        assert!(
            err.contains("memory budget"),
            "expected cumulative memory budget refusal on second track, got: {err}"
        );
        drop(tracks);

        // 5. YOLO mode lifts software memory ceilings even when ceiling=1 byte.
        apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: None,
        });
        let out_yolo_wav = dir.path.join("yolo_single.wav");
        let exported = render_loop(&single_mp4, 7000, 7500, &out_yolo_wav)
            .unwrap_or_else(|e| panic!("YOLO mode must lift ceilings for MP4->WAV: {e}"));
        assert_eq!(exported.tracks, 1);
        assert_eq!(exported.duration_ms, 500);

        let out_yolo_mka = dir.path.join("yolo_multi.mka");
        let exported = render_loop(&multi_mp4, 2000, 2500, &out_yolo_mka)
            .unwrap_or_else(|e| panic!("YOLO mode must lift ceilings for multi-track MP4->MKA: {e}"));
        assert_eq!(exported.tracks, 2);
        assert_eq!(exported.duration_ms, 500);
    }
}
