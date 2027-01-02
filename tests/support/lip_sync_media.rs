// The speech is the recorded local fixture. Aperture follows each unshifted
// interval of speech. Delay the actual PCM independently, after drawing the
// face, so timing is known and can be checked again by decoding the output.
use disc_library::media_pipeline::{
    active_topology,
    h264::RealH264Encoder,
    mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::{MarkerKind, MarkerSpan, MediaTags},
};
use std::path::Path;

pub fn movie(path: &Path, lag_ms: i32, drift_ppm: i32, seconds: usize) {
    let recording = include_bytes!("../fixtures/spoken_language/english_speech.mp3");
    let speech =
        disc_library::disc_mastering::mp3_dec::decode_mp3_bytes(recording, Path::new("speech.mp3"))
            .unwrap();
    let (w, h, rate, fps) = (96usize, 80usize, 16000usize, 25usize);
    let count = rate * seconds;
    let mut samples = Vec::new();
    for i in 0..count {
        let frame = (i * speech.sample_rate as usize / rate) * speech.channels;
        samples.push(speech.samples[frame]);
    }
    let levels: Vec<_> = samples
        .chunks_exact(rate / fps)
        .map(|block| (block.iter().map(|&x| x * x).sum::<f32>() / block.len() as f32).sqrt())
        .collect();
    let peak = levels.iter().copied().fold(0f32, f32::max);
    assert!(peak > 0.01);
    let tags = MediaTags {
        title: "Dialogue".into(),
        ..MediaTags::default()
    };
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: seconds as u64 * 1000,
        kind: MarkerKind::Chapter,
        label: "Conversation".into(),
    };
    let mut writer =
        Mp4Writer::create(path, w as u32, h as u32, fps as u32, &tags, &[chapter]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    let mut encoder = RealH264Encoder::new(w, h, fps as u32, 1500);
    writer.set_video_config(encoder.avcc_record());
    let topology = active_topology(false);
    let speech_track = writer.add_audio(AudioTrackSpec::pcm(
        "Dialogue",
        *b"eng",
        rate as u32,
        2,
        PcmDepth::Bits24,
    ));
    let other = writer.add_audio(AudioTrackSpec::pcm(
        "Commentary",
        *b"fra",
        rate as u32,
        1,
        PcmDepth::Bits16,
    ));
    writer.set_audio_default(other, false);
    let subtitle = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Captions".into(),
        language_iso639_2: *b"eng",
        width: w as u32,
        height: h as u32,
        palette_yuv: [0; 64],
        enabled: false,
    });
    writer
        .write_subtitle_sample(subtitle, 0, seconds as u64 * 1000, b"\x00\x06Speech")
        .unwrap();
    let chroma = vec![128; w * h / 4];
    for (i, &level) in levels.iter().enumerate() {
        let mut luma = vec![185; w * h];
        for y in 29..32 {
            for x in [30, 58] {
                luma[y * w + x..y * w + x + 6].fill(45);
            }
        }
        let radius = ((level / peak).sqrt() * 10.).round() as usize;
        for y in 53 - radius..=53 + radius {
            luma[y * w + 35..y * w + 61].fill(25);
        }
        let (frame, _) = encoder
            .try_encode_yuv420p(
                &topology,
                &luma,
                &chroma,
                &chroma,
                (i * 1_000_000 / fps) as u64,
                i % fps == 0,
            )
            .unwrap();
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    let mut delayed = Vec::with_capacity(2 * count);
    for i in 0..count {
        let index = ((i as f64 - lag_ms as f64 * rate as f64 / 1000.)
            / (1. + drift_ppm as f64 / 1e6))
            .round() as isize;
        let value = samples.get(index as usize).copied().unwrap_or_default();
        delayed.extend([value, -value]);
    }
    writer.write_pcm_samples(speech_track, &delayed).unwrap();
    writer.write_pcm_samples(other, &samples).unwrap();
    writer.finish().unwrap();
}

/// Build a playable MOV whose audio lag jumps abruptly between segments:
/// `(end_ms, lag_ms)` pairs in ascending order.
#[allow(dead_code)]
pub fn segmented_movie(path: &Path, jumps: &[(usize, i32)], seconds: usize) {
    let recording = include_bytes!("../fixtures/spoken_language/english_speech.mp3");
    let speech =
        disc_library::disc_mastering::mp3_dec::decode_mp3_bytes(recording, Path::new("speech.mp3"))
            .unwrap();
    let (w, h, rate, fps) = (96usize, 80usize, 16000usize, 25usize);
    let count = rate * seconds;
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let frame = (i * speech.sample_rate as usize / rate) * speech.channels;
        samples.push(speech.samples[frame % speech.samples.len()]);
    }
    let levels: Vec<_> = samples
        .chunks_exact(rate / fps)
        .map(|block| (block.iter().map(|&x| x * x).sum::<f32>() / block.len() as f32).sqrt())
        .collect();
    let peak = levels.iter().copied().fold(0f32, f32::max);
    let tags = MediaTags {
        title: "Segmented Dialogue".into(),
        ..MediaTags::default()
    };
    let mut writer = Mp4Writer::create(path, w as u32, h as u32, fps as u32, &tags, &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    let mut encoder = RealH264Encoder::new(w, h, fps as u32, 1500);
    writer.set_video_config(encoder.avcc_record());
    let topology = active_topology(false);
    let speech_track = writer.add_audio(AudioTrackSpec::pcm(
        "Dialogue",
        *b"eng",
        rate as u32,
        2,
        PcmDepth::Bits24,
    ));
    let chroma = vec![128; w * h / 4];
    for (i, &level) in levels.iter().enumerate() {
        let mut luma = vec![185; w * h];
        for y in 29..32 {
            for x in [30, 58] {
                luma[y * w + x..y * w + x + 6].fill(45);
            }
        }
        let radius = ((level / peak).sqrt() * 10.).round() as usize;
        for y in 53 - radius..=53 + radius {
            luma[y * w + 35..y * w + 61].fill(25);
        }
        let (frame, _) = encoder
            .try_encode_yuv420p(
                &topology,
                &luma,
                &chroma,
                &chroma,
                (i * 1_000_000 / fps) as u64,
                i % fps == 0,
            )
            .unwrap();
        writer
            .write_video_sample(&frame.avcc_sample, frame.keyframe)
            .unwrap();
    }
    let mut delayed = Vec::with_capacity(2 * count);
    for i in 0..count {
        let t_ms = i * 1000 / rate;
        let lag_ms = jumps
            .iter()
            .find(|&&(end_ms, _)| t_ms < end_ms)
            .map(|&(_, lag)| lag)
            .unwrap_or(0);
        let index = i as isize - (lag_ms as isize * rate as isize / 1000);
        let value = if index >= 0 && (index as usize) < count {
            samples[index as usize]
        } else {
            0.0
        };
        delayed.extend([value, -value]);
    }
    writer.write_pcm_samples(speech_track, &delayed).unwrap();
    writer.finish().unwrap();
}

/// Build a playable Matroska (`.mkv`) movie with H.264 video, FLAC speech audio,
/// an unselected PCM commentary track, a subtitle track, and a chapter marker.
#[allow(dead_code)]
pub fn mkv_movie(path: &Path, lag_ms: i32, seconds: usize) {
    use disc_library::audio_codecs::flac;
    use disc_library::media_pipeline::{
        mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
        profile::Colour,
    };
    let recording = include_bytes!("../fixtures/spoken_language/english_speech.mp3");
    let speech =
        disc_library::disc_mastering::mp3_dec::decode_mp3_bytes(recording, Path::new("speech.mp3"))
            .unwrap();
    let (w, h, rate, fps) = (96usize, 80usize, 16000usize, 25usize);
    let count = rate * seconds;
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let frame = (i * speech.sample_rate as usize / rate) * speech.channels;
        samples.push(speech.samples[frame % speech.samples.len()]);
    }
    let levels: Vec<_> = samples
        .chunks_exact(rate / fps)
        .map(|block| (block.iter().map(|&x| x * x).sum::<f32>() / block.len() as f32).sqrt())
        .collect();
    let peak = levels.iter().copied().fold(0f32, f32::max);
    let mut encoder = RealH264Encoder::new(w, h, fps as u32, 1500);
    let topology = active_topology(false);
    let mut delayed = Vec::with_capacity(2 * count);
    for i in 0..count {
        let index = i as isize - (lag_ms as isize * rate as isize / 1000);
        let value = if index >= 0 && (index as usize) < count {
            f64::from(samples[index as usize])
        } else {
            0.0
        };
        delayed.extend([value, -value]);
    }
    let (flac_header, flac_frames) =
        flac::encode_flac_packets_f64(&delayed, rate as u32, 2, 24).unwrap();
    let tracks = vec![
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: encoder.avcc_record(),
            language: *b"und",
            name: "Video".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 1_000_000_000 / fps as u64,
                colour: Colour::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_FLAC".into(),
            codec_private: flac_header,
            language: *b"eng",
            name: "Dialogue".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: rate as u32,
                channels: 2,
            },
        },
        MkvTrackSpec {
            track_number: 3,
            codec_id: "A_PCM/INT/LIT".into(),
            codec_private: Vec::new(),
            language: *b"fra",
            name: "Commentary".into(),
            default_track: false,
            kind: MkvTrackKind::Audio {
                sample_rate: rate as u32,
                channels: 1,
            },
        },
        MkvTrackSpec {
            track_number: 4,
            codec_id: "S_TEXT/UTF8".into(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "Captions".into(),
            default_track: false,
            kind: MkvTrackKind::Subtitle,
        },
    ];
    let file = std::fs::File::create(path).unwrap();
    let mut writer = MkvWriter::create_with_options(
        file,
        "MKV Dialogue",
        &tracks,
        &[(2, 24), (3, 16)],
        &[],
        &[],
        "matroska",
    )
    .unwrap();
    let chroma = vec![128; w * h / 4];
    for (i, &level) in levels.iter().enumerate() {
        let mut luma = vec![185; w * h];
        for y in 29..32 {
            for x in [30, 58] {
                luma[y * w + x..y * w + x + 6].fill(45);
            }
        }
        let radius = ((level / peak).sqrt() * 10.).round() as usize;
        for y in 53 - radius..=53 + radius {
            luma[y * w + 35..y * w + 61].fill(25);
        }
        let pts_ms = (i * 1000 / fps) as u64;
        let (frame, _) = encoder
            .try_encode_yuv420p(
                &topology,
                &luma,
                &chroma,
                &chroma,
                pts_ms * 1000,
                i % fps == 0,
            )
            .unwrap();
        writer
            .write_block(1, pts_ms, frame.keyframe, &frame.avcc_sample)
            .unwrap();
    }
    let mut pos = 0usize;
    for (pkt, n) in flac_frames {
        let pts = (pos as u64 * 1000) / rate as u64;
        writer.write_block(2, pts, true, &pkt).unwrap();
        pos += n as usize;
    }
    // Commentary 16-bit LE PCM
    for (chunk_idx, chunk) in samples.chunks(4096).enumerate() {
        let mut raw = Vec::with_capacity(chunk.len() * 2);
        for &s in chunk {
            let v = ((s * 32768.0).round() as i32).clamp(-32768, 32767) as i16;
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let pts = ((chunk_idx * 4096) as u64 * 1000) / rate as u64;
        writer.write_block(3, pts, true, &raw).unwrap();
    }
    writer
        .write_subtitle(4, 0, seconds as u64 * 1000, b"Speech caption")
        .unwrap();
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: seconds as u64 * 1000,
        kind: MarkerKind::Chapter,
        label: "Conversation".into(),
    };
    writer
        .finish_with_chapters(Some(seconds as u64 * 1000), &[chapter])
        .unwrap();
}
