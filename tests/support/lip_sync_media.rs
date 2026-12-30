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
