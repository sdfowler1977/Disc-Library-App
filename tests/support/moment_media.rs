//! Playable two-second movie, with three visual runs, lettering in the second,
//! real speech and a text track that starts between video frame boundaries.
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Writer, PcmDepth, SubtitleTrackSpec},
    types::{MediaTags, MemoryPolicy},
};
use disc_library::motion_graphics::{FontBook, GlyphCoverage};
use std::path::Path;

pub fn cpu_settings(home: &Path) {
    std::fs::write(
        home.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\nnormal\noff\nadv.accelerator=cpu\n",
    )
    .unwrap();
}

pub fn movie(path: &Path) {
    let (width, height) = (160, 80);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut settings = H264EncoderConfig::new(width, height, 4, 512);
    settings.keyframe_interval = 1;
    settings.b_frames = 0;
    settings.rate_control = RateControlMode::Cqp { qp: 12 };
    let mut encoder = RealH264Encoder::with_config(settings);
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        4,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let track = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(include_bytes!(
        "../fixtures/spoken_language/english_speech.mp3"
    ))
    .unwrap();
    let id = writer.add_audio(AudioTrackSpec::pcm(
        "Dialogue",
        *b"eng",
        track.sample_rate,
        track.channels as u16,
        PcmDepth::Bits16,
    ));
    let sub = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Dialogue".into(),
        language_iso639_2: *b"eng",
        width: width as u32,
        height: height as u32,
        palette_yuv: [0; 64],
        enabled: true,
    });
    let book = FontBook::new();
    for i in 0..8 {
        let (y, u, v) = match i {
            0 | 1 => (81, 90, 240),
            2..=4 => (16, 128, 128),
            _ => (41, 240, 110),
        };
        let mut luma = vec![y; width * height];
        if (2..=4).contains(&i) {
            for (n, c) in "EXIT".chars().enumerate() {
                let glyph = &book.font("default").unwrap().glyphs[&c];
                let GlyphCoverage::Bitmap { data, .. } = &glyph.coverage else {
                    unreachable!()
                };
                for y in 0..28 {
                    for x in 0..20 {
                        if data[(y / 4) * 5 + x / 4] > 0.5 {
                            luma[(24 + y) * width + 32 + n * 24 + x] = 235;
                        }
                    }
                }
            }
        }
        let mut batch = encoder.encode_picture(
            &topology,
            &luma,
            &vec![u; width * height / 4],
            &vec![v; width * height / 4],
            i * 250_000,
            true,
        );
        batch.extend(encoder.flush_pictures(&topology));
        assert_eq!(batch.len(), 1);
        writer
            .write_video_sample(&batch[0].0.avcc_sample, batch[0].0.keyframe)
            .unwrap();
    }
    writer
        .write_pcm_samples(
            id,
            &track.samples[..2 * track.sample_rate as usize * track.channels],
        )
        .unwrap();
    writer
        .write_subtitle_sample(sub, 1075, 320, b"\x00\x0aAll aboard")
        .unwrap();
    writer.finish().unwrap();
}
