// SPDX-License-Identifier: LicenseRef-MITNC-1.0
#[path = "gaze.rs"]
pub mod gaze;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    mp4::{AudioTrackSpec, Mp4Writer},
    types::MediaTags,
};
use gaze::{portrait, H, W};
use std::path::Path;

pub const POSES: [(i32, i32, i32); 6] = [
    (4, 0, 7),
    (4, 0, 0),
    (-4, 0, 7),
    (0, 0, 7),
    (0, 2, 7),
    (4, 0, 3),
];
pub const TICKS: [u32; 6] = [3003, 4505, 1501, 3003, 3003, 3003];

/// Lossless variable-rate QuickTime pictures with distinct low bits, straight
/// alpha, two independently timed audio tracks and a chapter.
pub fn movie(path: &Path) {
    use disc_library::media_pipeline::types::{MarkerKind, MarkerSpan};
    let mut tags = MediaTags::default();
    tags.title = "Camera study".into();
    let mut writer = Mp4Writer::create(
        path,
        W as u32,
        H as u32,
        30,
        &tags,
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 200,
            kind: MarkerKind::Chapter,
            label: "Reading".into(),
        }],
    )
    .unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    writer.set_video_sample_depth(64);
    writer.set_color_info(1, 1, 1, true);
    writer.set_hdr_boxes(vec![
        (
            *b"pasp",
            [128u32.to_be_bytes(), 117u32.to_be_bytes()].concat(),
        ),
        (*b"fiel", vec![1, 0]),
    ]);
    writer.set_picture_rate(90_000, TICKS[0]).unwrap();
    let aac = AacEncoder::new(48000, 2, 192);
    let main = writer.add_audio(AudioTrackSpec::aac(
        "Original",
        *b"fra",
        48000,
        2,
        aac.audio_specific_config(),
    ));
    let second = writer.add_audio(AudioTrackSpec::pcm("Mix", *b"eng", 48000, 1, 24u16));
    let mut config = aac.audio_specific_config().to_vec();
    config.extend([0x56, 0xe5, 0]); // Enhancement explicitly absent.
    writer.set_aac_config(main, &config).unwrap();
    writer.set_audio_default(main, true);
    writer.set_audio_default(second, false);
    writer.set_audio_lead_ms(second, 10);
    writer.set_audio_media_start(main, 32).unwrap();
    for (dx, dy, gap) in POSES {
        let mut sample = Vec::with_capacity(W * H * 8);
        for (i, p) in portrait(dx, dy, gap).chunks_exact(4).enumerate() {
            for c in [3, 2, 1, 0] {
                sample.extend([p[c], (i + c) as u8]);
            }
        }
        writer.write_video_sample(&sample, true).unwrap();
    }
    writer.set_video_durations(&TICKS).unwrap();
    let pcm: Vec<i16> = (0..10240)
        .flat_map(|n| {
            let value = ((n as f32 * 0.076).sin() * 13000.) as i16;
            [value, -value]
        })
        .collect();
    for unit in aac.encode_pcm(&pcm, 0) {
        writer
            .write_audio_sample_with_duration(main, &unit.data, unit.samples_per_channel)
            .unwrap();
    }
    let samples: Vec<_> = pcm
        .iter()
        .take(9100)
        .map(|v| f32::from(*v) / 32768.)
        .collect();
    writer.write_pcm_samples(second, &samples).unwrap();
    writer.finish().unwrap();
}
