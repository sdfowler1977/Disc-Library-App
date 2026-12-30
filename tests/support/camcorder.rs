//! A playable variable-duration home movie with camera lettering in the
//! picture only. The soundtrack, existing chapter and title are independent.
use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{AudioTrackSpec, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use disc_library::motion_graphics::{FontBook, GlyphCoverage};
use std::path::Path;

pub const WIDTH: usize = 256;
pub const HEIGHT: usize = 112;

pub fn lettering(pixels: &mut [u8], text: &str, x: usize, y: usize, level: u8) {
    let book = FontBook::new();
    let face = book.font("default").unwrap();
    for (i, ch) in text.chars().enumerate() {
        let GlyphCoverage::Bitmap { width, data, .. } = &face.glyphs[&ch].coverage else {
            panic!()
        };
        for (p, &v) in data.iter().enumerate() {
            if v == 0. {
                continue;
            }
            for dy in 0..2 {
                for dx in 0..2 {
                    pixels[(y + 2 * (p / *width as usize) + dy) * WIDTH
                        + x
                        + 12 * i
                        + 2 * (p % *width as usize)
                        + dx] = level;
                }
            }
        }
    }
}

pub fn movie(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = H264EncoderConfig::new(WIDTH, HEIGHT, 25, 2000);
    cfg.rate_control = RateControlMode::Cqp { qp: 8 };
    cfg.keyframe_interval = 4;
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        path,
        WIDTH as u32,
        HEIGHT as u32,
        25,
        &MediaTags {
            title: "Family album".into(),
            ..MediaTags::default()
        },
        &[MarkerSpan {
            kind: MarkerKind::Chapter,
            start_ms: 40,
            end_ms: 480,
            label: "Original".into(),
        }],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48000, 2, 128);
    let audio = writer.add_audio(AudioTrackSpec::aac(
        "Camera",
        *b"eng",
        aac.sample_rate,
        aac.channels,
        aac.audio_specific_config(),
    ));
    let uv = vec![128; WIDTH * HEIGHT / 4];
    let mut durations = vec![1000; 12];
    durations[0] = 1500;
    durations[10] = 500;
    for frame in 0..12 {
        let mut pixels = (0..WIDTH * HEIGHT)
            .map(|i| {
                let x = i % WIDTH;
                let y = i / WIDTH;
                (26 + (x + frame * 3) / 6 + y / 3 + ((x * 7 + y * 11 + frame) % 9)) as u8
            })
            .collect::<Vec<_>>();
        if (2..5).contains(&frame) {
            lettering(&mut pixels, "LAKE TRIP", 64, 42, 228);
        }
        if (8..11).contains(&frame) {
            lettering(&mut pixels, "SUNSET", 82, 42, 228);
        }
        let day = if frame == 1 {
            16
        } else if frame < 6 {
            14
        } else {
            15
        };
        lettering(
            &mut pixels,
            &format!("03/{day}/1998 12:30:0{}", frame / 3),
            10,
            88,
            232,
        );
        let mut coded = encoder.encode_picture(
            &topology,
            &pixels,
            &uv,
            &uv,
            frame as u64 * 40000,
            frame % 4 == 0,
        );
        coded.append(&mut encoder.flush_pictures(&topology));
        for (sample, _) in coded {
            writer
                .write_video_sample_at(&sample.avcc_sample, sample.keyframe, 0)
                .unwrap();
        }
    }
    writer.set_video_durations(&durations).unwrap();
    let pcm = (0..23 * 1024)
        .flat_map(|n| {
            let v = ((n as f32 * 0.055).sin() * 8100.) as i16;
            [v, -v]
        })
        .collect::<Vec<_>>();
    for block in aac.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(audio, &block.data).unwrap();
    }
    writer.finish().unwrap();
}
