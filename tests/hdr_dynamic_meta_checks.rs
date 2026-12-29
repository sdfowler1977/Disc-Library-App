//! The checks for the dynamic light of a scene.
//!
//! The checks run the module the way a player would: the scenes are built
//! from code values, the light the scenes carry is verified against the light
//! the checks build them from, the tone curve is verified to run forward and
//! to keep the light of each frame inside the range of the display, and the
//! metadata is verified to round-trip through its bytes and to carry nothing
//! that names its maker.

#[path = "../src/hdr_dynamic_meta.rs"]
mod hdr_dynamic_meta;

use hdr_dynamic_meta::{
    analyse_scene, build_dynamic_meta, pq_code_to_light, DynamicMetaPayload, FrameSamples,
};

/// The code value that carries the given light: the inverse of the curve the
/// module decodes with, written out from the constants of the standard.
fn light_to_code(light: f32) -> u16 {
    let y = (light / 10_000.0).clamp(0.0, 1.0);
    let root = y.powf(2610.0 / 16384.0);
    let encoded = ((3424.0 / 4096.0 + 2413.0 / 4096.0 * 32.0 * root)
        / (1.0 + 2392.0 / 4096.0 * 32.0 * root))
        .powf(2523.0 / 4096.0 * 128.0);
    (encoded * 65_535.0).round() as u16
}

/// The code values of a frame whose pixels carry the given lights in order.
fn codes(lights: &[f32]) -> Vec<u16> {
    lights.iter().map(|&light| light_to_code(light)).collect()
}

/// A frame of the given size whose pixels all carry the given light.
fn uniform(pixels: usize, light: f32) -> Vec<u16> {
    vec![light_to_code(light); pixels]
}

/// The curve carries the light the standard publishes at its ends, and the
/// light the checks build a scene from survives the round trip through the
/// code values.
#[test]
fn the_curve_carries_the_published_light() {
    assert_eq!(pq_code_to_light(0), 0.0);
    assert!((pq_code_to_light(65_535) - 10_000.0).abs() < 1e-3);
    for &light in &[0.1, 1.0, 10.0, 100.0, 1_000.0, 4_000.0] {
        let decoded = pq_code_to_light(light_to_code(light));
        let bound = (light * 0.005).max(0.005);
        assert!(
            (decoded - light).abs() <= bound,
            "light {light} came back as {decoded}"
        );
    }
    // The curve never runs backwards.
    let mut previous = 0.0;
    for code in (0..=65_535u16).step_by(257) {
        let light = pq_code_to_light(code);
        assert!(light >= previous, "code {code} came back as {light}");
        previous = light;
    }
}

/// The highest light of a scene is the light of its brightest pixel, however
/// few pixels carry it.
#[test]
fn the_scene_keeps_its_brightest_pixel() {
    let bright = codes(&[0.5, 0.5, 10_000.0, 0.5]);
    let dim = codes(&[1.0, 1.0, 1.0, 1.0]);
    let scene = analyse_scene(&[
        FrameSamples {
            width: 4,
            height: 1,
            pq: &bright,
            colour: None,
        },
        FrameSamples {
            width: 4,
            height: 1,
            pq: &dim,
            colour: None,
        },
    ])
    .unwrap();
    let expected = pq_code_to_light(light_to_code(10_000.0));
    assert!(
        (scene.max_content - expected).abs() < 1e-3,
        "max came out as {}",
        scene.max_content
    );
    // The bright pixel sits in the first frame only.
    assert!((scene.frames[0].peak - expected).abs() < 1e-3);
    assert!(scene.frames[1].peak < expected);
}

/// The highest frame average of a scene is the average of its brightest
/// frame, and the averages of the other frames stay below it.
#[test]
fn the_scene_keeps_its_brightest_frame_average() {
    let mixed = codes(&[10.0, 10.0, 100.0, 100.0]);
    let dim = codes(&[10.0, 10.0, 10.0, 10.0]);
    let scene = analyse_scene(&[
        FrameSamples {
            width: 4,
            height: 1,
            pq: &dim,
            colour: None,
        },
        FrameSamples {
            width: 4,
            height: 1,
            pq: &mixed,
            colour: None,
        },
    ])
    .unwrap();
    let dark = pq_code_to_light(light_to_code(10.0));
    let bright = pq_code_to_light(light_to_code(100.0));
    let expected = (dark + bright) / 2.0;
    assert!(
        (scene.max_frame_average - expected).abs() < 0.05,
        "frame average came out as {}",
        scene.max_frame_average
    );
    assert!((scene.frames[0].average - dark).abs() < 0.05);
    assert!((scene.frames[1].average - expected).abs() < 0.05);
}

/// A dark scene keeps every light of its analysis small, and the light
/// levels agree with each other.
#[test]
fn a_dark_scene_stays_dark() {
    let frame = uniform(64, 0.5);
    let scene = analyse_scene(&[FrameSamples {
        width: 8,
        height: 8,
        pq: &frame,
        colour: None,
    }])
    .unwrap();
    let expected = pq_code_to_light(light_to_code(0.5));
    assert!((scene.max_content - expected).abs() < 1e-3);
    assert!((scene.max_frame_average - expected).abs() < 1e-3);
    let bucket = scene.distribution.top / 4096.0;
    for &level in &[
        scene.percentiles.p1,
        scene.percentiles.p5,
        scene.percentiles.p10,
        scene.percentiles.p25,
        scene.percentiles.p50,
        scene.percentiles.p75,
        scene.percentiles.p90,
        scene.percentiles.p95,
        scene.percentiles.p99,
    ] {
        assert!(
            (level - expected).abs() <= bucket + 1e-3,
            "level {level} sits away from {expected}"
        );
    }
}

/// The light levels split a scene the way its pixels do: each level lands on
/// the light that the share of the scene carrying it holds.
#[test]
fn the_percentiles_split_the_scene() {
    let mut pq: Vec<u16> = uniform(25, 10.0);
    pq.extend(uniform(75, 100.0));
    let scene = analyse_scene(&[FrameSamples {
        width: 10,
        height: 10,
        pq: &pq,
        colour: None,
    }])
    .unwrap();
    let dark = pq_code_to_light(light_to_code(10.0));
    let bright = pq_code_to_light(light_to_code(100.0));
    let bound = bright / 2048.0;
    assert!((scene.percentiles.p1 - dark).abs() <= bound);
    assert!((scene.percentiles.p5 - dark).abs() <= bound);
    assert!((scene.percentiles.p10 - dark).abs() <= bound);
    assert!((scene.percentiles.p25 - dark).abs() <= bound);
    assert!((scene.percentiles.p50 - bright).abs() <= bound);
    assert!((scene.percentiles.p75 - bright).abs() <= bound);
    assert!((scene.percentiles.p90 - bright).abs() <= bound);
    assert!((scene.percentiles.p95 - bright).abs() <= bound);
    assert!((scene.percentiles.p99 - bright).abs() <= bound);
}

/// The distribution of a scene holds every pixel of it, in the bucket the
/// light of each pixel falls in, and its method agrees with the levels of
/// the analysis.
#[test]
fn the_distribution_holds_every_pixel() {
    let mut pq: Vec<u16> = uniform(25, 10.0);
    pq.extend(uniform(75, 100.0));
    let scene = analyse_scene(&[FrameSamples {
        width: 10,
        height: 10,
        pq: &pq,
        colour: None,
    }])
    .unwrap();
    let dark = pq_code_to_light(light_to_code(10.0));
    let bright = pq_code_to_light(light_to_code(100.0));
    assert!((scene.distribution.top - bright).abs() < 1e-3);
    let total: u64 = scene.distribution.counts.iter().sum();
    assert_eq!(total, 100);
    let dark_bucket = (dark / bright * 4096.0) as usize;
    assert_eq!(scene.distribution.counts[dark_bucket], 25);
    assert_eq!(scene.distribution.counts[4095], 75);
    let half = scene.distribution.percentile(50.0).unwrap();
    assert!((half - bright).abs() <= bright / 4096.0 + 0.01);
    assert!(scene.distribution.percentile(0.0).is_err());
    assert!(scene.distribution.percentile(150.0).is_err());
    assert!(scene.distribution.percentile(100.0).unwrap() >= scene.max_content - 1e-3);
}

/// The share of the wide colour range the colours span: the full range for
/// colours that reach its primaries, nothing for colours that stay grey, and
/// no measurement at all when no frame carries colour samples.
#[test]
fn the_gamut_occupancy_measures_the_colours() {
    // A frame whose pixels sit on the three primaries of the wide range.
    let primaries = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let pq = uniform(3, 100.0);
    let scene = analyse_scene(&[FrameSamples {
        width: 3,
        height: 1,
        pq: &pq,
        colour: Some(&primaries),
    }])
    .unwrap();
    let occupancy = scene.gamut_occupancy.unwrap();
    assert!(
        (occupancy - 1.0).abs() < 0.01,
        "occupancy came out as {occupancy}"
    );

    // A frame whose pixels all sit on the white of the range.
    let grey = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5];
    let scene = analyse_scene(&[FrameSamples {
        width: 3,
        height: 1,
        pq: &pq,
        colour: Some(&grey),
    }])
    .unwrap();
    assert!(scene.gamut_occupancy.unwrap() < 0.01);

    // A frame with no colour samples at all.
    let scene = analyse_scene(&[FrameSamples {
        width: 3,
        height: 1,
        pq: &pq,
        colour: None,
    }])
    .unwrap();
    assert_eq!(scene.gamut_occupancy, None);

    // A frame wider than the sampling cap: the extremes are still found.
    let wide_pq = uniform(10_000, 100.0);
    let mut wide_colour: Vec<f32> = Vec::with_capacity(30_000);
    for _ in 0..10_000 {
        wide_colour.extend_from_slice(&[0.25, 0.25, 0.25]);
    }
    wide_colour[0..3].copy_from_slice(&[1.0, 0.0, 0.0]); // the red primary
    wide_colour[6..9].copy_from_slice(&[0.0, 1.0, 0.0]); // the green primary
    wide_colour[12..15].copy_from_slice(&[0.0, 0.0, 1.0]); // the blue primary
    let scene = analyse_scene(&[FrameSamples {
        width: 100,
        height: 100,
        pq: &wide_pq,
        colour: Some(&wide_colour),
    }])
    .unwrap();
    let occupancy = scene.gamut_occupancy.unwrap();
    assert!(
        (occupancy - 1.0).abs() < 0.01,
        "occupancy of the wide frame came out as {occupancy}"
    );
}

/// The tone curve of every frame runs forward: its control points step up in
/// light, the light they send never steps back, nothing above the peak of the
/// display is ever asked for, a frame that fits the display keeps its light
/// as it is, and a frame above the display lands its peak on the peak of the
/// display.
#[test]
fn the_tone_curve_runs_forward() {
    let bright = codes(&[10.0, 10.0, 10_000.0, 10.0]);
    let dim = codes(&[5.0, 5.0, 5.0, 5.0]);
    let scene = analyse_scene(&[
        FrameSamples {
            width: 4,
            height: 1,
            pq: &bright,
            colour: None,
        },
        FrameSamples {
            width: 4,
            height: 1,
            pq: &dim,
            colour: None,
        },
    ])
    .unwrap();
    let display_peak = 1_000.0;
    let payload = build_dynamic_meta(&scene, display_peak).unwrap();
    assert_eq!(payload.frames.len(), 2);
    for frame in &payload.frames {
        assert!(frame.points.len() >= 2);
        let mut previous_input = f32::MIN;
        let mut previous_output = f32::MIN;
        for point in &frame.points {
            assert!(
                point.input > previous_input,
                "input {} does not step up",
                point.input
            );
            assert!(
                point.output >= previous_output,
                "output {} steps back",
                point.output
            );
            assert!(
                point.output <= display_peak + 0.01,
                "output {} overshoots the display",
                point.output
            );
            previous_input = point.input;
            previous_output = point.output;
        }
    }
    // The frame above the display lands its peak on the peak of the display.
    let last = payload.frames[0].points.last().unwrap();
    assert!((last.output - display_peak).abs() < 0.01);
    // The frame that fits the display keeps its light as it is below the
    // peak of the display, and asks for the peak of the display above it.
    for point in &payload.frames[1].points {
        if point.input < display_peak {
            assert_eq!(point.output, point.input);
        } else {
            assert!((point.output - display_peak).abs() < 1e-3);
        }
    }
}

/// The metadata round-trips through its bytes: the bytes it writes hold it
/// exactly, the metadata they carry holds the same light to within half a
/// code value, and the bytes are exactly as long as the fields they hold, so
/// nothing else can hide in them.
#[test]
fn the_metadata_round_trips_through_its_bytes() {
    let bright = codes(&[10.0, 10.0, 10_000.0, 10.0]);
    let dim = codes(&[5.0, 5.0, 5.0, 5.0]);
    let scene = analyse_scene(&[
        FrameSamples {
            width: 4,
            height: 1,
            pq: &bright,
            colour: None,
        },
        FrameSamples {
            width: 4,
            height: 1,
            pq: &dim,
            colour: None,
        },
    ])
    .unwrap();
    let payload = build_dynamic_meta(&scene, 1_000.0).unwrap();
    let bytes = payload.to_bytes();

    // The bytes are exactly as long as the fields they hold.
    let mut expected = 4usize;
    for frame in &payload.frames {
        expected += 4 + 4 * frame.points.len();
    }
    assert_eq!(bytes.len(), expected);

    // The metadata survives the round trip to within half a code value.
    let half = 10_000.0 / 65_535.0 / 2.0 + 1e-4;
    let carried = DynamicMetaPayload::from_bytes(&bytes).unwrap();
    assert!((carried.display_peak - payload.display_peak).abs() <= half);
    assert_eq!(carried.frames.len(), payload.frames.len());
    for (one, other) in carried.frames.iter().zip(&payload.frames) {
        assert!((one.peak - other.peak).abs() <= half);
        assert_eq!(one.points.len(), other.points.len());
        for (point, carried_point) in one.points.iter().zip(&other.points) {
            assert!((point.input - carried_point.input).abs() <= half);
            assert!((point.output - carried_point.output).abs() <= half);
        }
    }

    // The bytes of the metadata that comes back are the bytes that went in.
    assert_eq!(carried.to_bytes(), bytes);
}

/// The metadata carries no record of who made it: its bytes hold numbers and
/// nothing else, and no word that names a maker, a host or a date appears in
/// them.
#[test]
fn the_metadata_carries_no_identifying_text() {
    let bright = codes(&[10.0, 10.0, 10_000.0, 10.0]);
    let scene = analyse_scene(&[FrameSamples {
        width: 4,
        height: 1,
        pq: &bright,
        colour: None,
    }])
    .unwrap();
    let payload = build_dynamic_meta(&scene, 1_000.0).unwrap();
    let bytes = payload.to_bytes();
    for word in [
        "qwen",
        "claude",
        "minimax",
        "grok",
        "gpt",
        "host",
        "date",
        "tool",
        "version",
        "writer",
        "creator",
        "watermark",
        "writingapp",
        "muxingapp",
        "sei",
    ] {
        let needle = word.as_bytes();
        assert!(
            !bytes.windows(needle.len()).any(|window| window == needle),
            "the bytes carry {word:?}"
        );
    }
}

/// A scene, a frame, a display or a share that the analysis cannot read is
/// refused with a reason.
#[test]
fn the_analysis_refuses_what_it_cannot_read() {
    assert_eq!(analyse_scene(&[]).unwrap_err(), "the scene holds no frames");
    let wrong = vec![0u16; 3];
    assert_eq!(
        analyse_scene(&[FrameSamples {
            width: 2,
            height: 2,
            pq: &wrong,
            colour: None,
        }])
        .unwrap_err(),
        "the code values do not match the frame size"
    );
    assert_eq!(
        analyse_scene(&[FrameSamples {
            width: 0,
            height: 0,
            pq: &[],
            colour: None,
        }])
        .unwrap_err(),
        "the frame holds no pixels"
    );
    let colour = vec![0.0; 8];
    let two = vec![0u16; 2];
    assert_eq!(
        analyse_scene(&[FrameSamples {
            width: 2,
            height: 1,
            pq: &two,
            colour: Some(&colour),
        }])
        .unwrap_err(),
        "the colour samples do not match the frame size"
    );
    let not_a_number = vec![0.0, f32::NAN, 0.0, 0.0, 0.0, 0.0];
    assert_eq!(
        analyse_scene(&[FrameSamples {
            width: 2,
            height: 1,
            pq: &two,
            colour: Some(&not_a_number),
        }])
        .unwrap_err(),
        "the colour samples carry a value that is not a number"
    );

    let frame = uniform(4, 100.0);
    let scene = analyse_scene(&[FrameSamples {
        width: 4,
        height: 1,
        pq: &frame,
        colour: None,
    }])
    .unwrap();
    for display_peak in [0.0, -1.0, f32::NAN] {
        assert_eq!(
            build_dynamic_meta(&scene, display_peak).unwrap_err(),
            "the display peak must be positive"
        );
    }

    assert_eq!(
        DynamicMetaPayload::from_bytes(&[0x00, 0x01, 0x00]).unwrap_err(),
        "the metadata ends inside a field"
    );
    assert_eq!(
        DynamicMetaPayload::from_bytes(&[0x00, 0x00, 0x00, 0x00, 0xFF]).unwrap_err(),
        "the metadata holds bytes past its last frame"
    );
}

/// A scene of black keeps every light at black, holds its pixels in the
/// lowest bucket, and still builds a metadata that runs forward.
#[test]
fn an_all_black_scene_stays_at_black() {
    let pq = vec![0u16; 16];
    let scene = analyse_scene(&[FrameSamples {
        width: 4,
        height: 4,
        pq: &pq,
        colour: None,
    }])
    .unwrap();
    assert_eq!(scene.max_content, 0.0);
    assert_eq!(scene.max_frame_average, 0.0);
    assert_eq!(scene.percentiles.p50, 0.0);
    assert_eq!(scene.distribution.top, 0.0);
    let total: u64 = scene.distribution.counts.iter().sum();
    assert_eq!(total, 16);
    let payload = build_dynamic_meta(&scene, 1_000.0).unwrap();
    assert_eq!(payload.frames.len(), 1);
    for point in &payload.frames[0].points {
        assert_eq!(point.input, 0.0);
        assert_eq!(point.output, 0.0);
    }
    let carried = DynamicMetaPayload::from_bytes(&payload.to_bytes()).unwrap();
    assert_eq!(
        carried.frames[0].points.len(),
        payload.frames[0].points.len()
    );
}
