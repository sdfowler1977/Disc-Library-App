//! The proofs that the time-remapping engine holds its shape: the curve and
//! the time it takes, the frames it selects, the motion it recovers and the
//! audio it stretches.

#[path = "../src/time_remap.rs"]
mod time_remap;

use time_remap::{
    blend, default_workers, estimate_motion, estimate_motion_pair, mean_absolute_difference,
    plan_phase_stretch, plan_stretch, render_frames_with_settings, sample_frames,
    stretch_channels_phase, stretch_channels_wsola, strength_at, synthesize,
    synthesize_phase_stretch, synthesize_stretch, Colour, Direction, FrameSample, Interpolation,
    MotionSettings, Picture, RampSegment, RampShape, SpeedProfile, SpeedRamp,
};

/// The width of the pictures the motion is measured on.
const WIDTH: u32 = 64;
/// The height of the pictures the motion is measured on.
const HEIGHT: u32 = 48;
/// The size of the sprite that travels across the picture.
const SPRITE: u32 = 24;
/// Where the sprite sits in the first picture.
const SPRITE_X: u32 = 16;
/// Where the sprite sits in the second picture.
const MOVED_X: u32 = SPRITE_X + 4;
/// The rate the pictures run at.
const RATE: f64 = 24.0;

/// The wave of the sprite's texture: smooth, so that it survives being made
/// smaller, and unlike itself in every direction, so that the motion of it
/// cannot be read two ways.
fn wave(x: f64, y: f64, first: f64, second: f64) -> f64 {
    0.5 + 0.24 * (first * x + second * y).sin() + 0.16 * (-second * x + first * y).sin()
}

/// The colour of the sprite at the given place inside the sprite.
fn texture(x: u32, y: u32) -> Colour {
    let left = x as f64;
    let top = y as f64;
    let red = wave(left, top, 0.83, 0.41);
    let green = wave(left, top, -0.37, 0.91);
    let blue = wave(left, top, 0.61, -0.73);
    Colour::new(
        (red.clamp(0.0, 1.0) * 65535.0).round() as u16,
        (green.clamp(0.0, 1.0) * 65535.0).round() as u16,
        (blue.clamp(0.0, 1.0) * 65535.0).round() as u16,
    )
}

/// The colour of the sprite at a place that may fall between the threads of
/// the texture.
fn texture_at(x: f64, y: f64) -> Colour {
    let left = x.floor().clamp(0.0, (SPRITE - 1) as f64) as u32;
    let top = y.floor().clamp(0.0, (SPRITE - 1) as f64) as u32;
    let share_x = (x - x.floor()).clamp(0.0, 1.0);
    let share_y = (y - y.floor()).clamp(0.0, 1.0);
    let right = (left + 1).min(SPRITE - 1);
    let bottom = (top + 1).min(SPRITE - 1);
    let mut colour = Colour::default();
    for (row, weight_y) in [(top, 1.0 - share_y), (bottom, share_y)] {
        for (column, weight_x) in [(left, 1.0 - share_x), (right, share_x)] {
            let thread = texture(column, row);
            let weight = weight_x * weight_y;
            colour.r += ((thread.r as f64) * weight).round() as u16;
            colour.g += ((thread.g as f64) * weight).round() as u16;
            colour.b += ((thread.b as f64) * weight).round() as u16;
        }
    }
    colour
}

/// A picture of a still background with the sprite sitting on it, at a place
/// that may fall between two pixels.
fn sprite_picture_at(sprite_x: f64) -> Picture {
    let mut picture = Picture::solid(WIDTH, HEIGHT, Colour::new(1200, 1400, 1800));
    for row in 0..HEIGHT {
        for column in 0..WIDTH {
            let across = column as f64 - sprite_x;
            let down = row as f64 - 12.0;
            if across < 0.0 || across > (SPRITE - 1) as f64 {
                continue;
            }
            if down < 0.0 || down > (SPRITE - 1) as f64 {
                continue;
            }
            picture.set(column, row, texture_at(across, down));
        }
    }
    picture
}

/// A picture of a still background with the sprite sitting on it.
fn sprite_picture(sprite_x: u32) -> Picture {
    sprite_picture_at(sprite_x as f64)
}

/// The tone of the given frequency, played at the given rate.
fn tone(frequency: f64, rate: f64, samples: usize) -> Vec<f64> {
    (0..samples)
        .map(|index| (2.0 * std::f64::consts::PI * frequency * index as f64 / rate).sin())
        .collect()
}

/// The number of places the measure of disagreement marks.
fn hidden_places(first: &time_remap::MotionPair) -> usize {
    let mut count = 0;
    for y in 0..first.forward.height() {
        for x in 0..first.forward.width() {
            if first.occlusion.hides_from_second(x, y) {
                count += 1;
            }
        }
    }
    count
}

#[test]
fn a_constant_speed_integrates_exactly() {
    let ramp = SpeedRamp::constant(1.5, 2.0).expect("the curve fits");
    let layout = ramp.layout();
    assert_eq!(layout.output_duration(), 3.0);
    assert_eq!(layout.position_of_source(1.5), Some(3.0));
    assert_eq!(layout.position_of_source(0.75), Some(1.5));
    assert_eq!(layout.source_at(0.0).expect("the curve plays").source_time, 0.0);
    assert_eq!(layout.source_at(3.0).expect("the curve plays").source_time, 1.5);
    assert_eq!(layout.source_at(1.5).expect("the curve plays").source_time, 0.75);

    let slower = SpeedRamp::constant(1.5, 0.5).expect("the curve fits");
    let layout = slower.layout();
    assert_eq!(layout.output_duration(), 0.75);
    assert_eq!(layout.position_of_source(1.5), Some(0.75));
    assert_eq!(layout.source_at(0.375).expect("the curve plays").source_time, 0.75);
}

#[test]
fn a_reverse_segment_shows_the_source_backwards() {
    let ramp = SpeedRamp::reversed(1.5, 2.0).expect("the curve fits");
    let layout = ramp.layout();
    assert_eq!(layout.output_duration(), 3.0);
    let first = layout.source_at(0.0).expect("the curve plays");
    let last = layout.source_at(3.0).expect("the curve plays");
    assert_eq!(first.source_time, 1.5);
    assert_eq!(last.source_time, 0.0);
    assert_eq!(first.direction, Direction::Reverse);
    assert_eq!(last.direction, Direction::Reverse);
    let middle = layout.source_at(1.5).expect("the curve plays");
    assert_eq!(middle.source_time, 0.75);
}

#[test]
fn a_held_frame_takes_exactly_its_time() {
    let mut ramp = SpeedRamp::new();
    ramp.push(RampSegment::Hold {
        at: 0.75,
        seconds: 2.0,
    })
    .expect("the hold follows");
    let layout = ramp.layout();
    assert_eq!(layout.output_duration(), 2.0);
    for place in [0.0, 0.5, 1.0, 1.999] {
        let moment = layout.source_at(place).expect("the curve plays");
        assert_eq!(moment.source_time, 0.75);
    }
    assert_eq!(layout.position_of_source(0.75), Some(0.0));
}

#[test]
fn a_curve_of_several_parts_adds_up() {
    let mut ramp = SpeedRamp::new();
    ramp.push(RampSegment::Play {
        start: 0.0,
        end: 1.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Constant(1.0),
    })
    .expect("the first part fits");
    ramp.push(RampSegment::Hold {
        at: 1.0,
        seconds: 0.5,
    })
    .expect("the hold follows");
    ramp.push(RampSegment::Play {
        start: 1.0,
        end: 2.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Constant(2.0),
    })
    .expect("the last part fits");
    let layout = ramp.layout();
    assert_eq!(ramp.segments().len(), 3);
    assert_eq!(layout.output_duration(), 3.5);
    assert_eq!(layout.position_of_source(1.0), Some(1.0));
    assert_eq!(layout.position_of_source(2.0), Some(3.5));
    assert_eq!(layout.source_at(1.25).expect("the curve plays").source_time, 1.0);
    assert_eq!(layout.source_at(2.75).expect("the curve plays").source_time, 1.625);
}

#[test]
fn a_smooth_ramp_integrates_to_the_mean_of_its_ends() {
    let mut ramp = SpeedRamp::new();
    ramp.push(RampSegment::Play {
        start: 0.0,
        end: 1.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Ramp {
            from: 1.0,
            to: 3.0,
            shape: RampShape::Bezier {
                first: 1.0,
                second: 3.0,
            },
        },
    })
    .expect("the ramp fits");
    let layout = ramp.layout();
    assert_eq!(layout.output_duration(), 2.0);
    assert_eq!(layout.position_of_source(1.0), Some(2.0));
    // The ramp eases in and out, so the slow half of the source takes more
    // than half of the output: the middle of the output falls in the second
    // half of the source.
    let middle = layout.source_at(1.0).expect("the curve plays");
    assert!(
        middle.source_time > 0.5 && middle.source_time < 0.75,
        "the middle of the output falls in the second half of the source, at {}",
        middle.source_time
    );
    // The curve and its own inverse agree: the place of the source that the
    // output shows is the place the source came from.
    let end = layout.source_at(2.0).expect("the curve plays");
    assert!((end.source_time - 1.0).abs() < 1e-12);
    for place in [0.25, 0.5, 1.0, 1.5, 1.75] {
        let moment = layout.source_at(place).expect("the curve plays");
        let back = layout
            .position_of_source(moment.source_time)
            .expect("the source is on the curve");
        assert!(
            (back - place).abs() < 1e-9,
            "the curve and its inverse agree at {place}: {back}"
        );
    }
}

#[test]
fn a_curve_refuses_a_part_that_does_not_follow() {
    assert!(SpeedRamp::constant(1.5, 0.0).is_err());
    assert!(SpeedRamp::constant(1.5, -1.0).is_err());
    assert!(SpeedRamp::reversed(1.5, -1.0).is_err());
    assert!(SpeedRamp::constant(0.0, 1.0).is_err());
    let mut ramp = SpeedRamp::new();
    ramp.push(RampSegment::Play {
        start: 1.0,
        end: 2.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Constant(1.0),
    })
    .expect("the first part fits");
    let refused = ramp.push(RampSegment::Play {
        start: 0.0,
        end: 1.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Constant(1.0),
    });
    assert!(refused.is_err());
    let refused = ramp.push(RampSegment::Play {
        start: 2.0,
        end: 3.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Constant(0.0),
    });
    assert!(refused.is_err());
    let refused = ramp.push(RampSegment::Play {
        start: 2.0,
        end: 3.0,
        direction: Direction::Forward,
        profile: SpeedProfile::Ramp {
            from: 1.0,
            to: -1.0,
            shape: RampShape::Linear,
        },
    });
    assert!(refused.is_err());
}

#[test]
fn the_frames_of_the_output_name_their_source_frames() {
    let ramp = SpeedRamp::constant(1.5, 2.0).expect("the curve fits");
    let layout = ramp.layout();
    let samples = sample_frames(&layout, 36, RATE, RATE).expect("the curve plays");
    assert_eq!(samples.len(), 72);
    assert_eq!(samples[0].source_frame, 0);
    assert_eq!(samples[0].next_source_frame, 1);
    assert_eq!(samples[0].fraction, 0.0);
    assert_eq!(samples[12].source_frame, 6);
    assert_eq!(samples[12].next_source_frame, 7);
    assert!((samples[12].fraction).abs() < 1e-12);
    assert_eq!(samples[71].source_frame, 35);
    assert_eq!(samples[71].next_source_frame, 35);
}

#[test]
fn the_frames_of_a_reverse_curve_walk_backwards() {
    let ramp = SpeedRamp::reversed(1.5, 1.0).expect("the curve fits");
    let layout = ramp.layout();
    let samples = sample_frames(&layout, 36, RATE, RATE).expect("the curve plays");
    assert_eq!(samples.len(), 36);
    assert_eq!(samples[0].source_frame, 35);
    assert_eq!(samples[0].direction, Direction::Reverse);
    assert!((samples[0].source_time - 1.5).abs() < 1e-12);
    assert!((samples[35].source_time - 1.0 / RATE).abs() < 1e-9);
    assert_eq!(samples[35].direction, Direction::Reverse);
    // The source time walks backwards, one frame at a time.
    for pair in samples.windows(2) {
        assert!(
            pair[1].source_time < pair[0].source_time,
            "the source time falls as the output goes on: {} then {}",
            pair[0].source_time,
            pair[1].source_time
        );
    }
}

#[test]
fn a_blend_lies_between_the_two_pictures() {
    let mut first = Picture::new(4, 4);
    assert_eq!(first.pixels().len(), 16);
    first.set(0, 0, Colour::new(100, 200, 300));
    let second = Picture::solid(4, 4, Colour::new(65535, 32768, 1000));
    let middle = blend(&first, &second, 0.5).expect("the pictures agree");
    let colour = middle.pixel(1, 1).expect("the place is on the picture");
    assert_eq!(colour.r, 32768);
    assert_eq!(colour.g, 16384);
    assert_eq!(colour.b, 500);
    let corner = middle.pixel(0, 0).expect("the place is on the picture");
    assert!(corner.r > 100 && corner.r < 65535);
    assert!(corner.g > 200 && corner.g < 32768);
    let edge = blend(&first, &second, 0.0).expect("the pictures agree");
    assert_eq!(edge.pixel(1, 1).expect("the place is on the picture").r, 0);
    assert_eq!(edge.pixel(0, 0).expect("the place is on the picture").r, 100);
    let edge = blend(&first, &second, 1.0).expect("the pictures agree");
    assert_eq!(edge.pixel(1, 1).expect("the place is on the picture").r, 65535);
    assert_eq!(edge.pixel(0, 0).expect("the place is on the picture").r, 65535);
}

#[test]
fn the_motion_estimate_finds_the_translation() {
    let first = sprite_picture(SPRITE_X);
    let second = sprite_picture(MOVED_X);
    let settings = MotionSettings::for_picture(WIDTH, HEIGHT);
    let flow = estimate_motion(&first, &second, settings).expect("the pictures agree");
    let (dx, dy) = flow.at(SPRITE_X + 12, 20).expect("the place is on the picture");
    assert!(
        (dx - 4.0).abs() < 0.25,
        "the sprite travels four pixels across, the estimate says {dx}"
    );
    assert!(dy.abs() < 0.25, "the sprite does not travel up, the estimate says {dy}");
    let (dx, dy) = flow.at(2, 2).expect("the place is on the picture");
    assert!(dx.abs() < 0.5, "the background does not travel, the estimate says {dx}");
    assert!(dy.abs() < 0.5, "the background does not travel, the estimate says {dy}");
}

#[test]
fn the_motion_picture_recovers_the_motion_better_than_a_blend() {
    let first = sprite_picture(SPRITE_X);
    let second = sprite_picture(MOVED_X);
    let truth = sprite_picture(SPRITE_X + 2);
    let settings = MotionSettings::for_picture(WIDTH, HEIGHT);
    let motion = estimate_motion_pair(&first, &second, settings).expect("the pictures agree");

    let blended = blend(&first, &second, 0.5).expect("the pictures agree");
    let moved = synthesize(&first, &second, 0.5, &motion).expect("the pictures agree");

    let blend_error = mean_absolute_difference(&blended, &truth).expect("the pictures agree");
    let motion_error = mean_absolute_difference(&moved, &truth).expect("the pictures agree");
    assert!(
        motion_error < blend_error,
        "the motion picture should be closer to the truth than the blend: {motion_error} against {blend_error}"
    );
    assert!(
        motion_error < 0.001,
        "the motion picture should hold the truth closely: {motion_error}"
    );
}

#[test]
fn the_motion_picture_recovers_a_motion_of_part_of_a_pixel() {
    let first = sprite_picture_at(SPRITE_X as f64);
    let second = sprite_picture_at(SPRITE_X as f64 + 4.5);
    let truth = sprite_picture_at(SPRITE_X as f64 + 2.25);
    let settings = MotionSettings::for_picture(WIDTH, HEIGHT);
    let motion = estimate_motion_pair(&first, &second, settings).expect("the pictures agree");

    let (dx, dy) = motion
        .forward
        .at(SPRITE_X + 12, 20)
        .expect("the place is on the picture");
    assert!(
        (dx - 4.5).abs() < 0.25,
        "the sprite travels four and a half pixels across, the estimate says {dx}"
    );
    assert!(dy.abs() < 0.25);

    let blended = blend(&first, &second, 0.5).expect("the pictures agree");
    let moved = synthesize(&first, &second, 0.5, &motion).expect("the pictures agree");
    let blend_error = mean_absolute_difference(&blended, &truth).expect("the pictures agree");
    let motion_error = mean_absolute_difference(&moved, &truth).expect("the pictures agree");
    assert!(
        motion_error < blend_error,
        "the motion picture should be closer to the truth than the blend: {motion_error} against {blend_error}"
    );
}

#[test]
fn the_measure_of_disagreement_finds_the_moving_edge() {
    let still = sprite_picture(SPRITE_X);
    let same = sprite_picture(SPRITE_X);
    let moved = sprite_picture(MOVED_X);
    let settings = MotionSettings::for_picture(WIDTH, HEIGHT);

    let quiet = estimate_motion_pair(&still, &same, settings).expect("the pictures agree");
    assert_eq!(
        hidden_places(&quiet),
        0,
        "two pictures of the same thing disagree nowhere"
    );

    let busy = estimate_motion_pair(&still, &moved, settings).expect("the pictures agree");
    assert!(
        hidden_places(&busy) > 0,
        "the edge of the travelling sprite disagrees with itself"
    );
}

#[test]
fn the_stretch_plan_covers_the_output_exactly() {
    let input = tone(440.0, 48000.0, 12000);
    let plan = plan_stretch(&input, 1.5, 1024, 256).expect("the source holds a frame");
    assert_eq!(plan.input_samples(), 12000);
    assert_eq!(plan.output_samples(), 18000);
    assert_eq!(plan.ratio(), 1.5);
    assert!(!plan.frames().is_empty());
    for (index, frame) in plan.frames().iter().enumerate() {
        assert_eq!(frame.output_offset, index * 512);
        assert_eq!(frame.length, 1024);
        assert!(frame.source_offset + frame.length <= input.len());
    }
    let output = synthesize_stretch(&input, &plan);
    assert_eq!(output.len(), 18000);
}

#[test]
fn the_stretch_keeps_the_pitch() {
    let input = tone(440.0, 48000.0, 12000);
    let plan = plan_stretch(&input, 1.5, 1024, 256).expect("the source holds a frame");
    let output = synthesize_stretch(&input, &plan);
    let at_pitch = strength_at(&output, 440.0, 48000.0);
    let at_stretched = strength_at(&output, 660.0, 48000.0);
    assert!(
        at_pitch > at_stretched * 4.0,
        "the tone should keep its pitch: {at_pitch} at the pitch against {at_stretched} at the stretched pitch"
    );
    let compressed = plan_stretch(&input, 0.5, 1024, 256).expect("the source holds a frame");
    assert_eq!(compressed.output_samples(), 6000);
    let output = synthesize_stretch(&input, &compressed);
    assert_eq!(output.len(), 6000);
    let at_pitch = strength_at(&output, 440.0, 48000.0);
    let at_squeezed = strength_at(&output, 220.0, 48000.0);
    assert!(
        at_pitch > at_squeezed * 4.0,
        "the tone should keep its pitch when it is squeezed: {at_pitch} against {at_squeezed}"
    );
}

#[test]
fn the_rebuild_from_parts_keeps_the_pitch_and_the_length() {
    // The tone sits on one of the parts of the frame, so the rebuild can put
    // it back where it found it.
    let input = tone(468.75, 48000.0, 12000);
    let plan = plan_phase_stretch(&input, 1.5, 1024).expect("the plan fits");
    assert_eq!(plan.input_samples(), 12000);
    assert_eq!(plan.output_samples(), 18000);
    assert_eq!(plan.ratio(), 1.5);
    assert_eq!(plan.analysis_hop(), 256);
    assert_eq!(plan.synthesis_hop(), 384);
    assert!(!plan.frames().is_empty());
    for frame in plan.frames() {
        assert_eq!(frame.length, 1024);
    }
    let output = synthesize_phase_stretch(&input, &plan);
    assert_eq!(output.len(), 18000);
    let at_pitch = strength_at(&output, 468.75, 48000.0);
    let at_stretched = strength_at(&output, 703.125, 48000.0);
    assert!(
        at_pitch > at_stretched * 100.0,
        "the tone should keep its pitch: {at_pitch} at the pitch against {at_stretched} at the stretched pitch"
    );
    let squeezed = plan_phase_stretch(&input, 0.5, 1024).expect("the plan fits");
    assert_eq!(squeezed.output_samples(), 6000);
    let output = synthesize_phase_stretch(&input, &squeezed);
    assert_eq!(output.len(), 6000);
    let at_pitch = strength_at(&output, 468.75, 48000.0);
    let at_squeezed = strength_at(&output, 234.375, 48000.0);
    assert!(
        at_pitch > at_squeezed * 4.0,
        "the tone should keep its pitch when it is squeezed: {at_pitch} against {at_squeezed}"
    );
}

#[test]
fn a_held_frame_shows_the_frame_it_holds() {
    let mut ramp = SpeedRamp::new();
    ramp.push(RampSegment::Hold {
        at: 0.77,
        seconds: 1.0,
    })
    .expect("the hold fits");
    let layout = ramp.layout();
    let samples = sample_frames(&layout, 24, RATE, RATE).expect("the curve plays");
    assert_eq!(samples.len(), 24);
    for sample in &samples {
        // The held frame is the one nearest to where the hold sits.
        assert_eq!(sample.source_frame, 18);
        assert_eq!(sample.next_source_frame, 18);
        assert_eq!(sample.fraction, 0.0);
    }
}

#[test]
fn the_whole_output_is_rendered_from_the_source() {
    let first = sprite_picture(SPRITE_X);
    let second = sprite_picture(MOVED_X);
    let source = vec![first, second];
    let ramp = SpeedRamp::constant(2.0 / RATE, 2.0).expect("the curve fits");
    let layout = ramp.layout();
    let rendered = time_remap::render_frames(
        &source,
        &layout,
        RATE,
        RATE,
        Interpolation::Motion,
    )
    .expect("the pictures agree");
    assert_eq!(rendered.len(), 4);
    for picture in &rendered {
        assert_eq!(picture.width(), WIDTH);
        assert_eq!(picture.height(), HEIGHT);
    }
    // The first output frame is the first picture of the source.
    assert_eq!(
        rendered[0].pixel(2, 2).expect("the place is on the picture"),
        source[0].pixel(2, 2).expect("the place is on the picture")
    );
}

#[test]
fn a_frame_is_rendered_from_the_motion_or_from_the_blend() {
    let first = sprite_picture(SPRITE_X);
    let second = sprite_picture(MOVED_X);
    let settings = MotionSettings::for_picture(WIDTH, HEIGHT);
    let motion = estimate_motion_pair(&first, &second, settings).expect("the pictures agree");
    let ramp = SpeedRamp::constant(1.0, 2.0).expect("the curve fits");
    let layout = ramp.layout();
    let samples = sample_frames(&layout, 24, RATE, RATE).expect("the curve plays");
    let sample: FrameSample = samples[1];
    let blended = time_remap::render_frame(&first, &second, &sample, Interpolation::Blend, None)
        .expect("the pictures agree");
    let moved = time_remap::render_frame(
        &first,
        &second,
        &sample,
        Interpolation::Motion,
        Some(&motion),
    )
    .expect("the pictures agree");
    assert_eq!(blended.width(), WIDTH);
    assert_eq!(moved.height(), HEIGHT);
    let difference = mean_absolute_difference(&blended, &moved).expect("the pictures agree");
    assert!(difference > 0.0, "the two ways of building a frame differ");
}

#[test]
fn multithreaded_motion_render_is_bit_identical_and_refinements_are_uncapped() {
    let source = vec![
        sprite_picture(SPRITE_X),
        sprite_picture(MOVED_X),
        sprite_picture(MOVED_X + 4),
    ];
    let ramp = SpeedRamp::constant(3.0 / RATE, 2.0).expect("the curve fits");
    let layout = ramp.layout();

    // Zero workers is rejected; uncapped refinements (>4) and high worker counts are accepted.
    assert!(MotionSettings::for_picture(WIDTH, HEIGHT).with_workers(0).is_err());
    let uncapped = MotionSettings::for_picture_with_refinements(WIDTH, HEIGHT, 8)
        .with_workers(1)
        .expect("refinements=8, workers=1");
    assert_eq!(uncapped.refinements, 8);
    assert_eq!(uncapped.effective_workers(), 1);

    let baseline = render_frames_with_settings(
        &source,
        &layout,
        RATE,
        RATE,
        Interpolation::Motion,
        uncapped,
    )
    .expect("single-thread motion render");
    assert_eq!(baseline.len(), 6);

    for workers in [2, default_workers(), 8, 16] {
        let settings = MotionSettings::for_picture_with_refinements(WIDTH, HEIGHT, 8)
            .with_workers(workers)
            .expect("worker count accepted");
        assert_eq!(settings.effective_workers(), workers);
        let parallel = render_frames_with_settings(
            &source,
            &layout,
            RATE,
            RATE,
            Interpolation::Motion,
            settings,
        )
        .expect("parallel motion render");
        assert_eq!(
            parallel, baseline,
            "workers={workers} must produce bit-identical pixels to workers=1"
        );
    }
}

#[test]
fn multichannel_wsola_and_phase_stretch_match_single_channel_bit_identically() {
    let left = tone(440.0, 48_000.0, 4800);
    let right = tone(660.0, 48_000.0, 4800);

    let left_wsola_plan = plan_stretch(&left, 1.5, 1024, 256).expect("left wsola plan");
    let right_wsola_plan = plan_stretch(&right, 1.5, 1024, 256).expect("right wsola plan");
    let expected_left_wsola = synthesize_stretch(&left, &left_wsola_plan);
    let expected_right_wsola = synthesize_stretch(&right, &right_wsola_plan);
    let multi_wsola =
        stretch_channels_wsola(&[left.clone(), right.clone()], 1.5, 1024, 256, 2)
            .expect("multi wsola");
    assert_eq!(multi_wsola.len(), 2);
    assert_eq!(multi_wsola[0], expected_left_wsola);
    assert_eq!(multi_wsola[1], expected_right_wsola);

    let left_phase_plan = plan_phase_stretch(&left, 1.5, 1024).expect("left phase plan");
    let right_phase_plan = plan_phase_stretch(&right, 1.5, 1024).expect("right phase plan");
    let expected_left_phase = synthesize_phase_stretch(&left, &left_phase_plan);
    let expected_right_phase = synthesize_phase_stretch(&right, &right_phase_plan);
    let multi_phase =
        stretch_channels_phase(&[left, right], 1.5, 1024, 2).expect("multi phase");
    assert_eq!(multi_phase.len(), 2);
    assert_eq!(multi_phase[0], expected_left_phase);
    assert_eq!(multi_phase[1], expected_right_phase);
}
