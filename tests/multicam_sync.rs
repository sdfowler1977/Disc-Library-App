// ---------------------------------------------------------------------------
// The multi-camera group: the clock each camera counts on, the sound that
// lines the cameras up, the marks the operator sets by hand, the cut the
// operator makes live and the audio that follows the picture.
// ---------------------------------------------------------------------------

#[path = "../src/multicam_sync.rs"]
mod multicam_sync;

use multicam_sync::{
    AlignmentSource, Angle, AudioRouting, AudioSolver, CutList, EditSegment, FrameRate, Marker,
    MarkerKind, SyncGroup, SyncSettings, Timecode, TimelineMode,
};

/// A recording of broadband sound, made the same way every time.
fn noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let sample = ((state >> 40) as f32 / 8_388_608.0) - 1.0;
        out.push(sample);
    }
    out
}

/// The recording the operator made later: it holds what the reference held
/// `delay` samples later, so it runs behind the reference by that many
/// samples.
fn later(reference: &[f32], delay: usize) -> Vec<f32> {
    reference[delay..].to_vec()
}

/// The recording the operator made earlier: it holds what the reference held
/// `delay` samples earlier.
fn earlier(reference: &[f32], delay: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; delay];
    out.extend_from_slice(&reference[..reference.len() - delay]);
    out
}

/// A recording read at another speed, so its clock runs at `speed` times the
/// clock of the reference.
fn resampled(reference: &[f32], start: f64, speed: f64, len: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(len);
    for index in 0..len {
        let position = start + index as f64 * speed;
        let base = position.floor() as usize;
        let fraction = (position - base as f64) as f32;
        let first = reference.get(base).copied().unwrap_or(0.0);
        let second = reference.get(base + 1).copied().unwrap_or(0.0);
        out.push(first + (second - first) * fraction);
    }
    out
}

/// The settings the solver runs with.
fn settings(max_lag: usize, window: usize, hop: usize, margin: f64) -> SyncSettings {
    SyncSettings::new(max_lag, window, hop, 32, 0.2, margin).expect("usable settings")
}

/// A camera with a clock reading.
fn camera(name: &str, rate: FrameRate, clock: &str) -> Angle {
    Angle::new(name, rate, 48_000)
        .expect("an angle")
        .with_timecode(Timecode::parse(clock, rate).expect("a clock reading"))
}

/// A camera with a mark on it.
fn marked(name: &str, rate: FrameRate, marks: &[(&str, u64)]) -> Angle {
    let mut angle = Angle::new(name, rate, 48_000).expect("an angle");
    for (mark, frame) in marks {
        angle = angle.with_marker(Marker::new(mark, *frame, MarkerKind::Slate));
    }
    angle
}

#[test]
fn the_clock_reads_and_writes_its_own_rate() {
    for rate in FrameRate::ALL {
        let reading = Timecode::new(rate, 1, 2, 3, 4).expect("a reading");
        let text = reading.text();
        let back = Timecode::parse(&text, rate).expect("the reading reads back");
        assert_eq!(back, reading, "the reading {text:?} did not read back");
        assert_eq!(reading.rate(), rate);
        assert_eq!(reading.hours(), 1);
        assert_eq!(reading.minutes(), 2);
        assert_eq!(reading.seconds(), 3);
        assert_eq!(reading.frames(), 4);
    }
}

#[test]
fn the_clock_counts_the_frames_it_has_shown() {
    for rate in FrameRate::ALL {
        for ordinal in [
            0u64, 1, 29, 30, 1798, 1799, 1800, 1801, 17981, 17982, 17983, 20000, 100_000,
        ] {
            let reading = Timecode::from_frames(rate, ordinal);
            assert_eq!(
                reading.frames_since_midnight(),
                ordinal,
                "the clock at {} lost count at {ordinal}",
                rate.label()
            );
            let back = reading.add_frames(0);
            assert_eq!(back, reading);
        }
    }
}

#[test]
fn the_clock_that_skips_numbers_refuses_the_numbers_it_skipped() {
    assert!(Timecode::new(FrameRate::FPS_29_97_DROP, 0, 1, 0, 0).is_err());
    assert!(Timecode::new(FrameRate::FPS_29_97_DROP, 0, 1, 0, 1).is_err());
    assert!(Timecode::new(FrameRate::FPS_29_97_DROP, 0, 10, 0, 0).is_ok());
    assert!(Timecode::new(FrameRate::FPS_29_97, 0, 1, 0, 0).is_ok());
    assert!(Timecode::new(FrameRate::FPS_25, 0, 0, 0, 25).is_err());
    assert!(Timecode::new(FrameRate::FPS_25, 24, 0, 0, 0).is_err());
    assert!(Timecode::new(FrameRate::FPS_25, 0, 60, 0, 0).is_err());
    assert!(Timecode::parse("00:00:00", FrameRate::FPS_25).is_err());
}

#[test]
fn the_clock_that_skips_numbers_keeps_the_hour_honest() {
    assert_eq!(FrameRate::FPS_29_97_DROP.frames_per_ten_minutes(), 17_982);
    assert_eq!(FrameRate::FPS_59_94_DROP.frames_per_ten_minutes(), 35_964);
    assert_eq!(FrameRate::FPS_29_97_DROP.frames_per_day(), 2_589_408);
    assert_eq!(FrameRate::FPS_59_94_DROP.frames_per_day(), 5_178_816);
    assert_eq!(FrameRate::FPS_25.frames_per_day(), 2_160_000);

    // The tenth minute is the one that keeps every number.
    let tenth = Timecode::new(FrameRate::FPS_29_97_DROP, 0, 10, 0, 0).expect("a reading");
    assert_eq!(tenth.frames_since_midnight(), 17_982);
    assert_eq!(tenth.text(), "00:10:00;00");

    // The tenth minute lands exactly on the tenth minute of the wall clock,
    // and the clock that counts every number lags it by eighteen numbers.
    let skipping = Timecode::parse("00:10:00;00", FrameRate::FPS_29_97_DROP).expect("a reading");
    let plain = Timecode::parse("00:09:59:12", FrameRate::FPS_29_97).expect("a reading");
    assert!(
        (skipping.elapsed_seconds() - plain.elapsed_seconds()).abs() < 0.01,
        "the two clocks showed the same moment"
    );
    assert!((skipping.elapsed_seconds() - 600.0).abs() < 0.001);
}

#[test]
fn the_angle_reports_what_it_carries() {
    let clock = Timecode::parse("00:00:05:00", FrameRate::FPS_25).expect("a clock reading");
    let samples = noise(256, 3);
    let angle = Angle::new("left", FrameRate::FPS_25, 48_000)
        .expect("an angle")
        .with_timecode(clock)
        .with_audio(samples.clone())
        .with_marker(Marker::new("slate", 10, MarkerKind::Slate))
        .with_marker(Marker::new("clap", 20, MarkerKind::Clap))
        .with_marker(Marker::new("note", 30, MarkerKind::Cue));

    assert_eq!(angle.name(), "left");
    assert_eq!(angle.rate(), FrameRate::FPS_25);
    assert_eq!(angle.sample_rate(), 48_000);
    assert_eq!(angle.timecode(), Some(clock));
    assert_eq!(angle.audio(), samples.as_slice());
    assert_eq!(angle.markers().len(), 3);

    let clap = angle.marker("clap").expect("the clap");
    assert_eq!(clap.frame, 20);
    assert_eq!(clap.kind, MarkerKind::Clap);
    assert_eq!(
        angle.marker("note").expect("the note").kind,
        MarkerKind::Cue
    );
    assert!(angle.marker("nothing").is_none());
    assert!(angle.in_point().is_none());

    // The in-point is the one mark the operator measures from.
    let angle = angle.with_marker(Marker::new("in", 40, MarkerKind::InPoint));
    assert_eq!(angle.in_point().expect("the in-point").frame, 40);
}

#[test]
fn the_solver_reports_the_settings_it_runs_with() {
    let chosen = settings(512, 1024, 256, 0.05);
    let solver = AudioSolver::new(chosen).expect("a solver");
    assert_eq!(*solver.settings(), chosen);
}

#[test]
fn the_cut_list_reports_the_rate_and_the_mode_it_keeps() {
    let mut list = CutList::new(FrameRate::FPS_25);
    assert_eq!(list.rate(), FrameRate::FPS_25);
    assert_eq!(list.mode(), TimelineMode::Ripple);

    list.set_rate(FrameRate::FPS_24);
    assert_eq!(list.rate(), FrameRate::FPS_24);
    list.set_mode(TimelineMode::Overwrite);
    assert_eq!(list.mode(), TimelineMode::Overwrite);
}

#[test]
fn the_group_takes_another_angle_as_its_master() {
    let mut group = SyncGroup::new();
    group.add_angle(camera("first", FrameRate::FPS_25, "00:00:00:00"));
    group.add_angle(camera("second", FrameRate::FPS_24, "00:00:10:00"));
    assert_eq!(group.master(), 0);
    assert_eq!(group.cuts().rate(), FrameRate::FPS_25);

    group.set_master(1).expect("the second angle leads");
    assert_eq!(group.master(), 1);
    assert_eq!(group.alignment().master, 1);
    assert_eq!(
        group.cuts().rate(),
        FrameRate::FPS_24,
        "the recording follows the angle that leads"
    );
    assert!(group.set_master(9).is_err());

    // The offsets are measured from the angle that leads, so the angle that
    // came before it sits behind the master.
    let alignment = group.align_by_timecode().expect("the clocks line up");
    assert_eq!(alignment.master, 1);
    assert_eq!(alignment.offset(0), Some(-240));
    assert_eq!(alignment.offset(1), Some(0));
}

#[test]
fn the_cameras_line_up_by_their_clocks() {
    let mut group = SyncGroup::new();
    group.add_angle(camera("master", FrameRate::FPS_25, "00:00:00:00"));
    group.add_angle(camera("second", FrameRate::FPS_25, "00:00:10:00"));
    group.add_angle(camera("third", FrameRate::FPS_25, "01:00:00:00"));

    let alignment = group.align_by_timecode().expect("the clocks line up");
    assert_eq!(alignment.source, AlignmentSource::Timecode);
    assert_eq!(alignment.offset(0), Some(0));
    assert_eq!(alignment.offset(1), Some(250));
    assert_eq!(alignment.offset(2), Some(25 * 3600));
    assert_eq!(group.to_master(1, 0).expect("a master frame"), 250);
    assert_eq!(group.to_angle(1, 250).expect("an angle frame"), 0);
    assert_eq!(group.to_master(1, 100).expect("a master frame"), 350);
}

#[test]
fn the_camera_that_skips_numbers_lines_up_with_the_one_that_does_not() {
    let mut group = SyncGroup::new();
    group.add_angle(camera("skipping", FrameRate::FPS_29_97_DROP, "00:10:00;00"));
    group.add_angle(camera("plain", FrameRate::FPS_29_97, "00:09:59:12"));

    let alignment = group.align_by_timecode().expect("the clocks line up");
    assert_eq!(alignment.offset(0), Some(0));
    assert_eq!(
        alignment.offset(1),
        Some(0),
        "the two clocks showed the same moment"
    );
}

#[test]
fn the_cameras_line_up_by_the_marks_the_operator_set() {
    let mut group = SyncGroup::new();
    group.add_angle(marked(
        "master",
        FrameRate::FPS_25,
        &[("slate", 100), ("cue", 250)],
    ));
    group.add_angle(marked(
        "second",
        FrameRate::FPS_25,
        &[("slate", 40), ("cue", 190)],
    ));

    let alignment = group.align_by_markers().expect("the marks line up");
    assert_eq!(alignment.source, AlignmentSource::Markers);
    assert_eq!(alignment.offset(0), Some(0));
    assert_eq!(alignment.offset(1), Some(60));
    assert_eq!(group.to_master(1, 40).expect("a master frame"), 100);
    assert_eq!(group.to_angle(1, 100).expect("an angle frame"), 40);
}

#[test]
fn the_in_points_line_the_cameras_up() {
    let mut group = SyncGroup::new();
    group.add_angle(
        Angle::new("master", FrameRate::FPS_25, 48_000)
            .expect("an angle")
            .with_marker(Marker::new("in", 200, MarkerKind::InPoint)),
    );
    group.add_angle(
        Angle::new("second", FrameRate::FPS_25, 48_000)
            .expect("an angle")
            .with_marker(Marker::new("in", 120, MarkerKind::InPoint)),
    );

    let offsets = group
        .align_by_in_point()
        .expect("the in-points line up")
        .frame_offsets
        .clone();
    assert_eq!(offsets[0], 0);
    assert_eq!(offsets[1], 80);
    assert_eq!(group.to_master(1, 120).expect("a master frame"), 200);

    // An angle without an in-point cannot be lined up by one.
    let mut group = SyncGroup::new();
    group.add_angle(
        Angle::new("master", FrameRate::FPS_25, 48_000)
            .expect("an angle")
            .with_marker(Marker::new("in", 200, MarkerKind::InPoint)),
    );
    group.add_angle(Angle::new("second", FrameRate::FPS_25, 48_000).expect("an angle"));
    assert!(group.align_by_in_point().is_err());
}

#[test]
fn the_marks_that_disagree_are_refused() {
    let mut group = SyncGroup::new();
    group.add_angle(marked(
        "master",
        FrameRate::FPS_25,
        &[("slate", 100), ("cue", 250)],
    ));
    group.add_angle(marked(
        "second",
        FrameRate::FPS_25,
        &[("slate", 40), ("cue", 300)],
    ));

    let refused = group.align_by_markers().expect_err("the marks disagree");
    assert!(
        refused.to_string().contains("disagree"),
        "the refusal names the disagreement: {refused}"
    );
}

#[test]
fn the_sound_finds_the_offset_to_the_sample() {
    let reference = noise(4096, 7);
    let solver = AudioSolver::new(settings(512, 1024, 512, 0.05)).expect("a solver");

    let behind = later(&reference, 137);
    let estimate = solver
        .estimate(&reference, &behind)
        .expect("the sound lines up");
    assert!(
        (estimate.offset_samples - 137.0).abs() <= 1.0,
        "the offset was {}",
        estimate.offset_samples
    );
    assert!(estimate.correlation > 0.5, "the match was weak");
    assert!(
        estimate.sub_sample.abs() <= 0.5,
        "the part of a sample was {}",
        estimate.sub_sample
    );

    let ahead = earlier(&reference, 137);
    let estimate = solver
        .estimate(&reference, &ahead)
        .expect("the sound lines up");
    assert!(
        (estimate.offset_samples + 137.0).abs() <= 1.0,
        "the offset was {}",
        estimate.offset_samples
    );
}

#[test]
fn the_sound_finds_the_part_of_a_sample() {
    let reference = noise(8192, 13);
    let target = resampled(&reference, 25.5, 1.0, 8000);
    let solver = AudioSolver::new(settings(512, 1024, 512, 0.0)).expect("a solver");

    let estimate = solver
        .estimate(&reference, &target)
        .expect("the sound lines up");
    assert!(
        (estimate.offset_samples - 25.5).abs() < 0.2,
        "the offset was {}",
        estimate.offset_samples
    );
    assert!(estimate.sub_sample.abs() <= 0.5);
}

#[test]
fn the_sound_measures_the_drift_between_two_clocks() {
    let reference = noise(8192, 11);
    let target = resampled(&reference, 25.5, 1.002, 6000);
    let solver = AudioSolver::new(settings(512, 1024, 512, 0.0)).expect("a solver");

    let estimate = solver
        .estimate_with_drift(&reference, &target)
        .expect("the sound lines up");
    assert!(
        (estimate.drift - 0.002).abs() < 0.0005,
        "the drift was {}",
        estimate.drift
    );
    assert!(
        (estimate.offset_samples - 25.5).abs() < 0.5,
        "the offset was {}",
        estimate.offset_samples
    );
    assert!(
        estimate.windows > 1,
        "the fit used {} windows",
        estimate.windows
    );
    assert!(
        estimate.residual < 0.5,
        "the fit left {} behind",
        estimate.residual
    );
}

#[test]
fn the_group_lines_the_cameras_up_by_their_sound() {
    let reference = noise(60_000, 5);
    let mut group = SyncGroup::new();
    group.add_angle(
        Angle::new("master", FrameRate::FPS_24, 48_000)
            .expect("an angle")
            .with_audio(reference.clone()),
    );
    group.add_angle(
        Angle::new("second", FrameRate::FPS_24, 48_000)
            .expect("an angle")
            .with_audio(later(&reference, 6_000)),
    );
    group.add_angle(
        Angle::new("third", FrameRate::FPS_24, 48_000)
            .expect("an angle")
            .with_audio(later(&reference, 12_000)),
    );

    let audio = group
        .align_by_audio(&settings(16_384, 4096, 2048, 0.05))
        .expect("the sound lines up");
    assert_eq!(audio.sample_offsets[0], 0);
    assert_eq!(audio.sample_offsets[1], 6_000);
    assert_eq!(audio.sample_offsets[2], 12_000);
    assert_eq!(group.alignment().source, AlignmentSource::Audio);
    // 6000 samples of 48000 a second is an eighth of a second, which is
    // three frames at twenty-four frames a second.
    assert_eq!(group.alignment().offset(1), Some(3));
    assert_eq!(group.alignment().offset(2), Some(6));
    assert_eq!(group.to_master(1, 0).expect("a master frame"), 3);
    assert_eq!(group.to_master(2, 0).expect("a master frame"), 6);

    // The group keeps the sound it measured, so the caller can read it back
    // after the measurement is done.
    let audio = group.audio_alignment();
    assert_eq!(audio.sample_offsets, vec![0, 6_000, 12_000]);
    assert_eq!(audio.drift.len(), 3);
    assert_eq!(audio.rate_error.len(), 3);
    assert_eq!(audio.drift[0], 0.0);
    assert_eq!(audio.rate_error[0], 0.0);
    assert!(
        audio.drift[1].abs() < 0.001,
        "the drift of the second angle was {}",
        audio.drift[1]
    );
    assert!(
        audio.rate_error[1].abs() < 0.001,
        "the rate error of the second angle was {}",
        audio.rate_error[1]
    );
}

#[test]
fn the_live_cut_flattens_into_one_track() {
    let mut group = SyncGroup::new();
    group.add_angle(camera("master", FrameRate::FPS_25, "00:00:00:00"));
    group.add_angle(camera("second", FrameRate::FPS_25, "00:00:00:00"));

    let cuts = group.cuts_mut();
    cuts.start_with(0).expect("the first angle");
    cuts.cut_at(1, 100).expect("a cut");
    cuts.cut_at(0, 250).expect("a cut");
    cuts.set_end(400).expect("the live edge");

    let segments = group.flatten().expect("the program");
    assert_eq!(segments.len(), 3);
    assert_eq!(
        segments[0],
        EditSegment {
            angle: 0,
            program_start: 0,
            frames: 100,
            source_start: 0,
        }
    );
    assert_eq!(
        segments[1],
        EditSegment {
            angle: 1,
            program_start: 100,
            frames: 150,
            source_start: 100,
        }
    );
    assert_eq!(
        segments[2],
        EditSegment {
            angle: 0,
            program_start: 250,
            frames: 150,
            source_start: 250,
        }
    );

    // The program and the cut list are two ways of holding the same edit.
    let rebuilt =
        CutList::from_segments(FrameRate::FPS_25, &segments).expect("the program rebuilds");
    assert_eq!(rebuilt.cuts(), group.cuts().cuts());
    assert_eq!(rebuilt.end(), 400);
}

#[test]
fn a_trimmed_cut_moves_the_rest_of_the_recording() {
    let mut list = CutList::new(FrameRate::FPS_25);
    list.start_with(0).expect("the first angle");
    list.cut_at(1, 100).expect("a cut");
    list.cut_at(0, 200).expect("a cut");
    list.set_end(300).expect("the live edge");

    list.trim(0, 150).expect("a trim");
    assert_eq!(list.cuts()[1].start, 150);
    assert_eq!(list.cuts()[2].start, 250);
    assert_eq!(list.end(), 350);
    assert_eq!(list.segments().len(), 3);
}

#[test]
fn a_trimmed_cut_can_be_written_over_the_rest_of_the_recording() {
    let mut list = CutList::new(FrameRate::FPS_25);
    list.start_with(0).expect("the first angle");
    list.cut_at(1, 100).expect("a cut");
    list.cut_at(2, 200).expect("a cut");
    list.set_end(300).expect("the live edge");
    list.set_mode(TimelineMode::Overwrite);

    // A longer segment takes the frames that follow it, and the cut inside
    // those frames is gone.
    list.trim(0, 150).expect("a trim");
    assert_eq!(list.cuts().len(), 2);
    assert_eq!(list.cuts()[1].angle, 2);
    assert_eq!(list.cuts()[1].start, 200);
    assert_eq!(list.end(), 300);

    // A shorter segment hands the frames it gave up to the angle that
    // follows.
    let mut list = CutList::new(FrameRate::FPS_25);
    list.start_with(0).expect("the first angle");
    list.cut_at(1, 100).expect("a cut");
    list.set_end(300).expect("the live edge");
    list.set_mode(TimelineMode::Overwrite);
    list.trim(0, 50).expect("a trim");
    assert_eq!(list.cuts()[1].angle, 1);
    assert_eq!(list.cuts()[1].start, 50);
}

#[test]
fn the_audio_follows_the_picture_or_stays_on_the_master() {
    let mut group = SyncGroup::new();
    group.add_angle(camera("master", FrameRate::FPS_25, "00:00:00:00"));
    group.add_angle(camera("second", FrameRate::FPS_25, "00:00:00:00"));
    let cuts = group.cuts_mut();
    cuts.start_with(0).expect("the first angle");
    cuts.cut_at(1, 100).expect("a cut");
    cuts.set_end(300).expect("the live edge");

    group.set_routing(AudioRouting::FollowVideo, 10);
    assert_eq!(group.routing(), AudioRouting::FollowVideo);
    let mix = group.audio_mix_at(50).expect("a mix");
    assert_eq!(mix.sources, vec![(0, 1.0)]);

    // The sound of the angle that was on program fades out over the fade.
    let mix = group.audio_mix_at(100).expect("a mix");
    assert_eq!(mix.gain(0), 0.9);
    assert_eq!(mix.gain(1), 0.1);
    let mix = group.audio_mix_at(150).expect("a mix");
    assert_eq!(mix.sources, vec![(1, 1.0)]);

    // Locked to the master, the sound of the master runs under the whole
    // program.
    group.set_routing(AudioRouting::MasterLock, 10);
    let mix = group.audio_mix_at(150).expect("a mix");
    assert_eq!(mix.sources, vec![(0, 1.0)]);
    let mix = group.audio_mix_at(250).expect("a mix");
    assert_eq!(mix.sources, vec![(0, 1.0)]);
}

#[test]
fn the_group_holds_as_many_angles_as_it_is_given() {
    let count = 24;
    let mut group = SyncGroup::new();
    for index in 0..count {
        let clock = Timecode::new(FrameRate::FPS_25, 0, 0, index as u32, 0).expect("a reading");
        group.add_angle(
            Angle::new(&format!("camera {index}"), FrameRate::FPS_25, 48_000)
                .expect("an angle")
                .with_timecode(clock),
        );
    }
    assert_eq!(group.angle_count(), count);

    let offsets = group
        .align_by_timecode()
        .expect("the clocks line up")
        .frame_offsets
        .clone();
    for index in 0..count {
        assert_eq!(offsets[index], index as i64 * 25);
        assert_eq!(
            group.to_master(index, 0).expect("a master frame"),
            index as i64 * 25
        );
    }

    // Every angle carries the program, and the program holds every angle.
    let cuts = group.cuts_mut();
    cuts.start_with(0).expect("the first angle");
    for index in 1..count {
        cuts.cut_at(index, index as u64 * 25).expect("a cut");
    }
    cuts.set_end(count as u64 * 25).expect("the live edge");
    let segments = group.flatten().expect("the program");
    assert_eq!(segments.len(), count);
    for (index, segment) in segments.iter().enumerate() {
        assert_eq!(segment.angle, index);
        assert_eq!(segment.frames, 25);
    }
}

#[test]
fn the_group_refuses_what_it_cannot_measure() {
    let mut empty = SyncGroup::new();
    assert!(empty.align_by_timecode().is_err());
    assert!(empty.align_by_markers().is_err());
    assert!(empty.align_by_audio(&settings(64, 128, 64, 0.0)).is_err());

    let mut group = SyncGroup::new();
    group.add_angle(camera("master", FrameRate::FPS_25, "00:00:00:00"));
    group.add_angle(Angle::new("second", FrameRate::FPS_25, 48_000).expect("an angle"));
    assert!(group.align_by_timecode().is_err());
    assert!(group.align_by_markers().is_err());

    // A cut cannot land before the last cut, and a recording needs an angle
    // on program before it can be cut.
    let mut list = CutList::new(FrameRate::FPS_25);
    assert!(list.cut_at(0, 10).is_err());
    list.start_with(0).expect("the first angle");
    assert!(list.cut_at(1, 10).is_ok());
    assert!(list.cut_at(2, 5).is_err());
    assert!(list.trim(9, 10).is_err());

    // The solver refuses a recording it cannot compare.
    let solver = AudioSolver::new(settings(64, 128, 64, 0.0)).expect("a solver");
    assert!(solver.estimate(&[], &noise(64, 1)).is_err());
    assert!(solver.estimate(&noise(64, 1), &[]).is_err());
    assert!(solver.estimate(&noise(512, 1), &vec![0.0f32; 512]).is_err());
    assert!(solver
        .estimate_with_drift(&noise(512, 1), &noise(64, 2))
        .is_err());
}

#[test]
fn the_settings_refuse_what_the_solver_cannot_use() {
    assert!(SyncSettings::new(0, 128, 64, 32, 0.2, 0.05).is_err());
    assert!(SyncSettings::new(64, 1, 64, 32, 0.2, 0.05).is_err());
    assert!(SyncSettings::new(64, 128, 0, 32, 0.2, 0.05).is_err());
    assert!(SyncSettings::new(64, 128, 64, 0, 0.2, 0.05).is_err());
    assert!(SyncSettings::new(64, 128, 64, 32, 2.0, 0.05).is_err());
    assert!(SyncSettings::new(64, 128, 64, 32, 0.2, -1.0).is_err());
    assert!(SyncSettings::new(64, 128, 64, 32, 0.2, 0.05).is_ok());
}
