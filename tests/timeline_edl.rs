//! The proof that the timeline engine holds its shape: the edits, the cuts,
//! the curves and the two ways the cut travels.

#[path = "../src/timeline_edl.rs"]
mod timeline_edl;

use timeline_edl::{
    AudioChannel, Clip, Curve, Edl, Interpolation, Keyframe, Marker, MarkerColor, Rational,
    Timebase, Timecode, Timeline, TrackKind,
};

fn seconds(value: i64) -> Rational {
    Rational::from_int(value)
}

fn frames(base: &Timebase, count: i64) -> Rational {
    base.seconds_of_index(count)
}

fn sample_timeline() -> Timeline {
    let mut timeline = Timeline::new("Test Cut", Rational::new(25, 1));
    let base = Timebase::new(Rational::new(25, 1));
    let picture = timeline.add_track(TrackKind::Video, "Picture", base);
    timeline
        .add_clip(
            picture,
            Clip::new("Scene One", "REEL01", seconds(0), seconds(10), seconds(0)),
        )
        .expect("the clip fits");
    timeline
        .add_clip(
            picture,
            Clip::new("Scene Two", "REEL02", seconds(10), seconds(20), seconds(10)),
        )
        .expect("the clip fits");
    let sound = timeline.add_track(
        TrackKind::Audio(AudioChannel::Mono { group: 1, index: 1 }),
        "Sound",
        base,
    );
    timeline
        .add_clip(
            sound,
            Clip::new("Sound", "REEL01", seconds(0), seconds(20), seconds(0)),
        )
        .expect("the clip fits");
    timeline
}

#[test]
fn a_fraction_is_kept_exact() {
    let third = Rational::new(1, 3);
    assert_eq!(third, Rational::new(2, 6));
    assert_eq!(third.num(), 1);
    assert_eq!(third.den(), 3);
    assert_eq!(third + third, Rational::new(2, 3));
    assert_eq!(third * Rational::new(3, 1), Rational::from_int(1));
    assert_eq!(Rational::new(-1, -2), Rational::new(1, 2));
    assert_eq!(Rational::new(1, 3).to_f64(), 1.0 / 3.0);
    assert_eq!(Rational::new(5, 2).floor(), 2);
    assert_eq!(Rational::new(5, 2).ceil(), 3);
    assert_eq!(Rational::new(-5, 2).floor(), -3);
    assert_eq!(Rational::new(5, 2).round(), 3);
    assert_eq!(Rational::new(3, 2).round(), 2);
    assert_eq!(Rational::new(-3, 2).round(), -2);
    assert_eq!(
        Rational::new(1, 3) / Rational::new(2, 3),
        Rational::new(1, 2)
    );
}

#[test]
fn a_timebase_counts_frames_exactly() {
    let base = Timebase::new(Rational::new(25, 1));
    assert_eq!(base.frame_duration(), Rational::new(1, 25));
    assert_eq!(base.media_index(seconds(10)), 250);
    assert_eq!(base.seconds_of_index(250), seconds(10));
    assert!(base.is_on_grid(seconds(10)));
    assert!(!base.is_on_grid(Rational::new(1, 3)));
    assert_eq!(base.snap_to_grid(Rational::new(1001, 100)), seconds(10));
    assert_eq!(base.nominal_rate(), Some(25));
    assert!(!base.drop_frame());

    let ntsc = Timebase::new(Rational::new(30000, 1001));
    assert_eq!(ntsc.nominal_rate(), Some(30));
    assert!(ntsc.drop_frame());
    assert_eq!(ntsc.frame_duration(), Rational::new(1001, 30000));
    assert_eq!(ntsc.media_index(Rational::new(1001, 30000)), 1);
}

#[test]
fn a_skipping_clock_skips_the_numbers_it_must() {
    let base = Timebase::new(Rational::new(30000, 1001));
    // The first frame of the second minute of media carries the second number
    // of that minute, because the clock skipped the first two.
    assert_eq!(
        base.timecode(1800).expect("the clock reads").to_text(true),
        "00:01:00;02"
    );
    assert_eq!(
        base.timecode(1799).expect("the clock reads").to_text(true),
        "00:00:59;29"
    );
    // The tenth minute keeps every number it has.
    assert_eq!(
        base.timecode(17982).expect("the clock reads").to_text(true),
        "00:10:00;00"
    );
    // An hour of media reads an hour on the clock.
    assert_eq!(
        base.timecode(base.media_index(seconds(3600)))
            .expect("the clock reads")
            .to_text(true),
        "01:00:00;00"
    );
    // And the reading reads back to the same frame.
    assert_eq!(
        base.index_of(Timecode::parse("00:01:00;02").expect("the reading parses"))
            .expect("the reading holds a frame"),
        1800
    );
    // A number the skipping clock never reaches is refused.
    assert!(base
        .index_of(Timecode::parse("00:01:00;00").expect("the reading parses"))
        .is_err());
    // A clock that skips nothing holds the plain numbering.
    let plain = Timebase::new(Rational::new(30, 1));
    assert_eq!(
        plain
            .timecode(1800)
            .expect("the clock reads")
            .to_text(false),
        "00:01:00:00"
    );
}

#[test]
fn a_ripple_delete_closes_the_gap() {
    let mut timeline = sample_timeline();
    timeline.ripple_delete(0, 0).expect("the clip is there");
    let clips = &timeline.tracks[0].clips;
    assert_eq!(clips.len(), 1);
    // The clip that followed moved earlier by the length of the clip that was
    // taken off, and it still draws from the same source.
    assert_eq!(clips[0].timeline_in, seconds(0));
    assert_eq!(clips[0].timeline_out(), seconds(10));
    assert_eq!(clips[0].source_in, seconds(10));
    assert_eq!(clips[0].source_out, seconds(20));
}

#[test]
fn a_ripple_insert_pushes_the_rest_of_the_track() {
    let mut timeline = sample_timeline();
    let placed = timeline
        .ripple_insert(
            0,
            seconds(10),
            Clip::new("Bridge", "REEL03", seconds(0), seconds(5), seconds(0)),
        )
        .expect("the clip fits");
    assert_eq!(placed, 1);
    let clips = &timeline.tracks[0].clips;
    assert_eq!(clips.len(), 3);
    assert_eq!(clips[0].timeline_in, seconds(0));
    // The new clip stands where it was put.
    assert_eq!(clips[1].timeline_in, seconds(10));
    assert_eq!(clips[1].source_out, seconds(5));
    // The clip that followed moved later by its length, and it still draws
    // from the same source.
    assert_eq!(clips[2].timeline_in, seconds(15));
    assert_eq!(clips[2].source_in, seconds(10));
}

#[test]
fn a_ripple_insert_inside_a_clip_splits_it() {
    let mut timeline = sample_timeline();
    timeline
        .ripple_insert(
            0,
            seconds(15),
            Clip::new("Bridge", "REEL03", seconds(0), seconds(5), seconds(0)),
        )
        .expect("the clip fits");
    let clips = &timeline.tracks[0].clips;
    assert_eq!(clips.len(), 4);
    // The clip that held the place was split there, and the new clip stands
    // between the two halves.
    assert_eq!(clips[0].timeline_in, seconds(0));
    assert_eq!(clips[0].source_out, seconds(10));
    assert_eq!(clips[1].timeline_in, seconds(10));
    assert_eq!(clips[1].source_out, seconds(15));
    assert_eq!(clips[2].timeline_in, seconds(15));
    assert_eq!(clips[2].source_out, seconds(5));
    // The second half of the split clip moved later by the length of the new
    // clip.
    assert_eq!(clips[3].timeline_in, seconds(20));
    assert_eq!(clips[3].source_in, seconds(15));
    assert_eq!(clips[3].source_out, seconds(20));
}

#[test]
fn a_ripple_trim_moves_the_material_after_it() {
    let mut timeline = sample_timeline();
    timeline
        .ripple_trim(0, 0, seconds(2))
        .expect("the trim holds");
    let clips = &timeline.tracks[0].clips;
    // The clip grew, and the clip after it moved later by as much, so the
    // material after the edit holds its place in the cut.
    assert_eq!(clips[0].source_out, seconds(12));
    assert_eq!(clips[1].timeline_in, seconds(12));
    assert_eq!(clips[1].source_in, seconds(10));
    // A trim that would empty the clip is refused.
    assert!(timeline.ripple_trim(0, 0, seconds(-20)).is_err());
}

#[test]
fn a_roll_edit_moves_the_edit_point_only() {
    let mut timeline = sample_timeline();
    timeline
        .roll_edit(0, 0, seconds(2))
        .expect("the roll holds");
    let clips = &timeline.tracks[0].clips;
    // The clip before the point grew, the clip after it gave the room back,
    // and the point itself moved.
    assert_eq!(clips[0].source_out, seconds(12));
    assert_eq!(clips[0].timeline_out(), seconds(12));
    assert_eq!(clips[1].source_in, seconds(12));
    assert_eq!(clips[1].timeline_in, seconds(12));
    assert_eq!(clips[1].source_out, seconds(20));
    // The length of the cut did not change.
    assert_eq!(clips[1].timeline_out() - clips[0].timeline_in, seconds(20));
}

#[test]
fn a_slip_edit_moves_the_material_inside_the_source() {
    let mut timeline = sample_timeline();
    timeline
        .slip_edit(0, 1, seconds(2))
        .expect("the slip holds");
    let clip = &timeline.tracks[0].clips[1];
    // The clip holds its place and its length, and the source it draws from
    // moved under it.
    assert_eq!(clip.timeline_in, seconds(10));
    assert_eq!(clip.timeline_out(), seconds(20));
    assert_eq!(clip.source_in, seconds(12));
    assert_eq!(clip.source_out, seconds(22));
    // A slip that would reach before the start of the source is refused.
    assert!(timeline.slip_edit(0, 1, seconds(-30)).is_err());
}

#[test]
fn a_slide_edit_moves_the_clip_and_the_clip_before_it() {
    let mut timeline = sample_timeline();
    timeline
        .slide_edit(0, 1, seconds(2))
        .expect("the slide holds");
    let clips = &timeline.tracks[0].clips;
    // The clip moved later along the timeline and kept its length and the
    // material it shows.
    assert_eq!(clips[1].timeline_in, seconds(12));
    assert_eq!(clips[1].timeline_out(), seconds(22));
    assert_eq!(clips[1].source_in, seconds(10));
    assert_eq!(clips[1].source_out, seconds(20));
    // The clip before it took up the slack, so the two stay joined.
    assert_eq!(clips[0].source_out, seconds(12));
    assert_eq!(clips[0].timeline_out(), clips[1].timeline_in);
    // A slide that would run the clip into its neighbour is refused.
    assert!(timeline.slide_edit(0, 1, seconds(-20)).is_err());
}

#[test]
fn a_split_cut_makes_a_j_cut_and_an_l_cut() {
    let mut timeline = sample_timeline();
    // The sound changes two seconds before the picture does: the sound leads.
    let split = timeline
        .split_clip(1, 0, seconds(8))
        .expect("the split is inside the clip");
    assert_eq!(split, 1);
    let offset = timeline
        .cut_offset(0, 1, 0)
        .expect("the two tracks share the edit point");
    assert_eq!(offset, seconds(2));
    assert!(offset.is_positive());

    let mut other = sample_timeline();
    // The sound changes two seconds after the picture does: the sound follows.
    other
        .split_clip(1, 0, seconds(12))
        .expect("the split is inside the clip");
    let offset = other
        .cut_offset(0, 1, 0)
        .expect("the two tracks share the edit point");
    assert_eq!(offset, seconds(-2));
    assert!(offset.is_negative());
}

#[test]
fn a_split_clip_keeps_the_source_and_the_label() {
    let mut timeline = sample_timeline();
    timeline
        .split_clip(0, 0, seconds(4))
        .expect("the split is inside the clip");
    let clips = &timeline.tracks[0].clips;
    assert_eq!(clips.len(), 3);
    assert_eq!(clips[0].source_in, seconds(0));
    assert_eq!(clips[0].source_out, seconds(4));
    assert_eq!(clips[1].source_in, seconds(4));
    assert_eq!(clips[1].source_out, seconds(10));
    assert_eq!(clips[1].timeline_in, seconds(4));
    assert_eq!(clips[1].name, "Scene One");
    // A split outside the clip is refused.
    assert!(timeline.split_clip(0, 0, seconds(90)).is_err());
}

#[test]
fn a_curve_runs_straight_between_its_keys() {
    let mut curve = Curve::new("Opacity");
    curve.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::linear()));
    curve.add_key(Keyframe::new(seconds(10), 100.0, Interpolation::linear()));
    assert_eq!(curve.value_at(seconds(5)), Some(50.0));
    assert_eq!(curve.value_at(seconds(2)), Some(20.0));
    // Outside the curve the value of the nearest key holds.
    assert_eq!(curve.value_at(seconds(-4)), Some(0.0));
    assert_eq!(curve.value_at(seconds(40)), Some(100.0));
    // A curve with no keys holds nothing.
    assert_eq!(Curve::new("Empty").value_at(seconds(1)), None);
}

#[test]
fn a_curve_follows_its_handles() {
    let mut curve = Curve::new("Opacity");
    curve.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in_out()));
    curve.add_key(Keyframe::new(seconds(10), 100.0, Interpolation::linear()));
    // The ease starts slowly and ends slowly, so a quarter of the way along
    // the segment the value has not reached a quarter of the change, and
    // three quarters of the way it has passed it.
    let early = curve
        .value_at(Rational::new(5, 2))
        .expect("the curve holds a value");
    let late = curve
        .value_at(Rational::new(15, 2))
        .expect("the curve holds a value");
    assert!(early < 25.0, "the ease starts slowly, but it held {early}");
    assert!(late > 75.0, "the ease ends slowly, but it held {late}");
    // The ends of the segment are exact.
    assert_eq!(curve.value_at(seconds(0)), Some(0.0));
    assert_eq!(curve.value_at(seconds(10)), Some(100.0));
}

#[test]
fn an_edit_list_is_written_and_read_back() {
    let mut timeline = sample_timeline();
    let mut marker = Marker::new("Opening", seconds(2), MarkerColor::Yellow);
    marker.range = Some((seconds(2), seconds(8)));
    timeline.add_marker(marker);
    let text = timeline.to_edl_text().expect("the list is written");
    assert!(text.starts_with("TITLE: Test Cut\n"));
    assert!(text.contains("FCM: NON-DROP FRAME\n"));
    assert!(text.contains("* FROM CLIP NAME: Scene One"));
    // The list names the source and the clock of every event: the source
    // reads from the hour, the record reads from the start of the cut.
    assert!(text.contains("REEL01"));
    assert!(text.contains("01:00:00:00 01:00:10:00 00:00:00:00 00:00:10:00"));
    // The list carries the note on the cut and the span it covers.
    assert!(text.contains("* MARKER: Opening @ 00:00:02:00 yellow 2/1..8/1"));

    let read = Timeline::from_edl_text(&text, Rational::new(25, 1)).expect("the list is read");
    assert_eq!(read.title, timeline.title);
    assert_eq!(read.tracks.len(), timeline.tracks.len());
    assert_eq!(read.tracks[0].kind, TrackKind::Video);
    assert_eq!(
        read.tracks[1].kind,
        TrackKind::Audio(AudioChannel::Mono { group: 1, index: 1 })
    );
    for (held, back) in timeline.tracks[0]
        .clips
        .iter()
        .zip(read.tracks[0].clips.iter())
    {
        assert_eq!(held.name, back.name);
        assert_eq!(held.reel, back.reel);
        assert_eq!(held.source_in, back.source_in);
        assert_eq!(held.source_out, back.source_out);
        assert_eq!(held.timeline_in, back.timeline_in);
    }
    assert_eq!(read.markers, timeline.markers);
    // The list reads back as the same text.
    assert_eq!(read.to_edl_text().expect("the list is written"), text);
}

#[test]
fn a_gap_in_the_cut_travels_as_black() {
    let mut timeline = Timeline::new("Gapped", Rational::new(25, 1));
    let base = Timebase::new(Rational::new(25, 1));
    let picture = timeline.add_track(TrackKind::Video, "Picture", base);
    timeline
        .add_clip(
            picture,
            Clip::new("First", "REEL01", seconds(0), seconds(10), seconds(0)),
        )
        .expect("the clip fits");
    timeline
        .add_clip(
            picture,
            Clip::new("Second", "REEL02", seconds(0), seconds(5), seconds(15)),
        )
        .expect("the clip fits");
    let text = timeline.to_edl_text().expect("the list is written");
    // The gap between the two clips holds nothing, and the list says so.
    assert!(text.contains("BL "));
    assert!(text.contains("BB"));
    let read = Timeline::from_edl_text(&text, Rational::new(25, 1)).expect("the list is read");
    // The gap holds its place on the timeline.
    assert_eq!(read.tracks.len(), 1);
    assert_eq!(read.tracks[0].clips.len(), 2);
    assert_eq!(read.tracks[0].clips[0].timeline_in, seconds(0));
    assert_eq!(read.tracks[0].clips[1].timeline_in, seconds(15));
}

#[test]
fn an_edit_list_reads_the_clock_it_declares() {
    let text = "TITLE: Drop\nFCM: DROP FRAME\n\n001  REEL01   V     C        01:00:00;00 01:00:10;00 01:00:00;00 01:00:10;00\n";
    let list = Edl::parse(text, Rational::new(30000, 1001)).expect("the list is read");
    assert!(list.drop_frame);
    assert_eq!(list.events.len(), 1);
    assert_eq!(list.events[0].source_in.to_text(true), "01:00:00;00");
    assert_eq!(list.events[0].record_out.to_text(true), "01:00:10;00");
    // A list that declares no clock cannot be read.
    assert!(Edl::parse(
        "TITLE: None\n\n001  REEL01   V     C  00:00:00:00 00:00:10:00 00:00:00:00 00:00:10:00\n",
        Rational::new(25, 1)
    )
    .is_err());
}

#[test]
fn an_interchange_document_is_written_and_read_back() {
    let mut timeline = sample_timeline();
    let mut marker = Marker::new("Opening", seconds(2), MarkerColor::Yellow);
    marker.range = Some((seconds(2), seconds(8)));
    timeline.add_marker(marker);
    let mut curve = Curve::new("Opacity");
    curve.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in_out()));
    curve.add_key(Keyframe::new(seconds(10), 100.0, Interpolation::linear()));
    timeline.add_curve(curve);

    let document = timeline.to_xml().expect("the document is written");
    assert!(document.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"));
    assert!(document.contains("format=\"timeline.interchange\""));
    assert!(document.contains("frame-rate=\"25/1\""));
    assert!(document.contains("source-in=\"0/1\""));

    let read = Timeline::from_xml(&document).expect("the document is read");
    assert_eq!(read.title, timeline.title);
    assert_eq!(read.frame_rate, timeline.frame_rate);
    assert_eq!(read.tracks.len(), timeline.tracks.len());
    assert_eq!(read.tracks[0].name, timeline.tracks[0].name);
    assert_eq!(read.tracks[0].timebase, timeline.tracks[0].timebase);
    assert_eq!(read.tracks[0].clips, timeline.tracks[0].clips);
    assert_eq!(read.tracks[1].clips, timeline.tracks[1].clips);
    assert_eq!(read.markers, timeline.markers);
    assert_eq!(read.curves, timeline.curves);
    // The document reads back as the same text.
    assert_eq!(read.to_xml().expect("the document is written"), document);
}

#[test]
fn a_document_that_carries_another_format_is_refused() {
    let document = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<timeline format=\"timeline.other\" title=\"X\" frame-rate=\"25/1\"/>\n";
    let refused = Timeline::from_xml(document);
    assert!(
        refused.is_err(),
        "a document of another format must be refused"
    );
    // And the refusal says which format it carries.
    let message = refused.expect_err("the document is refused").to_string();
    assert!(
        message.contains("timeline.other"),
        "the refusal reads {message}"
    );
}

#[test]
fn a_document_that_is_not_a_document_is_refused() {
    assert!(Timeline::from_xml("").is_err());
    assert!(Timeline::from_xml("<timeline format=\"timeline.interchange\"").is_err());
    assert!(Timeline::from_xml("<other format=\"timeline.interchange\"/>").is_err());
    assert!(Timeline::from_xml(
        "<timeline format=\"timeline.interchange\" title=\"X\" frame-rate=\"25/1\"><track kind=\"video\" name=\"V1\" timebase=\"25/1\"><clip name=\"\" reel=\"R\" source-in=\"0/1\" source-out=\"0/1\" timeline-in=\"0/1\"/></track></timeline>"
    )
    .is_err());
}

#[test]
fn the_documents_carry_no_record_of_who_made_them() {
    let timeline = sample_timeline();
    let text = timeline.to_edl_text().expect("the list is written");
    let document = timeline.to_xml().expect("the document is written");
    for name in ["USER", "LOGNAME", "HOME", "HOSTNAME", "PWD"] {
        let Ok(value) = std::env::var(name) else {
            continue;
        };
        if value.len() < 4 {
            continue;
        }
        assert!(
            !text.contains(&value),
            "the list holds the {name} of the machine"
        );
        assert!(
            !document.contains(&value),
            "the document holds the {name} of the machine"
        );
    }
    // The title of the cut is a label and never a path.
    let mut titled = Timeline::new("/home/someone/Movies/holiday.mov", Rational::new(25, 1));
    titled.add_track(
        TrackKind::Video,
        "Picture",
        Timebase::new(Rational::new(25, 1)),
    );
    assert_eq!(titled.title, "holiday.mov");
    let document = titled.to_xml().expect("the document is written");
    assert!(!document.contains("/home/someone"));
}

#[test]
fn the_engine_reads_no_clock_and_no_machine() {
    let source = std::fs::read_to_string("src/timeline_edl.rs").expect("the engine is there");
    for needle in [
        "std::env",
        "SystemTime",
        "Instant",
        "std::fs",
        "std::process",
        "unsafe",
    ] {
        assert!(
            !source.contains(needle),
            "the engine names {needle}, and it must name nothing outside itself"
        );
    }
}

#[test]
fn the_engine_sets_no_ceiling_on_the_cut() {
    let source = std::fs::read_to_string("src/timeline_edl.rs").expect("the engine is there");
    for needle in [
        "const MAX",
        "const LIMIT",
        "const CAP",
        "MAX_TRACKS",
        "MAX_CLIPS",
    ] {
        assert!(
            !source.contains(needle),
            "the engine sets the ceiling {needle}"
        );
    }
    // A cut as wide as it is given is held whole.
    let mut timeline = Timeline::new("Wide", Rational::new(25, 1));
    let base = Timebase::new(Rational::new(25, 1));
    for track_number in 0..64 {
        let slot = timeline.add_track(TrackKind::Video, &format!("Picture {track_number}"), base);
        for clip_number in 0..128 {
            let start = seconds(clip_number * 10);
            timeline
                .add_clip(
                    slot,
                    Clip::new("Clip", "REEL01", start, start + seconds(10), start),
                )
                .expect("the clip fits");
        }
    }
    assert_eq!(timeline.tracks.len(), 64);
    assert_eq!(timeline.tracks[0].clips.len(), 128);
    assert_eq!(timeline.tracks[63].clips.len(), 128);
    // And the whole of it travels.
    let document = timeline.to_xml().expect("the document is written");
    let read = Timeline::from_xml(&document).expect("the document is read");
    assert_eq!(read.tracks.len(), 64);
    assert_eq!(read.tracks[63].clips.len(), 128);
}

#[test]
fn the_engine_places_a_cut_on_the_frame_grid() {
    let base = Timebase::new(Rational::new(25, 1));
    let start = frames(&base, 250);
    assert_eq!(start, seconds(10));
    assert!(base.is_on_grid(start));
    assert!(!base.is_on_grid(Rational::new(1001, 30000)));
}

#[test]
fn the_engine_hands_back_what_it_was_given() {
    let mut timeline = sample_timeline();
    let base = Timebase::new(Rational::new(25, 1));
    // The track hands back its frame, the timeline hands back its tracks, its
    // clips and its curves.
    assert_eq!(
        timeline
            .track(0)
            .expect("the track is there")
            .frame_duration(),
        base.frame_duration()
    );
    assert_eq!(timeline.track(99), None);
    assert_eq!(
        timeline.clip(0, 0).expect("the clip is there").name,
        "Scene One"
    );
    assert_eq!(timeline.clip(0, 9), None);
    let mut curve = Curve::new("Opacity");
    curve.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in()));
    curve.add_key(Keyframe::new(seconds(4), 100.0, Interpolation::linear()));
    timeline.add_curve(curve);
    let held = timeline.curve("Opacity").expect("the curve is there");
    assert_eq!(held.keys.len(), 2);
    assert_eq!(timeline.curve("Absent"), None);
    let mut slow = Curve::new("Slow Start");
    slow.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in()));
    slow.add_key(Keyframe::new(seconds(4), 100.0, Interpolation::linear()));
    // The ease that starts slowly is slower than a quarter of the way along
    // and quicker by the time it is three quarters of the way.
    assert!(slow.value_at(seconds(1)).expect("the curve holds a value") < 25.0);
    assert!(slow.value_at(seconds(3)).expect("the curve holds a value") > 50.0);

    let mut quick = Curve::new("Quick Start");
    quick.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_out()));
    quick.add_key(Keyframe::new(seconds(4), 100.0, Interpolation::linear()));
    // The ease that ends slowly runs ahead of the straight line and waits at
    // the end.
    assert!(quick.value_at(seconds(1)).expect("the curve holds a value") > 25.0);
    assert!(quick.value_at(seconds(3)).expect("the curve holds a value") > 75.0);
}

#[test]
fn discrete_audio_channels_round_trip_beyond_eight_without_collisions() {
    use std::collections::BTreeSet;

    let base = Timebase::new(Rational::new(30, 1));
    for count in [12usize, 80usize] {
        let mut timeline = Timeline::new(&format!("Discrete{count}"), Rational::new(30, 1));
        let v = timeline.add_track(TrackKind::Video, "V1", base);
        timeline
            .add_clip(
                v,
                Clip::new("Program", "AX", seconds(0), seconds(2), seconds(0)),
            )
            .expect("video clip fits");

        let mut expected = Vec::with_capacity(count);
        let mut designations = BTreeSet::new();
        for i in 0..count {
            let ch = AudioChannel::Mono {
                group: ((i / 4) + 1) as u32,
                index: ((i % 4) + 1) as u8,
            };
            let desig = ch.designation();
            assert_eq!(AudioChannel::from_designation(&desig), Some(ch));
            assert!(designations.insert(desig), "collision at audio track {i}");
            expected.push(ch);
            let slot = timeline.add_track(TrackKind::Audio(ch), &format!("A{}", i + 1), base);
            timeline
                .add_clip(
                    slot,
                    Clip::new("Program", "AX", seconds(0), seconds(2), seconds(0)),
                )
                .expect("audio clip fits");
        }

        let xml = timeline.to_xml().expect("xml writes");
        let back_xml = Timeline::from_xml(&xml).expect("xml reads back");
        let xml_channels: Vec<AudioChannel> = back_xml
            .tracks
            .iter()
            .filter_map(|t| match t.kind {
                TrackKind::Audio(ch) => Some(ch),
                _ => None,
            })
            .collect();
        assert_eq!(xml_channels, expected);

        let edl = timeline.to_edl_text().expect("edl writes");
        let back_edl = Timeline::from_edl_text(&edl, Rational::new(30, 1)).expect("edl reads back");
        let edl_channels: Vec<AudioChannel> = back_edl
            .tracks
            .iter()
            .filter_map(|t| match t.kind {
                TrackKind::Audio(ch) => Some(ch),
                _ => None,
            })
            .collect();
        assert_eq!(edl_channels, expected);
    }
}
