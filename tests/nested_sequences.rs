//! The proof that a sequence can be placed inside another sequence as one
//! clip: the timing it keeps, the sound it carries, the notes and the
//! curves it holds, the change of its source it follows, and the circle it
//! refuses to close.

use disc_library::nested_sequences::{FlattenOptions, SequenceLibrary};
use disc_library::timeline_edl::{
    Clip, Curve, Edl, Interpolation, Keyframe, Marker, MarkerColor, Rational, Timebase, Timeline,
    TrackKind,
};

fn rate() -> Rational {
    Rational::new(25, 1)
}

fn seconds(value: i64) -> Rational {
    Rational::from_int(value)
}

/// Reads a cut from an edit list.
fn cut(text: &str) -> Timeline {
    let list = Edl::parse(text, rate()).expect("the list reads");
    list.to_timeline().expect("the list holds a cut")
}

/// A cut with one picture track and one sound track.
fn stage() -> Timeline {
    let mut timeline = Timeline::new("Root", rate());
    let base = Timebase::new(rate());
    let picture = timeline.add_track(TrackKind::Video, "Picture", base);
    let sound = timeline.add_track(
        TrackKind::Audio(disc_library::timeline_edl::AudioChannel::Stereo { group: 1, index: 1 }),
        "Sound",
        base,
    );
    timeline
        .add_clip(
            picture,
            Clip::new("Opening", "REEL01", seconds(0), seconds(4), seconds(0)),
        )
        .expect("the clip fits");
    timeline
        .add_clip(
            sound,
            Clip::new(
                "Opening sound",
                "REEL01",
                seconds(0),
                seconds(4),
                seconds(0),
            ),
        )
        .expect("the clip fits");
    timeline
}

const SOURCE_CUT: &str = "TITLE: Source\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n\
002  REEL03   AA    C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";

#[test]
fn a_sequence_can_be_placed_inside_another_as_one_clip() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    let mut root = stage();
    root.add_track(TrackKind::Video, "Second", Timebase::new(rate()));
    library.sequences.insert("Root".to_owned(), root);

    let instance = library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");
    assert_eq!(instance.parent, "Root");
    assert_eq!(instance.sequence, "Source");
    assert_eq!(instance.timeline_in, seconds(4));
    assert_eq!(instance.duration, seconds(2));

    let held = library.sequence("Root").expect("the root is there");
    let picture = held.track(0).expect("the picture track is there");
    assert_eq!(picture.clips.len(), 2);
    let placed = &picture.clips[1];
    assert!(placed.is_nested());
    assert_eq!(placed.sequence.as_deref(), Some("Source"));
    assert_eq!(placed.timeline_in, seconds(4));
    assert_eq!(placed.duration(), seconds(2));
}

#[test]
fn the_nested_content_keeps_its_timing() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    let picture = flat.timeline.track(0).expect("the picture track is there");
    assert_eq!(picture.clips.len(), 2);
    let nested = &picture.clips[1];
    assert!(!nested.is_nested());
    assert_eq!(nested.reel, "REEL02");
    assert_eq!(nested.timeline_in, seconds(4));
    assert_eq!(nested.duration(), seconds(2));
    assert_eq!(flat.instances.len(), 1);
    assert_eq!(flat.instances[0].sequence, "Source");
}

#[test]
fn the_sound_of_the_nested_sequence_is_carried() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    let sound = flat.timeline.track(1).expect("the sound track is there");
    assert_eq!(sound.clips.len(), 2);
    let nested = &sound.clips[1];
    assert_eq!(nested.reel, "REEL03");
    assert_eq!(nested.timeline_in, seconds(4));
    assert_eq!(nested.duration(), seconds(2));
    assert_eq!(flat.sound.len(), 1);
    assert_eq!(flat.sound[0].reel, "REEL03");
    assert_eq!(flat.sound[0].timeline_in, seconds(4));
}

#[test]
fn the_notes_and_the_curves_of_the_nested_sequence_are_carried() {
    let mut library = SequenceLibrary::new();
    let mut source = cut(SOURCE_CUT);
    source.add_marker(Marker::new("Opening note", seconds(1), MarkerColor::Yellow));
    let mut curve = Curve::new("Grade");
    curve.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::Linear));
    curve.add_key(Keyframe::new(seconds(2), 1.0, Interpolation::Linear));
    source.add_curve(curve);
    library
        .insert("Source", source)
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    assert_eq!(flat.markers.len(), 1);
    assert_eq!(flat.markers[0].sequence, "Source");
    assert_eq!(flat.markers[0].marker.position, seconds(5));
    assert_eq!(flat.curves.len(), 1);
    assert_eq!(flat.curves[0].curve.name, "Grade");
    assert_eq!(flat.curves[0].curve.keys.len(), 2);
    assert_eq!(flat.curves[0].curve.keys[1].time, seconds(6));
    assert_eq!(flat.timeline.markers.len(), 1);
    assert_eq!(flat.timeline.curves.len(), 1);
}

#[test]
fn the_notes_and_the_curves_can_be_left_behind() {
    let mut library = SequenceLibrary::new();
    let mut source = cut(SOURCE_CUT);
    source.add_marker(Marker::new("Opening note", seconds(1), MarkerColor::Yellow));
    source.add_curve(Curve::new("Grade"));
    library
        .insert("Source", source)
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let options = FlattenOptions {
        carry_markers: false,
        carry_effects: false,
        ..FlattenOptions::default()
    };
    let flat = library.flatten("Root", &options).expect("the cut resolves");
    assert!(flat.markers.is_empty());
    assert!(flat.curves.is_empty());
}

#[test]
fn every_instance_follows_the_change_of_its_source() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");
    library
        .place("Root", 0, "Source", seconds(8), seconds(0), None)
        .expect("the sequence is placed again");

    let changed = "TITLE: Source\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:04:00 00:00:00:00 00:00:04:00\n";
    let touched = library
        .update("Source", cut(changed))
        .expect("the source is replaced");
    assert_eq!(touched.len(), 2);
    assert_eq!(touched[0].parent, "Root");
    assert_eq!(touched[1].parent, "Root");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    let picture = flat.timeline.track(0).expect("the picture track is there");
    let nested: Vec<_> = picture
        .clips
        .iter()
        .filter(|piece| piece.reel == "REEL02")
        .collect();
    assert_eq!(nested.len(), 2);
    assert_eq!(nested[0].duration(), seconds(4));
    assert_eq!(nested[1].duration(), seconds(4));
    assert_eq!(nested[1].timeline_in, seconds(8));
}

#[test]
fn an_instance_follows_the_length_of_its_source() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place(
            "Root",
            0,
            "Source",
            seconds(4),
            seconds(0),
            Some(seconds(1)),
        )
        .expect("the sequence is placed");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    let picture = flat.timeline.track(0).expect("the picture track is there");
    let nested = &picture.clips[1];
    assert_eq!(nested.timeline_in, seconds(4));
    assert_eq!(nested.duration(), seconds(2));

    let held = FlattenOptions {
        follow_source_length: false,
        ..FlattenOptions::default()
    };
    let fixed = library.flatten("Root", &held).expect("the cut resolves");
    let picture = fixed.timeline.track(0).expect("the picture track is there");
    let nested = &picture.clips[1];
    assert_eq!(nested.duration(), seconds(1));
}

#[test]
fn a_sequence_cannot_hold_itself() {
    let mut library = SequenceLibrary::new();
    let mut source = cut(SOURCE_CUT);
    source
        .add_clip(
            0,
            Clip::nested("Self", "Source", seconds(0), seconds(1), seconds(4)),
        )
        .expect("the clip fits");
    let error = library
        .insert("Source", source)
        .expect_err("the circle is refused");
    assert!(error.to_string().contains("circle"));
}

#[test]
fn a_sequence_cannot_hold_a_sequence_that_holds_it() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    let mut other = cut(SOURCE_CUT);
    other
        .add_clip(
            0,
            Clip::nested("Held", "Source", seconds(0), seconds(1), seconds(4)),
        )
        .expect("the clip fits");
    library.insert("Other", other).expect("the other is taken");
    library.sequences.insert("Root".to_owned(), stage());

    // A sequence that holds a sequence which holds it is refused.
    let mut closing = cut(SOURCE_CUT);
    closing
        .add_clip(
            0,
            Clip::nested("Held", "Other", seconds(0), seconds(1), seconds(4)),
        )
        .expect("the clip fits");
    let error = library
        .update("Source", closing)
        .expect_err("the circle is refused");
    assert!(error.to_string().contains("circle"));

    // Placing a sequence that holds its own holder is refused as well.
    let error = library
        .place("Source", 0, "Other", seconds(4), seconds(0), None)
        .expect_err("the circle is refused");
    assert!(error.to_string().contains("circle"));
}

#[test]
fn a_sequence_cannot_be_placed_on_a_sound_track() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    let error = library
        .place("Root", 1, "Source", seconds(4), seconds(0), None)
        .expect_err("the sound track is refused");
    assert!(error.to_string().contains("picture track"));
}

#[test]
fn the_list_carries_the_sequence_a_clip_holds() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    let mut root = stage();
    root.add_clip(
        0,
        Clip::nested("Held", "Source", seconds(0), seconds(2), seconds(4)),
    )
    .expect("the clip fits");
    library.sequences.insert("Root".to_owned(), root);

    let text = library
        .sequence("Root")
        .expect("the root is there")
        .to_edl_text()
        .expect("the cut writes");
    assert!(
        text.contains("SEQUENCE: Source"),
        "the list names the sequence: {text}"
    );
    let read = cut(&text);
    let picture = read.track(0).expect("the picture track is there");
    let held = picture
        .clips
        .iter()
        .find(|piece| piece.is_nested())
        .expect("the clip holds the sequence");
    assert_eq!(held.sequence.as_deref(), Some("Source"));
    assert_eq!(held.timeline_in, seconds(4));
}

#[test]
fn the_document_carries_the_sequence_a_clip_holds() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    let mut root = stage();
    root.add_clip(
        0,
        Clip::nested("Held", "Source", seconds(0), seconds(2), seconds(4)),
    )
    .expect("the clip fits");
    library.sequences.insert("Root".to_owned(), root);

    let document = library
        .sequence("Root")
        .expect("the root is there")
        .to_xml()
        .expect("the cut writes");
    assert!(
        document.contains("sequence=\"Source\""),
        "the document names the sequence: {document}"
    );
    let read = Timeline::from_xml(&document).expect("the document reads");
    let picture = read.track(0).expect("the picture track is there");
    let held = picture
        .clips
        .iter()
        .find(|piece| piece.is_nested())
        .expect("the clip holds the sequence");
    assert_eq!(held.sequence.as_deref(), Some("Source"));
}

#[test]
fn a_sequence_of_sequences_is_resolved() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    let mut inner = cut(SOURCE_CUT);
    inner
        .add_clip(
            0,
            Clip::nested("Held", "Source", seconds(0), seconds(2), seconds(2)),
        )
        .expect("the clip fits");
    library.insert("Inner", inner).expect("the inner is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Inner", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("the cut resolves");
    assert_eq!(flat.instances.len(), 2);
    let picture = flat.timeline.track(0).expect("the picture track is there");
    let nested: Vec<_> = picture
        .clips
        .iter()
        .filter(|piece| piece.reel == "REEL02")
        .collect();
    assert_eq!(nested.len(), 2);
    assert_eq!(nested[0].timeline_in, seconds(4));
    assert_eq!(nested[0].duration(), seconds(2));
    assert_eq!(nested[1].timeline_in, seconds(6));
    assert_eq!(nested[1].duration(), seconds(2));
}

#[test]
fn the_sound_of_the_nested_sequence_can_be_left_behind() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("the sequence is placed");

    let options = FlattenOptions {
        mix_audio: false,
        ..FlattenOptions::default()
    };
    let flat = library.flatten("Root", &options).expect("the cut resolves");
    assert!(flat.sound.is_empty(), "the sound stays behind");
    assert_eq!(
        flat.timeline
            .track(1)
            .expect("the sound track is there")
            .clips
            .len(),
        1
    );
}

#[test]
fn the_length_of_a_sequence_is_the_end_of_its_last_clip() {
    let library = {
        let mut library = SequenceLibrary::new();
        library
            .insert("Source", cut(SOURCE_CUT))
            .expect("the source is taken");
        library
    };
    assert_eq!(library.length("Source"), Some(seconds(2)));
    assert_eq!(library.length("Nothing"), None);
}

#[test]
fn reversed_or_empty_explicit_window_is_refused() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Source", cut(SOURCE_CUT))
        .expect("the source is taken");
    library.sequences.insert("Root".to_owned(), stage());

    // Equal in/out must fail rather than falling back to the full source length.
    let eq_err = library
        .place(
            "Root",
            0,
            "Source",
            seconds(4),
            seconds(1),
            Some(seconds(1)),
        )
        .expect_err("zero-length window must be refused");
    assert!(eq_err.to_string().contains("window"), "{eq_err}");

    // Reversed in/out must fail rather than falling back to the full source length.
    let rev_err = library
        .place(
            "Root",
            0,
            "Source",
            seconds(4),
            seconds(2),
            Some(seconds(1)),
        )
        .expect_err("reversed window must be refused");
    assert!(rev_err.to_string().contains("window"), "{rev_err}");

    // Negative source_in must fail.
    let neg_err = library
        .place(
            "Root",
            0,
            "Source",
            seconds(4),
            seconds(-1),
            Some(seconds(1)),
        )
        .expect_err("negative window start must be refused");
    assert!(neg_err.to_string().contains("window"), "{neg_err}");
}

#[test]
fn multi_level_window_clips_grandchild_sequences_and_markers() {
    let mut library = SequenceLibrary::new();
    let leaf_cut = "TITLE: Leaf\nFCM: NON-DROP FRAME\n\n\
001  REEL04   V     C      01:00:00:00 01:00:03:00 00:00:00:00 00:00:03:00\n";
    let mut leaf = cut(leaf_cut);
    let mut ranged = Marker::new("Span", seconds(0), MarkerColor::Green);
    ranged.range = Some((seconds(0), seconds(3)));
    leaf.add_marker(ranged);
    library.insert("Leaf", leaf).expect("leaf inserts");

    let extra_cut = "TITLE: Extra\nFCM: NON-DROP FRAME\n\n\
001  REEL05   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";
    library
        .insert("Extra", cut(extra_cut))
        .expect("extra inserts");

    // Mid holds a 1s clip, then Leaf at 1..4s, then Extra at 4..6s.
    let mid_cut = "TITLE: Mid\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n";
    let mut mid = cut(mid_cut);
    mid.add_clip(
        0,
        Clip::nested("LeafInst", "Leaf", seconds(0), seconds(3), seconds(1)),
    )
    .expect("leaf fits");
    mid.add_clip(
        0,
        Clip::nested("ExtraInst", "Extra", seconds(0), seconds(2), seconds(4)),
    )
    .expect("extra fits");
    library.insert("Mid", mid).expect("mid inserts");

    // Root shows only 0..2s of Mid (with follow_source_length = false).
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Mid", seconds(4), seconds(0), Some(seconds(2)))
        .expect("mid placed");

    let options = FlattenOptions {
        follow_source_length: false,
        ..FlattenOptions::default()
    };
    let flat = library.flatten("Root", &options).expect("flattens");
    let picture = flat.timeline.track(0).expect("picture track");
    let reels: Vec<&str> = picture.clips.iter().map(|c| c.reel.as_str()).collect();
    assert_eq!(reels, vec!["REEL01", "REEL02", "REEL04"]);
    // Leaf was clipped from 3s down to 1s (5s..6s in Root).
    assert_eq!(picture.clips[2].timeline_in, seconds(5));
    assert_eq!(picture.clips[2].duration(), seconds(1));
    // Extra (at 4..6s in Mid) was completely outside 0..2s and omitted.
    assert!(!reels.contains(&"REEL05"));
    // Leaf's marker range was clamped to the 1s visible window (5s..6s in Root).
    assert_eq!(flat.markers.len(), 1);
    assert_eq!(flat.markers[0].marker.position, seconds(5));
    assert_eq!(flat.markers[0].marker.range, Some((seconds(5), seconds(6))));
}

#[test]
fn multi_level_source_update_propagates_length_through_intermediate_sequence() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Leaf", cut(SOURCE_CUT))
        .expect("leaf inserts");

    let mut mid = Timeline::new("Mid", rate());
    mid.add_track(TrackKind::Video, "Picture", Timebase::new(rate()));
    mid.add_clip(
        0,
        Clip::nested("LeafInst", "Leaf", seconds(0), seconds(2), seconds(0)),
    )
    .expect("leaf fits");
    library.insert("Mid", mid).expect("mid inserts");

    library.sequences.insert("Root".to_owned(), stage());
    library
        .place("Root", 0, "Mid", seconds(4), seconds(0), None)
        .expect("mid placed");

    // Grow Leaf from 2s to 4s.
    let longer = "TITLE: Leaf\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:04:00 00:00:00:00 00:00:04:00\n";
    library.update("Leaf", cut(longer)).expect("leaf updates");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("flattens");
    let picture = flat.timeline.track(0).expect("picture track");
    assert_eq!(picture.clips.len(), 2);
    assert_eq!(picture.clips[1].reel, "REEL02");
    assert_eq!(picture.clips[1].timeline_in, seconds(4));
    assert_eq!(picture.clips[1].duration(), seconds(4));
}

#[test]
fn nested_instance_dissolve_transition_propagates_to_opening_clip() {
    let mut library = SequenceLibrary::new();
    let two_clips = "TITLE: Inner\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n\
002  REEL03   V     C      01:00:00:00 01:00:01:00 00:00:01:00 00:00:02:00\n";
    library
        .insert("Inner", cut(two_clips))
        .expect("inner inserts");
    library.sequences.insert("Root".to_owned(), stage());
    library
        .place_with_transition("Root", 0, "Inner", seconds(3), seconds(0), None, "D")
        .expect("dissolve placement succeeds");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("flattens");
    let picture = flat.timeline.track(0).expect("picture track");
    assert_eq!(picture.clips.len(), 3);
    assert_eq!(picture.clips[0].transition, "C");
    assert_eq!(picture.clips[1].reel, "REEL02");
    assert_eq!(picture.clips[1].timeline_in, seconds(3));
    assert_eq!(picture.clips[1].transition, "D");
    assert_eq!(picture.clips[2].reel, "REEL03");
    assert_eq!(picture.clips[2].timeline_in, seconds(4));
    assert_eq!(picture.clips[2].transition, "C");
}

#[test]
fn secondary_video_track_placement_preserves_target_track_when_first_track_is_empty() {
    let mut library = SequenceLibrary::new();
    library
        .insert("Inner", cut(SOURCE_CUT))
        .expect("inner inserts");

    let mut root = Timeline::new("Root", rate());
    let base = Timebase::new(rate());
    root.add_track(TrackKind::Video, "Picture 1", base);
    root.add_track(TrackKind::Video, "Picture 2", base);
    library.insert("Root", root).expect("root inserts");

    let instance = library
        .place("Root", 1, "Inner", seconds(0), seconds(0), None)
        .expect("placement on secondary video track succeeds");
    assert_eq!(instance.track, 1);

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("flattens");
    assert!(flat
        .timeline
        .track(0)
        .expect("first picture track")
        .clips
        .is_empty());
    let second = flat.timeline.track(1).expect("second picture track");
    assert_eq!(second.clips.len(), 1);
    assert_eq!(second.clips[0].reel, "REEL02");
    assert_eq!(second.clips[0].timeline_in, seconds(0));
    assert_eq!(second.clips[0].duration(), seconds(2));
}

#[test]
fn multi_video_track_nested_sequence_preserves_z_order_below_upper_parent_track() {
    let mut library = SequenceLibrary::new();
    let base = Timebase::new(rate());

    let mut inner = Timeline::new("Inner", rate());
    let inner_base = inner.add_track(TrackKind::Video, "Inner Base", base);
    let inner_overlay = inner.add_track(TrackKind::Video, "Inner Overlay", base);
    inner
        .add_clip(
            inner_base,
            Clip::new("Base", "REEL01", seconds(0), seconds(2), seconds(0)),
        )
        .expect("base fits");
    inner
        .add_clip(
            inner_overlay,
            Clip::new("Overlay", "REEL02", seconds(0), seconds(1), seconds(0)),
        )
        .expect("overlay fits");
    library.insert("Inner", inner).expect("inner inserts");

    let mut root = Timeline::new("Root", rate());
    let root_base = root.add_track(TrackKind::Video, "Root Base", base);
    let root_upper = root.add_track(TrackKind::Video, "Root Upper", base);
    root.add_clip(
        root_upper,
        Clip::new("Top", "REEL03", seconds(0), seconds(2), seconds(0)),
    )
    .expect("top fits");
    library.insert("Root", root).expect("root inserts");

    library
        .place("Root", root_base, "Inner", seconds(0), seconds(0), None)
        .expect("nested placement succeeds");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("flattens");
    let video_reels: Vec<Vec<&str>> = flat
        .timeline
        .tracks
        .iter()
        .filter(|track| track.kind == TrackKind::Video)
        .map(|track| track.clips.iter().map(|clip| clip.reel.as_str()).collect())
        .collect();
    assert_eq!(
        video_reels,
        vec![vec!["REEL01"], vec!["REEL02"], vec!["REEL03"]],
        "Inner overlay track must sit above inner base track and strictly below root upper track"
    );
}

#[test]
fn cropped_nested_windows_preserve_linear_bezier_and_constant_curves_with_boundary_keys() {
    let mut library = SequenceLibrary::new();
    let base = Timebase::new(rate());
    let mut source = Timeline::new("Source", rate());
    let pic = source.add_track(TrackKind::Video, "Picture", base);
    source
        .add_clip(
            pic,
            Clip::new("Clip", "REEL02", seconds(0), seconds(4), seconds(0)),
        )
        .expect("clip fits");

    let mut linear = Curve::new("LinearGain");
    linear.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::Linear));
    linear.add_key(Keyframe::new(seconds(4), 1.0, Interpolation::Linear));
    source.add_curve(linear.clone());

    let mut bezier = Curve::new("EaseGain");
    bezier.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in_out()));
    bezier.add_key(Keyframe::new(seconds(4), 1.0, Interpolation::Linear));
    source.add_curve(bezier.clone());

    let mut multi_bezier = Curve::new("MultiBezier");
    multi_bezier.add_key(Keyframe::new(seconds(0), 0.0, Interpolation::ease_in()));
    multi_bezier.add_key(Keyframe::new(seconds(2), 0.6, Interpolation::ease_out()));
    multi_bezier.add_key(Keyframe::new(seconds(4), 1.0, Interpolation::Linear));
    source.add_curve(multi_bezier.clone());

    let mut held_after = Curve::new("HeldAfter");
    held_after.add_key(Keyframe::new(seconds(0), 0.2, Interpolation::Linear));
    held_after.add_key(Keyframe::new(
        Rational::new(1, 2),
        0.8,
        Interpolation::Linear,
    ));
    source.add_curve(held_after.clone());

    let mut held_before = Curve::new("HeldBefore");
    held_before.add_key(Keyframe::new(
        Rational::new(7, 2),
        0.35,
        Interpolation::Linear,
    ));
    held_before.add_key(Keyframe::new(seconds(4), 0.9, Interpolation::Linear));
    source.add_curve(held_before.clone());

    source.add_curve(Curve::new("EmptyCurve"));

    library.insert("Source", source).expect("source inserts");
    library.sequences.insert("Root".to_owned(), stage());
    // Crop strictly between outer keys: [1s, 3s] placed at 10s (offset = +9s).
    library
        .place(
            "Root",
            0,
            "Source",
            seconds(10),
            seconds(1),
            Some(seconds(3)),
        )
        .expect("cropped source placed");

    let options = FlattenOptions {
        follow_source_length: false,
        ..FlattenOptions::default()
    };
    let flat = library.flatten("Root", &options).expect("flattens");

    // Empty curve is omitted; all 5 curves with valid values across [1s, 3s] survive.
    assert_eq!(flat.curves.len(), 5);
    assert!(flat.timeline.curve("EmptyCurve").is_none());

    let flat_linear = flat
        .timeline
        .curve("LinearGain")
        .expect("linear curve kept");
    assert_eq!(flat_linear.keys.len(), 2);
    assert_eq!(flat_linear.keys[0].time, seconds(10));
    assert!((flat_linear.keys[0].value - 0.25).abs() < 1e-9);
    assert_eq!(flat_linear.keys[1].time, seconds(12));
    assert!((flat_linear.keys[1].value - 0.75).abs() < 1e-9);

    for &(name, original) in &[
        ("LinearGain", &linear),
        ("EaseGain", &bezier),
        ("MultiBezier", &multi_bezier),
        ("HeldAfter", &held_after),
        ("HeldBefore", &held_before),
    ] {
        let carried = flat
            .timeline
            .curve(name)
            .unwrap_or_else(|| panic!("missing carried curve {name}"));
        assert_eq!(carried.keys.first().unwrap().time, seconds(10), "{name}");
        assert_eq!(carried.keys.last().unwrap().time, seconds(12), "{name}");
        for step in 0..=8 {
            let src_t = Rational::new(4 + step, 4); // 1.0 .. 3.0 in 0.25s steps
            let flat_t = Rational::new(40 + step, 4); // 10.0 .. 12.0
            let expected = original.value_at(src_t).unwrap();
            let actual = carried.value_at(flat_t).unwrap();
            assert!(
                (actual - expected).abs() < 1e-6,
                "{name} mismatch at src={src_t:?} flat={flat_t:?}: expected={expected} actual={actual}"
            );
        }
    }
}

#[test]
fn repeated_instances_guarantee_unique_curve_names() {
    let mut library = SequenceLibrary::new();
    let mut source = cut(SOURCE_CUT);
    let mut grade = Curve::new("Grade");
    grade.add_key(Keyframe::new(seconds(0), 0.1, Interpolation::Linear));
    grade.add_key(Keyframe::new(seconds(2), 0.9, Interpolation::Linear));
    source.add_curve(grade);
    library.insert("Source", source).expect("source inserts");

    let mut root = stage();
    let mut root_grade = Curve::new("Grade");
    root_grade.add_key(Keyframe::new(seconds(0), 0.5, Interpolation::Linear));
    root.add_curve(root_grade);
    // Pre-occupy the first qualified name as well.
    let mut pre_qualified = Curve::new("Source.Grade");
    pre_qualified.add_key(Keyframe::new(seconds(0), 0.7, Interpolation::Linear));
    root.add_curve(pre_qualified);
    library.sequences.insert("Root".to_owned(), root);

    // Place three repeated instances of Source.
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("first placement");
    library
        .place("Root", 0, "Source", seconds(6), seconds(0), None)
        .expect("second placement");
    library
        .place("Root", 0, "Source", seconds(8), seconds(0), None)
        .expect("third placement");

    let flat = library
        .flatten("Root", &FlattenOptions::default())
        .expect("flattens");
    assert_eq!(flat.curves.len(), 3);
    assert_eq!(flat.timeline.curves.len(), 5);

    let names: std::collections::BTreeSet<&str> = flat
        .timeline
        .curves
        .iter()
        .map(|curve| curve.name.as_str())
        .collect();
    assert_eq!(
        names.len(),
        flat.timeline.curves.len(),
        "every flattened curve must have a unique name: {:?}",
        flat.timeline
            .curves
            .iter()
            .map(|c| &c.name)
            .collect::<Vec<_>>()
    );

    // Each carried curve name resolves uniquely via Timeline::curve to its own shifted keys.
    let expected_starts = [seconds(4), seconds(6), seconds(8)];
    for (carried, expected_start) in flat.curves.iter().zip(expected_starts) {
        let looked_up = flat
            .timeline
            .curve(&carried.curve.name)
            .expect("carried curve name resolves in flattened timeline");
        assert_eq!(looked_up, &carried.curve);
        assert_eq!(looked_up.keys[0].time, expected_start);
    }
}

#[test]
fn nested_subtitle_tracks_and_clips_are_carried_and_clipped_during_flattening() {
    let mut library = SequenceLibrary::new();
    let base = Timebase::new(rate());

    let mut leaf = Timeline::new("Leaf", rate());
    let leaf_v = leaf.add_track(TrackKind::Video, "Picture", base);
    let leaf_en = leaf.add_track(TrackKind::Subtitle, "English", base);
    let leaf_es = leaf.add_track(TrackKind::Subtitle, "Spanish", base);
    leaf.add_clip(
        leaf_v,
        Clip::new("LeafPic", "REEL02", seconds(0), seconds(4), seconds(0)),
    )
    .expect("video fits");
    // English clips: one spanning 0..2s (partially clipped), one at 2..3s (inside), one at 3..4s (outside).
    leaf.add_clip(
        leaf_en,
        Clip::new("Hello", "SUB_EN", seconds(0), seconds(2), seconds(0)),
    )
    .expect("en1 fits");
    leaf.add_clip(
        leaf_en,
        Clip::new("World", "SUB_EN", seconds(2), seconds(3), seconds(2)),
    )
    .expect("en2 fits");
    leaf.add_clip(
        leaf_en,
        Clip::new("Dropped", "SUB_EN", seconds(3), seconds(4), seconds(3)),
    )
    .expect("en3 fits");
    leaf.add_clip(
        leaf_es,
        Clip::new("Hola", "SUB_ES", seconds(0), seconds(4), seconds(0)),
    )
    .expect("es fits");
    library.insert("Leaf", leaf).expect("leaf inserts");

    let mut root = stage();
    let root_en = root.add_track(TrackKind::Subtitle, "English", base);
    root.add_clip(
        root_en,
        Clip::new("IntroSub", "SUB_EN", seconds(0), seconds(2), seconds(0)),
    )
    .expect("root sub fits");
    library.sequences.insert("Root".to_owned(), root);

    // Place Leaf cropped to [1s, 3s] at 4s on Root.
    library
        .place("Root", 0, "Leaf", seconds(4), seconds(1), Some(seconds(3)))
        .expect("leaf placed");

    let options = FlattenOptions {
        follow_source_length: false,
        ..FlattenOptions::default()
    };
    let flat = library.flatten("Root", &options).expect("flattens");

    let sub_tracks: Vec<_> = flat
        .timeline
        .tracks
        .iter()
        .filter(|track| track.kind == TrackKind::Subtitle)
        .collect();
    assert_eq!(sub_tracks.len(), 2, "English merged and Spanish carried");

    let en = sub_tracks
        .iter()
        .find(|track| track.name == "English")
        .expect("English subtitle track");
    assert_eq!(en.clips.len(), 3);
    assert_eq!(en.clips[0].name, "IntroSub");
    assert_eq!(en.clips[0].timeline_in, seconds(0));
    assert_eq!(en.clips[1].name, "Hello");
    assert_eq!(en.clips[1].source_in, seconds(1));
    assert_eq!(en.clips[1].source_out, seconds(2));
    assert_eq!(en.clips[1].timeline_in, seconds(4));
    assert_eq!(en.clips[2].name, "World");
    assert_eq!(en.clips[2].timeline_in, seconds(5));
    assert_eq!(en.clips[2].duration(), seconds(1));

    let es = sub_tracks
        .iter()
        .find(|track| track.name == "Spanish")
        .expect("Spanish subtitle track");
    assert_eq!(es.clips.len(), 1);
    assert_eq!(es.clips[0].name, "Hola");
    assert_eq!(es.clips[0].source_in, seconds(1));
    assert_eq!(es.clips[0].source_out, seconds(3));
    assert_eq!(es.clips[0].timeline_in, seconds(4));
    assert_eq!(es.clips[0].duration(), seconds(2));

    // A nested sequence clip placed on a subtitle track must be refused during flatten.
    let mut bad_sub = Timeline::new("BadSub", rate());
    let sub_idx = bad_sub.add_track(TrackKind::Subtitle, "Bad", base);
    bad_sub
        .add_clip(
            sub_idx,
            Clip::nested("Illegal", "Leaf", seconds(0), seconds(1), seconds(0)),
        )
        .expect("clip inserts");
    library.insert("BadSub", bad_sub).expect("bad_sub inserts");
    library
        .place("Root", 0, "BadSub", seconds(8), seconds(0), None)
        .expect("bad_sub placed");
    let err = library
        .flatten("Root", &FlattenOptions::default())
        .expect_err("nested sequence on subtitle track must be refused");
    assert!(err.to_string().contains("picture track"), "{err}");
}

#[test]
fn update_reports_current_instance_windows_and_durations_after_source_shrinks_or_grows() {
    let mut library = SequenceLibrary::new();
    let long_source = "TITLE: Source\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:04:00 00:00:00:00 00:00:04:00\n";
    library
        .insert("Source", cut(long_source))
        .expect("source inserts");
    library.sequences.insert("Root".to_owned(), stage());

    // Instance 0: full 0..4s
    library
        .place("Root", 0, "Source", seconds(4), seconds(0), None)
        .expect("full placement");
    // Instance 1: cropped 1..3s
    library
        .place(
            "Root",
            0,
            "Source",
            seconds(8),
            seconds(1),
            Some(seconds(3)),
        )
        .expect("mid placement");
    // Instance 2: late tail 3..4s (will collapse to 0 duration when source shrinks to 2s)
    library
        .place(
            "Root",
            0,
            "Source",
            seconds(12),
            seconds(3),
            Some(seconds(4)),
        )
        .expect("tail placement");

    // Shrink Source from 4s down to 2s.
    let shrunk = "TITLE: Source\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:02:00 00:00:00:00 00:00:02:00\n";
    let touched = library
        .update("Source", cut(shrunk))
        .expect("source shrinks");
    assert_eq!(touched.len(), 3);
    assert_eq!(touched[0].source_in, seconds(0));
    assert_eq!(touched[0].source_out, seconds(2));
    assert_eq!(touched[0].duration, seconds(2));

    assert_eq!(touched[1].source_in, seconds(1));
    assert_eq!(touched[1].source_out, seconds(2));
    assert_eq!(touched[1].duration, seconds(1));

    assert_eq!(touched[2].source_in, seconds(2));
    assert_eq!(touched[2].source_out, seconds(2));
    assert_eq!(touched[2].duration, seconds(0));

    // Grow Source from 2s up to 5s: follow_source_length=false keeps fixed windows while
    // follow_source_length=true expands to 5s.
    let grown = "TITLE: Source\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:05:00 00:00:00:00 00:00:05:00\n";
    let fixed_options = FlattenOptions {
        follow_source_length: false,
        ..FlattenOptions::default()
    };
    let fixed_touched = library
        .update_with_options("Source", cut(grown), &fixed_options)
        .expect("source grows");
    assert_eq!(fixed_touched[0].source_out, seconds(4));
    assert_eq!(fixed_touched[0].duration, seconds(4));
    assert_eq!(fixed_touched[1].source_in, seconds(1));
    assert_eq!(fixed_touched[1].source_out, seconds(3));
    assert_eq!(fixed_touched[1].duration, seconds(2));

    let following = library.instances_of("Source");
    assert_eq!(following[0].source_out, seconds(5));
    assert_eq!(following[0].duration, seconds(5));
    assert_eq!(following[1].source_in, seconds(1));
    assert_eq!(following[1].source_out, seconds(5));
    assert_eq!(following[1].duration, seconds(4));
}
