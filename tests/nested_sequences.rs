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
            Clip::new("Opening sound", "REEL01", seconds(0), seconds(4), seconds(0)),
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
    library.insert("Source", source).expect("the source is taken");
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
    library.insert("Source", source).expect("the source is taken");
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
        .place("Root", 0, "Source", seconds(4), seconds(0), Some(seconds(1)))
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
            Clip::nested(
                "Self",
                "Source",
                seconds(0),
                seconds(1),
                seconds(4),
            ),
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
    assert!(text.contains("SEQUENCE: Source"), "the list names the sequence: {text}");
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
    assert!(document.contains("sequence=\"Source\""), "the document names the sequence: {document}");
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
        flat.timeline.track(1).expect("the sound track is there").clips.len(),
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
        .place("Root", 0, "Source", seconds(4), seconds(1), Some(seconds(1)))
        .expect_err("zero-length window must be refused");
    assert!(eq_err.to_string().contains("window"), "{eq_err}");

    // Reversed in/out must fail rather than falling back to the full source length.
    let rev_err = library
        .place("Root", 0, "Source", seconds(4), seconds(2), Some(seconds(1)))
        .expect_err("reversed window must be refused");
    assert!(rev_err.to_string().contains("window"), "{rev_err}");

    // Negative source_in must fail.
    let neg_err = library
        .place("Root", 0, "Source", seconds(4), seconds(-1), Some(seconds(1)))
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
    library.insert("Extra", cut(extra_cut)).expect("extra inserts");

    // Mid holds a 1s clip, then Leaf at 1..4s, then Extra at 4..6s.
    let mid_cut = "TITLE: Mid\nFCM: NON-DROP FRAME\n\n\
001  REEL02   V     C      01:00:00:00 01:00:01:00 00:00:00:00 00:00:01:00\n";
    let mut mid = cut(mid_cut);
    mid.add_clip(0, Clip::nested("LeafInst", "Leaf", seconds(0), seconds(3), seconds(1)))
        .expect("leaf fits");
    mid.add_clip(0, Clip::nested("ExtraInst", "Extra", seconds(0), seconds(2), seconds(4)))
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
    mid.add_clip(0, Clip::nested("LeafInst", "Leaf", seconds(0), seconds(2), seconds(0)))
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
    library.insert("Inner", cut(two_clips)).expect("inner inserts");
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
    assert!(flat.timeline.track(0).expect("first picture track").clips.is_empty());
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
