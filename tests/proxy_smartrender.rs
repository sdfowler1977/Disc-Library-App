//! Proxy media workflow and segment planner checks.
//!
//! These checks drive the proxy toggle mapper and the GOP-aligned segment
//! planner over deterministic media descriptions and prove: the toggle
//! mapping is frame-accurate across mixed frame rates, with every mapped
//! proxy frame verified by independent time-interval containment; toggle
//! switches take effect at the exact output frame; a cut whose two sides
//! both land on keyframes is pure passthrough; a mid-GOP trim re-encodes
//! only the smallest span that makes the cut decodable, down to a single
//! frame; effect ranges re-encode their frames plus the GOP tail that
//! restores the reference chain; and the planner imposes no cap on the
//! number of segments, their length, or the size of the timeline.

#[path = "../src/proxy_smartrender.rs"]
mod proxy_smartrender;

use proxy_smartrender::{
    plan_segments, EditList, EffectRange, EffectSpan, FrameRate, GopPlan, KeptSpan, MediaSource,
    PlannedSegment, ProxyProfile, ProxyToggleMapper, ProxyWorkflow, ReencodeReason, SourceMedia,
    ToggleSwitch, Treatment,
};

fn rate(num: u32, den: u32) -> FrameRate {
    FrameRate::new(num, den).expect("the check frame rate is valid")
}

fn make_source(
    frame_count: u64,
    num: u32,
    den: u32,
    gop_size: u64,
    first_keyframe: u64,
) -> SourceMedia {
    SourceMedia::new(
        "check source",
        frame_count,
        rate(num, den),
        GopPlan::new_regular(gop_size, first_keyframe).expect("the check GOP plan is valid"),
    )
    .expect("the check source is valid")
}

fn make_explicit_source(frame_count: u64, num: u32, den: u32, keyframes: Vec<u64>) -> SourceMedia {
    SourceMedia::new(
        "check source",
        frame_count,
        rate(num, den),
        GopPlan::new_explicit(keyframes).expect("the check GOP plan is valid"),
    )
    .expect("the check source is valid")
}

fn make_proxy(frame_count: u64, num: u32, den: u32) -> ProxyProfile {
    ProxyProfile::new(
        "check proxy",
        960,
        540,
        rate(num, den),
        frame_count,
        GopPlan::new_regular(12, 0).expect("the check proxy GOP plan is valid"),
        4_000_000,
        "h264",
    )
    .expect("the check proxy is valid")
}

fn kept(start: u64, end: u64) -> KeptSpan {
    KeptSpan { start, end }
}

fn effect(start: u64, end: u64, label: &str) -> EffectRange {
    EffectRange {
        start,
        end,
        label: label.to_string(),
    }
}

fn make_edit(source: &SourceMedia, keeps: Vec<KeptSpan>, effects: Vec<EffectRange>) -> EditList {
    EditList::new(source, keeps, effects).expect("the check edit list is valid")
}

fn switch_at(at: u64, to: MediaSource) -> ToggleSwitch {
    ToggleSwitch {
        at_output_frame: at,
        to,
    }
}

/// The re-encode reasons one planned segment carries.
fn reasons_of(segment: &PlannedSegment) -> Vec<ReencodeReason> {
    match &segment.treatment {
        Treatment::Reencode { reasons } => reasons.clone(),
        Treatment::Passthrough => Vec::new(),
    }
}

/// True when `frame` at (`rate_num`, `rate_den`) frames per second holds
/// the instant `t_num / t_den` seconds. The check cross-multiplies the
/// time intervals and shares no arithmetic with the module's conversion.
fn holds_instant(rate_num: u32, rate_den: u32, frame: u64, t_num: u64, t_den: u64) -> bool {
    let frame_start = (frame as u128) * (rate_den as u128) * (t_den as u128);
    let frame_end = ((frame + 1) as u128) * (rate_den as u128) * (t_den as u128);
    let instant = (t_num as u128) * (rate_num as u128);
    frame_start <= instant && instant < frame_end
}

#[test]
fn proxy_toggle_mapping_is_frame_across_rate_changes() {
    // The original runs at 30000/1001 and the proxy at 24 fps, so the
    // proxy frame of source frame n is the frame holding the instant
    // n * 1001 / 30000 seconds. The edit keeps frames 10 to 2989, so
    // output frame i keeps source frame i + 10.
    let source = make_source(3000, 30_000, 1001, 12, 0);
    let proxy = make_proxy(2500, 24, 1);
    let edit = make_edit(&source, vec![kept(10, 2990)], Vec::new());
    let mapper = ProxyToggleMapper::new(
        source.clone(),
        proxy.clone(),
        &edit,
        MediaSource::Proxy,
        vec![
            switch_at(500, MediaSource::Original),
            switch_at(1000, MediaSource::Proxy),
        ],
    )
    .expect("the mapper is valid");

    assert_eq!(mapper.output_frames(), 2980);

    let mut last_proxy: Option<(u64, u64)> = None;
    for output in 0..2980u64 {
        let mapping = mapper.map(output).expect("the mapping is in range");
        assert_eq!(
            mapping.source_frame,
            output + 10,
            "the edit mapping is exact at output frame {output}"
        );
        let expected_media = if output < 500 {
            MediaSource::Proxy
        } else if output < 1000 {
            MediaSource::Original
        } else {
            MediaSource::Proxy
        };
        assert_eq!(
            mapping.media, expected_media,
            "the switch takes effect at the exact frame {output}"
        );
        if mapping.media == MediaSource::Proxy {
            // The mapped proxy frame must hold the source frame's own
            // instant, checked independently of the module.
            assert!(
                holds_instant(
                    24,
                    1,
                    mapping.media_frame,
                    mapping.source_frame * 1001,
                    30_000
                ),
                "proxy frame {} holds the instant of source frame {}",
                mapping.media_frame,
                mapping.source_frame
            );
            if let Some((last_source, last_frame)) = last_proxy {
                assert!(
                    mapping.media_frame >= last_frame,
                    "the proxy mapping never runs backwards at output frame {output}"
                );
                assert!(
                    mapping.source_frame > last_source,
                    "the source frames advance with the timeline"
                );
            }
            last_proxy = Some((mapping.source_frame, mapping.media_frame));
        } else {
            assert_eq!(
                mapping.media_frame, mapping.source_frame,
                "the original serves its own frame"
            );
        }
    }

    // The exact-boundary vectors: source frame 1249 sits inside proxy
    // frame 1000, and source frame 1250 lands exactly on proxy frame
    // 1001 with no off-by-one.
    let at_1249 = mapper.map(1239).expect("the mapping is in range");
    assert_eq!(at_1249.source_frame, 1249);
    assert_eq!(at_1249.media_frame, 1000);
    let at_1250 = mapper.map(1240).expect("the mapping is in range");
    assert_eq!(at_1250.source_frame, 1250);
    assert_eq!(at_1250.media_frame, 1001);

    // The whole mapped range comes back in one call.
    let range = mapper.map_range(0, 2980).expect("the range is in bounds");
    assert_eq!(range.len(), 2980);
    assert_eq!(range[0].source_frame, 10);
    assert_eq!(range[2979].source_frame, 2989);
}

#[test]
fn the_same_rate_mapping_is_the_identity_and_up_rates_stay_exact() {
    // Same rate: the proxy frame is the source frame.
    let source = make_source(1000, 24_000, 1001, 12, 0);
    let same = make_proxy(1000, 24_000, 1001);
    let edit = make_edit(&source, vec![kept(0, 1000)], Vec::new());
    let mapper =
        ProxyToggleMapper::new(source.clone(), same, &edit, MediaSource::Proxy, Vec::new())
            .expect("the mapper is valid");
    for output in [0u64, 1, 500, 999] {
        let mapping = mapper.map(output).expect("the mapping is in range");
        assert_eq!(mapping.media_frame, mapping.source_frame);
        assert!(holds_instant(
            24_000,
            1001,
            mapping.media_frame,
            mapping.source_frame * 1001,
            24_000
        ));
    }

    // Up rate: 24000/1001 to 30000/1001 maps source frame n to the frame
    // holding the same instant, which is floor(n * 5 / 4).
    let up = make_proxy(2000, 30_000, 1001);
    let mapper = ProxyToggleMapper::new(source.clone(), up, &edit, MediaSource::Proxy, Vec::new())
        .expect("the mapper is valid");
    for n in [0u64, 1, 4, 5, 100, 999] {
        let mapping = mapper.map(n).expect("the mapping is in range");
        assert_eq!(mapping.source_frame, n);
        let expected = n * 5 / 4;
        assert_eq!(
            mapping.media_frame, expected,
            "the up-rate mapping of source frame {n} is exact"
        );
        assert!(holds_instant(
            30_000,
            1001,
            mapping.media_frame,
            n * 1001,
            24_000
        ));
    }
}

#[test]
fn toggle_switches_take_effect_at_the_exact_output_frame() {
    let source = make_source(3000, 30_000, 1001, 12, 0);
    let proxy = make_proxy(2500, 24, 1);
    let edit = make_edit(&source, vec![kept(10, 2990)], Vec::new());
    let mapper = ProxyToggleMapper::new(
        source.clone(),
        proxy.clone(),
        &edit,
        MediaSource::Proxy,
        vec![
            switch_at(500, MediaSource::Original),
            switch_at(1000, MediaSource::Proxy),
        ],
    )
    .expect("the mapper is valid");

    assert_eq!(mapper.media_at(0).unwrap(), MediaSource::Proxy);
    assert_eq!(mapper.media_at(499).unwrap(), MediaSource::Proxy);
    assert_eq!(mapper.media_at(500).unwrap(), MediaSource::Original);
    assert_eq!(mapper.media_at(999).unwrap(), MediaSource::Original);
    assert_eq!(mapper.media_at(1000).unwrap(), MediaSource::Proxy);
    assert_eq!(mapper.media_at(2979).unwrap(), MediaSource::Proxy);

    // A duplicate switch position is refused.
    let duplicate = ProxyToggleMapper::new(
        source.clone(),
        proxy.clone(),
        &edit,
        MediaSource::Proxy,
        vec![
            switch_at(500, MediaSource::Original),
            switch_at(500, MediaSource::Proxy),
        ],
    );
    assert!(duplicate.is_err(), "a duplicate switch position is refused");

    // A switch at the timeline end never fires and is refused.
    let beyond = ProxyToggleMapper::new(
        source.clone(),
        proxy.clone(),
        &edit,
        MediaSource::Original,
        vec![switch_at(2980, MediaSource::Proxy)],
    );
    assert!(beyond.is_err(), "a switch beyond the timeline is refused");

    // The proxy media that does not cover the edit is refused.
    let short = ProxyToggleMapper::new(
        source.clone(),
        make_proxy(100, 24, 1),
        &edit,
        MediaSource::Original,
        Vec::new(),
    );
    assert!(short.is_err(), "a proxy shorter than the edit is refused");

    // The initial media serves every frame when no switch is set.
    let steady = ProxyToggleMapper::new(
        source.clone(),
        proxy.clone(),
        &edit,
        MediaSource::Original,
        Vec::new(),
    )
    .expect("the mapper is valid");
    assert_eq!(steady.media_at(0).unwrap(), MediaSource::Original);
    assert_eq!(steady.media_at(2979).unwrap(), MediaSource::Original);
    let mapping = steady.map(1234).expect("the mapping is in range");
    assert_eq!(mapping.media_frame, 1244);

    // Out-of-range lookups are refused.
    assert!(mapper.map(2980).is_err());
    assert!(mapper.map_range(10, 5).is_err());
    assert!(mapper.map_range(0, 2981).is_err());
}

#[test]
fn a_cut_on_gop_boundaries_is_pure_passthrough() {
    // Keyframes every 12 frames from frame 0; the cut removes frames 60
    // to 119 and both sides land on keyframes.
    let source = make_source(240, 24, 1, 12, 0);
    let edit = make_edit(&source, vec![kept(0, 60), kept(120, 240)], Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 2);
    assert_eq!(
        plan.reencode_frames, 0,
        "a cut on keyframes re-encodes nothing"
    );
    assert_eq!(plan.output_frames, 180);
    assert_eq!(plan.passthrough_frames, 180);
    assert!(plan
        .segments
        .iter()
        .all(|segment| segment.treatment == Treatment::Passthrough));
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (0, 60)
    );
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (120, 240)
    );

    // An offset keyframe layout behaves the same: keyframes at 7, 22, 37,
    // 52, ...; the cut removes frames 37 to 111 and both sides land on
    // keyframes.
    let offset = make_source(240, 24, 1, 15, 7);
    let edit = make_edit(&offset, vec![kept(0, 37), kept(112, 240)], Vec::new());
    let plan = plan_segments(&offset, &edit);
    assert_eq!(plan.reencode_frames, 0);
    assert!(plan
        .segments
        .iter()
        .all(|segment| segment.treatment == Treatment::Passthrough));

    // Measured keyframe positions behave the same.
    let measured = make_explicit_source(240, 24, 1, (0..20u64).map(|k| 10 + 12 * k).collect());
    let edit = make_edit(&measured, vec![kept(0, 34), kept(94, 240)], Vec::new());
    let plan = plan_segments(&measured, &edit);
    assert_eq!(plan.reencode_frames, 0);
    assert!(plan
        .segments
        .iter()
        .all(|segment| segment.treatment == Treatment::Passthrough));
}

#[test]
fn a_mid_gop_trim_reencodes_only_the_minimal_boundary_span() {
    // Keyframes every 12 frames from frame 0.
    let source = make_source(240, 24, 1, 12, 0);

    // A head trim at frame 5 sits mid-GOP: the run re-encodes frames 5 to
    // 11 and streams through from the next keyframe.
    let edit = make_edit(&source, vec![kept(5, 240)], Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 2);
    let reencoded = &plan.segments[0];
    assert_eq!((reencoded.source_start, reencoded.source_end), (5, 12));
    assert_eq!(reencoded.effect_ranges.len(), 0);
    assert_eq!(reasons_of(reencoded), vec![ReencodeReason::BoundaryAnchor]);
    assert_eq!(
        plan.reencode_frames, 7,
        "the boundary span is exactly the distance to the next keyframe"
    );
    assert_eq!(plan.segments[1].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (12, 240)
    );

    // A cut that removes frames 30 to 129: the left run ends mid-GOP and
    // streams through; the right run starts mid-GOP and re-encodes the
    // two frames up to keyframe 132.
    let edit = make_edit(&source, vec![kept(0, 30), kept(130, 240)], Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 3);
    assert_eq!(plan.segments[0].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (0, 30)
    );
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (130, 132)
    );
    assert_eq!(
        reasons_of(&plan.segments[1]),
        vec![ReencodeReason::BoundaryAnchor]
    );
    assert_eq!(plan.reencode_frames, 2, "the boundary span is minimal");
    assert_eq!(plan.segments[2].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[2].source_start, plan.segments[2].source_end),
        (132, 240)
    );

    // A single-frame boundary span: the cut removes frames 100 to 130 and
    // the right run starts at frame 131, one frame before keyframe 132.
    // No minimum span floors the re-encode.
    let edit = make_edit(&source, vec![kept(0, 100), kept(131, 240)], Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(
        plan.reencode_frames, 1,
        "a one-frame boundary span is not floored"
    );
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (131, 132)
    );
    assert_eq!(
        reasons_of(&plan.segments[1]),
        vec![ReencodeReason::BoundaryAnchor]
    );

    // A tail trim at frame 105: the kept run starts on frame 0 and ends
    // mid-GOP; its frames reference only frames that stay, so nothing
    // re-encodes.
    let edit = make_edit(&source, vec![kept(0, 105)], Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 1);
    assert_eq!(plan.reencode_frames, 0, "a tail trim re-encodes nothing");
    assert_eq!(plan.segments[0].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (0, 105)
    );
}

#[test]
fn effect_ranges_reencode_their_span_and_the_gop_tail() {
    // Keyframes every 12 frames from frame 0.
    let source = make_source(240, 24, 1, 12, 0);

    // An effect over frames 50 to 89 re-encodes those frames and the six
    // frames after them up to keyframe 96, because the copied frames from
    // 96 on must reference pictures the re-encode did not replace.
    let edit = make_edit(&source, vec![kept(0, 240)], vec![effect(50, 90, "denoise")]);
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 3);
    assert_eq!(plan.segments[0].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (0, 50)
    );
    let affected = &plan.segments[1];
    assert_eq!((affected.source_start, affected.source_end), (50, 96));
    assert_eq!(reasons_of(affected), vec![ReencodeReason::EffectCoverage]);
    assert_eq!(
        affected.effect_ranges,
        vec![EffectSpan { start: 50, end: 90 }]
    );
    assert_eq!(plan.segments[2].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[2].source_start, plan.segments[2].source_end),
        (96, 240)
    );
    assert_eq!(
        plan.reencode_frames, 46,
        "the effect plus its GOP tail re-encode"
    );

    // An effect that ends exactly on a keyframe carries no tail.
    let edit = make_edit(&source, vec![kept(0, 240)], vec![effect(60, 96, "color")]);
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 3);
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (60, 96)
    );
    assert_eq!(
        plan.segments[1].effect_ranges,
        vec![EffectSpan { start: 60, end: 96 }]
    );
    assert_eq!(plan.reencode_frames, 36);

    // An effect that runs to the end of the media re-encodes to the end.
    let edit = make_edit(
        &source,
        vec![kept(0, 240)],
        vec![effect(200, 240, "stabilize")],
    );
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 2);
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (200, 240)
    );
    assert_eq!(plan.reencode_frames, 40);

    // A head trim plus an effect: the boundary span and the effect span
    // stay separate runs.
    let edit = make_edit(&source, vec![kept(5, 240)], vec![effect(50, 90, "denoise")]);
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 4);
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (5, 12)
    );
    assert_eq!(
        reasons_of(&plan.segments[0]),
        vec![ReencodeReason::BoundaryAnchor]
    );
    assert_eq!(plan.segments[1].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (12, 50)
    );
    assert_eq!(
        (plan.segments[2].source_start, plan.segments[2].source_end),
        (50, 96)
    );
    assert_eq!(
        reasons_of(&plan.segments[2]),
        vec![ReencodeReason::EffectCoverage]
    );
    assert_eq!(plan.segments[3].treatment, Treatment::Passthrough);

    // Two overlapping effects merge into one re-encode run that carries
    // both effect spans.
    let edit = make_edit(
        &source,
        vec![kept(0, 240)],
        vec![effect(50, 58, "denoise"), effect(56, 70, "color")],
    );
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 3);
    let affected = &plan.segments[1];
    assert_eq!((affected.source_start, affected.source_end), (50, 72));
    assert_eq!(reasons_of(affected), vec![ReencodeReason::EffectCoverage]);
    assert_eq!(
        affected.effect_ranges,
        vec![
            EffectSpan { start: 50, end: 58 },
            EffectSpan { start: 56, end: 70 }
        ]
    );
    assert_eq!(
        (plan.segments[2].source_start, plan.segments[2].source_end),
        (72, 240)
    );

    // An effect that starts before a kept run re-encodes the run's first
    // frames together with the boundary anchor, in canonical order.
    let edit = make_edit(
        &source,
        vec![kept(100, 240)],
        vec![effect(50, 150, "denoise")],
    );
    let plan = plan_segments(&source, &edit);
    assert_eq!(plan.segments.len(), 2);
    let affected = &plan.segments[0];
    assert_eq!((affected.source_start, affected.source_end), (100, 156));
    assert_eq!(
        reasons_of(affected),
        vec![
            ReencodeReason::BoundaryAnchor,
            ReencodeReason::EffectCoverage
        ]
    );
    assert_eq!(
        affected.effect_ranges,
        vec![EffectSpan {
            start: 100,
            end: 150
        }]
    );
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (156, 240)
    );
    assert_eq!(plan.segments[1].treatment, Treatment::Passthrough);
}

#[test]
fn the_planner_imposes_no_artificial_segment_caps() {
    // A 1200000 frame timeline cut into 20000 short runs: the plan carries
    // every segment, two per run, with no cap on the count.
    let source = make_source(1_200_000, 24, 1, 12, 0);
    let keeps: Vec<KeptSpan> = (0..20_000u64)
        .map(|i| kept(i * 60 + 5, i * 60 + 35))
        .collect();
    let edit = make_edit(&source, keeps, Vec::new());
    let plan = plan_segments(&source, &edit);
    assert_eq!(
        plan.segments.len(),
        40_000,
        "every run yields its boundary and passthrough segments"
    );
    assert_eq!(plan.output_frames, 600_000);
    assert_eq!(plan.reencode_frames, 140_000, "seven frames per run");
    assert_eq!(plan.passthrough_frames, 460_000, "23 frames per run");
    assert_eq!(
        (plan.segments[0].source_start, plan.segments[0].source_end),
        (5, 12)
    );
    assert_eq!(
        reasons_of(&plan.segments[0]),
        vec![ReencodeReason::BoundaryAnchor]
    );
    assert_eq!(plan.segments[1].treatment, Treatment::Passthrough);
    assert_eq!(
        (plan.segments[1].source_start, plan.segments[1].source_end),
        (12, 35)
    );
    assert_eq!(
        (plan.segments[2].source_start, plan.segments[2].source_end),
        (65, 72)
    );
    let last = plan.segments.len() - 1;
    assert_eq!(
        (
            plan.segments[last].source_start,
            plan.segments[last].source_end
        ),
        (1_199_952, 1_199_975)
    );
    assert_eq!(plan.segments[last].treatment, Treatment::Passthrough);

    // The segments ascend without overlap and cover the first and last
    // kept frame.
    let mut previous_end = 0u64;
    for segment in &plan.segments {
        assert!(
            segment.source_start >= previous_end,
            "the segments ascend without overlap"
        );
        assert!(
            segment.source_end > segment.source_start,
            "every segment carries frames"
        );
        previous_end = segment.source_end;
    }
    assert_eq!(plan.segments[0].source_start, 5);
    assert_eq!(previous_end, 1_199_975);

    // One unbroken run stays one segment however long it is.
    let full = make_edit(&source, vec![kept(0, 1_200_000)], Vec::new());
    let plan = plan_segments(&source, &full);
    assert_eq!(
        plan.segments.len(),
        1,
        "a long run is not split into chunks"
    );
    assert_eq!(plan.segments[0].treatment, Treatment::Passthrough);
    assert_eq!(plan.output_frames, 1_200_000);
    assert_eq!(plan.passthrough_frames, 1_200_000);
}

#[test]
fn the_workflow_ties_the_mapper_and_the_planner_together() {
    let source = make_source(240, 30_000, 1001, 12, 0);
    let proxy = make_proxy(250, 24, 1);
    let edit = make_edit(&source, vec![kept(5, 240)], vec![effect(50, 90, "denoise")]);
    let workflow = ProxyWorkflow::new(source.clone(), proxy.clone(), edit.clone());

    let plan = workflow.render_plan();
    assert_eq!(
        plan.reencode_frames, 53,
        "the boundary span plus the effect tail"
    );
    assert_eq!(plan.segments.len(), 4);

    let mapper = workflow
        .toggle_mapper(MediaSource::Proxy, &[switch_at(100, MediaSource::Original)])
        .expect("the mapper is valid");
    assert_eq!(mapper.output_frames(), 235);
    let mapping = mapper.map(0).expect("the mapping is in range");
    assert_eq!(mapping.source_frame, 5);
    assert_eq!(mapping.media, MediaSource::Proxy);
    assert!(holds_instant(24, 1, mapping.media_frame, 5 * 1001, 30_000));
    assert_eq!(mapper.map(99).unwrap().media, MediaSource::Proxy);
    assert_eq!(mapper.map(100).unwrap().media, MediaSource::Original);
    assert_eq!(workflow.source().frame_count, 240);
    assert_eq!(workflow.source().label, "check source");
    assert_eq!(workflow.source().rate, rate(30_000, 1001));
    assert_eq!(workflow.proxy().frame_count, 250);
    assert_eq!(workflow.proxy().label, "check proxy");
    assert_eq!(workflow.proxy().width, 960);
    assert_eq!(workflow.proxy().height, 540);
    assert_eq!(workflow.proxy().rate, rate(24, 1));
    assert_eq!(workflow.proxy().bitrate_bps, 4_000_000);
    assert_eq!(workflow.proxy().codec, "h264");
    assert_eq!(workflow.proxy().gop, GopPlan::new_regular(12, 0).unwrap());
    assert_eq!(workflow.edit().keeps.len(), 1);
    assert_eq!(workflow.edit().effects.len(), 1);
}

#[test]
fn the_edit_list_constructors_agree_with_the_manual_lists() {
    let source = make_source(240, 24, 1, 12, 0);

    // The full list keeps the whole media as one run.
    let full = EditList::full(&source);
    assert_eq!(full.keeps, vec![kept(0, 240)]);
    let plan = plan_segments(&source, &full);
    assert_eq!(plan.segments.len(), 1);
    assert_eq!(plan.segments[0].treatment, Treatment::Passthrough);
    assert_eq!(plan.output_frames, 240);

    // The trim list keeps one run, and its plan matches the manual one.
    let trimmed = EditList::trimmed(&source, 5, 240).expect("the trim is valid");
    let manual = make_edit(&source, vec![kept(5, 240)], Vec::new());
    assert_eq!(trimmed.keeps, manual.keeps);
    assert_eq!(
        plan_segments(&source, &trimmed).segments,
        plan_segments(&source, &manual).segments
    );

    // An added effect matches the one passed to the list constructor.
    let mut with_added = manual.clone();
    with_added
        .add_effect(&source, 50, 90, "denoise")
        .expect("the effect is valid");
    let with_constructor = make_edit(&source, vec![kept(5, 240)], vec![effect(50, 90, "denoise")]);
    assert_eq!(with_added.effects, with_constructor.effects);
    assert_eq!(
        plan_segments(&source, &with_added).segments,
        plan_segments(&source, &with_constructor).segments
    );

    // The constructors refuse the same bad inputs the list constructor does.
    assert!(EditList::trimmed(&source, 240, 100).is_err());
    assert!(with_added.add_effect(&source, 50, 300, "x").is_err());
}

#[test]
fn inputs_are_validated() {
    assert!(FrameRate::new(0, 24).is_err());
    assert!(FrameRate::new(24, 0).is_err());
    assert!(GopPlan::new_regular(0, 0).is_err());
    assert!(GopPlan::new_explicit(vec![10, 10, 20]).is_err());
    assert!(GopPlan::new_explicit(vec![20, 5]).is_err());

    assert!(SourceMedia::new("m", 0, rate(24, 1), GopPlan::new_regular(12, 0).unwrap()).is_err());
    assert!(
        SourceMedia::new(
            "m",
            240,
            rate(24, 1),
            GopPlan::new_explicit(vec![10, 300]).unwrap(),
        )
        .is_err(),
        "a keyframe beyond the media is refused"
    );

    let gop = GopPlan::new_regular(12, 0).unwrap();
    assert!(ProxyProfile::new(
        "p",
        0,
        540,
        rate(24, 1),
        100,
        gop.clone(),
        4_000_000,
        "h264"
    )
    .is_err());
    assert!(ProxyProfile::new(
        "p",
        960,
        0,
        rate(24, 1),
        100,
        gop.clone(),
        4_000_000,
        "h264"
    )
    .is_err());
    assert!(ProxyProfile::new(
        "p",
        960,
        540,
        rate(24, 1),
        0,
        gop.clone(),
        4_000_000,
        "h264"
    )
    .is_err());
    assert!(ProxyProfile::new("p", 960, 540, rate(24, 1), 100, gop.clone(), 0, "h264").is_err());

    let source = make_source(240, 24, 1, 12, 0);
    assert!(
        EditList::new(&source, vec![kept(5, 10), kept(3, 8)], Vec::new()).is_err(),
        "overlapping runs are refused"
    );
    assert!(
        EditList::new(&source, vec![kept(0, 300)], Vec::new()).is_err(),
        "a run beyond the media is refused"
    );
    assert!(
        EditList::new(&source, vec![kept(10, 10)], Vec::new()).is_err(),
        "an empty run is refused"
    );
    assert!(
        EditList::new(&source, vec![kept(0, 240)], vec![effect(0, 300, "x")]).is_err(),
        "an effect beyond the media is refused"
    );
    assert!(
        EditList::new(&source, vec![kept(0, 240)], vec![effect(50, 50, "x")]).is_err(),
        "an empty effect is refused"
    );

    // Adjacent runs merge into the smallest set.
    let merged = EditList::new(&source, vec![kept(0, 10), kept(10, 20)], Vec::new())
        .expect("the edit list is valid");
    assert_eq!(merged.keeps, vec![kept(0, 20)]);
    assert_eq!(merged.output_frames(), 20);
}

#[test]
fn the_plan_receipt_is_a_single_deterministic_line() {
    let source = make_source(240, 24, 1, 12, 0);
    let edit = make_edit(&source, vec![kept(5, 240)], vec![effect(50, 90, "denoise")]);
    let first = plan_segments(&source, &edit);
    let second = plan_segments(&source, &edit);
    let receipt = first.receipt();
    assert!(!receipt.contains('\n'), "the receipt stays one line");
    assert_eq!(
        receipt,
        second.receipt(),
        "the same inputs produce the same receipt"
    );
    assert_eq!(
        receipt,
        "segment plan: 4 segments, 235 output frames, 182 passthrough frames, 53 re-encode frames"
    );
}
