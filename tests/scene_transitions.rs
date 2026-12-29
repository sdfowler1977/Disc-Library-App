//! The scene transition engine, proved at its boundaries: the first moment
//! of every change shows the first scene, the last moment shows the second,
//! the middle of every change blends the two, and the sound follows the
//! plan the stinger carries.

#[path = "../src/scene_transitions.rs"]
mod scene_transitions;

use scene_transitions::{
    AudioPlan, AudioShape, Color, Direction, LumaMatte, Picture, PresetLibrary, SceneChange,
    StingerClip, StingerSettings, Transition, TransitionKind, FULL_SCALE,
};

// ---------------------------------------------------------------------------
// The scenes under test
// ---------------------------------------------------------------------------

/// The first scene: a four by two picture in which every pixel carries its
/// own color, so every mix can be told apart. Red runs with the column,
/// green with the row, blue is fixed.
fn first_scene() -> Picture {
    let mut samples = Vec::with_capacity(4 * 2 * 4);
    for y in 0..2u32 {
        for x in 0..4u32 {
            samples.extend_from_slice(&[
                (1000 + 100 * x) as u16,
                (2000 + 100 * y) as u16,
                3000,
                FULL_SCALE,
            ]);
        }
    }
    Picture::new(4, 2, samples).unwrap()
}

/// The second scene: red runs against the column, green against the row,
/// blue is fixed. No pixel of one scene matches the pixel of the other, so
/// a frame can never be confused with the wrong scene.
fn second_scene() -> Picture {
    let mut samples = Vec::with_capacity(4 * 2 * 4);
    for y in 0..2u32 {
        for x in 0..4u32 {
            samples.extend_from_slice(&[
                (60000 - 100 * x) as u16,
                (50000 - 100 * y) as u16,
                4000,
                FULL_SCALE,
            ]);
        }
    }
    Picture::new(4, 2, samples).unwrap()
}

/// The change between the two scenes, of the given kind and length.
fn change_of(kind: TransitionKind, duration_ms: u64) -> SceneChange {
    SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(kind, duration_ms),
    )
    .expect("the two scenes match")
}

/// The pixel of a picture, unwrapped: every pixel read here is inside it.
fn pixel(picture: &Picture, x: u32, y: u32) -> [u16; 4] {
    picture
        .pixel(x, y)
        .expect("the pixel is inside the picture")
}

/// A picture of one color, every pixel the same.
fn uniform(color: [u16; 4]) -> Picture {
    Picture::solid(4, 2, Color::new(color[0], color[1], color[2], color[3]))
}

// ---------------------------------------------------------------------------
// The boundaries of every change
// ---------------------------------------------------------------------------

/// The cut shows the second scene at once, and carries no time.
#[test]
fn the_cut_shows_the_second_scene_at_once() {
    let change = change_of(TransitionKind::Cut, 500);
    assert_eq!(change.duration_ms(), 0, "a cut carries no time");
    assert_eq!(
        change.progress(0),
        1.0,
        "a cut stands complete at its start"
    );
    assert!(change.is_complete(0));
    assert_eq!(change.render(0), second_scene());
    assert_eq!(change.render(500), second_scene());
    assert_eq!(change.render(u64::MAX), second_scene());
}

/// The first moment of every change of scene is the first scene and the
/// last moment is the second, for every kind, soft edge or hard.
#[test]
fn the_first_moment_of_every_change_is_the_first_scene_and_the_last_is_the_second() {
    let clip = StingerClip::new(
        vec![
            Picture::solid(4, 2, Color::new(60000, 1000, 60000, FULL_SCALE)),
            Picture::solid(4, 2, Color::new(1000, 60000, 1000, FULL_SCALE)),
        ],
        500,
    )
    .expect("the clip is even");
    let stinger = StingerSettings::new(clip, 500, 250, 250, AudioPlan::Hold)
        .expect("the transition point stands inside the clip");
    let cases: Vec<(TransitionKind, u64)> = vec![
        (TransitionKind::CrossFade, 1000),
        (
            TransitionKind::Swipe {
                direction: Direction::Right,
                softness_px: 0,
            },
            1000,
        ),
        (
            TransitionKind::Swipe {
                direction: Direction::Left,
                softness_px: 3,
            },
            1000,
        ),
        (
            TransitionKind::Swipe {
                direction: Direction::Down,
                softness_px: 0,
            },
            1000,
        ),
        (
            TransitionKind::Swipe {
                direction: Direction::Up,
                // A soft edge wider than the canvas travels on.
                softness_px: 5,
            },
            1000,
        ),
        (
            TransitionKind::Slide {
                direction: Direction::Right,
            },
            1000,
        ),
        (
            TransitionKind::Slide {
                direction: Direction::Left,
            },
            1000,
        ),
        (
            TransitionKind::Slide {
                direction: Direction::Down,
            },
            1000,
        ),
        (
            TransitionKind::Slide {
                direction: Direction::Up,
            },
            1000,
        ),
        (
            TransitionKind::LumaWipe {
                matte: LumaMatte::Ramp(Direction::Right),
                softness_px: 0,
            },
            1000,
        ),
        (
            TransitionKind::LumaWipe {
                matte: LumaMatte::Ramp(Direction::Up),
                softness_px: 3,
            },
            1000,
        ),
        (
            TransitionKind::LumaWipe {
                matte: LumaMatte::Pattern(
                    Picture::new(
                        4,
                        2,
                        vec![
                            0, 0, 0, FULL_SCALE, 0, 0, 0, FULL_SCALE, 32768, 32768, 32768,
                            FULL_SCALE, 65535, 65535, 65535, FULL_SCALE, 0, 0, 0, FULL_SCALE, 0, 0,
                            0, FULL_SCALE, 32768, 32768, 32768, FULL_SCALE, 65535, 65535, 65535,
                            FULL_SCALE,
                        ],
                    )
                    .expect("the matte is whole"),
                ),
                softness_px: 4,
            },
            1000,
        ),
        (
            TransitionKind::FadeToColor {
                color: Color::from_rgb8(255, 0, 128),
            },
            1000,
        ),
        (TransitionKind::Stinger { stinger }, 1000),
    ];
    for (kind, duration_ms) in cases {
        let name = kind.name();
        let change = change_of(kind, duration_ms);
        assert_eq!(
            change.duration_ms(),
            duration_ms,
            "the change of kind {} lasts the time it was given",
            name
        );
        assert_eq!(
            change.render(0),
            first_scene(),
            "the first moment of the {} shows the first scene",
            name
        );
        assert_eq!(
            change.render(duration_ms),
            second_scene(),
            "the last moment of the {} shows the second scene",
            name
        );
        assert_eq!(
            change.render(duration_ms + 500),
            second_scene(),
            "a moment past the end of the {} holds the second scene",
            name
        );
    }
}

/// The progress and the completion of a change follow the clock.
#[test]
fn the_progress_and_the_completion_follow_the_clock() {
    let change = change_of(TransitionKind::CrossFade, 1000);
    assert_eq!(change.progress(0), 0.0);
    assert_eq!(change.progress(500), 0.5);
    assert_eq!(change.progress(1000), 1.0);
    assert_eq!(
        change.progress(1500),
        1.0,
        "a moment after the end stands at one"
    );
    assert!(!change.is_complete(999));
    assert!(change.is_complete(1000));
}

// ---------------------------------------------------------------------------
// The cross-fade
// ---------------------------------------------------------------------------

/// The cross-fade blends the two scenes at the middle and at every fraction
/// of the way, pixel by pixel.
#[test]
fn the_cross_fade_blends_the_two_scenes_at_the_middle() {
    let change = change_of(TransitionKind::CrossFade, 1000);
    // At the middle every pixel is the halfway mix of the two scenes. The
    // two scenes were built so the halfway mix is one color for all.
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), [30500, 26000, 3500, FULL_SCALE]);
    assert_eq!(pixel(&middle, 3, 1), [30500, 26000, 3500, FULL_SCALE]);
    // A quarter of the way every pixel is three quarters first scene and
    // one quarter second scene.
    let quarter = change.render(250);
    assert_eq!(pixel(&quarter, 0, 0), [15750, 14000, 3250, FULL_SCALE]);
    assert_eq!(pixel(&quarter, 3, 1), [15900, 14050, 3250, FULL_SCALE]);
}

// ---------------------------------------------------------------------------
// The swipe
// ---------------------------------------------------------------------------

/// The swipe reveals the second scene behind its edge, in all four
/// directions, with a hard edge.
#[test]
fn the_swipe_reveals_the_second_scene_behind_its_edge() {
    // To the right: the edge travels right and the new scene comes in from
    // the left, so at the middle the left half is the second scene.
    let right = change_of(
        TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: 0,
        },
        1000,
    );
    let middle = right.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 1, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&first_scene(), 2, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 1));

    // To the left: the new scene comes in from the right.
    let left = change_of(
        TransitionKind::Swipe {
            direction: Direction::Left,
            softness_px: 0,
        },
        1000,
    );
    let middle = left.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 1, 0), pixel(&first_scene(), 1, 0));
    assert_eq!(pixel(&middle, 2, 0), pixel(&second_scene(), 2, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&second_scene(), 3, 1));

    // Down: the new scene comes in from the top.
    let down = change_of(
        TransitionKind::Swipe {
            direction: Direction::Down,
            softness_px: 0,
        },
        1000,
    );
    let middle = down.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 0), pixel(&second_scene(), 3, 0));
    assert_eq!(pixel(&middle, 0, 1), pixel(&first_scene(), 0, 1));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 1));

    // Up: the new scene comes in from the bottom.
    let up = change_of(
        TransitionKind::Swipe {
            direction: Direction::Up,
            softness_px: 0,
        },
        1000,
    );
    let middle = up.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 0), pixel(&first_scene(), 3, 0));
    assert_eq!(pixel(&middle, 0, 1), pixel(&second_scene(), 0, 1));
    assert_eq!(pixel(&middle, 3, 1), pixel(&second_scene(), 3, 1));
}

/// The soft edge of the swipe blends the two scenes across its band.
#[test]
fn the_swipe_soft_edge_blends_across_its_band() {
    let change = change_of(
        TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: 2,
        },
        1000,
    );
    let middle = change.render(500);
    // The edge stands at three pixels; the band covers the third pixel.
    assert_eq!(
        pixel(&middle, 0, 0),
        pixel(&second_scene(), 0, 0),
        "the first pixel is fully the second scene"
    );
    assert_eq!(pixel(&middle, 1, 0), pixel(&second_scene(), 1, 0));
    assert_eq!(
        pixel(&middle, 2, 0),
        [30500, 26000, 3500, FULL_SCALE],
        "the pixel inside the band blends halfway"
    );
    assert_eq!(
        pixel(&middle, 3, 0),
        pixel(&first_scene(), 3, 0),
        "the pixel past the band keeps the first scene"
    );
}

// ---------------------------------------------------------------------------
// The slide
// ---------------------------------------------------------------------------

/// The slide splits the canvas between the two scenes at the middle, in all
/// four directions: the old scene is pushed out at the far side and the new
/// scene takes the side the travel starts at.
#[test]
fn the_slide_splits_the_canvas_between_the_two_scenes() {
    // To the right: the old scene is pushed out at the right edge; at the
    // middle the left half is the second scene, leading with its right side.
    let right = change_of(
        TransitionKind::Slide {
            direction: Direction::Right,
        },
        1000,
    );
    let middle = right.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 2, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 3, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 1, 1));

    // To the left: the old scene is pushed out at the left edge; the right
    // half is the second scene.
    let left = change_of(
        TransitionKind::Slide {
            direction: Direction::Left,
        },
        1000,
    );
    let middle = left.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&first_scene(), 2, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&first_scene(), 3, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&second_scene(), 1, 1));

    // Down: the new scene comes in from the top.
    let down = change_of(
        TransitionKind::Slide {
            direction: Direction::Down,
        },
        1000,
    );
    let middle = down.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 1));
    assert_eq!(pixel(&middle, 3, 0), pixel(&second_scene(), 3, 1));
    assert_eq!(pixel(&middle, 0, 1), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 0));

    // Up: the new scene comes in from the bottom.
    let up = change_of(
        TransitionKind::Slide {
            direction: Direction::Up,
        },
        1000,
    );
    let middle = up.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&first_scene(), 0, 1));
    assert_eq!(pixel(&middle, 3, 0), pixel(&first_scene(), 3, 1));
    assert_eq!(pixel(&middle, 0, 1), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&second_scene(), 3, 0));
}

// ---------------------------------------------------------------------------
// The luma matte wipe
// ---------------------------------------------------------------------------

/// The luma matte wipe reveals the second scene where the matte is dark.
#[test]
fn the_luma_wipe_reveals_where_the_matte_is_dark() {
    let change = change_of(
        TransitionKind::LumaWipe {
            matte: LumaMatte::Ramp(Direction::Right),
            softness_px: 0,
        },
        1000,
    );
    assert_eq!(change.render(0), first_scene());
    assert_eq!(change.render(1000), second_scene());
    // At the middle the threshold stands at the middle of the matte: the
    // dark half of the ramp shows the second scene.
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 1, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&first_scene(), 2, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 1));
}

/// The soft edge of the luma matte wipe blends the two scenes across the
/// threshold, by how far the matte is from it.
#[test]
fn the_luma_wipe_soft_edge_blends_across_the_threshold() {
    let change = change_of(
        TransitionKind::LumaWipe {
            matte: LumaMatte::Ramp(Direction::Right),
            softness_px: 3,
        },
        1000,
    );
    assert_eq!(
        change.render(0),
        first_scene(),
        "the first moment keeps the whole first scene"
    );
    assert_eq!(
        change.render(1000),
        second_scene(),
        "the last moment keeps the whole second scene"
    );
    // The threshold stands at the middle of the matte and the band is three
    // pixels wide. The first pixel is fully the second scene, the last is
    // fully the first, and the two in between blend by how far the matte is
    // from the threshold: the second column at thirteen eighteenths of the
    // second scene, the third at five eighteenths.
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 1, 0), [43567, 36667, 3722, FULL_SCALE]);
    assert_eq!(pixel(&middle, 2, 0), [17478, 15333, 3278, FULL_SCALE]);
    assert_eq!(pixel(&middle, 3, 0), pixel(&first_scene(), 3, 0));
}

/// The luma matte wipe follows a picture matte, of the size of the canvas
/// or sampled onto it one step at a time.
#[test]
fn the_luma_wipe_follows_a_picture_matte() {
    // A matte whose columns run from dark to bright, with grey in the
    // middle: the dark columns show the second scene at the middle, and
    // the grey column stands past the threshold.
    let matte = Picture::new(
        4,
        2,
        vec![
            0, 0, 0, FULL_SCALE, 0, 0, 0, FULL_SCALE, 32768, 32768, 32768, FULL_SCALE, 65535,
            65535, 65535, FULL_SCALE, 0, 0, 0, FULL_SCALE, 0, 0, 0, FULL_SCALE, 32768, 32768,
            32768, FULL_SCALE, 65535, 65535, 65535, FULL_SCALE,
        ],
    )
    .expect("the matte is whole");
    let change = change_of(
        TransitionKind::LumaWipe {
            matte: LumaMatte::Pattern(matte),
            softness_px: 0,
        },
        1000,
    );
    assert_eq!(change.render(0), first_scene());
    assert_eq!(change.render(1000), second_scene());
    let middle = change.render(500);
    assert_eq!(
        pixel(&middle, 0, 0),
        pixel(&second_scene(), 0, 0),
        "the dark column shows the second scene"
    );
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 1, 1));
    assert_eq!(
        pixel(&middle, 2, 0),
        pixel(&first_scene(), 2, 0),
        "the grey column stands past the threshold and keeps the first scene"
    );
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 1));

    // A matte of another size is sampled onto the canvas one step at a
    // time: each of its two pixels covers two columns.
    let small = Picture::new(
        2,
        1,
        vec![0, 0, 0, FULL_SCALE, 65535, 65535, 65535, FULL_SCALE],
    )
    .expect("the small matte is whole");
    let change = change_of(
        TransitionKind::LumaWipe {
            matte: LumaMatte::Pattern(small),
            softness_px: 0,
        },
        1000,
    );
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 1, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&first_scene(), 2, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 1));
}

// ---------------------------------------------------------------------------
// The fade into a color
// ---------------------------------------------------------------------------

/// The fade into a color dips the first scene into the color at the middle
/// of the change and lifts the color into the second scene.
#[test]
fn the_fade_to_color_dips_into_the_color_and_back() {
    let color = Color::from_rgb8(255, 0, 128);
    let change = change_of(TransitionKind::FadeToColor { color }, 1000);
    assert_eq!(change.render(0), first_scene());
    assert_eq!(change.render(1000), second_scene());
    // At the middle the picture is the color alone: two fifty-seven times
    // two hundred and fifty-five is sixty-five thousand five hundred and
    // thirty-five for the red, and one hundred and twenty-eight steps for
    // the blue.
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), [65535, 0, 32896, FULL_SCALE]);
    assert_eq!(pixel(&middle, 3, 1), [65535, 0, 32896, FULL_SCALE]);
    // A quarter of the way the dip is halfway: the first pixel is three
    // quarters first scene and one quarter color.
    let quarter = change.render(250);
    assert_eq!(pixel(&quarter, 0, 0), [33268, 1000, 17948, FULL_SCALE]);
    // Three quarters of the way the dip comes back up: the first pixel is
    // one quarter color and three quarters second scene.
    let three_quarters = change.render(750);
    assert_eq!(
        pixel(&three_quarters, 0, 0),
        [62768, 25000, 18448, FULL_SCALE]
    );
}

/// The opacity of the color sets how far the picture dips into it.
#[test]
fn the_fade_to_color_dips_only_as_far_as_the_color_is_opaque() {
    // A color of half opacity: the picture dips only halfway into it, and
    // the boundaries hold whatever the opacity.
    let color = Color::new(65535, 65535, 65535, 32768);
    let change = change_of(TransitionKind::FadeToColor { color }, 1000);
    let middle = change.render(500);
    assert_eq!(pixel(&middle, 0, 0), [33268, 33768, 34268, 49151]);
    assert_eq!(change.render(0), first_scene());
    assert_eq!(change.render(1000), second_scene());
}

// ---------------------------------------------------------------------------
// The stinger
// ---------------------------------------------------------------------------

/// The scene under the stinger clip changes at the transition point.
#[test]
fn the_stinger_changes_the_scene_under_its_clip_at_the_transition_point() {
    // A clip that covers only the middle of the canvas, so the scene under
    // it stays visible at the edges.
    let red = [65535u16, 0, 0, FULL_SCALE];
    let clip = StingerClip::new(
        vec![Picture::solid(
            2,
            2,
            Color::new(red[0], red[1], red[2], red[3]),
        )],
        1000,
    )
    .expect("the clip is whole");
    let stinger = StingerSettings::new(clip, 500, 0, 0, AudioPlan::Hold)
        .expect("the transition point stands inside the clip");
    let change = change_of(TransitionKind::Stinger { stinger }, 1000);

    // Before the transition point the scene under the clip is the first.
    let before = change.render(499);
    assert_eq!(pixel(&before, 0, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&before, 3, 1), pixel(&first_scene(), 3, 1));
    assert_eq!(pixel(&before, 1, 0), red);
    assert_eq!(pixel(&before, 2, 1), red);

    // At the transition point the scene under the clip is the second.
    let after = change.render(500);
    assert_eq!(pixel(&after, 0, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&after, 3, 1), pixel(&second_scene(), 3, 1));
    assert_eq!(pixel(&after, 1, 0), red);
    assert_eq!(pixel(&after, 2, 1), red);
}

/// The stinger clip blends over the scene by its own alpha, and by the
/// coverage of its envelope.
#[test]
fn the_stinger_clip_blends_over_the_scene_by_its_alpha() {
    // A clip of half-opaque grey.
    let half = [32768u16, 32768, 32768, 32768];
    let make_clip = || {
        StingerClip::new(
            vec![Picture::solid(
                4,
                2,
                Color::new(half[0], half[1], half[2], half[3]),
            )],
            1000,
        )
        .expect("the clip is whole")
    };
    let change = change_of(
        TransitionKind::Stinger {
            stinger: StingerSettings::new(make_clip(), 1000, 0, 0, AudioPlan::Hold)
                .expect("the transition point stands inside the clip"),
        },
        1000,
    );
    // The clip carries half its alpha over the first scene: the scene
    // shows through by half.
    let blended = change.render(500);
    assert_eq!(pixel(&blended, 0, 0), [16884, 17384, 17884, FULL_SCALE]);

    // With a fade in, the clip is covered only as far as its envelope has
    // lifted: at half coverage the blend is half again.
    let fading = change_of(
        TransitionKind::Stinger {
            stinger: StingerSettings::new(make_clip(), 1000, 250, 0, AudioPlan::Hold)
                .expect("the transition point stands inside the clip"),
        },
        1000,
    );
    let mid_fade = fading.render(125);
    assert_eq!(pixel(&mid_fade, 0, 0), [8942, 9692, 10442, FULL_SCALE]);
}

/// The envelope of the stinger clip lifts it over the first scene and
/// lowers it over the second, so the boundaries of the change show the
/// scenes alone.
#[test]
fn the_stinger_envelope_lifts_and_lowers_the_clip() {
    let clip = StingerClip::new(
        vec![
            Picture::solid(4, 2, Color::new(60000, 1000, 60000, FULL_SCALE)),
            Picture::solid(4, 2, Color::new(1000, 60000, 1000, FULL_SCALE)),
        ],
        500,
    )
    .expect("the clip is even");
    let stinger = StingerSettings::new(clip, 500, 250, 250, AudioPlan::Hold)
        .expect("the transition point stands inside the clip");
    let change = change_of(TransitionKind::Stinger { stinger }, 1000);
    // The first moment: the envelope has not lifted, the first scene shows.
    assert_eq!(change.render(0), first_scene());
    // The last moment: the envelope has fallen, the second scene shows.
    assert_eq!(change.render(1000), second_scene());
    // A quarter of the way in the clip is fully up over the first scene.
    let full_up = change.render(250);
    assert_eq!(pixel(&full_up, 0, 0), [60000, 1000, 60000, FULL_SCALE]);
    assert_eq!(pixel(&full_up, 3, 1), [60000, 1000, 60000, FULL_SCALE]);
    // Halfway up the fade in, the clip blends halfway over the first
    // scene: thirty thousand five hundred for the red of the first pixel.
    let half_up = change.render(125);
    assert_eq!(pixel(&half_up, 0, 0), [30500, 1500, 31500, FULL_SCALE]);
    // Halfway down the fade out, the clip blends halfway over the second
    // scene.
    let half_down = change.render(875);
    assert_eq!(pixel(&half_down, 0, 0), [30500, 55000, 2500, FULL_SCALE]);
}

/// The stinger and its clip refuse what they cannot hold.
#[test]
fn the_stinger_and_its_clip_refuse_what_they_cannot_hold() {
    let clip = StingerClip::new(
        vec![Picture::solid(2, 2, Color::new(0, 0, 0, FULL_SCALE))],
        500,
    )
    .expect("the clip is whole");
    // The transition point may stand at the end of the clip.
    assert!(StingerSettings::new(clip.clone(), 500, 0, 0, AudioPlan::Hold).is_ok());
    // Past the end of the clip it is refused.
    assert!(StingerSettings::new(clip.clone(), 501, 0, 0, AudioPlan::Hold).is_err());
    // A clip holds pictures, each for a time, all of one size.
    assert!(StingerClip::new(vec![], 33).is_err());
    assert!(StingerClip::new(
        vec![Picture::solid(1, 1, Color::new(0, 0, 0, FULL_SCALE))],
        0
    )
    .is_err());
    assert!(StingerClip::new(
        vec![
            Picture::solid(1, 1, Color::new(0, 0, 0, FULL_SCALE)),
            Picture::solid(2, 1, Color::new(0, 0, 0, FULL_SCALE)),
        ],
        33,
    )
    .is_err());
    // A long clip carries its length and holds its last picture.
    let long = StingerClip::new(
        vec![Picture::solid(1, 1, Color::new(0, 0, 0, FULL_SCALE)); 600],
        33,
    )
    .expect("the long clip is whole");
    assert_eq!(long.duration_ms(), 19800);
    assert_eq!(long.frame_index_at(0), 0);
    assert_eq!(long.frame_index_at(19799), 599);
    assert_eq!(
        long.frame_index_at(999999),
        599,
        "the last picture is held once the clip has run out"
    );
}

// ---------------------------------------------------------------------------
// The sound
// ---------------------------------------------------------------------------

/// The linear cross-fade moves the sound from the full outgoing side to the
/// full incoming side, and keeps the total gain.
#[test]
fn the_cross_fade_sound_moves_from_full_outgoing_to_full_incoming() {
    let plan = AudioPlan::CrossFade(AudioShape::Linear);
    assert_eq!(plan.gains(0, 1000), (FULL_SCALE, 0));
    assert_eq!(plan.gains(500, 1000), (32768, 32768));
    assert_eq!(plan.gains(1000, 1000), (0, FULL_SCALE));
    let mut previous_out = FULL_SCALE;
    let mut previous_in = 0u16;
    for elapsed in (0..=1000u64).step_by(25) {
        let (out, incoming) = plan.gains(elapsed, 1000);
        assert!(out <= previous_out, "the outgoing sound never rises");
        assert!(incoming >= previous_in, "the incoming sound never falls");
        let sum = out as u32 + incoming as u32;
        assert!(
            sum == FULL_SCALE as u32 || sum == FULL_SCALE as u32 + 1,
            "the linear cross-fade keeps the total gain"
        );
        previous_out = out;
        previous_in = incoming;
    }
}

/// The equal-power cross-fade keeps the two sides together at constant
/// power.
#[test]
fn the_equal_power_sound_keeps_its_power_across_the_crossing() {
    let plan = AudioPlan::CrossFade(AudioShape::EqualPower);
    assert_eq!(plan.gains(0, 1000), (FULL_SCALE, 0));
    assert_eq!(plan.gains(1000, 1000), (0, FULL_SCALE));
    // A quarter of the way: the two gains the crossing carries there, the
    // cosine and the sine of a quarter of the right angle.
    assert_eq!(plan.gains(250, 1000), (60546, 25079));
    let (out, incoming) = plan.gains(250, 1000);
    let power = out as u64 * out as u64 + incoming as u64 * incoming as u64;
    let full = FULL_SCALE as u64 * FULL_SCALE as u64;
    assert!(
        power.abs_diff(full) <= 131070,
        "the two sides carry constant power"
    );
    let mut previous = 0u16;
    for elapsed in (0..=1000u64).step_by(50) {
        let (_, incoming) = plan.gains(elapsed, 1000);
        assert!(incoming >= previous, "the incoming sound never falls");
        previous = incoming;
    }
}

/// The smooth cross-fade eases into and out of the crossing.
#[test]
fn the_smooth_sound_eases_across_the_crossing() {
    let plan = AudioPlan::CrossFade(AudioShape::Smooth);
    assert_eq!(plan.gains(0, 1000), (FULL_SCALE, 0));
    assert_eq!(plan.gains(500, 1000), (32768, 32768));
    assert_eq!(plan.gains(1000, 1000), (0, FULL_SCALE));
    let mut previous_out = FULL_SCALE;
    let mut previous_in = 0u16;
    for elapsed in (0..=1000u64).step_by(50) {
        let (out, incoming) = plan.gains(elapsed, 1000);
        assert!(out <= previous_out, "the outgoing sound never rises");
        assert!(incoming >= previous_in, "the incoming sound never falls");
        previous_out = out;
        previous_in = incoming;
    }
}

/// The fade-out-fade-in plan falls to silence between the two steps and
/// rises again after them.
#[test]
fn the_fade_out_fade_in_sound_falls_to_silence_and_rises_again() {
    let plan = AudioPlan::FadeOutFadeIn {
        shape: AudioShape::Linear,
        fade_out_ms: 400,
        fade_in_ms: 300,
    };
    assert_eq!(plan.gains(0, 1000), (FULL_SCALE, 0));
    assert_eq!(
        plan.gains(200, 1000),
        (32768, 0),
        "halfway down the fade out"
    );
    assert_eq!(
        plan.gains(400, 1000),
        (0, 0),
        "the sound is silent between the two steps"
    );
    assert_eq!(plan.gains(550, 1000), (0, 32768), "halfway up the fade in");
    assert_eq!(
        plan.gains(700, 1000),
        (0, FULL_SCALE),
        "the fade in has ended"
    );
    assert_eq!(plan.gains(1000, 1000), (0, FULL_SCALE));
}

/// The hold plan never moves the sound.
#[test]
fn the_hold_sound_never_moves() {
    assert_eq!(AudioPlan::default(), AudioPlan::Hold);
    assert_eq!(AudioPlan::Hold.gains(0, 1000), (FULL_SCALE, FULL_SCALE));
    assert_eq!(AudioPlan::Hold.gains(500, 1000), (FULL_SCALE, FULL_SCALE));
    assert_eq!(AudioPlan::Hold.gains(1000, 1000), (FULL_SCALE, FULL_SCALE));
}

/// The engine carries the plan of the stinger, and leaves the sound alone
/// when there is no stinger.
#[test]
fn the_engine_carries_the_stinger_sound_plan() {
    let clip =
        StingerClip::new(vec![first_scene(), second_scene()], 500).expect("the clip is even");
    let stinger = StingerSettings::new(clip, 500, 0, 0, AudioPlan::CrossFade(AudioShape::Linear))
        .expect("the transition point stands inside the clip");
    let change = change_of(TransitionKind::Stinger { stinger }, 1000);
    assert_eq!(change.audio_gains(0), (FULL_SCALE, 0));
    assert_eq!(change.audio_gains(500), (32768, 32768));
    assert_eq!(change.audio_gains(1000), (0, FULL_SCALE));

    let plain = change_of(TransitionKind::CrossFade, 1000);
    assert_eq!(
        plain.audio_gains(500),
        (FULL_SCALE, FULL_SCALE),
        "a change without a stinger leaves both sides at full"
    );
}

// ---------------------------------------------------------------------------
// The bounds the module does not set
// ---------------------------------------------------------------------------

/// The engine holds no cap on the length of a change or on the number of
/// presets: a change a trillion milliseconds long, a change as long as the
/// clock carries, and a library of a thousand presets.
#[test]
fn the_engine_holds_no_cap_on_length_or_presets() {
    // A change a trillion milliseconds long still blends at its middle.
    let slow = change_of(TransitionKind::CrossFade, 1_000_000_000_000);
    assert_eq!(
        slow.render(500_000_000_000),
        uniform([30500, 26000, 3500, FULL_SCALE])
    );
    assert_eq!(slow.render(1_000_000_000_000), second_scene());

    // A change as long as the clock carries.
    let longest = change_of(TransitionKind::CrossFade, u64::MAX);
    assert_eq!(longest.render(u64::MAX), second_scene());
    assert_eq!(longest.progress(u64::MAX), 1.0);

    // A library of a thousand presets, each with its own length.
    let mut library = PresetLibrary::new();
    assert!(library.is_empty());
    for index in 0..1000u32 {
        library
            .define(
                &format!("scene change {index}"),
                Transition::new(TransitionKind::CrossFade, index as u64 + 1),
            )
            .expect("the preset is named");
    }
    assert_eq!(library.len(), 1000);
    for index in 0..1000u32 {
        assert!(
            library.get(&format!("scene change {index}")).is_some(),
            "the library holds every preset"
        );
    }
    assert_eq!(library.names().len(), 1000);

    // Defining under a held name replaces it; taking a preset out leaves
    // the rest.
    library
        .define("scene change 0", Transition::new(TransitionKind::Cut, 0))
        .expect("the preset is named");
    assert_eq!(
        library
            .get("scene change 0")
            .expect("the preset is held")
            .kind,
        TransitionKind::Cut
    );
    assert_eq!(library.len(), 1000);
    assert!(library.remove("scene change 0").is_some());
    assert!(library.get("scene change 0").is_none());
    assert_eq!(library.len(), 999);
    assert_eq!(library.names().first().copied(), Some("scene change 1"));
}

// ---------------------------------------------------------------------------
// The pictures
// ---------------------------------------------------------------------------

/// The eight-bit scale sits exactly on the sixteen-bit one: every step
/// lifts to its wide step and comes back down to it.
#[test]
fn the_pictures_lift_and_lower_without_losing_a_step() {
    let bytes: Vec<u8> = (0..256u32).map(|step| step as u8).collect();
    let picture = Picture::from_rgba8(64, 1, &bytes).expect("the picture is whole");
    for index in 0..64usize {
        assert_eq!(
            picture.pixel(index as u32, 0).expect("the pixel is inside")[0],
            (bytes[index * 4] as u16) * 257,
            "every eight-bit step lifts to its wide step"
        );
    }
    assert_eq!(picture.to_rgba8(), bytes, "every step comes back down");

    // The color round-trips the same way.
    let color = Color::from_rgba8([12, 200, 7, 255]);
    assert_eq!(color.to_rgba8(), [12, 200, 7, 255]);
    assert_eq!(
        Color::from_rgb8(255, 0, 128).rgba,
        [65535, 0, 32896, FULL_SCALE]
    );

    // The sampling keeps every step: each pixel of the small picture
    // covers a block of the large one.
    let mut small = Picture::new(
        2,
        1,
        vec![1000, 2000, 3000, FULL_SCALE, 60000, 50000, 4000, FULL_SCALE],
    )
    .expect("the small picture is whole");
    let large = small.resize_nearest(4, 2);
    assert_eq!(pixel(&large, 0, 0), [1000, 2000, 3000, FULL_SCALE]);
    assert_eq!(pixel(&large, 1, 1), [1000, 2000, 3000, FULL_SCALE]);
    assert_eq!(pixel(&large, 2, 0), [60000, 50000, 4000, FULL_SCALE]);
    assert_eq!(pixel(&large, 3, 1), [60000, 50000, 4000, FULL_SCALE]);

    // The pixel accessors hold the picture's bounds.
    assert!(small.pixel(2, 0).is_none());
    assert!(small.put_pixel(0, 1, [0; 4]).is_err());
}

/// The stored names round-trip, for the directions, the shapes and the
/// kinds of change.
#[test]
fn the_stored_names_round_trip() {
    for direction in [
        Direction::Right,
        Direction::Left,
        Direction::Down,
        Direction::Up,
    ] {
        assert_eq!(Direction::parse(direction.name()), Some(direction));
    }
    assert_eq!(Direction::parse("diagonal"), None);
    assert!(Direction::Right.is_horizontal());
    assert!(Direction::Left.is_horizontal());
    assert!(!Direction::Down.is_horizontal());
    assert!(!Direction::Up.is_horizontal());

    for shape in [
        AudioShape::Linear,
        AudioShape::EqualPower,
        AudioShape::Smooth,
    ] {
        assert_eq!(AudioShape::parse(shape.name()), Some(shape));
    }
    assert_eq!(AudioShape::parse("sawtooth"), None);

    let clip = StingerClip::new(
        vec![Picture::solid(1, 1, Color::new(0, 0, 0, FULL_SCALE))],
        10,
    )
    .expect("the clip is whole");
    let stinger = TransitionKind::Stinger {
        stinger: StingerSettings::new(clip, 0, 0, 0, AudioPlan::Hold).expect("the point stands"),
    };
    let names = [
        (TransitionKind::Cut, "cut"),
        (TransitionKind::CrossFade, "cross_fade"),
        (
            TransitionKind::Swipe {
                direction: Direction::Right,
                softness_px: 0,
            },
            "swipe",
        ),
        (
            TransitionKind::Slide {
                direction: Direction::Up,
            },
            "slide",
        ),
        (
            TransitionKind::LumaWipe {
                matte: LumaMatte::Ramp(Direction::Right),
                softness_px: 0,
            },
            "luma_wipe",
        ),
        (
            TransitionKind::FadeToColor {
                color: Color::from_rgb8(0, 0, 0),
            },
            "fade_to_color",
        ),
        (stinger, "stinger"),
    ];
    for (kind, name) in names {
        assert_eq!(kind.name(), name);
    }
}

/// The module refuses the changes of scene and the pictures it cannot hold.
#[test]
fn the_module_refuses_scenes_it_cannot_blend() {
    // The two scenes must match.
    let other = Picture::solid(2, 2, Color::new(0, 0, 0, FULL_SCALE));
    assert!(SceneChange::new(
        first_scene(),
        other,
        Transition::new(TransitionKind::Cut, 0)
    )
    .is_err());
    // A picture carries four samples per pixel.
    assert!(Picture::new(4, 2, vec![0u16; 31]).is_err());
    assert!(Picture::from_rgba8(4, 2, &[0u8; 33]).is_err());
    // A preset is named.
    let mut library = PresetLibrary::new();
    assert!(library
        .define("", Transition::new(TransitionKind::Cut, 0))
        .is_err());
}

#[test]
fn video_time_base_and_manual_retiming_keep_the_last_picture_inside_the_clip() {
    let green = Picture::from_rgba8(1, 1, &[0, 255, 0, 255]).unwrap();
    let mut clip = StingerClip::video(vec![green; 30], (30_000, 1001)).unwrap();
    assert_eq!(clip.duration_ms(), 1001);
    assert_eq!(clip.frame_index_at(33), 0);
    assert_eq!(clip.frame_index_at(34), 1);
    assert_eq!(clip.frame_index_at(500), 14);
    assert_eq!(clip.frame_index_at(501), 15);
    assert_eq!(clip.frame_index_at(1000), 29);
    assert!(clip.set_duration(0).is_err());
    clip.set_duration(240).unwrap();
    assert_eq!(clip.frame_index_at(8), 1);
    assert_eq!(clip.frame_index_at(239), 29);
    let audio = AudioPlan::Switch { point_ms: 117 };
    assert_eq!(audio.gains_at(116.999, 240), (FULL_SCALE, 0));
    assert_eq!(audio.gains_at(117.0, 240), (0, FULL_SCALE));
    let stinger = StingerSettings::new(clip, 117, 0, 0, audio).unwrap();
    let change = change_of(TransitionKind::Stinger { stinger }, 300);
    assert_eq!(
        pixel(&change.render(239), 3, 1),
        [0, FULL_SCALE, 0, FULL_SCALE]
    );
    assert_eq!(change.render(240), second_scene());
    assert_eq!(change.render(u64::MAX), second_scene());
}

#[test]
fn live_bgra_and_wide_picture_compositors_agree_across_uneven_worker_bands() {
    let (w, h) = (331, 203);
    let bgra = |mut rgba: Vec<u8>| {
        for p in rgba.chunks_exact_mut(4) {
            p.swap(0, 2);
        }
        rgba
    };
    let a = Picture::from_rgba8(w, h, &[23, 10, 41, 200].repeat((w * h) as usize)).unwrap();
    let b = Picture::from_rgba8(w, h, &[230, 15, 189, 128].repeat((w * h) as usize)).unwrap();
    let from = bgra(a.to_rgba8());
    let to = bgra(b.to_rgba8());
    let clip = StingerClip::video(
        vec![Picture::from_rgba8(1, 1, &[1, 2, 3, 174]).unwrap()],
        (2, 1),
    )
    .unwrap();
    let stinger = StingerSettings::new(clip, 250, 175, 150, AudioPlan::Hold).unwrap();
    for kind in [
        TransitionKind::CrossFade,
        TransitionKind::FadeToColor {
            color: Color::from_rgb8(170, 0, 89),
        },
        TransitionKind::Swipe {
            direction: Direction::Up,
            softness_px: 37,
        },
        TransitionKind::Slide {
            direction: Direction::Down,
        },
        TransitionKind::LumaWipe {
            matte: LumaMatte::Ramp(Direction::Left),
            softness_px: 42,
        },
        TransitionKind::Stinger { stinger },
    ] {
        let effect = Transition::new(kind, 500);
        let change = SceneChange::new(a.clone(), b.clone(), effect.clone()).unwrap();
        assert!(effect.render_bgra(w, h, &from[4..], &to, 125).is_err());
        for at in [125, 333, 500] {
            let live = effect.render_bgra(w, h, &from, &to, at).unwrap();
            let expected = bgra(change.render(at).to_rgba8());
            assert!(live == expected, "{} at {at} ms", effect.kind.name());
        }
    }
}
