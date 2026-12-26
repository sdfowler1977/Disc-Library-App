//! The scene transition engine, proved at its boundaries: the first moment
//! of every change shows the first scene, the last moment shows the second,
//! the middle of every change blends the two, and the sound follows the
//! plan the stinger carries.

#[path = "../src/scene_transitions.rs"]
mod scene_transitions;

use scene_transitions::{
    AudioPlan, AudioShape, Color, Direction, Easing, FULL_SCALE, LumaMatte, MORPH_DEFAULT_PEAK_ZOOM,
    Picture, PresetLibrary, SceneChange, StingerClip, StingerSettings, TrackMatte, TrackMatteMode,
    Transition, TransitionKind,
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
            samples.extend_from_slice(&[(1000 + 100 * x) as u16, (2000 + 100 * y) as u16, 3000, FULL_SCALE]);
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
            samples.extend_from_slice(&[(60000 - 100 * x) as u16, (50000 - 100 * y) as u16, 4000, FULL_SCALE]);
        }
    }
    Picture::new(4, 2, samples).unwrap()
}

/// The change between the two scenes, of the given kind and length.
fn change_of(kind: TransitionKind, duration_ms: u64) -> SceneChange {
    SceneChange::new(first_scene(), second_scene(), Transition::new(kind, duration_ms))
        .expect("the two scenes match")
}

/// The pixel of a picture, unwrapped: every pixel read here is inside it.
fn pixel(picture: &Picture, x: u32, y: u32) -> [u16; 4] {
    picture.pixel(x, y).expect("the pixel is inside the picture")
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
    assert_eq!(change.progress(0), 1.0, "a cut stands complete at its start");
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
        (TransitionKind::Slide { direction: Direction::Right }, 1000),
        (TransitionKind::Slide { direction: Direction::Left }, 1000),
        (TransitionKind::Slide { direction: Direction::Down }, 1000),
        (TransitionKind::Slide { direction: Direction::Up }, 1000),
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
                            FULL_SCALE, 65535, 65535, 65535, FULL_SCALE, 0, 0, 0, FULL_SCALE,
                            0, 0, 0, FULL_SCALE, 32768, 32768, 32768, FULL_SCALE, 65535,
                            65535, 65535, FULL_SCALE,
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
    assert_eq!(change.progress(1500), 1.0, "a moment after the end stands at one");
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
    let right = change_of(TransitionKind::Slide { direction: Direction::Right }, 1000);
    let middle = right.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 2, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&second_scene(), 3, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 1, 1));

    // To the left: the old scene is pushed out at the left edge; the right
    // half is the second scene.
    let left = change_of(TransitionKind::Slide { direction: Direction::Left }, 1000);
    let middle = left.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&first_scene(), 2, 0));
    assert_eq!(pixel(&middle, 1, 1), pixel(&first_scene(), 3, 1));
    assert_eq!(pixel(&middle, 2, 0), pixel(&second_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&second_scene(), 1, 1));

    // Down: the new scene comes in from the top.
    let down = change_of(TransitionKind::Slide { direction: Direction::Down }, 1000);
    let middle = down.render(500);
    assert_eq!(pixel(&middle, 0, 0), pixel(&second_scene(), 0, 1));
    assert_eq!(pixel(&middle, 3, 0), pixel(&second_scene(), 3, 1));
    assert_eq!(pixel(&middle, 0, 1), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&middle, 3, 1), pixel(&first_scene(), 3, 0));

    // Up: the new scene comes in from the bottom.
    let up = change_of(TransitionKind::Slide { direction: Direction::Up }, 1000);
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
    assert_eq!(change.render(0), first_scene(), "the first moment keeps the whole first scene");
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
    assert_eq!(pixel(&three_quarters, 0, 0), [62768, 25000, 18448, FULL_SCALE]);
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
        vec![Picture::solid(2, 2, Color::new(red[0], red[1], red[2], red[3]))],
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
            vec![Picture::solid(4, 2, Color::new(half[0], half[1], half[2], half[3]))],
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
    assert!(
        StingerClip::new(vec![Picture::solid(1, 1, Color::new(0, 0, 0, FULL_SCALE))], 0).is_err()
    );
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
    assert_eq!(plan.gains(200, 1000), (32768, 0), "halfway down the fade out");
    assert_eq!(plan.gains(400, 1000), (0, 0), "the sound is silent between the two steps");
    assert_eq!(plan.gains(550, 1000), (0, 32768), "halfway up the fade in");
    assert_eq!(plan.gains(700, 1000), (0, FULL_SCALE), "the fade in has ended");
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
    let clip = StingerClip::new(vec![first_scene(), second_scene()], 500)
        .expect("the clip is even");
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
    assert_eq!(library.get("scene change 0").expect("the preset is held").kind, TransitionKind::Cut);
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
    assert_eq!(Color::from_rgb8(255, 0, 128).rgba, [65535, 0, 32896, FULL_SCALE]);

    // The sampling keeps every step: each pixel of the small picture
    // covers a block of the large one.
    let mut small = Picture::new(
        2,
        1,
        vec![
            1000, 2000, 3000, FULL_SCALE, 60000, 50000, 4000, FULL_SCALE,
        ],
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
    for direction in [Direction::Right, Direction::Left, Direction::Down, Direction::Up] {
        assert_eq!(Direction::parse(direction.name()), Some(direction));
    }
    assert_eq!(Direction::parse("diagonal"), None);
    assert!(Direction::Right.is_horizontal());
    assert!(Direction::Left.is_horizontal());
    assert!(!Direction::Down.is_horizontal());
    assert!(!Direction::Up.is_horizontal());

    for shape in [AudioShape::Linear, AudioShape::EqualPower, AudioShape::Smooth] {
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
        (TransitionKind::Slide { direction: Direction::Up }, "slide"),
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
    assert!(SceneChange::new(first_scene(), other, Transition::new(TransitionKind::Cut, 0)).is_err());
    // A picture carries four samples per pixel.
    assert!(Picture::new(4, 2, vec![0u16; 31]).is_err());
    assert!(Picture::from_rgba8(4, 2, &[0u8; 33]).is_err());
    // A preset is named.
    let mut library = PresetLibrary::new();
    assert!(library.define("", Transition::new(TransitionKind::Cut, 0)).is_err());
}

// ---------------------------------------------------------------------------
// The names, the pace and the extra kinds of the program
// ---------------------------------------------------------------------------

/// Every name the program stores a kind under names it, and every alias
/// the program answers to names it; a name that names no kind is refused.
/// The stinger names nothing, because a stinger carries a clip and a name
/// does not hold one.
#[test]
fn the_stored_names_of_kinds_round_trip() {
    assert_eq!(TransitionKind::parse("cut"), Some(TransitionKind::Cut));
    assert_eq!(
        TransitionKind::parse("cross_fade"),
        Some(TransitionKind::CrossFade)
    );
    assert_eq!(TransitionKind::parse("fade"), Some(TransitionKind::CrossFade));
    assert_eq!(
        TransitionKind::parse("dissolve"),
        Some(TransitionKind::CrossFade)
    );
    assert_eq!(
        TransitionKind::parse("swipe"),
        Some(TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: 0
        })
    );
    assert_eq!(
        TransitionKind::parse("slide"),
        Some(TransitionKind::Slide {
            direction: Direction::Right
        })
    );
    assert_eq!(
        TransitionKind::parse("luma_wipe"),
        Some(TransitionKind::LumaWipe {
            matte: LumaMatte::Ramp(Direction::Right),
            softness_px: 0
        })
    );
    assert_eq!(
        TransitionKind::parse("fade_to_color"),
        Some(TransitionKind::FadeToColor {
            color: Color::from_rgb8(0, 0, 0)
        })
    );
    assert_eq!(
        TransitionKind::parse("morph"),
        Some(TransitionKind::Morph {
            peak_zoom: MORPH_DEFAULT_PEAK_ZOOM
        })
    );
    assert_eq!(
        TransitionKind::parse("cross_dissolve"),
        Some(TransitionKind::Morph {
            peak_zoom: MORPH_DEFAULT_PEAK_ZOOM
        })
    );
    assert_eq!(
        TransitionKind::parse("stinger"),
        None,
        "a stinger carries a clip, which a name does not hold"
    );
    assert_eq!(TransitionKind::parse("dip to black"), None);
    assert_eq!(TransitionKind::parse(""), None);

    // Every kind the program holds answers its own name.
    let held = [
        TransitionKind::Cut,
        TransitionKind::CrossFade,
        TransitionKind::Swipe {
            direction: Direction::Right,
            softness_px: 0,
        },
        TransitionKind::Slide {
            direction: Direction::Right,
        },
        TransitionKind::LumaWipe {
            matte: LumaMatte::Ramp(Direction::Right),
            softness_px: 0,
        },
        TransitionKind::FadeToColor {
            color: Color::from_rgb8(0, 0, 0),
        },
        TransitionKind::Morph {
            peak_zoom: MORPH_DEFAULT_PEAK_ZOOM,
        },
    ];
    for kind in held {
        assert_eq!(TransitionKind::parse(kind.name()), Some(kind));
    }
}

/// Every easing name names an easing, and every easing stands at its ends:
/// the easing moves the pace of the change between its ends, never the ends
/// themselves. Each pace moves forwards and never backwards.
#[test]
fn the_easings_move_the_pace_and_never_the_ends() {
    let easings = [
        Easing::Linear,
        Easing::EaseIn,
        Easing::EaseOut,
        Easing::EaseInOut,
    ];
    for easing in easings {
        assert_eq!(Easing::parse(easing.name()), Some(easing));
        assert_eq!(easing.apply(0.0), 0.0, "{} stands at zero", easing.name());
        assert_eq!(easing.apply(1.0), 1.0, "{} stands at one", easing.name());
        assert_eq!(
            easing.apply(-0.5),
            0.0,
            "{} holds zero before the start",
            easing.name()
        );
        assert_eq!(
            easing.apply(1.5),
            1.0,
            "{} holds one after the end",
            easing.name()
        );
        let mut previous = 0.0;
        for index in 1..=100u32 {
            let next = easing.apply(index as f64 / 100.0);
            assert!(
                next >= previous,
                "{} never moves backwards",
                easing.name()
            );
            previous = next;
        }
    }
    assert_eq!(Easing::parse("ease-in"), None);
    assert_eq!(Easing::parse("smooth"), None);

    // The pace of each curve: the accelerating one lags at the middle, the
    // decelerating one leads at it, and the in-and-out one stands on it.
    assert!(Easing::EaseIn.apply(0.5) < 0.5);
    assert!(Easing::EaseOut.apply(0.5) > 0.5);
    assert_eq!(Easing::EaseInOut.apply(0.5), 0.5);

    // The in-and-out curve is symmetric about the middle of the change, and
    // the accelerating curve mirrors the decelerating one.
    for index in 1..100u32 {
        let t = index as f64 / 100.0;
        assert!(
            (Easing::EaseInOut.apply(t) + Easing::EaseInOut.apply(1.0 - t) - 1.0).abs() < 1e-9,
            "the in-and-out curve mirrors itself about the middle"
        );
        assert!(
            (Easing::EaseIn.apply(t) - (1.0 - Easing::EaseOut.apply(1.0 - t))).abs() < 1e-9,
            "the accelerating curve mirrors the decelerating one"
        );
    }
}

/// The easing moves the progress of the change between its ends: the change
/// with an easing stands at the same ends as the constant-pace one, and the
/// middle of the change moves with the pace.
#[test]
fn the_easing_moves_the_progress_between_the_ends() {
    let constant = change_of(TransitionKind::CrossFade, 1000);
    let eased = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::with_easing(TransitionKind::CrossFade, 1000, Easing::EaseIn),
    )
    .expect("the two scenes match");
    assert_eq!(eased.duration_ms(), constant.duration_ms());
    assert_eq!(eased.progress(0), constant.progress(0));
    assert_eq!(eased.progress(1000), constant.progress(1000));
    assert!(
        eased.progress(500) < constant.progress(500),
        "the accelerating change lags at the middle"
    );

    // The rendering follows the eased progress: at the middle of the
    // accelerated change the first scene still carries the pixel, and the
    // pixel sits between the two scenes.
    let plain = pixel(&constant.render(500), 0, 0);
    let slow = pixel(&eased.render(500), 0, 0);
    let first = pixel(&first_scene(), 0, 0);
    let second = pixel(&second_scene(), 0, 0);
    assert_eq!(first[0], 1000);
    assert_eq!(second[0], 60000);
    assert_eq!(plain[0], 30500, "the constant pace meets at the middle");
    assert_eq!(slow[0], 15750, "the accelerated pace lags behind");
    assert!(slow[0] > first[0] && slow[0] < second[0]);
}

/// The morph dissolve stands exact at its ends whatever the peak it
/// carries, and the middle of the change is sampled through the zoom the
/// peak stands at. A zoom that is not a zoom is refused.
#[test]
fn the_morph_stands_exact_at_its_ends_and_peaks_at_the_middle() {
    let gentle = change_of(
        TransitionKind::Morph {
            peak_zoom: MORPH_DEFAULT_PEAK_ZOOM,
        },
        1000,
    );
    assert_eq!(
        gentle.render(0),
        first_scene(),
        "the first moment keeps the first scene"
    );
    assert_eq!(
        gentle.render(1000),
        second_scene(),
        "the last moment keeps the second scene"
    );
    assert_eq!(gentle.duration_ms(), 1000);

    // A steeper peak stands at the same ends, and the change refuses a
    // zoom that is not a zoom.
    let steep = change_of(TransitionKind::Morph { peak_zoom: 3.0 }, 1000);
    assert_eq!(steep.render(0), first_scene());
    assert_eq!(steep.render(1000), second_scene());
    for peak in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert!(
            SceneChange::new(
                first_scene(),
                second_scene(),
                Transition::new(TransitionKind::Morph { peak_zoom: peak }, 1000)
            )
            .is_err(),
            "a peak of {peak} is not a zoom"
        );
    }

    // The zoom moves the sampling: at a quarter of the change the far edge
    // of the steep morph samples nearer the centre than the flat one does.
    let flat = pixel(&change_of(TransitionKind::Morph { peak_zoom: 1.0 }, 1000).render(250), 3, 0);
    let zoomed = pixel(&steep.render(250), 3, 0);
    assert_ne!(
        flat[0], zoomed[0],
        "the zoom moves the sample of the far edge"
    );
    // Both frames sit between the two scenes at the sampled pixel.
    assert!(zoomed[0] > pixel(&first_scene(), 3, 0)[0]);
    assert!(zoomed[0] < pixel(&second_scene(), 3, 0)[0]);
}

/// The stinger carries a track matte: the builder holds it on the settings,
/// and the clip is revealed through the matte instead of standing whole
/// over the change. The ramp shows the clip at the edge the travel starts
/// at and holds it back at the far edge; a matte of light holds the clip
/// back everywhere.
#[test]
fn the_stinger_carries_a_track_matte() {
    let clip = StingerClip::new(
        vec![Picture::solid(
            4,
            2,
            Color::new(60000, 60000, 60000, FULL_SCALE),
        )],
        1000,
    )
    .expect("the clip is whole");
    let plain = StingerSettings::new(clip.clone(), 500, 250, 250, AudioPlan::Hold)
        .expect("the transition point stands inside the clip");
    let ramped = plain
        .clone()
        .with_track_matte(TrackMatte::Ramp {
            direction: Direction::Right,
            softness_px: 0,
        });
    assert!(matches!(ramped.matte, Some(TrackMatte::Ramp { .. })));
    let patterned = plain.clone().with_track_matte(TrackMatte::Pattern {
        picture: Picture::solid(
            4,
            2,
            Color::new(FULL_SCALE, FULL_SCALE, FULL_SCALE, FULL_SCALE),
        ),
        softness_px: 0,
    });
    assert!(matches!(patterned.matte, Some(TrackMatte::Pattern { .. })));

    // At a quarter of the fade-in the clip stands at half coverage over the
    // first scene. Without a matte the clip covers the whole canvas; under
    // the ramp the far edge still shows the scene alone, and under the
    // matte of light the whole canvas does.
    let of = |settings: StingerSettings| {
        SceneChange::new(
            first_scene(),
            second_scene(),
            Transition::new(TransitionKind::Stinger { stinger: settings }, 0),
        )
        .expect("the two scenes match")
        .render(125)
    };
    let covered = of(plain);
    let ramp_gated = of(ramped);
    let light_gated = of(patterned);
    let scene = first_scene();
    assert_ne!(
        pixel(&covered, 3, 0),
        pixel(&scene, 3, 0),
        "the clip stands whole over the change without a matte"
    );
    assert_eq!(
        pixel(&ramp_gated, 3, 0),
        pixel(&scene, 3, 0),
        "the ramp holds the clip back at the far edge"
    );
    assert_ne!(
        pixel(&ramp_gated, 0, 0),
        pixel(&scene, 0, 0),
        "the ramp lets the clip through at the edge the travel starts at"
    );
    assert_eq!(
        light_gated, scene,
        "a matte of light holds the clip back everywhere"
    );
}

/// Easing drives stinger playback, coverage, transition point, and audio gains
/// rather than being silently ignored.
#[test]
fn the_stinger_easing_moves_coverage_transition_point_and_audio_gains() {
    let f0 = Picture::solid(4, 2, Color::new(10000, 10000, 10000, FULL_SCALE));
    let f1 = Picture::solid(4, 2, Color::new(30000, 30000, 30000, FULL_SCALE));
    let f2 = Picture::solid(4, 2, Color::new(50000, 50000, 50000, FULL_SCALE));
    let clip = StingerClip::new(vec![f0, f1, f2], 400).expect("clip");
    let stinger = StingerSettings::new(
        clip,
        600,
        300,
        300,
        AudioPlan::CrossFade(AudioShape::Linear),
    )
    .expect("settings");

    let build = |easing: Easing| {
        SceneChange::new(
            first_scene(),
            second_scene(),
            Transition::with_easing(
                TransitionKind::Stinger {
                    stinger: stinger.clone(),
                },
                0,
                easing,
            ),
        )
        .expect("change")
    };
    let linear = build(Easing::Linear);
    let ease_in = build(Easing::EaseIn);
    let ease_out = build(Easing::EaseOut);

    // At 600ms (midpoint of 1200ms clip): EaseIn maps to 300ms (still in first half),
    // Linear maps to 600ms (transition point), EaseOut maps to 900ms (second half).
    let g_lin = linear.audio_gains(600);
    let g_in = ease_in.audio_gains(600);
    let g_out = ease_out.audio_gains(600);
    assert!(g_in.0 > g_lin.0, "EaseIn lags behind linear audio fade");
    assert!(g_out.1 > g_lin.1, "EaseOut leads ahead of linear audio fade");

    // Visual frames at 150ms differ because EaseIn and EaseOut remap coverage and clip time.
    let p_in = pixel(&ease_in.render(150), 0, 0)[0];
    let p_lin = pixel(&linear.render(150), 0, 0)[0];
    let p_out = pixel(&ease_out.render(150), 0, 0)[0];
    assert!(
        p_in != p_lin && p_out != p_lin,
        "stinger easing must change mid-transition rendering: in={p_in}, lin={p_lin}, out={p_out}"
    );
    // Endpoints remain exact regardless of easing.
    assert_eq!(ease_in.render(0), first_scene());
    assert_eq!(ease_in.render(1200), second_scene());
    assert_eq!(ease_out.render(0), first_scene());
    assert_eq!(ease_out.render(1200), second_scene());
}

/// OBS-style animated track-matte stingers (separate matte clip, side-by-side,
/// and stacked layouts, both luma and alpha modes, plus inversion) drive the
/// pixel-by-pixel reveal from scene A to scene B while compositing the overlay.
#[test]
fn the_animated_track_matte_stinger_reveals_scene_b_pixel_by_pixel() {
    // 4x2 matte frame: left 2 columns black (0 -> scene A), right 2 columns white (FULL_SCALE -> scene B).
    let mut matte_samples = Vec::with_capacity(4 * 2 * 4);
    for _y in 0..2 {
        for x in 0..4 {
            let v = if x < 2 { 0 } else { FULL_SCALE };
            matte_samples.extend_from_slice(&[v, v, v, v]);
        }
    }
    let matte_frame = Picture::new(4, 2, matte_samples).expect("matte frame");
    // Transparent stinger overlay so we directly observe the matte-driven A->B scene split.
    let transparent_overlay = Picture::solid(4, 2, Color::new(0, 0, 0, 0));
    let clip = StingerClip::new(vec![transparent_overlay.clone()], 1000).expect("clip");
    let matte_clip = StingerClip::new(vec![matte_frame.clone()], 1000).expect("matte clip");

    let settings = StingerSettings::new(clip, 500, 0, 0, AudioPlan::Hold)
        .expect("settings")
        .with_track_matte(TrackMatte::Animated {
            clip: matte_clip.clone(),
            mode: TrackMatteMode::Luma,
            invert: false,
        });
    let change = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(TransitionKind::Stinger { stinger: settings }, 0),
    )
    .expect("change");
    let mid = change.render(500);
    assert_eq!(pixel(&mid, 0, 0), pixel(&first_scene(), 0, 0), "black matte pixel keeps scene A");
    assert_eq!(pixel(&mid, 3, 0), pixel(&second_scene(), 3, 0), "white matte pixel reveals scene B");

    // Inverted alpha matte swaps the left/right reveal.
    let inv_settings = StingerSettings::new(
        StingerClip::new(vec![transparent_overlay.clone()], 1000).unwrap(),
        500,
        0,
        0,
        AudioPlan::Hold,
    )
    .unwrap()
    .with_track_matte(TrackMatte::Animated {
        clip: matte_clip,
        mode: TrackMatteMode::Alpha,
        invert: true,
    });
    let inv_mid = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(TransitionKind::Stinger { stinger: inv_settings }, 0),
    )
    .unwrap()
    .render(500);
    assert_eq!(pixel(&inv_mid, 0, 0), pixel(&second_scene(), 0, 0), "inverted matte reveals scene B on left");
    assert_eq!(pixel(&inv_mid, 3, 0), pixel(&first_scene(), 3, 0), "inverted matte keeps scene A on right");

    // Same-file side-by-side layout (8x2: left 4x2 = transparent stinger, right 4x2 = matte).
    let mut sbs = Vec::with_capacity(8 * 2 * 4);
    for y in 0..2 {
        for x in 0..4 {
            let p = pixel(&transparent_overlay, x, y);
            sbs.extend_from_slice(&p);
        }
        for x in 0..4 {
            let p = pixel(&matte_frame, x, y);
            sbs.extend_from_slice(&p);
        }
    }
    let sbs_clip = StingerClip::new(vec![Picture::new(8, 2, sbs).unwrap()], 1000).unwrap();
    let sbs_settings = StingerSettings::new(sbs_clip, 500, 0, 0, AudioPlan::Hold)
        .unwrap()
        .with_track_matte(TrackMatte::SameFileSideBySide {
            mode: TrackMatteMode::Luma,
            invert: false,
        });
    let sbs_mid = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(TransitionKind::Stinger { stinger: sbs_settings }, 0),
    )
    .unwrap()
    .render(500);
    assert_eq!(pixel(&sbs_mid, 0, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&sbs_mid, 3, 0), pixel(&second_scene(), 3, 0));

    // Same-file stacked layout (4x4: top 4x2 = transparent stinger, bottom 4x2 = matte).
    let mut stacked = transparent_overlay.samples().to_vec();
    stacked.extend_from_slice(matte_frame.samples());
    let stacked_clip = StingerClip::new(vec![Picture::new(4, 4, stacked).unwrap()], 1000).unwrap();
    let stacked_settings = StingerSettings::new(stacked_clip, 500, 0, 0, AudioPlan::Hold)
        .unwrap()
        .with_track_matte(TrackMatte::SameFileStacked {
            mode: TrackMatteMode::Luma,
            invert: false,
        });
    let stacked_mid = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(TransitionKind::Stinger { stinger: stacked_settings }, 0),
    )
    .unwrap()
    .render(500);
    assert_eq!(pixel(&stacked_mid, 0, 0), pixel(&first_scene(), 0, 0));
    assert_eq!(pixel(&stacked_mid, 3, 0), pixel(&second_scene(), 3, 0));
}

/// Animated luma wipes accept a frame sequence matte clip.
#[test]
fn the_animated_luma_wipe_drives_reveal_from_frame_sequence() {
    let dark = Picture::solid(4, 2, Color::new(0, 0, 0, FULL_SCALE));
    let bright = Picture::solid(4, 2, Color::new(FULL_SCALE, FULL_SCALE, FULL_SCALE, FULL_SCALE));
    let seq = StingerClip::new(vec![dark, bright], 1000).unwrap();
    let change = SceneChange::new(
        first_scene(),
        second_scene(),
        Transition::new(
            TransitionKind::LumaWipe {
                matte: LumaMatte::Animated(seq),
                softness_px: 0,
            },
            1000,
        ),
    )
    .unwrap();
    // Early frame uses dark matte (threshold <= t -> reveals B); late frame at 0.6 uses bright matte.
    assert_eq!(change.render(0), first_scene());
    assert_eq!(change.render(1000), second_scene());
    let early = change.render(200);
    assert_eq!(pixel(&early, 0, 0), pixel(&second_scene(), 0, 0));
}

/// Morph zoom uses 16-bit separable Lanczos-3 fractional sampling rather than
/// staircase nearest-neighbor duplication, while remaining exact at t=0 and t=1.
#[test]
fn the_morph_uses_lanczos3_fractional_reconstruction_instead_of_nearest() {
    // 16x4 horizontal step/ramp image with distinct per-column values.
    let mut s = Vec::with_capacity(16 * 4 * 4);
    for _y in 0..4 {
        for x in 0..16u16 {
            let v = x * 4000;
            s.extend_from_slice(&[v, v, v, FULL_SCALE]);
        }
    }
    let grad = Picture::new(16, 4, s).unwrap();
    let change = SceneChange::new(
        grad.clone(),
        grad.clone(),
        Transition::new(TransitionKind::Morph { peak_zoom: 1.4 }, 1000),
    )
    .unwrap();
    assert_eq!(change.render(0), grad);
    assert_eq!(change.render(1000), grad);

    let mid = change.render(500);
    // At fractional zoom, a nearest-neighbor sampler can ONLY emit exact multiples of 4000;
    // Lanczos-3 produces smooth intermediate values between adjacent columns.
    let mut fractional_found = false;
    for x in 1..15 {
        let v = pixel(&mid, x, 2)[0];
        if v % 4000 != 0 {
            fractional_found = true;
            break;
        }
    }
    assert!(
        fractional_found,
        "morph zoom must use smooth Lanczos-3 reconstruction rather than nearest-neighbor"
    );
}
