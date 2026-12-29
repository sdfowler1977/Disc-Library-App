//! The checks for the studio compositor.
//!
//! The checks run the module the way a show runs it: a scene is built from
//! code values, the pictures are rendered from real pixel buffers, the
//! transitions are measured on the frames they blend, the mixer is measured on
//! the samples it mixes, and the show is written to a file and read back.
//!
//! Every check measures the behaviour it names. A check that reads a picture
//! reads the pixels that came out of the compositor, and a check that reads
//! the sound reads the samples that came out of the mixer.

#[path = "../src/studio_compositor.rs"]
mod studio_compositor;

use std::fs;
use std::path::{Path, PathBuf};
use studio_compositor::*;

/// A frame of the given size holding the given pixels.
fn frame_of(width: u32, height: u32, pixels: &[u8]) -> Frame {
    Frame::from_rgba(width, height, pixels.to_vec())
        .expect("the frame holds the pixels it was given")
}

/// A frame of the given size in one colour.
fn flat(width: u32, height: u32, colour: Rgb) -> Frame {
    Frame::solid(width, height, PixelFormat::Rgba8, colour)
}

/// The pixel at the given place.
fn at(frame: &Frame, x: u32, y: u32) -> [u8; 4] {
    frame.pixel(x, y).expect("the pixel lies inside the frame")
}

/// The loudness of a signal.
fn loudness(signal: &[f32]) -> f32 {
    if signal.is_empty() {
        return 0.0;
    }
    let sum: f32 = signal.iter().map(|value| value * value).sum();
    (sum / signal.len() as f32).sqrt()
}

/// The loudest sample of a signal.
fn loudest(signal: &[f32]) -> f32 {
    signal
        .iter()
        .fold(0.0f32, |peak, value| peak.max(value.abs()))
}

/// A signal of the given length at one level.
fn level(frames: usize, channels: usize, amplitude: f32) -> Vec<f32> {
    vec![amplitude; frames * channels]
}

/// A scratch folder inside the project, for the files a check writes.
fn scratch_dir(name: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target")
        .join("studio-compositor-scratch")
        .join(name);
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).expect("the scratch folder is created");
    path
}

/// The compositor draws the layers of a scene over the canvas, the first one
/// at the back.
#[test]
fn the_compositor_draws_the_layers_over_the_canvas() {
    let mut compositor = Compositor::new(8, 4);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    let mut camera = Source::new(
        "camera",
        "Camera",
        SourceKind::Camera,
        SourceContent::External,
    );
    camera.transform = Transform {
        position: Vec2::new(2.0, 1.0),
        scale: Vec2::new(1.0, 1.0),
        rotation_degrees: 0.0,
        crop: None,
        pad: None,
        bounds: Alignment::TopLeft,
    };
    scene.add_source(camera);
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    frames.insert("camera", flat(2, 2, Rgb::new(1.0, 0.0, 0.0)));
    let rendered = compositor
        .render_scene("main", &mut frames)
        .expect("the scene renders");

    assert_eq!(
        at(&rendered, 0, 0),
        [0, 0, 255, 255],
        "the backdrop covers the canvas"
    );
    assert_eq!(
        at(&rendered, 2, 1),
        [255, 0, 0, 255],
        "the camera is drawn where its transform puts it"
    );
    assert_eq!(
        at(&rendered, 3, 2),
        [255, 0, 0, 255],
        "the camera covers its whole picture"
    );
    assert_eq!(
        at(&rendered, 4, 2),
        [0, 0, 255, 255],
        "the canvas shows beside the camera"
    );
}

/// A source with half an opacity lets the layer below it through.
#[test]
fn a_source_with_half_an_opacity_lets_the_layer_below_through() {
    let mut compositor = Compositor::new(2, 1);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    let mut veil = Source::new("veil", "Veil", SourceKind::Image, SourceContent::External);
    veil.opacity = 0.5;
    veil.transform.bounds = Alignment::TopLeft;
    scene.add_source(veil);
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    frames.insert("veil", flat(1, 1, Rgb::WHITE));
    let rendered = compositor
        .render_scene("main", &mut frames)
        .expect("the scene renders");

    assert_eq!(
        at(&rendered, 0, 0),
        [128, 128, 255, 255],
        "the veil mixes with the layer below it"
    );
}

/// A source with no frame yet is left out of the picture.
#[test]
fn a_source_with_no_frame_is_left_out_of_the_picture() {
    let mut compositor = Compositor::new(2, 2);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    scene.add_source(Source::new(
        "camera",
        "Camera",
        SourceKind::Camera,
        SourceContent::External,
    ));
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    let rendered = compositor
        .render_scene("main", &mut frames)
        .expect("the scene renders");
    assert_eq!(
        at(&rendered, 0, 0),
        [0, 0, 255, 255],
        "the layer with no frame is not drawn"
    );
}

/// The chroma key drops the pixels close to the key colour and lets the layer
/// below them show through.
#[test]
fn the_chroma_key_cuts_the_backdrop_out_of_the_picture() {
    let mut picture = frame_of(
        4,
        1,
        &[
            0, 255, 0, 255, 0, 255, 0, 255, 255, 0, 0, 255, 0, 255, 0, 255,
        ],
    );
    let key = Filter::ChromaKey {
        key: Rgb::new(0.0, 1.0, 0.0),
        similarity: 0.3,
        smoothness: 0.1,
        spill: 0.0,
    };
    apply_filters(&mut picture, std::slice::from_ref(&key)).expect("the key applies");

    assert_eq!(at(&picture, 0, 0)[3], 0, "the green is keyed out");
    assert_eq!(at(&picture, 2, 0)[3], 255, "the red is kept");
    assert_eq!(at(&picture, 2, 0)[0], 255, "the red keeps its colour");

    let mut compositor = Compositor::new(4, 1);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    let mut camera = Source::new(
        "camera",
        "Camera",
        SourceKind::Camera,
        SourceContent::External,
    );
    camera.filters.push(key);
    scene.add_source(camera);
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    frames.insert("camera", picture);
    let rendered = compositor
        .render_scene("main", &mut frames)
        .expect("the scene renders");
    assert_eq!(
        at(&rendered, 0, 0),
        [0, 0, 255, 255],
        "the backdrop shows through the keyed pixels"
    );
    assert_eq!(
        at(&rendered, 2, 0),
        [255, 0, 0, 255],
        "the subject keeps its colour"
    );
}

/// The colour correction moves the brightness, the contrast, the saturation,
/// the tone curve and the hue of every pixel.
#[test]
fn the_color_correction_moves_every_pixel() {
    let mut grey = frame_of(1, 1, &[128, 128, 128, 255]);
    apply_filters(
        &mut grey,
        &[Filter::ColorCorrection {
            brightness: 0.5,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            hue_degrees: 0.0,
        }],
    )
    .expect("the correction applies");
    assert!(
        (at(&grey, 0, 0)[0] as i32 - 192).abs() <= 1,
        "the brightness lifts the pixel: {:?}",
        at(&grey, 0, 0)
    );

    let mut red = frame_of(1, 1, &[255, 0, 0, 255]);
    apply_filters(
        &mut red,
        &[Filter::ColorCorrection {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 0.0,
            gamma: 1.0,
            hue_degrees: 0.0,
        }],
    )
    .expect("the correction applies");
    assert_eq!(
        at(&red, 0, 0),
        [54, 54, 54, 255],
        "the saturation takes the colour out"
    );

    let mut red = frame_of(1, 1, &[255, 0, 0, 255]);
    apply_filters(
        &mut red,
        &[Filter::ColorCorrection {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 1.0,
            hue_degrees: 120.0,
        }],
    )
    .expect("the correction applies");
    assert_eq!(
        at(&red, 0, 0),
        [0, 255, 0, 255],
        "the hue turns the colour round"
    );

    let mut grey = frame_of(1, 1, &[128, 128, 128, 255]);
    apply_filters(
        &mut grey,
        &[Filter::ColorCorrection {
            brightness: 0.0,
            contrast: 2.0,
            saturation: 1.0,
            gamma: 1.0,
            hue_degrees: 0.0,
        }],
    )
    .expect("the correction applies");
    assert!(
        (at(&grey, 0, 0)[0] as i32 - 128).abs() <= 1,
        "the contrast about the middle leaves the middle alone: {:?}",
        at(&grey, 0, 0)
    );

    let mut grey = frame_of(1, 1, &[128, 128, 128, 255]);
    apply_filters(
        &mut grey,
        &[Filter::ColorCorrection {
            brightness: 0.0,
            contrast: 1.0,
            saturation: 1.0,
            gamma: 2.0,
            hue_degrees: 0.0,
        }],
    )
    .expect("the correction applies");
    assert!(
        (at(&grey, 0, 0)[0] as i32 - 180).abs() <= 2,
        "the tone curve lifts the middle: {:?}",
        at(&grey, 0, 0)
    );
}

/// The lookup table maps every pixel through the cube, reading between the
/// entries of the cube.
#[test]
fn the_lookup_table_maps_the_pixels_through_the_cube() {
    let cube = Lut3d {
        size: 2,
        domain_min: [0.0, 0.0, 0.0],
        domain_max: [1.0, 1.0, 1.0],
        table: vec![
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
    };

    let mut red = frame_of(1, 1, &[255, 0, 0, 255]);
    apply_filters(&mut red, &[Filter::Lut3d { lut: cube.clone() }]).expect("the table applies");
    assert_eq!(
        at(&red, 0, 0),
        [0, 0, 255, 255],
        "the cube exchanges the red and the blue"
    );

    let mut half = frame_of(1, 1, &[128, 0, 0, 255]);
    apply_filters(&mut half, &[Filter::Lut3d { lut: cube.clone() }]).expect("the table applies");
    assert!(
        (at(&half, 0, 0)[2] as i32 - 128).abs() <= 2,
        "the cube reads between its entries: {:?}",
        at(&half, 0, 0)
    );

    let text = cube.to_cube_text();
    let parsed = Lut3d::parse_cube(&text).expect("the cube file parses");
    assert_eq!(
        parsed, cube,
        "the cube file holds the cube it was written from"
    );

    let broken = Lut3d::parse_cube("LUT_3D_SIZE 2\n0 0 0\n").expect_err("a short cube is refused");
    assert!(
        broken.contains("entries"),
        "the error says what is wrong: {broken}"
    );
}

/// The crop, the border, the sharpen and the size change the picture.
#[test]
fn the_crop_the_border_the_sharpen_and_the_size_change_the_picture() {
    let mut picture = frame_of(
        4,
        2,
        &[
            10, 0, 0, 255, 11, 0, 0, 255, 12, 0, 0, 255, 13, 0, 0, 255, 20, 0, 0, 255, 21, 0, 0,
            255, 22, 0, 0, 255, 23, 0, 0, 255,
        ],
    );
    apply_filters(
        &mut picture,
        &[Filter::CropPad {
            crop: Some(Rect::new(1, 0, 2, 2)),
            pad: None,
            fill: Rgb::BLACK,
        }],
    )
    .expect("the crop applies");
    assert_eq!(
        picture.width, 2,
        "the crop takes the picture down to its rectangle"
    );
    assert_eq!(
        picture.height, 2,
        "the crop takes the picture down to its rectangle"
    );
    assert_eq!(
        at(&picture, 0, 0)[0],
        11,
        "the crop keeps the pixels inside it"
    );
    assert_eq!(
        at(&picture, 1, 1)[0],
        22,
        "the crop keeps the far corner of the rectangle"
    );

    apply_filters(
        &mut picture,
        &[Filter::CropPad {
            crop: None,
            pad: Some(Pad::uniform(1)),
            fill: Rgb::BLACK,
        }],
    )
    .expect("the border applies");
    assert_eq!(picture.width, 4, "the border grows the picture");
    assert_eq!(picture.height, 4, "the border grows the picture");
    assert_eq!(
        at(&picture, 0, 0)[0],
        0,
        "the border is filled with the fill colour"
    );
    assert_eq!(
        at(&picture, 1, 1)[0],
        11,
        "the picture sits inside the border"
    );

    let outside = picture
        .clone()
        .pixel(0, 0)
        .expect("the pixel is inside the picture");
    assert_eq!(outside[3], 255, "the border is opaque");

    let mut step = vec![0u8; 5 * 5 * 4];
    for y in 0..5usize {
        for x in 2..5usize {
            let at = (y * 5 + x) * 4;
            step[at] = 100;
            step[at + 3] = 255;
        }
    }
    let mut step = frame_of(5, 5, &step);
    apply_filters(&mut step, &[Filter::Sharpen { amount: 1.0 }]).expect("the sharpen applies");
    assert_eq!(
        at(&step, 2, 2)[0],
        125,
        "the sharpen lifts the edge of the step"
    );
    assert_eq!(
        at(&step, 1, 2)[0],
        0,
        "the sharpen leaves the flat side of the step alone"
    );

    let mut checker = frame_of(
        2,
        2,
        &[0, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 0, 255],
    );
    apply_filters(
        &mut checker,
        &[Filter::Scale {
            width: 4,
            height: 4,
        }],
    )
    .expect("the size applies");
    assert_eq!(checker.width, 4, "the picture takes the new size");
    assert_eq!(at(&checker, 0, 0)[0], 0, "the corner keeps its colour");
    assert_eq!(at(&checker, 3, 0)[0], 255, "the corner keeps its colour");
    assert!(
        (at(&checker, 1, 1)[0] as i32 - 96).abs() <= 3,
        "the new size reads between the pixels: {:?}",
        at(&checker, 1, 1)
    );
}

/// A picture that is carried as a luma and two chroma planes keeps its colour.
#[test]
fn a_picture_carried_as_luma_and_chroma_keeps_its_colour() {
    let red = flat(2, 2, Rgb::new(1.0, 0.0, 0.0));
    let rgba = red.to_rgba();
    let luma =
        Frame::from_rgba_bytes(2, 2, PixelFormat::Yuv444p, &rgba).expect("the picture converts");
    let back = luma.to_rgba();
    for index in 0..4 {
        assert!(
            (back[index * 4] as i32 - 255).abs() <= 2,
            "the red survives the round trip: {back:?}"
        );
        assert!(
            (back[index * 4 + 1] as i32).abs() <= 2,
            "no green comes out of the red: {back:?}"
        );
    }
    let half =
        Frame::from_rgba_bytes(2, 2, PixelFormat::Yuv420p, &rgba).expect("the picture converts");
    assert!(
        half.data.len() < luma.data.len(),
        "the half size chroma holds fewer bytes"
    );
}

/// The fade mixes the two pictures into each other.
#[test]
fn the_fade_mixes_the_two_pictures() {
    let from = flat(2, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(2, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::Fade,
            duration_ms: 1000,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: None,
        },
    )
    .expect("the change of scene starts");
    engine.start(0);

    assert_eq!(
        engine.progress(0),
        0.0,
        "the change of scene starts at nothing"
    );
    assert_eq!(
        engine.progress(500),
        0.5,
        "the change of scene moves at its own pace"
    );
    assert_eq!(engine.progress(2000), 1.0, "the change of scene ends");
    assert!(engine.is_complete(1000), "the change of scene is done");

    assert_eq!(
        at(&engine.render(0), 0, 0),
        [255, 0, 0, 255],
        "the fade starts at the old picture"
    );
    assert_eq!(
        at(&engine.render(500), 0, 0),
        [128, 0, 128, 255],
        "the fade mixes the two pictures"
    );
    assert_eq!(
        at(&engine.render(1000), 0, 0),
        [0, 0, 255, 255],
        "the fade ends at the new picture"
    );
}

/// The swipe reveals the new picture behind an edge that crosses the canvas.
#[test]
fn the_swipe_reveals_the_new_picture_behind_the_edge() {
    let from = flat(4, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(4, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::Swipe,
            duration_ms: 1000,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: None,
        },
    )
    .expect("the change of scene starts");
    engine.start(0);

    let middle = engine.render(500);
    assert_eq!(
        at(&middle, 0, 0),
        [0, 0, 255, 255],
        "the new picture is behind the edge"
    );
    assert_eq!(
        at(&middle, 1, 0),
        [0, 0, 255, 255],
        "the edge is at the middle"
    );
    assert_eq!(
        at(&middle, 2, 0),
        [255, 0, 0, 255],
        "the old picture is ahead of the edge"
    );
    assert_eq!(
        at(&middle, 3, 0),
        [255, 0, 0, 255],
        "the old picture is ahead of the edge"
    );
}

/// The luma wipe follows the map of light, not the place of the pixel.
#[test]
fn the_luma_wipe_follows_the_map_of_light() {
    let from = flat(4, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(4, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut map = vec![0u8; 4 * 2 * 4];
    for y in 0..2usize {
        for x in 0..4usize {
            let at = (y * 4 + x) * 4;
            let light = if x % 2 == 1 { 255 } else { 0 };
            map[at] = light;
            map[at + 1] = light;
            map[at + 2] = light;
            map[at + 3] = 255;
        }
    }
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::LumaWipe,
            duration_ms: 1000,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Pattern(frame_of(4, 2, &map)),
            stinger: None,
        },
    )
    .expect("the change of scene starts");
    engine.start(0);

    let middle = engine.render(500);
    assert_eq!(
        at(&middle, 0, 0),
        [0, 0, 255, 255],
        "the dark column of the map shows the new picture"
    );
    assert_eq!(
        at(&middle, 1, 0),
        [255, 0, 0, 255],
        "the light column of the map shows the old picture"
    );
    assert_eq!(
        at(&middle, 2, 0),
        [0, 0, 255, 255],
        "the dark column of the map shows the new picture"
    );
    assert_eq!(
        at(&middle, 3, 0),
        [255, 0, 0, 255],
        "the light column of the map shows the old picture"
    );
}

/// The slide moves the two pictures across each other.
#[test]
fn the_slide_moves_the_two_pictures_across_each_other() {
    let from = flat(4, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(4, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::Slide,
            duration_ms: 1000,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: None,
        },
    )
    .expect("the change of scene starts");
    engine.start(0);

    let middle = engine.render(500);
    assert_eq!(
        at(&middle, 0, 0),
        [0, 0, 255, 255],
        "the new picture has come half way in"
    );
    assert_eq!(
        at(&middle, 1, 0),
        [0, 0, 255, 255],
        "the new picture has come half way in"
    );
    assert_eq!(
        at(&middle, 2, 0),
        [255, 0, 0, 255],
        "the old picture has gone half way out"
    );
    assert_eq!(
        at(&middle, 3, 0),
        [255, 0, 0, 255],
        "the old picture has gone half way out"
    );
}

/// The stinger plays its clip over the change of scene.
#[test]
fn the_stinger_is_played_over_the_change_of_scene() {
    let from = flat(2, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(2, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut first = flat(2, 2, Rgb::WHITE);
    for pixel in first.data.chunks_exact_mut(4) {
        pixel[3] = 128;
    }
    let second = flat(2, 2, Rgb::new(0.0, 1.0, 0.0));
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::Stinger,
            duration_ms: 1000,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: Some(Stinger {
                frames: vec![first, second],
                cut_point: 0.5,
            }),
        },
    )
    .expect("the change of scene starts");
    engine.start(0);

    assert_eq!(
        at(&engine.render(250), 0, 0),
        [255, 128, 128, 255],
        "the first frame of the clip plays over the old picture"
    );
    assert_eq!(
        at(&engine.render(750), 0, 0),
        [0, 255, 0, 255],
        "the second frame of the clip plays over the new picture"
    );
}

/// The cut shows the new picture at once.
#[test]
fn the_cut_shows_the_new_picture_at_once() {
    let from = flat(2, 2, Rgb::new(1.0, 0.0, 0.0));
    let to = flat(2, 2, Rgb::new(0.0, 0.0, 1.0));
    let mut engine = TransitionEngine::new(
        from,
        to,
        Transition {
            kind: TransitionKind::Cut,
            duration_ms: 0,
            direction: Direction::Right,
            easing: Easing::Linear,
            softness: 0.0,
            luma_map: LumaMap::Gradient(Direction::Right),
            stinger: None,
        },
    )
    .expect("the change of scene starts");
    engine.start(0);
    assert_eq!(engine.progress(0), 1.0, "the cut is over at once");
    assert_eq!(
        at(&engine.render(0), 0, 0),
        [0, 0, 255, 255],
        "the cut shows the new picture"
    );
}

/// The mixer sends the sound of a source to the tracks its routing names.
#[test]
fn the_mixer_routes_the_sound_to_the_tracks_it_names() {
    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    mixer.add_track(AudioTrack::new("program", "Program", Bus::Output));
    mixer.add_track(AudioTrack::new("monitor", "Monitor", Bus::Monitor));

    let program = MixInput {
        source_id: "bell".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(4800, 1, 0.5)),
    };
    let monitor = MixInput {
        source_id: "cue".into(),
        routing: AudioRouting::to_monitor(1),
        clip: AudioClip::mono(48000, level(4800, 1, 0.25)),
    };
    let result = mixer.mix(&[program, monitor]).expect("the mix runs");

    assert!(
        (loudest(&result.output) - 0.5).abs() < 1.0e-4,
        "the program holds the sound routed to it: {:?}",
        loudest(&result.output)
    );
    assert!(
        (loudest(&result.monitor) - 0.25).abs() < 1.0e-4,
        "the monitor holds the sound routed to it: {:?}",
        loudest(&result.monitor)
    );
}

/// The mixer refuses a routing that names a track of the other bus.
#[test]
fn the_mixer_refuses_a_routing_to_the_wrong_bus() {
    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    mixer.add_track(AudioTrack::new("monitor", "Monitor", Bus::Monitor));

    let input = MixInput {
        source_id: "bell".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(100, 1, 1.0)),
    };
    let error = mixer.mix(&[input]).expect_err("the routing is refused");
    assert!(
        error.contains("monitor"),
        "the error says which bus the track is on: {error}"
    );
}

/// A track holds the sound back and places it between the two channels.
#[test]
fn a_track_holds_the_sound_back_and_places_it_between_the_channels() {
    let mut mixer = AudioMixer::new(1000);
    mixer.tracks.clear();
    let mut track = AudioTrack::new("program", "Program", Bus::Output);
    track.balance = -1.0;
    track.sync_offset_ms = 10.0;
    mixer.add_track(track);

    let input = MixInput {
        source_id: "bell".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::stereo(1000, level(100, 2, 1.0)),
    };
    let result = mixer.mix(&[input]).expect("the mix runs");

    for frame in 0..10 {
        assert_eq!(
            result.output[frame * 2],
            0.0,
            "the sound is held back until the delay has passed"
        );
    }
    assert!(
        (result.output[20] - 1.0).abs() < 1.0e-6,
        "the sound arrives after the delay: {:?}",
        result.output[20]
    );
    assert_eq!(
        result.output[21], 0.0,
        "the balance puts the sound in the left channel alone"
    );
}

/// The compressor holds the loud sound down by the ratio it is given.
#[test]
fn the_compressor_holds_the_loud_sound_down() {
    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    let mut track = AudioTrack::new("program", "Program", Bus::Output);
    track.effects.push(AudioEffect::Compressor {
        threshold_db: -20.0,
        ratio: 4.0,
        attack_ms: 1.0,
        release_ms: 100.0,
        makeup_db: 0.0,
        knee_db: 0.0,
    });
    mixer.add_track(track);

    let input = MixInput {
        source_id: "loud".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(48000, 1, 1.0)),
    };
    let result = mixer.mix(&[input]).expect("the mix runs");

    assert!(
        result.gain_reduction_db[0] < -14.0 && result.gain_reduction_db[0] > -16.0,
        "the loud sound is held down by the ratio: {:?}",
        result.gain_reduction_db
    );
    // The attack of the compressor takes a few milliseconds to close, so the
    // level of the whole clip and the peak of the settled part are measured.
    assert!(
        loudness(&result.output) < 0.25,
        "the held down sound is quiet: {:?}",
        loudness(&result.output)
    );
    let settled = &result.output[result.output.len() / 2..];
    let held = 10.0f32.powf(result.gain_reduction_db[0] / 20.0);
    assert!(
        (loudest(settled) - held).abs() < 0.01,
        "the sound is held down by the amount that is reported: {:?}",
        loudest(settled)
    );
}

/// The gate hushes the sound that falls below its threshold.
#[test]
fn the_gate_hushes_the_sound_below_its_threshold() {
    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    let mut track = AudioTrack::new("program", "Program", Bus::Output);
    track.effects.push(AudioEffect::NoiseGate {
        threshold_db: -40.0,
        range_db: 30.0,
        attack_ms: 1.0,
        release_ms: 50.0,
    });
    mixer.add_track(track);

    let quiet = MixInput {
        source_id: "room".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(48000, 1, 0.001)),
    };
    let hushed = mixer.mix(&[quiet]).expect("the mix runs");
    assert!(
        loudness(&hushed.output) < 0.0001,
        "the gate hushes the quiet sound: {:?}",
        loudness(&hushed.output)
    );

    let loud = MixInput {
        source_id: "bell".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(48000, 1, 1.0)),
    };
    let passed = mixer.mix(&[loud]).expect("the mix runs");
    assert!(
        (loudness(&passed.output) - 1.0).abs() < 0.01,
        "the gate lets the loud sound through: {:?}",
        loudness(&passed.output)
    );
}

/// The expander turns the quiet sound down.
#[test]
fn the_expander_turns_the_quiet_sound_down() {
    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    let mut track = AudioTrack::new("program", "Program", Bus::Output);
    track.effects.push(AudioEffect::Expander {
        threshold_db: -20.0,
        ratio: 2.0,
        attack_ms: 1.0,
        release_ms: 50.0,
    });
    mixer.add_track(track);

    let input = MixInput {
        source_id: "room".into(),
        routing: AudioRouting::to_output(0),
        clip: AudioClip::mono(48000, level(48000, 1, 0.01)),
    };
    let result = mixer.mix(&[input]).expect("the mix runs");
    assert!(
        (loudness(&result.output) - 0.00316).abs() < 0.0005,
        "the quiet sound is turned down by the ratio: {:?}",
        loudness(&result.output)
    );
}

/// The equaliser lifts the low band of the sound.
#[test]
fn the_equalizer_lifts_the_low_band() {
    let tone: Vec<f32> = (0..48000usize)
        .map(|index| (2.0 * std::f32::consts::PI * 50.0 * index as f32 / 48000.0).sin())
        .collect();

    let mut mixer = AudioMixer::new(48000);
    mixer.tracks.clear();
    let mut track = AudioTrack::new("program", "Program", Bus::Output);
    track.effects.push(AudioEffect::Equalizer {
        low: Band::new(100.0, 12.0, 0.707),
        mid: Band::new(1000.0, 0.0, 1.0),
        high: Band::new(8000.0, 0.0, 0.707),
    });
    mixer.add_track(track);
    let equalised = mixer
        .mix(&[MixInput {
            source_id: "tone".into(),
            routing: AudioRouting::to_output(0),
            clip: AudioClip::mono(48000, tone.clone()),
        }])
        .expect("the mix runs");

    let mut plain_mixer = AudioMixer::new(48000);
    plain_mixer.tracks.clear();
    plain_mixer.add_track(AudioTrack::new("program", "Program", Bus::Output));
    let plain = plain_mixer
        .mix(&[MixInput {
            source_id: "tone".into(),
            routing: AudioRouting::to_output(0),
            clip: AudioClip::mono(48000, tone),
        }])
        .expect("the mix runs");

    assert!(
        loudness(&equalised.output) > loudness(&plain.output) * 2.0,
        "the equaliser lifts the low band: {:?} against {:?}",
        loudness(&equalised.output),
        loudness(&plain.output)
    );
}

/// The ducking hushes a track while the track it is keyed to is loud.
#[test]
fn the_ducking_hushes_the_track_the_key_plays_on() {
    let build = |ducking: bool| {
        let mut mixer = AudioMixer::new(48000);
        mixer.tracks.clear();
        mixer.add_track(AudioTrack::new("key", "Key", Bus::Output));
        let mut ducked = AudioTrack::new("voice", "Voice", Bus::Output);
        if ducking {
            ducked.effects.push(AudioEffect::Sidechain {
                key_track: 0,
                threshold_db: -20.0,
                ratio: 4.0,
                attack_ms: 1.0,
                release_ms: 100.0,
                depth_db: 12.0,
            });
        }
        mixer.add_track(ducked);
        mixer
    };
    let inputs = vec![
        MixInput {
            source_id: "music".into(),
            routing: AudioRouting::to_output(0),
            clip: AudioClip::mono(48000, level(48000, 1, 1.0)),
        },
        MixInput {
            source_id: "voice".into(),
            routing: AudioRouting::to_output(1),
            clip: AudioClip::mono(48000, level(48000, 1, 0.5)),
        },
    ];

    let plain = build(false).mix(&inputs).expect("the mix runs");
    let ducked = build(true).mix(&inputs).expect("the mix runs");

    assert!(
        (loudness(&plain.track_signals[1]) - 0.5).abs() < 1.0e-3,
        "the track is as loud as it was: {:?}",
        loudness(&plain.track_signals[1])
    );
    assert!(
        loudness(&ducked.track_signals[1]) < loudness(&plain.track_signals[1]) * 0.5,
        "the ducking hushes the track: {:?} against {:?}",
        loudness(&ducked.track_signals[1]),
        loudness(&plain.track_signals[1])
    );
    assert!(
        ducked.gain_reduction_db[1] <= -10.0,
        "the ducking is reported: {:?}",
        ducked.gain_reduction_db
    );
}

/// The show is written to a file and read back as it was written, with no
/// record of the machine or of the person in the file.
#[test]
fn the_show_round_trips_through_its_file_with_more_than_four_sources() {
    let mut collection = SceneCollection::new("Evening");
    let mut main = Scene::new("main", "Main");
    let names = [
        ("camera", "Camera", SourceKind::Camera),
        ("screen", "Screen", SourceKind::Display),
        ("overlay", "Overlay", SourceKind::Image),
        ("title", "Title", SourceKind::Color),
        ("logo", "Logo", SourceKind::Media),
        ("lower", "Lower Third", SourceKind::Window),
    ];
    for (index, (id, name, kind)) in names.iter().enumerate() {
        let mut source = Source::new(
            id,
            name,
            *kind,
            SourceContent::Color(Rgb::new(index as f32 / 6.0, 0.25, 0.5)),
        );
        source.transform = Transform {
            position: Vec2::new(index as f32 * 12.5, 25.0),
            scale: Vec2::new(1.0, 1.0),
            rotation_degrees: 30.0,
            crop: Some(Rect::new(0, 0, 16, 9)),
            pad: Some(Pad::uniform(2)),
            bounds: Alignment::TopLeft,
        };
        source.opacity = 0.5;
        source.blend_mode = BlendMode::Screen;
        source.locked = index == 2;
        source.filters.push(Filter::Sharpen { amount: 0.5 });
        source.filters.push(Filter::LumaKey {
            low: 0.25,
            high: 0.75,
        });
        source.routing = AudioRouting {
            output_tracks: 1,
            monitor_tracks: 2,
        };
        main.add_source(source);
    }
    assert_eq!(
        main.sources.len(),
        6,
        "the scene holds more than four sources"
    );
    collection.add_scene(main);
    let mut other = Scene::new("other", "Other");
    other.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::BLACK),
    ));
    collection.add_scene(other);
    let mut profile = Profile::new("Small");
    profile.set("canvas.width", "1280");
    profile.set("canvas.height", "720");
    collection.add_profile(profile);

    let text = collection.to_json();
    let read = SceneCollection::from_json(&text).expect("the show reads back");
    assert_eq!(read, collection, "the show reads back as it was written");

    let scratch = scratch_dir("collection");
    let path = scratch.join("evening.json");
    collection.save(&path).expect("the show is written");
    let loaded = SceneCollection::load(&path).expect("the show is read");
    assert_eq!(loaded, collection, "the file holds the show");

    let written = fs::read_to_string(&path).expect("the file is read");
    for name in ["USER", "USERNAME", "LOGNAME", "HOME"] {
        if let Ok(value) = std::env::var(name) {
            if !value.is_empty() {
                assert!(
                    !written.contains(&value),
                    "the show holds no {name}: {value}"
                );
            }
        }
    }
    if let Ok(host) = fs::read_to_string("/proc/sys/kernel/hostname") {
        let host = host.trim();
        if !host.is_empty() {
            assert!(!written.contains(host), "the show holds no host name");
        }
    }

    let parts: Vec<PathBuf> = fs::read_dir(&scratch)
        .expect("the scratch folder is read")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|path| path.extension().is_some_and(|suffix| suffix == "part"))
        .collect();
    assert!(
        parts.is_empty(),
        "the show leaves no partly written file behind: {parts:?}"
    );
    let _ = fs::remove_dir_all(&scratch);
}

/// A profile moves the canvas and the mixer.
#[test]
fn a_profile_moves_the_canvas_and_the_mixer() {
    let mut collection = SceneCollection::new("Evening");
    let mut profile = Profile::new("Small");
    profile.set("canvas.width", "1280");
    profile.set("canvas.height", "720");
    profile.set("audio.sample_rate", "44100");
    profile.set("audio.output_gain_db", "-3");
    collection.add_profile(profile);

    let mut compositor = Compositor::new(1920, 1080);
    let mut mixer = AudioMixer::new(48000);
    collection
        .apply_profile("Small", &mut compositor, &mut mixer)
        .expect("the profile applies");

    assert_eq!(compositor.width, 1280, "the profile moves the canvas");
    assert_eq!(compositor.height, 720, "the profile moves the canvas");
    assert_eq!(mixer.sample_rate, 44100, "the profile moves the mixer");
    assert!(
        (mixer.output_gain_db + 3.0).abs() < 1.0e-6,
        "the profile sets the gain of the program"
    );

    let mut broken = Profile::new("Broken");
    broken.set("canvas.depth", "8");
    collection.add_profile(broken);
    let error = collection
        .apply_profile("Broken", &mut compositor, &mut mixer)
        .expect_err("a setting the show does not know is refused");
    assert!(
        error.contains("canvas.depth"),
        "the error names the setting: {error}"
    );
}

/// The scene takes sources at runtime, and a locked source stays where it is.
#[test]
fn the_scene_takes_sources_at_runtime() {
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::WHITE),
    ));
    scene.add_source(Source::new(
        "camera",
        "Camera",
        SourceKind::Camera,
        SourceContent::External,
    ));
    assert_eq!(
        scene.sources.len(),
        2,
        "the scene holds the sources it was given"
    );

    scene
        .set_visible("camera", false)
        .expect("the source is hidden");
    assert!(
        !scene.source("camera").expect("the source is there").visible,
        "the hidden source says so"
    );
    scene
        .set_locked("camera", true)
        .expect("the source is locked");
    let error = scene
        .remove_source("camera")
        .expect_err("a locked source stays");
    assert!(error.contains("locked"), "the error says why: {error}");
    scene
        .set_locked("camera", false)
        .expect("the source is unlocked");
    let taken = scene
        .remove_source("camera")
        .expect("the source is taken out");
    assert_eq!(
        taken.id, "camera",
        "the source that was taken out is the right one"
    );
    assert_eq!(scene.sources.len(), 1, "the scene holds what is left");

    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "back",
        "Back",
        SourceKind::Color,
        SourceContent::Color(Rgb::WHITE),
    ));
    scene.add_source(Source::new(
        "front",
        "Front",
        SourceKind::Color,
        SourceContent::Color(Rgb::BLACK),
    ));
    scene.move_source("front", 0).expect("the source moves");
    assert_eq!(
        scene.sources[0].id, "front",
        "the source moved to the place it was given"
    );
    let error = scene
        .move_source("front", 5)
        .expect_err("there is no place five");
    assert!(error.contains("place"), "the error says why: {error}");
}

/// A scene holds as many layers as it is given.
#[test]
fn a_scene_holds_as_many_layers_as_it_is_given() {
    let mut compositor = Compositor::new(16, 16);
    let mut scene = Scene::new("main", "Main");
    for index in 0..32 {
        let mut source = Source::new(
            &format!("layer-{index}"),
            "Layer",
            SourceKind::Color,
            SourceContent::Color(Rgb::new(index as f32 / 32.0, 0.0, 0.0)),
        );
        source.transform.bounds = Alignment::TopLeft;
        scene.add_source(source);
    }
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    let rendered = compositor
        .render_scene("main", &mut frames)
        .expect("the scene renders");
    assert_eq!(
        at(&rendered, 0, 0)[0],
        247,
        "the last layer added is the one that shows"
    );
}

/// A scene that holds itself is refused.
#[test]
fn a_scene_that_holds_itself_is_refused() {
    let mut compositor = Compositor::new(4, 4);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "loop",
        "Loop",
        SourceKind::Scene,
        SourceContent::Scene("main".into()),
    ));
    compositor.add_scene(scene);

    let mut frames = StaticFrames::new();
    let error = compositor
        .render_scene("main", &mut frames)
        .expect_err("the scene is refused");
    assert!(
        error.contains("holds itself"),
        "the error says why: {error}"
    );
}

/// A scene inside a scene is drawn inside its parent.
#[test]
fn a_scene_inside_a_scene_is_drawn_inside_its_parent() {
    let mut compositor = Compositor::new(4, 4);
    let mut inner = Scene::new("inner", "Inner");
    inner.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 1.0, 0.0)),
    ));
    compositor.add_scene(inner);
    let mut outer = Scene::new("outer", "Outer");
    outer.add_source(Source::new(
        "inner",
        "Inner",
        SourceKind::Scene,
        SourceContent::Scene("inner".into()),
    ));
    compositor.add_scene(outer);

    let mut frames = StaticFrames::new();
    let rendered = compositor
        .render_scene("outer", &mut frames)
        .expect("the scene renders");
    assert_eq!(
        at(&rendered, 0, 0),
        [0, 255, 0, 255],
        "the scene inside the scene is drawn"
    );
}

/// The studio holds the show, the canvas and the mixer, and writes the show
/// to a file.
#[test]
fn the_studio_holds_the_show_and_writes_it_to_a_file() {
    let mut studio = Studio::new("Evening", 16, 16, 48000);
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    studio.compositor.add_scene(scene);
    studio
        .compositor
        .set_program("main")
        .expect("the scene is in the program");
    studio
        .compositor
        .set_preview("main")
        .expect("the scene is in the preview");

    let mut frames = StaticFrames::new();
    let program = studio
        .render_program(&mut frames)
        .expect("the program renders");
    assert_eq!(
        at(&program, 0, 0),
        [0, 0, 255, 255],
        "the program shows the scene"
    );
    let preview = studio
        .render_preview(&mut frames)
        .expect("the preview renders");
    assert_eq!(
        at(&preview, 0, 0),
        [0, 0, 255, 255],
        "the preview shows the scene"
    );

    let scratch = scratch_dir("studio");
    let path = scratch.join("evening.json");
    studio.save(&path).expect("the show is written");
    let read = Studio::load(&path, 16, 16, 48000).expect("the show is read");
    assert_eq!(
        read.compositor.scenes, studio.compositor.scenes,
        "the file holds the scenes"
    );
    let _ = fs::remove_dir_all(&scratch);
}

/// The studio starts a change of scene between the program and the scene that
/// comes next.
#[test]
fn the_studio_starts_a_change_of_scene() {
    let mut studio = Studio::new("Evening", 4, 4, 48000);
    let mut first = Scene::new("first", "First");
    first.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(1.0, 0.0, 0.0)),
    ));
    studio.compositor.add_scene(first);
    let mut second = Scene::new("second", "Second");
    second.add_source(Source::new(
        "backdrop",
        "Backdrop",
        SourceKind::Color,
        SourceContent::Color(Rgb::new(0.0, 0.0, 1.0)),
    ));
    studio.compositor.add_scene(second);
    studio
        .compositor
        .set_program("first")
        .expect("the scene is in the program");

    let mut frames = StaticFrames::new();
    let mut engine = studio
        .begin_transition(
            "second",
            Transition {
                kind: TransitionKind::Fade,
                duration_ms: 1000,
                direction: Direction::Right,
                easing: Easing::Linear,
                softness: 0.0,
                luma_map: LumaMap::Gradient(Direction::Right),
                stinger: None,
            },
            &mut frames,
        )
        .expect("the change of scene starts");
    engine.start(0);

    assert_eq!(
        at(&engine.render(500), 0, 0),
        [128, 0, 128, 255],
        "the change of scene mixes the two scenes"
    );
}
