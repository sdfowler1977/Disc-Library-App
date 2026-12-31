use super::*;
use crate::screen_capture::frame::Frame;
use crate::screen_capture::studio::sources::glyph_5x7;
use disc_library::memory_budget;
use disc_os_ffi::capture_devices::{CaptureRect, WindowInfo};
use std::sync::{Arc, Mutex};

fn configured(params: Value) -> Policy {
    let mut value = defaults();
    value["enabled"] = true.into();
    value["workers"] = 2.into();
    value
        .as_object_mut()
        .unwrap()
        .extend(params.as_object().unwrap().clone());
    Policy::parse(&value).unwrap()
}

fn caption(text: &str, scale: u32, dark: bool) -> Frame {
    let (bg, fg) = if dark { (25, 233) } else { (231, 33) };
    let mut frame = Frame::solid(
        [bg, bg, bg, 255],
        16 + 6 * scale * text.len() as u32,
        16 + 7 * scale,
        0,
    );
    for (i, ch) in text.chars().enumerate() {
        for (y, row) in glyph_5x7(ch).iter().enumerate() {
            for x in 0..5 {
                if (row & (16 >> x)) == 0 {
                    continue;
                }
                for dx in 0..scale {
                    for dy in 0..scale {
                        frame.set_pixel(
                            8 + (i as u32 * 6 + x) * scale + dx,
                            8 + y as u32 * scale + dy,
                            [fg, fg, fg, 255],
                        );
                    }
                }
            }
        }
    }
    frame
}

#[test]
fn categories_are_independent_on_both_polarities_at_multiple_scales() {
    for (text, category, flag) in [
        ("ALEX+MAIL@EXAMPLE.ORG", Kind::Email, "emails"),
        ("(202) 555-0134", Kind::Phone, "phones"),
        ("+1 202 555 0181", Kind::Phone, "phones"),
        ("4111 1111 1111 1111", Kind::Card, "cards"),
        ("5555-5555-5555-4444", Kind::Card, "cards"),
    ] {
        for scale in [1, 2, 4] {
            let mut frame = caption(text, scale, scale != 2);
            let policy = configured(json!({}));
            let hits = policy.areas(&frame, 0).unwrap();
            assert_eq!(
                hits.iter().map(|hit| hit.1).collect::<Vec<_>>(),
                vec![category],
                "{text} scale {scale}, {hits:?}"
            );
            let mut off = configured(json!({flag:false}));
            assert!(!off.frame(&mut frame).unwrap(), "{text}");
            off.enabled = false;
            assert!(!off.frame(&mut frame).unwrap());
            let original = frame.clone();
            assert!(policy.frame(&mut frame).unwrap());
            assert_eq!(frame.pixel(0, 0), original.pixel(0, 0));
            for y in 0..frame.height {
                for x in 0..frame.width {
                    if original.pixel(x, y) != original.pixel(0, 0) {
                        assert_eq!(frame.pixel(x, y), [0, 0, 0, 255], "{text} ({x}, {y})");
                    }
                }
            }
        }
    }
}

#[test]
fn ordinary_text_and_short_numbers_are_not_redacted() {
    for text in [
        "MEETING AT NOON",
        "ORDER 12345",
        "EXAMPLE.ORG",
        "WEATHER FORECAST",
    ] {
        let mut frame = caption(text, 2, false);
        let before = frame.bgra.clone();
        assert!(!configured(json!({})).frame(&mut frame).unwrap(), "{text}");
        assert_eq!(before, frame.bgra);
    }
}

#[test]
fn temporal_masks_and_all_styles_are_deterministic() {
    for style in ["solid", "blur", "pixelate"] {
        let mut p = configured(
            json!({"style":style,"strength":4,"padding":0,"emails":false,"cards":false,"phones":false,
            "regions":[{"x":5,"y":6,"width":15,"height":8,"start_ms":20,"end_ms":60}]}),
        );
        let mut picture = caption("NEWS", 2, false);
        picture.pts_ms = 19;
        let original = picture.clone();
        assert!(!p.frame(&mut picture).unwrap());
        picture.pts_ms = 20;
        assert!(p.frame(&mut picture).unwrap());
        assert_ne!(original.bgra, picture.bgra);
        let mut serial = original.clone();
        serial.pts_ms = 59;
        p.workers = 1;
        p.frame(&mut serial).unwrap();
        assert_eq!(picture.bgra, serial.bgra);
        for y in 0..picture.height {
            for x in 0..picture.width {
                if !(5..20).contains(&x) || !(6..14).contains(&y) {
                    assert_eq!(picture.pixel(x, y), original.pixel(x, y));
                }
            }
        }
        serial.pts_ms = 60;
        assert!(!p.frame(&mut serial).unwrap());
    }
}

#[test]
fn pixelation_keeps_uneven_tiles_within_the_requested_block_size() {
    let p = configured(json!({
        "style":"pixelate",
        "strength":4,
        "padding":0,
        "emails":false,
        "cards":false,
        "phones":false,
        "regions":[{"x":0,"y":0,"width":9,"height":1}]
    }));
    let mut picture = Frame::solid([0, 0, 0, 255], 9, 1, 0);
    for x in 0..9 {
        picture.set_pixel(x, 0, [x as u8, x as u8, x as u8, 255]);
    }
    assert!(p.frame(&mut picture).unwrap());
    assert_eq!(picture.pixel(0, 0), [1, 1, 1, 255]);
    assert_eq!(picture.pixel(2, 0), [1, 1, 1, 255]);
    assert_eq!(picture.pixel(3, 0), [4, 4, 4, 255]);
    assert_eq!(picture.pixel(5, 0), [4, 4, 4, 255]);
    assert_eq!(picture.pixel(6, 0), [7, 7, 7, 255]);
    assert_eq!(picture.pixel(8, 0), [7, 7, 7, 255]);
}

#[test]
fn desktop_projection_handles_negative_origins_motion_and_direct_capture() {
    let policy = configured(json!({"protected_windows":[123,"window:0xff","slides"],"padding":0}));
    let bounds = CaptureRect {
        x: -110,
        y: 30,
        width: 40,
        height: 14,
    };
    let screen = CaptureRect {
        x: -100,
        y: 20,
        width: 100,
        height: 50,
    };
    let window = WindowInfo {
        id: 123,
        title: String::new(),
        pid: 1,
        bounds,
        visible: true,
        monitor_index: Some(1),
    };
    let before = vec![window.clone()];
    let original = [12, 34, 56, 255];
    let mut picture = Frame::solid(original, 200, 100, 0);
    policy
        .desktop(&mut picture, screen, None, &before, &before)
        .unwrap();
    assert_eq!(picture.pixel(0, 20), [0, 0, 0, 255]);
    assert_eq!(picture.pixel(59, 47), [0, 0, 0, 255]);
    assert_eq!(picture.pixel(60, 47), original);
    assert_eq!(picture.pixel(59, 48), original);
    let mut moved = window;
    moved.bounds.x += 15;
    policy
        .desktop(&mut picture, screen, None, &before, &[moved])
        .unwrap();
    assert!(picture.bgra.chunks_exact(4).all(|p| p == [0, 0, 0, 255]));
    let mut direct = Frame::solid(original, 100, 50, 0);
    policy
        .desktop(&mut direct, screen, Some(255), &before, &before)
        .unwrap();
    assert_eq!(direct.pixel(99, 49), [0, 0, 0, 255]);
    let mut layer = Frame::solid(original, 40, 20, 0);
    policy.layer(&mut layer, "other").unwrap();
    assert_eq!(layer.pixel(0, 0), original);
    policy.layer(&mut layer, "slides").unwrap();
    assert_eq!(layer.pixel(0, 0), [0, 0, 0, 255]);
}

#[test]
fn stale_frames_are_unavailable_after_protection_changes() {
    use crate::screen_capture::studio::{
        recorder::LiveCaptureControl,
        sources::{DelayedFrameSource, FrameSource, MockFrameSource},
    };
    use disc_library::render_delay_filter::RenderDelaySpec;
    let _lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("redaction-delay");
    let old = Frame::solid([122, 122, 122, 255], 32, 24, 0);
    let mut latest = LiveCaptureControl::default();
    latest.latest_program_frame = Some(Arc::new(old.clone()));
    assert!(latest.protected_program().is_some());
    let mut source = DelayedFrameSource::new(Box::new(MockFrameSource::new("desktop", vec![old])));
    use crate::screen_capture::studio::sources::{GameCaptureMode, GameCaptureSource};
    let frames = vec![Frame::solid([100, 100, 100, 255], 32, 24, 0); 2];
    let mut target = GameCaptureSource::with_mock_backend(
        GameCaptureMode::SpecificWindow("123".into()),
        Box::new(MockFrameSource::new("target", frames)),
    );
    assert_eq!(
        target.read_frame().unwrap().unwrap().pixel(8, 8),
        [100, 100, 100, 255]
    );
    source.set_render_delay(&RenderDelaySpec::milliseconds(100));
    assert!(source.read_frame_at(50).unwrap().is_none());
    crate::engine_cli::operation(
        NAME,
        r#"{"action":"configure","enabled":true,"protected_windows":[123]}"#,
    )
    .unwrap();
    assert!(latest.protected_program().is_none());
    assert!(source.read_frame_at(100).unwrap().is_none());
    assert_eq!(
        target.read_frame().unwrap().unwrap().pixel(8, 8),
        [0, 0, 0, 255]
    );
}

#[test]
fn explicit_workers_and_invalid_settings() {
    let automatic = Policy::parse(&defaults()).unwrap();
    assert_eq!(automatic.workers, memory_budget::host_cpu_cores());
    let workers = automatic.workers + 3;
    assert_eq!(configured(json!({"workers":workers})).workers, workers);
    let mut stripes = vec![0; workers * 2];
    let ids = Mutex::new(std::collections::HashSet::new());
    mask::stripes(&mut stripes, 1, workers, |_, rows| {
        ids.lock().unwrap().insert(std::thread::current().id());
        rows.fill(1);
    })
    .unwrap();
    assert_eq!(ids.into_inner().unwrap().len(), workers);
    assert!(stripes.iter().all(|v| *v == 1));
    for bad in [
        json!({"min_height":0}),
        json!({"color":"#ffffffZ"}),
        json!({"workers":-1}),
        json!({"contrast":0}),
        json!({"style":"none"}),
        json!({"tolerance":-0.1}),
        json!({"regions":[{"x":0,"y":0,"width":0,"height":1}]}),
        json!({"protected_windows":[0]}),
    ] {
        assert!(
            validate_defaults(bad.as_object().unwrap()).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn antialiased_proportional_text_and_labels() {
    let p = configured(json!({}));
    for (s, kind) in [
        ("user@example.org", Kind::Email),
        ("202-555-0147", Kind::Phone),
        ("4111 1111 1111 1111", Kind::Card),
    ] {
        for height in [13, 18, 23] {
            let mut pixels = vec![0x00e0e0e0; 400 * 48];
            disc_library::ui_font::draw_text(
                &mut pixels,
                400,
                48,
                10,
                6,
                380,
                height,
                s,
                height,
                false,
                0x00222222,
                0,
            );
            let mut picture = Frame::new(400, 48, 0);
            for (pixel, &rgb) in picture.bgra.chunks_exact_mut(4).zip(&pixels) {
                pixel.copy_from_slice(&(rgb | 0xff000000).to_le_bytes());
            }
            let hits = p.areas(&picture, 0).unwrap();
            assert_eq!(
                hits.iter().map(|hit| hit.1).collect::<Vec<_>>(),
                vec![kind],
                "{s}, height {height} {hits:?}"
            );
            p.frame(&mut picture).unwrap();
            for (i, &rgb) in pixels.iter().enumerate() {
                if (rgb & 255) < 140 {
                    assert_eq!(
                        picture.bgra[i * 4],
                        0,
                        "{s} at {height} px, ({},{})",
                        i % 400,
                        i / 400
                    );
                }
            }
        }
    }
}

#[test]
fn cancellation_after_masking_keeps_existing_output() {
    let _lock = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("redaction-cancel");
    let source = dir.path.join("clip.mp4");
    let output = dir.path.join("frame.png");
    let clip = crate::footage::Clip {
        width: 64,
        height: 48,
        fps: (25, 1),
        frames: vec![vec![230; 64 * 48 * 3]; 3],
        audio: Vec::new(),
    };
    crate::footage::write(&source, &clip, 600).unwrap();
    std::fs::write(&output, b"keep this preview").unwrap();
    let request = json!({"action":"preview","source":source,"output":output,"overwrite":true,
        "regions":[{"x":5,"y":5,"width":10,"height":8}],"workers":2});
    let input = crate::engine_cli::operation_input(NAME, &request.to_string(), true).unwrap();
    let before = std::fs::read_dir(&dir.path).unwrap().count();
    let cancel = AtomicBool::new(false);
    let result = operation_with_preview(
        &input,
        Some(&cancel),
        Some(&mut |width, height, pixels| {
            assert_eq!((width, height), (64, 48));
            assert_eq!(pixels[(7 * width + 7) * 4], 0);
            assert!(pixels[0] > 32768);
            cancel.store(true, Ordering::Release);
            Ok(())
        }),
    );
    assert!(result.unwrap_err().contains("cancelled"));
    assert_eq!(std::fs::read(&output).unwrap(), b"keep this preview");
    assert_eq!(std::fs::read_dir(&dir.path).unwrap().count(), before);
    assert!(
        crate::engine_cli::operation_cancellable(NAME, &request.to_string(), &cancel)
            .unwrap_err()
            .contains("cancelled")
    );
    assert_eq!(std::fs::read(&output).unwrap(), b"keep this preview");
}

#[test]
fn studio_masks_text_before_a_layer_is_scaled_and_clipped() {
    use crate::screen_capture::studio::{
        compositor::render_scene,
        scene::{Layer, Scene, SourceSpec},
        sources::SourceKind,
    };
    let _lock = crate::overrides::test_env_lock();
    let _dir = crate::overrides::TestDataDir::new("redaction-clipped");
    let text = caption("202-555-0144", 3, false);
    let mut scene = Scene::new("Desk", 160, 48);
    let mut layer = Layer::full_canvas(
        "Panel",
        SourceSpec {
            kind: SourceKind::Window,
            id: "unselected".into(),
        },
        text.width,
        text.height,
    );
    layer.transform.x = -112;
    scene.layers.push(layer);
    let clear = render_scene(&scene, 20, &mut |_| Ok(Some(text.clone()))).unwrap();
    assert_ne!(clear.pixel(4, 11), [0, 0, 0, 255]);
    crate::engine_cli::operation(NAME, r#"{"action":"configure","enabled":true,"workers":2}"#)
        .unwrap();
    let masked = render_scene(&scene, 40, &mut |_| Ok(Some(text.clone()))).unwrap();
    assert_eq!(masked.pixel(4, 11), [0, 0, 0, 255]);
    assert_eq!(masked.pixel(4, 0), clear.pixel(4, 0));
    assert_eq!(masked.pts_ms, 40);
}

#[test]
fn live_settings_refresh_is_scoped_to_redaction() {
    let _lock = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("redaction-preferences");
    let path = dir.path.join("studio.json");
    let mut prefs =
        json!({"overrides":{"other_operation":"broken", NAME:r#"{"enabled":true,"workers":2}"#}});
    std::fs::write(&path, prefs.to_string()).unwrap();
    let policy = live().unwrap();
    assert!(policy.enabled);
    prefs["overrides"]["other_operation"] = "unrelated change".into();
    std::fs::write(&path, prefs.to_string()).unwrap();
    assert!(Arc::ptr_eq(&policy, &live().unwrap()));
    prefs["overrides"][NAME] = r#"{"enabled":true,"style":"invalid"}"#.into();
    std::fs::write(&path, prefs.to_string()).unwrap();
    assert!(live().is_err());
    prefs["overrides"][NAME] = r#"{"enabled":false}"#.into();
    std::fs::write(&path, prefs.to_string()).unwrap();
    assert!(!live().unwrap().enabled);
}
