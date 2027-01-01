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

fn draw_ui_frame(text: &str, height: i32, bold: bool, bg: [u8; 3], fg: [u8; 3]) -> Frame {
    let w = (disc_library::ui_font::measure_width(text, height, bold) + 32).max(160) as usize;
    let h = (height + 24).max(40) as usize;
    let bg_u32 = (u32::from(bg[0]) << 16) | (u32::from(bg[1]) << 8) | u32::from(bg[2]);
    let fg_u32 = (u32::from(fg[0]) << 16) | (u32::from(fg[1]) << 8) | u32::from(fg[2]);
    let mut pixels = vec![bg_u32; w * h];
    disc_library::ui_font::draw_text(
        &mut pixels,
        w as i32,
        h as i32,
        14,
        10,
        w as i32 - 20,
        height,
        text,
        height,
        bold,
        fg_u32,
        0,
    );
    let mut frame = Frame::new(w as u32, h as u32, 0);
    for (dst, &rgb) in frame.bgra.chunks_exact_mut(4).zip(&pixels) {
        let r = ((rgb >> 16) & 0xff) as u8;
        let g = ((rgb >> 8) & 0xff) as u8;
        let b = (rgb & 0xff) as u8;
        dst.copy_from_slice(&[b, g, r, 255]);
    }
    frame
}

fn caption_joined(text: &str, scale: u32) -> Frame {
    let (bg, fg) = (232u8, 28u8);
    let mut frame = Frame::solid(
        [bg, bg, bg, 255],
        20 + 5 * scale * text.len() as u32,
        20 + 7 * scale,
        0,
    );
    let mut pen_x = 10u32;
    for ch in text.chars() {
        if ch == ' ' {
            pen_x += 4 * scale;
            continue;
        }
        let rows = glyph_5x7(ch);
        let bits = rows.iter().fold(0u8, |a, &b| a | b);
        let left = (0..5).find(|&x| bits & (16 >> x) != 0).unwrap_or(0);
        let right = (0..5).rfind(|&x| bits & (16 >> x) != 0).unwrap_or(4) + 1;
        for (y, row) in rows.iter().enumerate() {
            for x in left..right {
                if (row & (16 >> x)) == 0 {
                    continue;
                }
                for dx in 0..scale {
                    for dy in 0..scale {
                        frame.set_pixel(
                            pen_x + (x - left) as u32 * scale + dx,
                            10 + y as u32 * scale + dy,
                            [fg, fg, fg, 255],
                        );
                    }
                }
            }
        }
        // Zero gap: next glyph starts immediately adjacent (touching).
        pen_x += (right - left) as u32 * scale;
    }
    frame
}

fn rotate_frame(src: &Frame, deg: f64) -> Frame {
    let rad = deg.to_radians();
    let (c, s) = (rad.cos(), rad.sin());
    let (sw, sh) = (src.width as f64, src.height as f64);
    let dw = (sw * c.abs() + sh * s.abs()).ceil() as u32 + 24;
    let dh = (sw * s.abs() + sh * c.abs()).ceil() as u32 + 24;
    let bg = src.pixel(0, 0);
    let mut out = Frame::solid(bg, dw, dh, 0);
    let (scx, scy) = (sw * 0.5, sh * 0.5);
    let (dcx, dcy) = (dw as f64 * 0.5, dh as f64 * 0.5);
    for dy in 0..dh {
        for dx in 0..dw {
            let rx = dx as f64 + 0.5 - dcx;
            let ry = dy as f64 + 0.5 - dcy;
            let sx = rx * c + ry * s + scx - 0.5;
            let sy = -rx * s + ry * c + scy - 0.5;
            if sx < 0.0 || sy < 0.0 || sx >= sw - 1.0 || sy >= sh - 1.0 {
                continue;
            }
            let x0 = sx.floor() as u32;
            let y0 = sy.floor() as u32;
            let fx = sx - f64::from(x0);
            let fy = sy - f64::from(y0);
            let p00 = src.pixel(x0, y0);
            let p10 = src.pixel(x0 + 1, y0);
            let p01 = src.pixel(x0, y0 + 1);
            let p11 = src.pixel(x0 + 1, y0 + 1);
            let mut px = [0u8; 4];
            for ch in 0..3 {
                let top = f64::from(p00[ch]) + (f64::from(p10[ch]) - f64::from(p00[ch])) * fx;
                let bot = f64::from(p01[ch]) + (f64::from(p11[ch]) - f64::from(p01[ch])) * fx;
                px[ch] = (top + (bot - top) * fy).round().clamp(0.0, 255.0) as u8;
            }
            px[3] = 255;
            out.set_pixel(dx, dy, px);
        }
    }
    out
}

fn shear_italic(src: &Frame, slant: f64) -> Frame {
    let extra = (src.height as f64 * slant.abs()).ceil() as u32 + 8;
    let bg = src.pixel(0, 0);
    let mut out = Frame::solid(bg, src.width + extra, src.height, 0);
    let mid_y = src.height as f64 * 0.5;
    for y in 0..src.height {
        for x in 0..out.width {
            let sx = x as f64 - (extra as f64 * 0.5) + (y as f64 - mid_y) * slant;
            if sx < 0.0 || sx >= (src.width as f64 - 1.0) {
                continue;
            }
            let x0 = sx.floor() as u32;
            let fx = sx - f64::from(x0);
            let p0 = src.pixel(x0, y);
            let p1 = src.pixel(x0 + 1, y);
            let mut px = [0u8; 4];
            for ch in 0..3 {
                px[ch] = (f64::from(p0[ch]) + (f64::from(p1[ch]) - f64::from(p0[ch])) * fx)
                    .round()
                    .clamp(0.0, 255.0) as u8;
            }
            px[3] = 255;
            out.set_pixel(x, y, px);
        }
    }
    out
}

#[test]
fn ten_and_eleven_digit_pans_are_detected_independently_of_phones() {
    let cards_only = configured(json!({"emails":false,"phones":false,"cards":true}));
    let phones_only = configured(json!({"emails":false,"phones":true,"cards":false}));
    let all = configured(json!({}));

    for pan in [
        "4111 1111 10",
        "4111111110",
        "4111 1111 112",
        "4111-1111-112",
        "4111 1111 1117",
        "4111 1111 1111 1111",
        "4111 1111 1111 1111 110",
    ] {
        let mut frame = draw_ui_frame(pan, 18, false, [230, 230, 230], [28, 28, 28]);
        let hits = cards_only.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![Kind::Card],
            "cards-only failed for PAN {pan}: {hits:?}"
        );
        let hits_all = all.areas(&frame, 0).unwrap();
        assert_eq!(
            hits_all.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![Kind::Card],
            "all-enabled failed for PAN {pan}: {hits_all:?}"
        );
        assert!(
            phones_only.areas(&frame, 0).unwrap().is_empty(),
            "phones-only should not misclassify PAN {pan}"
        );
        let original = frame.clone();
        assert!(cards_only.frame(&mut frame).unwrap());
        for y in 0..frame.height {
            for x in 0..frame.width {
                if original.pixel(x, y)[0] < 140 {
                    assert_eq!(frame.pixel(x, y), [0, 0, 0, 255], "{pan} ({x},{y})");
                }
            }
        }
    }

    // Invalid Luhn 10-digit number is not a payment card when phones are disabled.
    let non_luhn = draw_ui_frame("4111 1111 15", 18, false, [230, 230, 230], [28, 28, 28]);
    assert!(cards_only.areas(&non_luhn, 0).unwrap().is_empty());

    // Parenthesized 10-digit phone (even Luhn-valid) and '+' international phone stay phones.
    for phone in ["(202) 555-0134", "+1 202 555 0181"] {
        let frame = caption(phone, 2, false);
        assert!(
            cards_only.areas(&frame, 0).unwrap().is_empty(),
            "{phone} must not be classified as card"
        );
        let hits = all.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![Kind::Phone],
            "{phone}"
        );
    }
}

#[test]
fn joined_touching_characters_are_split_and_redacted() {
    let policy = configured(json!({}));
    for (text, kind) in [
        ("4111111111111111", Kind::Card),
        ("202-555-0147", Kind::Phone),
        ("USER@EXAMPLE.ORG", Kind::Email),
    ] {
        let mut frame = caption_joined(text, 2);
        let hits = policy.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![kind],
            "joined text {text}: {hits:?}"
        );
        let original = frame.clone();
        assert!(policy.frame(&mut frame).unwrap());
        for y in 0..frame.height {
            for x in 0..frame.width {
                if original.pixel(x, y)[0] < 120 {
                    assert_eq!(frame.pixel(x, y), [0, 0, 0, 255], "joined {text} ({x},{y})");
                }
            }
        }
    }
}

#[test]
fn rotated_and_tilted_text_is_detected_and_redacted() {
    let policy = configured(json!({}));
    for (text, kind) in [
        ("user@example.org", Kind::Email),
        ("202-555-0147", Kind::Phone),
        ("4111 1111 1111 1111", Kind::Card),
    ] {
        let base = draw_ui_frame(text, 18, false, [230, 230, 230], [24, 24, 24]);
        for angle in [90.0, 180.0, 270.0, 18.0, -20.0] {
            let mut rotated = rotate_frame(&base, angle);
            let hits = policy.areas(&rotated, 0).unwrap();
            assert_eq!(
                hits.iter().map(|h| h.1).collect::<Vec<_>>(),
                vec![kind],
                "{text} at {angle} deg: {hits:?}"
            );
            let original = rotated.clone();
            assert!(policy.frame(&mut rotated).unwrap());
            for y in 0..rotated.height {
                for x in 0..rotated.width {
                    if original.pixel(x, y)[0] < 120 {
                        assert_eq!(
                            rotated.pixel(x, y),
                            [0, 0, 0, 255],
                            "{text} at {angle} deg ({x},{y})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn tiny_bold_italic_chromatic_and_compressed_text_is_redacted() {
    let policy = configured(json!({}));

    // 1. Tiny 5px-tall micro-font text (at default min_height = 5).
    let micro_glyph = |ch: char| -> (&[u8], u32) {
        match ch {
            '0' => (&[0b111, 0b101, 0b101, 0b101, 0b111], 3),
            '1' => (&[0b010, 0b110, 0b010, 0b010, 0b111], 3),
            '2' => (&[0b111, 0b001, 0b111, 0b100, 0b111], 3),
            '4' => (&[0b101, 0b101, 0b111, 0b001, 0b001], 3),
            '5' => (&[0b111, 0b100, 0b111, 0b001, 0b111], 3),
            '7' => (&[0b111, 0b001, 0b010, 0b010, 0b010], 3),
            '-' => (&[0b000, 0b000, 0b111, 0b000, 0b000], 3),
            ' ' => (&[0, 0, 0, 0, 0], 2),
            _ => (&[0, 0, 0, 0, 0], 3),
        }
    };
    for (text, kind) in [
        ("4111 1111 1111 1111", Kind::Card),
        ("202-555-0147", Kind::Phone),
    ] {
        let mut frame = Frame::solid([235, 235, 235, 255], 120, 21, 0);
        let mut cx = 8u32;
        for ch in text.chars() {
            let (rows, gw) = micro_glyph(ch);
            for (y, &bits) in rows.iter().enumerate() {
                for x in 0..gw {
                    if bits & (1 << (gw - 1 - x)) != 0 {
                        frame.set_pixel(cx + x, 8 + y as u32, [24, 24, 24, 255]);
                    }
                }
            }
            cx += gw + 1;
        }
        let hits = policy.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![kind],
            "tiny 5px {text}: {hits:?}"
        );
    }

    // 2. Bold proportional text.
    for (text, kind) in [
        ("user@example.org", Kind::Email),
        ("202-555-0147", Kind::Phone),
        ("4111 1111 1111 1111", Kind::Card),
    ] {
        let frame = draw_ui_frame(text, 18, true, [230, 230, 230], [28, 28, 28]);
        let hits = policy.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![kind],
            "bold {text}: {hits:?}"
        );
    }

    // 3. Italic / slanted text with overlapping glyph bounding boxes.
    for (text, kind) in [
        ("user@example.org", Kind::Email),
        ("202-555-0147", Kind::Phone),
        ("4111 1111 1111 1111", Kind::Card),
    ] {
        let base = draw_ui_frame(text, 18, false, [230, 230, 230], [28, 28, 28]);
        let italic = shear_italic(&base, 0.22);
        let hits = policy.areas(&italic, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![kind],
            "italic {text}: {hits:?}"
        );
    }

    // 4. Equal-luma chromatic red text on green background (luma delta = 0).
    let chromatic = draw_ui_frame(
        "4111 1111 1111 1111",
        18,
        false,
        [45, 95, 45],
        [230, 40, 40],
    );
    let hits = policy.areas(&chromatic, 0).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.1).collect::<Vec<_>>(),
        vec![Kind::Card],
        "equal-luma chromatic: {hits:?}"
    );

    // 5. Heavily compressed lossy H.264 VBR video frame round-trip.
    use crate::media_pipeline::h264::{
        BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder,
    };
    let (w, h) = (320usize, 96usize);
    let mut canvas = vec![0x00e0e0e0u32; w * h];
    for (row, text) in ["user@example.org", "202-555-0147", "4111 1111 1111 1111"]
        .iter()
        .enumerate()
    {
        disc_library::ui_font::draw_text(
            &mut canvas,
            w as i32,
            h as i32,
            12,
            8 + row as i32 * 28,
            w as i32 - 20,
            18,
            text,
            18,
            false,
            0x00242424,
            0,
        );
    }
    let y_plane: Vec<u8> = canvas.iter().map(|p| (*p & 0xff) as u8).collect();
    let uv = vec![128u8; w * h / 4];
    let topology = crate::media_pipeline::active_topology(false);
    let mut cfg = H264EncoderConfig::new(w, h, 25, 160);
    cfg.rate_control = RateControlMode::Vbr;
    let mut enc = RealH264Encoder::with_config(cfg);
    let (pkt, _) = enc
        .try_encode_yuv420p(&topology, &y_plane, &uv, &uv, 0, true)
        .unwrap();
    let mut dec = BaselineH264Decoder::from_avcc(&enc.avcc_record()).unwrap();
    let decoded = dec.decode_avcc_sample(&pkt.avcc_sample).unwrap();
    let mut compressed = Frame::new(w as u32, h as u32, 0);
    for (dst, &luma) in compressed.bgra.chunks_exact_mut(4).zip(&decoded.y) {
        dst.copy_from_slice(&[luma, luma, luma, 255]);
    }
    let hits = policy.areas(&compressed, 0).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.1).collect::<Vec<_>>(),
        vec![Kind::Email, Kind::Phone, Kind::Card],
        "lossy H.264 compressed frame: {hits:?}"
    );
}

#[test]
fn internationalized_unicode_emails_and_non_ascii_digits_are_redacted() {
    let policy = configured(json!({}));

    // 1. Accented UTF-8 internationalized email (RFC 6531).
    let mut email = draw_ui_frame(
        "josé.müller@büro.de",
        18,
        false,
        [232, 232, 232],
        [28, 28, 28],
    );
    let hits = policy.areas(&email, 0).unwrap();
    assert_eq!(
        hits.iter().map(|h| h.1).collect::<Vec<_>>(),
        vec![Kind::Email],
        "internationalized email: {hits:?}"
    );
    let before = email.clone();
    assert!(policy.frame(&mut email).unwrap());
    for y in 0..email.height {
        for x in 0..email.width {
            if before.pixel(x, y)[0] < 130 {
                assert_eq!(email.pixel(x, y), [0, 0, 0, 255], "email ({x},{y})");
            }
        }
    }

    // 2. Arabic-Indic digits for card (16 digits) and phone (10 digits).
    let arabic_rows = |ch: char| -> Option<&'static [u8]> {
        match ch {
            '٠' => Some(&[0, 0, 0, 0b0011000, 0b0111100, 0b0011000, 0, 0, 0]),
            '١' => Some(&[
                0b0001000, 0b0001100, 0b0001100, 0b0001100, 0b0001100, 0b0001100, 0b0001100,
                0b0001100, 0b0001100,
            ]),
            '٢' => Some(&[
                0b1000010, 0b1100110, 0b0111100, 0b0011000, 0b0011000, 0b0011000, 0b0011000,
                0b0011000, 0b0011000,
            ]),
            '٤' => Some(&[
                0b0011100, 0b0110010, 0b0110000, 0b0011100, 0b0110000, 0b0110010, 0b0011110,
                0b0000110, 0b0000010,
            ]),
            '٥' => Some(&[
                0b0011000, 0b0111100, 0b1100110, 0b1100110, 0b1100110, 0b1100110, 0b0111100,
                0b0011000, 0,
            ]),
            '٧' => Some(&[
                0b1100011, 0b1100011, 0b0110110, 0b0110110, 0b0110110, 0b0011100, 0b0011100,
                0b0001000, 0b0001000,
            ]),
            '-' => Some(&[0, 0, 0, 0, 0b0111110, 0, 0, 0, 0]),
            _ => None,
        }
    };
    for (text, kind) in [
        ("٤١١١ ١١١١ ١١١١ ١١١١", Kind::Card),
        ("٢٠٢-٥٥٥-٠١٤٧", Kind::Phone),
    ] {
        let scale = 2u32;
        let mut frame = Frame::solid(
            [232, 232, 232, 255],
            40 + 18 * text.chars().count() as u32,
            40,
            0,
        );
        let mut cx = 16u32;
        for ch in text.chars() {
            if let Some(rows) = arabic_rows(ch) {
                let bits = rows.iter().fold(0u8, |a, &b| a | b);
                let left = (0..7).find(|&x| bits & (64 >> x) != 0).unwrap_or(0);
                let right = (0..7).rfind(|&x| bits & (64 >> x) != 0).unwrap_or(6) + 1;
                for (y, &row) in rows.iter().enumerate() {
                    for x in left..right {
                        if row & (64 >> x) != 0 {
                            for dy in 0..scale {
                                for dx in 0..scale {
                                    frame.set_pixel(
                                        cx + (x - left) as u32 * scale + dx,
                                        10 + y as u32 * scale + dy,
                                        [24, 24, 24, 255],
                                    );
                                }
                            }
                        }
                    }
                }
                cx += ((right - left) as u32 + 2) * scale;
            } else {
                cx += 5 * scale;
            }
        }
        let hits = policy.areas(&frame, 0).unwrap();
        assert_eq!(
            hits.iter().map(|h| h.1).collect::<Vec<_>>(),
            vec![kind],
            "Arabic-Indic {text}: {hits:?}"
        );
    }
}

#[test]
fn out_of_frame_and_partial_regions_clip_cleanly_on_frame_and_live_scene() {
    use crate::screen_capture::studio::{
        compositor::render_scene,
        scene::{Layer, Scene, SourceSpec},
        sources::SourceKind,
    };
    let _lock = crate::overrides::test_env_lock();
    let _dir = crate::overrides::TestDataDir::new("redaction-clip-region");
    let bg = [180, 190, 200, 255];

    // Wholly out-of-frame region produces no error and leaves the frame intact.
    let policy = configured(json!({
        "emails": false,
        "phones": false,
        "cards": false,
        "padding": 3,
        "regions": [{"x": 700, "y": 0, "width": 20, "height": 10}]
    }));
    let mut frame = Frame::solid(bg, 64, 32, 0);
    let before = frame.bgra.clone();
    assert!(!policy.frame(&mut frame).unwrap());
    assert_eq!(frame.bgra, before);

    // Partially overlapping region clips to frame bounds and masks only the overlap.
    let partial = configured(json!({
        "emails": false,
        "phones": false,
        "cards": false,
        "padding": 0,
        "regions": [{"x": 58, "y": 26, "width": 30, "height": 20}]
    }));
    let mut pframe = Frame::solid(bg, 64, 32, 0);
    assert!(partial.frame(&mut pframe).unwrap());
    assert_eq!(pframe.pixel(57, 26), bg);
    assert_eq!(pframe.pixel(58, 25), bg);
    assert_eq!(pframe.pixel(58, 26), [0, 0, 0, 255]);
    assert_eq!(pframe.pixel(63, 31), [0, 0, 0, 255]);

    // Live studio scene rendering succeeds when a saved live region lies outside the canvas.
    crate::engine_cli::operation(
        NAME,
        r#"{"action":"configure","enabled":true,"emails":false,"phones":false,"cards":false,
            "regions":[{"x":700,"y":0,"width":5,"height":5}],"workers":2}"#,
    )
    .unwrap();
    let mut scene = Scene::new("Live", 64, 32);
    scene.layers.push(Layer::full_canvas(
        "Backdrop",
        SourceSpec {
            kind: SourceKind::Window,
            id: "desk".into(),
        },
        64,
        32,
    ));
    let rendered = render_scene(&scene, 10, &mut |_| Ok(Some(Frame::solid(bg, 64, 32, 10))))
        .expect("out-of-frame live region must clip instead of aborting scene rendering");
    assert_eq!(rendered.pixel(0, 0), bg);
}

#[test]
fn workers_zero_saves_automatic_and_resolves_to_logical_cpu_count() {
    let _lock = crate::overrides::test_env_lock();
    let dir = crate::overrides::TestDataDir::new("redaction-workers-zero");
    let expected = memory_budget::host_cpu_cores();
    let configured_resp =
        crate::engine_cli::operation(NAME, r#"{"action":"configure","enabled":true,"workers":0}"#)
            .unwrap();
    assert_eq!(configured_resp["workers"], expected);
    let status = crate::engine_cli::operation(NAME, r#"{"action":"status"}"#).unwrap();
    assert_eq!(status["workers"], expected);
    // Persisted studio.json keeps 0 so automatic selection remains portable across hosts.
    let raw = std::fs::read_to_string(dir.path.join("studio.json")).unwrap();
    let doc: Value = serde_json::from_str(&raw).unwrap();
    let saved: Value = serde_json::from_str(doc["overrides"][NAME].as_str().unwrap()).unwrap();
    assert_eq!(saved["workers"], 0);
    assert_eq!(live().unwrap().workers, expected);
}

#[test]
fn mask_and_rect_arithmetic_guard_zero_and_out_of_bounds_inputs() {
    let inverted = Rect {
        x: 20,
        y: 30,
        end_x: 10,
        end_y: 12,
    };
    assert_eq!(inverted.width(), 0);
    assert_eq!(inverted.height(), 0);
    assert!(inverted.is_empty());

    let outside = Rect {
        x: 100,
        y: 80,
        end_x: 120,
        end_y: 90,
    };
    let padded = outside.padded(4, 64, 48);
    assert_eq!(padded.x, 64);
    assert_eq!(padded.end_x, 64);
    assert_eq!(padded.y, 48);
    assert_eq!(padded.end_y, 48);
    assert!(padded.is_empty());
    assert!(outside.intersect(Rect::full(64, 48)).is_empty());

    let mut empty: Vec<u8> = Vec::new();
    mask::stripes(&mut empty, 0, 0, |_, _| panic!("empty must not run")).unwrap();
    let mut non_empty = vec![1u8; 8];
    mask::stripes(&mut non_empty, 0, 2, |_, _| {
        panic!("zero stride must not run")
    })
    .unwrap();
    let mut single_worker_fallback = vec![0u8; 8];
    mask::stripes(&mut single_worker_fallback, 2, 0, |_, rows| rows.fill(7)).unwrap();
    assert!(single_worker_fallback.iter().all(|&v| v == 7));

    let policy = configured(json!({"regions":[{"x":0,"y":0,"width":4,"height":4}]}));
    let mut zero_frame = Frame::new(0, 0, 0);
    assert!(!policy.frame(&mut zero_frame).unwrap());
    policy.source_text(&mut zero_frame).unwrap();
}

#[test]
fn frame_digest_reuse_never_exposes_changed_frames() {
    let policy = configured(json!({"padding": 0}));
    let first = caption("202-555-0147", 2, false);
    let hits_first = policy.areas(&first, 0).unwrap();
    assert_eq!(hits_first.len(), 1);
    assert_eq!(hits_first[0].1, Kind::Phone);
    // Identical second frame reuses the exact detection geometry.
    let hits_repeat = policy.areas(&first, 40).unwrap();
    assert_eq!(hits_repeat, hits_first);

    // Shifting the private text to a new position invalidates the previous frame's
    // digest immediately so the newly positioned text is fully masked.
    let mut shifted = Frame::solid(first.pixel(0, 0), first.width + 40, first.height, 80);
    for y in 0..first.height {
        for x in 0..first.width {
            shifted.set_pixel(x + 32, y, first.pixel(x, y));
        }
    }
    let before = shifted.clone();
    assert!(policy.frame(&mut shifted).unwrap());
    for y in 0..shifted.height {
        for x in 0..shifted.width {
            if before.pixel(x, y) != before.pixel(0, 0) {
                assert_eq!(shifted.pixel(x, y), [0, 0, 0, 255], "shifted ({x},{y})");
            }
        }
    }
}
