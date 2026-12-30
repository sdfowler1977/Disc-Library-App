use super::*;
use crate::screen_capture::studio::sources::glyph_5x7;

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
        json!({"contrast":256}),
        json!({"style":"none"}),
        json!({"tolerance":1.1}),
        json!({"regions":[{"x":0,"y":0,"width":0,"height":1}]}),
        json!({"protected_windows":[0]}),
    ] {
        assert!(
            validate_defaults(bad.as_object().unwrap()).is_err(),
            "{bad}"
        );
    }
}
