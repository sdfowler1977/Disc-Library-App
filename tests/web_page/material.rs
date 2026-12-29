// Input documents for both the UI and headless rendering tests.
pub fn overlay(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("overlay.html");
    std::fs::write(&path, include_str!("overlay.html")).unwrap();
    std::fs::write(dir.join("worker.js"), include_str!("worker.js")).unwrap();
    std::fs::write(
        dir.join("panel.html"),
        r#"<html><body style="margin:0;background:#008040"></body></html>"#,
    )
    .unwrap();
    std::fs::write(dir.join("badge.svg"),r##"<svg width="32" height="32" xmlns="http://www.w3.org/2000/svg"><rect width="32" height="32" fill="#ff00ff"/></svg>"##).unwrap();
    path
}
pub fn verify(report: &serde_json::Value, output: &std::path::Path) {
    assert_eq!(report["script_errors"], serde_json::json!([]), "{report}");
    assert_eq!(report["warnings"], serde_json::json!([]), "{report}");
    assert_eq!(report["title"], "Live caption", "{report}");
    for msg in ["blue 255", "worker On air", "record On air"] {
        assert!(
            report["console_logs"].to_string().contains(msg),
            "{msg} missing from {report}"
        );
    }
    let ppm = std::fs::read(output).unwrap();
    let pixels = ppm.strip_prefix(b"P6\n128 32\n255\n").unwrap();
    for (x, expected) in [
        (16, [0, 128, 64]),
        (48, [255, 0, 255]),
        (80, [0, 0, 255]),
        (112, [255, 255, 0]),
    ] {
        let offset = 3 * (16 * 128 + x);
        assert_eq!(&pixels[offset..offset + 3], &expected, "x={x} {report}");
    }
}
