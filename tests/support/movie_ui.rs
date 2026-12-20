#[test]
fn movie_controls_probe_and_convert_on_canvas() {
    use super::*;
    let _lock = crate::overrides::test_env_lock();
    let _data = crate::overrides::TestDataDir::new("movie-ui");
    let root = std::env::current_dir().unwrap();
    let output_dir = root.join("bloat/ui");
    std::fs::create_dir_all(&output_dir).unwrap();
    let supplied = root.join("bloat/samples/fade.mp4");
    let source = if supplied.is_file() {
        supplied
    } else {
        let generated = output_dir.join("movie-source.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-y",
                "-nostdin",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=red:size=64x48:rate=5:duration=1,fade=in:0:5",
                "-threads",
                "2",
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-g",
                "1",
            ])
            .arg(&generated)
            .status()
            .expect("ffmpeg is required to prepare this test input");
        assert!(status.success(), "sample generation failed");
        generated
    };
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let output = output_dir.join(format!("movie-conversion-{stamp}.mp4"));
    let mut app = App::new(start(true));
    let mut canvas = Canvas::new(1200, 750);
    app.action("operations_page").unwrap();
    app.action("op:kind:movie_file").unwrap();
    app.draw(&mut canvas);
    for key in [
        "op:pick:source",
        "op:field:source",
        "op:field:output",
        "op:action:probe",
        "op:action:convert",
    ] {
        let hit = app
            .hits
            .iter()
            .find(|hit| hit.action == key)
            .unwrap_or_else(|| panic!("missing {key}"));
        assert!(hit.w >= 24 && hit.h >= 24);
    }
    let field_hit = app
        .hits
        .iter()
        .find(|hit| hit.action == "op:field:source")
        .unwrap();
    app.hover = (field_hit.x + field_hit.w / 2, field_hit.y + field_hit.h / 2);
    let selected = app
        .at()
        .map(|index| app.hits[index].action.clone())
        .unwrap();
    assert_eq!(selected, "op:field:source");
    app.action(&selected).unwrap();
    app.input(source.to_str().unwrap());
    app.action("op:field:bitrate_kbps").unwrap();
    app.input("invalid");
    execute(&mut app, &mut canvas);
    assert!(
        app.operation.result.contains("MP4"),
        "{}",
        app.operation.result
    );
    assert!(
        app.operation.result.contains("Picture"),
        "{}",
        app.operation.result
    );
    assert!(!app.operation.result.contains('{'));
    app.action("op:action:convert").unwrap();
    app.action("op:field:output").unwrap();
    app.input(output.to_str().unwrap());
    app.action("op:execute").unwrap();
    assert!(app.operation.result.contains("Bitrate"));
    app.operation.bitrate = String::new();
    execute(&mut app, &mut canvas);
    assert!(output.is_file(), "{}", app.operation.result);
    assert!(
        app.operation.result.contains("Saved"),
        "{}",
        app.operation.result
    );
    app.draw(&mut canvas);
    let image = crate::snapshot_png::encode(1200, 750, canvas.data(), &[]);
    std::fs::write(output_dir.join("movie-conversion.png"), image).unwrap();
    for (name, expected) in [
        ("transport.m2ts", "M2TS"),
        ("video.wmv", "ASF"),
        ("tagged.wmv", "WMV2"),
        ("key.wmv", "WMV3"),
        ("keys.wmv", "WMV3"),
        ("animation.bk2", "BINK"),
        ("pictures.avi", "AVI"),
        ("high.mp4", "MP4"),
        ("complex.mp4", "HEVC"),
    ] {
        let sample = root.join("bloat/samples").join(name);
        if sample.is_file() {
            app.action("op:action:probe").unwrap();
            app.operation.source = sample.to_string_lossy().into_owned();
            execute(&mut app, &mut canvas);
            assert!(
                app.operation.result.contains(expected),
                "{name}: {}",
                app.operation.result
            );
            if matches!(
                name,
                "transport.m2ts" | "pictures.avi" | "complex.mp4" | "high.mp4" | "tagged.wmv" | "keys.wmv"
            ) {
                let target = output_dir.join(format!("conversion-{stamp}-{name}.mp4"));
                app.action("op:action:convert").unwrap();
                app.operation.output = target.to_string_lossy().into_owned();
                execute(&mut app, &mut canvas);
                assert!(target.is_file(), "{name}: {}", app.operation.result);
                let info = crate::movie::probe(&target).unwrap();
                assert_eq!(info["samples"], if name == "keys.wmv" { 2 } else { 5 });
                assert_eq!(info["audio"].as_array().unwrap().len(), 2);
            }
        }
    }
}
