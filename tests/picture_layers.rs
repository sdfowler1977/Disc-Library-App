#[path = "../src/interchange_atoms.rs"]
mod interchange_atoms;
#[path = "../src/media_pipeline/mpeg2.rs"]
mod mpeg2;

use serde_json::{json, Value as JsonValue};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
#[path = "../src/keyframe_motion.rs"]
mod keyframe_motion;

use keyframe_motion::{
    Easing, Image16, Keyframe, Matrix4, Property, PropertyTracks, Sampling, Track, Value, Warp,
};

#[test]
fn timed_properties_change_binary_samples() {
    let mut tracks = PropertyTracks::default();
    let mut position = Track::new(Property::Position);
    position
        .add_key(Keyframe::new(
            0.0,
            Value::vector(&[0.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .unwrap();
    position
        .add_key(Keyframe::new(
            2.0,
            Value::vector(&[1.0, 0.0, 0.0]),
            Easing::Linear,
        ))
        .unwrap();
    tracks.position = Some(position);
    let mut opacity = Track::new(Property::Opacity);
    opacity
        .add_key(Keyframe::new(0.0, Value::scalar(0.0), Easing::Linear))
        .unwrap();
    opacity
        .add_key(Keyframe::new(2.0, Value::scalar(1.0), Easing::Linear))
        .unwrap();
    tracks.opacity = Some(opacity);
    assert_eq!(tracks.transform_at(1.0).position[0], 0.5);
    assert_eq!(tracks.transform_at(1.0).opacity, 0.5);
    let source = Image16::from_samples(3, 1, vec![[65535, 0, 0], [0, 0, 0], [0, 0, 0]]).unwrap();
    let mut output = Image16::new(3, 1);
    Warp::new(Matrix4::translation([1.0, 0.0, 0.0]), Sampling::Bilinear)
        .sample_into(&source, &mut output)
        .unwrap();
    assert_eq!(output.samples()[1], [65535, 0, 0]);
}

#[test]
fn field_order_is_binary_round_trip() {
    let order = interchange_atoms::FieldOrder {
        fields: 2,
        detail: 9,
    };
    let bytes = interchange_atoms::write_field_order(&order).unwrap();
    assert_eq!(&bytes[..8], &[0, 0, 0, 10, b'f', b'i', b'e', b'l']);
    assert_eq!(interchange_atoms::parse_field_order(&bytes).unwrap(), order);
    assert!(
        interchange_atoms::write_field_order(&interchange_atoms::FieldOrder {
            fields: 2,
            detail: 3
        })
        .is_err()
    );
}

fn work() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("picture-layers-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    let mut settings = [""; 11];
    settings[9] = "true";
    fs::write(path.join("settings"), settings.join("\n")).unwrap();
    path
}
fn call(dir: &Path, name: &str, request: JsonValue) -> JsonValue {
    let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", dir)
        .args([format!("--{}", name.replace('_', "-")), request.to_string()])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}: {}",
        name,
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
}
fn source(dir: &Path) -> PathBuf {
    let source = dir.join("source.m2v");
    let data = mpeg2::generate_mpeg2_clip(&mpeg2::Mpeg2ClipSpec {
        width: 64,
        height: 32,
        aspect: mpeg2::VideoAspect::Ratio4x3,
        frame_count: 4,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    fs::write(&source, data).unwrap();
    source
}
#[test]
fn command_writes_timed_layers_and_interchange_atoms() {
    let dir = work();
    let src = source(&dir);
    let movie = dir.join("layers.mp4");
    let graphics = call(
        &dir,
        "motion_graphics",
        json!({"source":src,"output":movie,"layers":[
            {"title":"A","font_size":7,"title_x":2,"title_y":2,"start_frame":0,"end_frame":2,"keyframes":[{"frame":0,"position":[0,0],"opacity":0.2},{"frame":1,"position":[4,0],"opacity":1.0}]},
            {"title":"B","font_size":7,"title_x":2,"title_y":2,"start_frame":2,"end_frame":4,"keyframes":[{"frame":0,"scale":[1,1],"rotation":0},{"frame":1,"scale":[1.5,1.5],"rotation":30}]}
        ]}),
    );
    assert_eq!(graphics["frames"], 4);
    let wrong = dir.join("interchange.mkv");
    let rejected = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--interchange-atoms",
            &json!({"source":movie,"output":wrong,"horizontal":4,"vertical":3}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(!wrong.exists());
    let output = dir.join("atoms.mp4");
    let edited = call(
        &dir,
        "interchange_atoms",
        json!({"source":movie,"output":output,"horizontal":4,"vertical":3,"crop_width_n":64,"crop_width_d":1,"crop_height_n":32,"crop_height_d":1,"fields":2,"field_detail":9,"colour":"bt2020_pq","timecode":{"rate":"29.97","hours":1,"minutes":2,"seconds":3,"frames":4,"drop_frame":true},"chapters":[{"start_ms":0,"label":"Start"},{"start_ms":500,"label":"Middle"}],"chapter_duration_ms":1000,"track_name":"Picture"}),
    );
    assert_eq!(edited["frames"], 4);
    assert_eq!(edited["atoms"]["field_order"]["detail"], 9);
    assert_eq!(edited["atoms"]["clean_aperture"]["width"], json!([64, 1]));
    assert_eq!(edited["atoms"]["chapters"].as_array().unwrap().len(), 2);
    assert_eq!(edited["atoms"]["track_name"], "Picture");
    let bytes = fs::read(output).unwrap();
    for tag in [b"pasp", b"colr", b"fiel", b"tmcd", b"chpl", b"ctra"] {
        assert!(bytes.windows(4).any(|w| w == tag));
    }
    let second = dir.join("roundtrip.mp4");
    let read = call(
        &dir,
        "interchange_atoms",
        json!({"source":dir.join("atoms.mp4"),"output":second}),
    );
    assert_eq!(read["horizontal"], 4);
    assert_eq!(read["vertical"], 3);
    assert_eq!(read["atoms"]["track_name"], "Picture");
    assert_eq!(read["atoms"]["timecode"]["rate"], "29.97");
    assert_eq!(read["atoms"]["chapter_track"]["duration_ms"], 1000);
}

#[test]
fn timecode_forms_match_on_real_mp4_and_incomplete_edit_is_refused() {
    let dir = work();
    let movie = dir.join("timecode-source.mp4");
    call(
        &dir,
        "motion_graphics",
        json!({
            "source":source(&dir), "output":movie,
            "layers":[{"title":"Clock","font_size":7,"start_frame":0,"end_frame":4}]
        }),
    );
    let object = dir.join("timecode-object.mp4");
    let flat = dir.join("timecode-flat.mp4");
    let object_result = call(
        &dir,
        "interchange_atoms",
        json!({
            "source":movie,"output":object,"timecode":{"rate":"24","hours":1}
        }),
    );
    let flat_result = call(
        &dir,
        "interchange_atoms",
        json!({
            "source":movie,"output":flat,"timecode_rate":"24","timecode_hours":1
        }),
    );
    assert_eq!(
        object_result["atoms"]["timecode"],
        flat_result["atoms"]["timecode"]
    );
    assert_eq!(
        flat_result["atoms"]["timecode"],
        json!({
            "rate":"24","hours":1,"minutes":0,"seconds":0,"frames":0,"drop_frame":false
        })
    );
    assert_eq!(fs::read(&object).unwrap(), fs::read(&flat).unwrap());

    let numeric = dir.join("timecode-numeric.mp4");
    call(
        &dir,
        "interchange_atoms",
        json!({
            "source":movie,"output":numeric,"timecode_rate":24.0,"timecode_hours":1
        }),
    );
    assert_eq!(fs::read(&object).unwrap(), fs::read(&numeric).unwrap());

    let ratio = dir.join("ratio.mp4");
    let spacing = dir.join("spacing.mp4");
    call(
        &dir,
        "interchange_atoms",
        json!({
            "source_path":movie,"output":ratio,"pixel_aspect_ratio":{"horizontal":4,"vertical":3}
        }),
    );
    call(
        &dir,
        "interchange_atoms",
        json!({
            "source":movie,"output":spacing,"horizontal":4,"vertical":3
        }),
    );
    assert_eq!(fs::read(&ratio).unwrap(), fs::read(&spacing).unwrap());
    assert_ne!(fs::read(&ratio).unwrap(), fs::read(&movie).unwrap());

    for request in [
        json!({"source":movie,"output":dir.join("missing-flat.mp4"),"timecode_hours":1}),
        json!({"source":movie,"output":dir.join("missing-object.mp4"),"timecode":{"hours":1}}),
    ] {
        let output = PathBuf::from(request["output"].as_str().unwrap());
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--interchange-atoms", &request.to_string()])
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(String::from_utf8_lossy(&result.stderr).contains("Missing timecode rate"));
        assert!(!output.exists());
    }

    for (idx, (flat_key, flat_value)) in [
        ("timecode_rate", json!("29.97")),
        ("timecode_hours", json!(2)),
        ("timecode_minutes", json!(3)),
        ("timecode_seconds", json!(4)),
        ("timecode_frames", json!(5)),
        ("timecode_drop_frame", json!(true)),
        ("rate", json!("29.97")),
        ("drop_frame", json!(true)),
    ]
    .into_iter()
    .enumerate()
    {
        let mixed_out = dir.join(format!("mixed-tc-{idx}.mp4"));
        let request = json!({
            "source": movie,
            "output": mixed_out,
            "timecode": {"rate": "24", "hours": 1},
            flat_key: flat_value
        });
        let result = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &dir)
            .args(["--interchange-atoms", &request.to_string()])
            .output()
            .unwrap();
        assert!(
            !result.status.success(),
            "{flat_key} unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            stderr.contains("Use either timecode or flat timecode fields"),
            "{flat_key}: {stderr}"
        );
        assert!(!mixed_out.exists());
    }

    let mixed_par_out = dir.join("mixed-par.mp4");
    let mixed_par = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--interchange-atoms",
            &json!({
                "source": movie,
                "output": mixed_par_out,
                "pixel_aspect_ratio": {"horizontal": 4, "vertical": 3},
                "horizontal": 16
            })
            .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!mixed_par.status.success());
    assert!(String::from_utf8_lossy(&mixed_par.stderr)
        .contains("Use either pixel_aspect_ratio or flat spacing fields"));
    assert!(!mixed_par_out.exists());

    // Saved flat timecode settings work when requests omit timecode, and can be
    // cleanly overridden by a nested timecode request (or vice versa).
    let set_flat = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--settings-set",
            r#"interchange_atoms={"timecode_rate":"24","timecode_hours":1}"#,
        ])
        .output()
        .unwrap();
    assert!(
        set_flat.status.success(),
        "{}",
        String::from_utf8_lossy(&set_flat.stderr)
    );
    let inherited_flat = dir.join("inherited-flat.mp4");
    let inherited_res = call(
        &dir,
        "interchange_atoms",
        json!({"source": movie, "output": inherited_flat}),
    );
    assert_eq!(inherited_res["atoms"]["timecode"]["rate"], "24");
    assert_eq!(inherited_res["atoms"]["timecode"]["hours"], 1);
    assert_eq!(
        fs::read(&inherited_flat).unwrap(),
        fs::read(&object).unwrap()
    );

    let override_nested = dir.join("override-nested.mp4");
    let override_res = call(
        &dir,
        "interchange_atoms",
        json!({"source": movie, "output": override_nested, "timecode": {"rate": "29.97", "hours": 2, "drop_frame": true}}),
    );
    assert_eq!(
        override_res["atoms"]["timecode"],
        json!({"rate":"29.97","hours":2,"minutes":0,"seconds":0,"frames":0,"drop_frame":true})
    );

    let set_nested = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--settings-set",
            r#"interchange_atoms={"timecode":{"rate":"24","hours":1}}"#,
        ])
        .output()
        .unwrap();
    assert!(
        set_nested.status.success(),
        "{}",
        String::from_utf8_lossy(&set_nested.stderr)
    );
    let override_flat = dir.join("override-flat.mp4");
    let override_flat_res = call(
        &dir,
        "interchange_atoms",
        json!({"source": movie, "output": override_flat, "rate": "30", "timecode_hours": 3}),
    );
    assert_eq!(
        override_flat_res["atoms"]["timecode"],
        json!({"rate":"30","hours":3,"minutes":0,"seconds":0,"frames":0,"drop_frame":false})
    );
}

#[test]
fn command_animates_video_properties() {
    let dir = work();
    let input = source(&dir);
    let output = dir.join("motion.mp4");
    let result = call(
        &dir,
        "keyframe_motion",
        json!({"source":input,"output":output,"keyframes":[
            {"frame":0,"position":[0,0],"scale":[1,1],"rotation":0,"opacity":1,"crop":[0,0,64,32],"easing":"ease_in"},
            {"frame":3,"position":[6,0],"scale":[0.8,0.8],"rotation":30,"opacity":0.5,"crop":[4,2,60,30]}
        ]}),
    );
    assert_eq!(result["frames"], 4);
    assert!(fs::metadata(output).unwrap().len() > 100);
}

#[test]
fn command_moves_picture_samples() {
    let dir = work();
    let source = dir.join("source.ppm");
    let output = dir.join("shifted.ppm");
    let mut bytes = b"P6\n3 1\n255\n".to_vec();
    bytes.extend_from_slice(&[255, 0, 0, 0, 0, 0, 0, 0, 0]);
    fs::write(&source, bytes).unwrap();
    let result = call(
        &dir,
        "keyframe_motion",
        json!({"source":source,"output":output,"keyframes":[{"frame":0,"position":[1,0],"opacity":1,"scale":[1,1],"crop":[0,0,3,1]}]}),
    );
    assert_eq!(result["frames"], 1);
    let shifted = fs::read(output).unwrap();
    assert_eq!(
        &shifted[shifted.len() - 9..],
        &[0, 0, 0, 255, 0, 0, 0, 0, 0]
    );
    let wrong = dir.join("wrong.mkv");
    let rejected = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--keyframe-motion",
            &json!({"source":source,"output":wrong,"keyframes":[{"frame":0,"position":[1,0]}]})
                .to_string(),
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(!wrong.exists());
    let rejected_interchange = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &dir)
        .args([
            "--interchange-atoms",
            &json!({"source":source,"output":wrong}).to_string(),
        ])
        .output()
        .unwrap();
    assert!(!rejected_interchange.status.success());
    assert!(!wrong.exists());
}
