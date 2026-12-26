//! Public render, persistence, failure isolation, and byte-level export checks.
use disc_library::studio_compositor::*;
use serde_json::{json, Value};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Session(PathBuf);
impl Session {
    fn new() -> Self {
        let mut nonce = [0; 16];
        getrandom::fill(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!("compositor-{:x}", u128::from_le_bytes(nonce)));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.current_dir(&self.0).env("DISC_LIBRARY_DATA", &self.0);
        cmd
    }
    fn invoke(&self, request: &Value) -> Output {
        self.command()
            .args(["--studio-compositor", &request.to_string()])
            .output()
            .unwrap()
    }
    fn render(&self, request: &Value) -> Value {
        response(self.invoke(request))
    }
    fn refuse(&self, request: &Value) {
        let result = self.invoke(request);
        assert_eq!(result.status.code(), Some(1), "{result:?}");
        assert!(!result.stderr.is_empty());
    }
    fn read(&self, name: &str) -> Vec<u8> {
        fs::read(self.0.join(name)).unwrap()
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn response(result: Output) -> Value {
    assert!(result.status.success(), "{result:?}");
    serde_json::from_slice(&result.stdout).unwrap()
}

fn show() -> Value {
    let mut show = SceneCollection::new("PrivateStudioXYZ");
    let mut scene = Scene::new("main", "Main");
    scene.add_source(Source::new(
        "s",
        "Card",
        SourceKind::Image,
        SourceContent::External,
    ));
    show.add_scene(scene);
    serde_json::from_str(&show.to_json()).unwrap()
}

fn request(path: &str) -> Value {
    json!({"action":"render","show":show(),"sources":{"s":{"color":"#ff2010"}},"width":64,"height":64,"output":path})
}

#[test]
fn concurrent_outputs_and_aliases_never_replace_media() {
    let session = Session::new();
    let mut r = request("take.ppm");
    let mut writers = Vec::new();
    for _ in 0..4 {
        writers.push(
            session
                .command()
                .args(["--studio-compositor", &r.to_string()])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped())
                .spawn()
                .unwrap(),
        );
    }
    let results = writers
        .into_iter()
        .map(|child| child.wait_with_output().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        results.iter().filter(|v| v.status.success()).count(),
        1,
        "{results:?}"
    );
    let saved = session.read("take.ppm");
    assert_eq!(saved.len(), 12301);
    assert_eq!(&saved[13..16], &[255, 32, 16]);
    r["sources"]["s"] = json!({"image":"take.ppm"});
    r["width"] = json!(32);
    session.refuse(&r);
    fs::hard_link(session.0.join("take.ppm"), session.0.join("alias.ppm")).unwrap();
    r["output"] = json!("alias.ppm");
    session.refuse(&r);
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink("take.ppm", session.0.join("link.ppm")).unwrap();
        r["output"] = json!("link.ppm");
        session.refuse(&r);
    }
    assert_eq!(saved, session.read("take.ppm"));
    assert!(fs::read_dir(&session.0).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".render-")));
}

#[test]
fn invalid_precision_and_scene_extents_are_scoped_errors() {
    let session = Session::new();
    let mut r = request("invalid.ppm");
    r["show"]["scenes"][0]["sources"][0]["transform"]["position"][0] = json!(1e100);
    session.refuse(&r);
    r["show"] = show();
    r["show"]["scenes"][0]["sources"][0]["filters"] =
        json!([{"kind":"lut3d","cube":"LUT_3D_SIZE 4294967295"}]);
    session.refuse(&r);
    r["show"] = json!({"active":0,"scenes":[{"name":"Bad","width":4294967360u64,"height":64,"layers":[]}]});
    session.refuse(&r);
    r["show"]["scenes"][0]["width"] = json!(64);
    r["show"]["scenes"][0]["layers"] = json!("broken");
    session.refuse(&r);
    assert!(!session.0.join("invalid.ppm").exists());
}

#[test]
fn geometry_is_exact_or_refused_before_publication() {
    let session = Session::new();
    for (name, w, h) in [
        ("odd.mp4", 65, 67),
        ("tiny.mp4", 8, 16),
        ("wide.jpg", 65537, 1),
        ("tall.jpeg", 1, 65536),
        ("empty.ppm", 0, 8),
        ("overflow.png", u32::MAX, u32::MAX),
    ] {
        let mut r = request(name);
        r["width"] = json!(w);
        r["height"] = json!(h);
        session.refuse(&r);
        assert!(!session.0.join(name).exists());
    }
    for name in ["still.bmp", "still.jpg", "still.mp4", "still.png"] {
        let report = session.render(&request(name));
        assert_eq!(
            (report["width"].as_u64(), report["height"].as_u64()),
            (Some(64), Some(64))
        );
        let bytes = session.read(name);
        match name {
            "still.bmp" => assert_eq!(&bytes[18..26], &[64, 0, 0, 0, 64, 0, 0, 0]),
            "still.png" => assert_eq!(&bytes[16..24], &[0, 0, 0, 64, 0, 0, 0, 64]),
            "still.jpg" => {
                let sof = bytes.windows(2).position(|s| s == [255, 192]).unwrap();
                assert_eq!(&bytes[sof + 5..sof + 9], &[0, 64, 0, 64]);
            }
            _ => {
                let header = bytes
                    .windows(4)
                    .enumerate()
                    .find(|(at, s)| *s == b"avc1" && *at > 32)
                    .unwrap()
                    .0;
                assert_eq!(&bytes[header + 28..header + 32], &[0, 64, 0, 64]);
            }
        }
    }
}

#[test]
fn high_depth_samples_and_transparent_png_survive_without_metadata() {
    let session = Session::new();
    let data = b"P6\n# native range\n1 1\n65535\n\x12\x34\x00\x01\xff\xff";
    fs::write(session.0.join("sample.ppm"), data).unwrap();
    let mut r = request("exact.ppm");
    r["width"] = json!(1);
    r["height"] = json!(1);
    r["bit_depth"] = json!(16);
    r["sources"]["s"] = json!({"image":"sample.ppm"});
    r["show"]["scenes"][0]["sources"][0]["filters"] = json!([
        {"kind":"scale","width":2,"height":2},
        {"kind":"scale","width":1,"height":1}
    ]);
    session.render(&r);
    assert!(session.read("exact.ppm").ends_with(&data[data.len() - 6..]));
    r["transparent"] = json!(true);
    r["show"]["scenes"][0]["sources"][0]["opacity"] = json!(0.5);
    for name in ["first.png", "repeat.png"] {
        r["output"] = json!(name);
        session.render(&r);
    }
    let png = session.read("first.png");
    assert_eq!(png, session.read("repeat.png"));
    assert_eq!(&png[24..26], &[16, 6]);
    assert!(png
        .windows(8)
        .any(|part| part == [0x12, 0x34, 0, 1, 255, 255, 128, 0]));
    for key in ["PrivateStudioXYZ", "Captured", "Screen", "tEXt", "tIME"] {
        assert!(!png.windows(key.len()).any(|data| data == key.as_bytes()));
    }
}

#[test]
fn nested_scene_identity_and_actual_frame_requests() {
    let session = Session::new();
    let mut r = request("nested.ppm");
    let mut child = r["show"]["scenes"][0].clone();
    child["name"] = json!("Blue");
    r["show"]["scenes"].as_array_mut().unwrap().push(child);
    r["scene"] = json!("Blue");
    session.refuse(&r);
    r["show"]["scenes"][1]["id"] = json!("blue");
    r["show"]["scenes"][1]["sources"][0]["id"] = json!("remote");
    r["show"]["scenes"][0]["sources"][0]["content"] = json!({"kind":"scene","scene":"blue"});
    r["scene"] = json!("main");
    let mut hidden = r["show"]["scenes"][1]["sources"][0].clone();
    hidden["id"] = json!("hidden");
    hidden["visible"] = json!(false);
    r["show"]["scenes"][1]["sources"]
        .as_array_mut()
        .unwrap()
        .push(hidden);
    let outcome = session.render(&r);
    assert_eq!(outcome["partial"], true);
    assert_eq!(outcome["sources_without_frames"], json!(["remote"]));
    r["sources"]["remote"] = json!({"color":"0000ff"});
    r["output"] = json!("blue.ppm");
    assert_eq!(session.render(&r)["partial"], false);
    assert!(session.read("blue.ppm").ends_with(&[0, 0, 255]));
    r["show"]["scenes"][1]["sources"][0]["content"] = json!({"kind":"scene","scene":"main"});
    r["output"] = json!("loop.ppm");
    session.refuse(&r);
    assert!(!session.0.join("loop.ppm").exists());
}

#[test]
fn preferences_cancellation_and_memory_refusals_are_local() {
    let session = Session::new();
    let set = |pair: &str| {
        session
            .command()
            .args(["--settings-set", pair])
            .output()
            .unwrap()
    };
    assert!(!set(r#"studio_compositor={"width":"32"}"#).status.success());
    response(set(
        r#"studio_compositor={"width":32,"show_file":"unused.json","sources_file":"absent.json"}"#,
    ));
    let status = || {
        response(
            session
                .command()
                .args(["--studio-compositor", "status"])
                .output()
                .unwrap(),
        )
    };
    assert_eq!(status()["action"], "status");
    let mut r = request("out.ppm");
    r.as_object_mut().unwrap().remove("width");
    r["cancel_file"] = json!("stop");
    fs::write(session.0.join("stop"), b"cancel").unwrap();
    session.refuse(&r);
    r["cancel_file"] = json!("next");
    response(set("memory_budget.ceiling_bytes=1"));
    session.refuse(&r);
    assert!(!session.0.join("out.ppm").exists());
    assert_eq!(status()["action"], "status");
    let answer = response(
        session
            .command()
            .args(["--yolo", "--studio-compositor", "render", &r.to_string()])
            .output()
            .unwrap(),
    );
    assert_eq!(answer["width"], 32);
    assert_eq!(answer["height"], 64);
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(answer["compute"]["workers"].as_u64().unwrap() > 1);
    }
    assert_eq!(session.read("out.ppm").len(), 13 + 32 * 64 * 3);
}
