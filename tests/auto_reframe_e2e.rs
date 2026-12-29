//! The automatic reframe, end to end.
//!
//! The test builds a real movie with a picture, a sound track and chapter
//! markers, reframes it through the command line, and reads the result back.
//! Nothing here is stubbed: the movie is decoded, cut and written by the
//! product's own engine.

use disc_library::media_pipeline::{h264, mkv, mp4};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn call(work: &Path, operation: &str, request: Value) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", work)
        .arg(format!("--{}", operation.replace('_', "-")))
        .arg(request.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{operation} failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap_or_else(|error| {
        panic!(
            "{operation} answered with unreadable JSON: {error}: {}",
            String::from_utf8_lossy(&output.stdout)
        )
    })
}

fn wave(path: &Path) {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36u32 + 8192 * 4).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&48_000u32.to_le_bytes());
    bytes.extend_from_slice(&192_000u32.to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&(8192u32 * 4).to_le_bytes());
    for index in 0..8192usize {
        let sample = (((index % 97) as i16) - 48) * 400;
        bytes.extend_from_slice(&sample.to_le_bytes());
        bytes.extend_from_slice(&(-sample).to_le_bytes());
    }
    fs::write(path, bytes).unwrap();
}

/// A working folder that belongs to this test alone.
fn work_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let work = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!("auto-reframe-{tag}-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&work).unwrap();
    work
}

/// A real movie: a picture, a sound track and chapter markers.
fn movie(work: &Path) -> PathBuf {
    let picture = work.join("picture.m2v");
    fs::write(
        &picture,
        disc_library::media_pipeline::mpeg2::generate_mpeg2_clip(
            &disc_library::media_pipeline::mpeg2::Mpeg2ClipSpec {
                width: 320,
                height: 240,
                aspect: disc_library::media_pipeline::mpeg2::VideoAspect::Ratio4x3,
                frame_count: 12,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            },
        ),
    )
    .unwrap();
    let sound = work.join("sound.wav");
    wave(&sound);
    let mixed = work.join("mixed.mp4");
    call(
        work,
        "studio_audio_mixer",
        json!({"source":picture,"output":mixed,"media":true,
        "tracks":[{"source":picture},{"source":sound}]}),
    );
    let marked = work.join("marked.mp4");
    call(
        work,
        "interchange_atoms",
        json!({"source":mixed,"output":marked,
        "chapters":[{"start_ms":0,"label":"Opening"},{"start_ms":400,"label":"Middle"}]}),
    );
    marked
}

/// The first picture of a movie, as it comes back out of the decoder.
fn first_picture(path: &Path) -> (usize, usize, Vec<u8>) {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("decoder");
    let mut file = fs::File::open(path).unwrap();
    let sample = mp4::read_sample(&mut file, video, 0).expect("sample");
    let picture = decoder.decode_avcc_sample(&sample).expect("decode");
    (picture.width, picture.height, picture.y)
}

#[test]
fn a_movie_is_reframed_to_vertical_and_keeps_its_sound_and_chapters() {
    let work = work_dir("vertical");
    let source = movie(&work);
    let before = mp4::read_tracks(&source).expect("source tracks");
    let source_video = before.iter().find(|track| track.is_video()).expect("video");
    let source_pictures = source_video.sizes.len();
    let source_rate = (source_video.timescale, source_video.sample_delta);
    let source_sound = before.iter().filter(|track| track.is_audio()).count();
    let source_chapters = mp4::read_chapters(&source).expect("source chapters");
    assert_eq!(source_sound, 1, "the movie holds one sound track");
    assert_eq!(source_chapters.len(), 2, "the movie holds two markers");

    let output = work.join("vertical.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":output,"aspect":"9:16"}),
    );

    // The written picture is the shape that was asked for.
    let tracks = mp4::read_tracks(&output).expect("result tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (134, 240));
    assert_eq!(receipt["width"], 134);
    assert_eq!(receipt["height"], 240);
    assert_eq!(receipt["aspect"], "9:16");
    assert_eq!(receipt["shape"], "Vertical");

    // The rate of the pictures is the rate of the source.
    assert_eq!((video.timescale, video.sample_delta), source_rate);
    assert_eq!(video.sizes.len(), source_pictures);

    // The sound and the markers travel with the movie.
    assert_eq!(
        tracks.iter().filter(|track| track.is_audio()).count(),
        source_sound
    );
    assert_eq!(receipt["audio_tracks"], source_sound);
    let chapters = mp4::read_chapters(&output).expect("result chapters");
    assert_eq!(chapters.len(), source_chapters.len());
    for (read, written) in chapters.iter().zip(source_chapters.iter()) {
        assert_eq!(read.start_ms, written.start_ms);
        assert_eq!(read.label, written.label);
    }
    assert_eq!(receipt["chapters"], source_chapters.len());

    // The receipt tells the truth about what was written.
    assert_eq!(receipt["frames"], source_pictures);
    assert!(receipt["cuts"].as_u64().unwrap() <= source_pictures as u64);

    // No line of the picture is a black bar.
    let (width, height, luma) = first_picture(&output);
    assert_eq!((width, height), (134, 240));
    for row in 0..height {
        let line = &luma[row * width..(row + 1) * width];
        assert!(
            line.iter().any(|value| *value > 8),
            "row {row} of the result is a black bar"
        );
    }
}

#[test]
fn a_movie_is_reframed_to_square_and_to_a_taller_shape() {
    let work = work_dir("square");
    let source = movie(&work);

    let square = work.join("square.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":square,"aspect":"1:1"}),
    );
    let tracks = mp4::read_tracks(&square).expect("square tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (240, 240));
    assert_eq!(receipt["width"], 240);
    assert_eq!(receipt["height"], 240);
    assert_eq!(receipt["shape"], "Square");

    let tall = work.join("tall.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":tall,"aspect":"4:5"}),
    );
    let tracks = mp4::read_tracks(&tall).expect("tall tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (192, 240));
    assert_eq!(receipt["aspect"], "4:5");
    assert_eq!(receipt["shape"], "Portrait");
}

#[test]
fn a_movie_can_be_reframed_with_the_whole_frame_and_a_filled_background() {
    let work = work_dir("filled");
    let source = movie(&work);
    let output = work.join("filled.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":output,"aspect":"1:1","fill":"blur"}),
    );
    assert_eq!(receipt["fill"], "blur");
    assert_eq!(receipt["width"], 240);
    assert_eq!(receipt["height"], 240);

    let tracks = mp4::read_tracks(&output).expect("result tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (240, 240));
    assert_eq!(tracks.iter().filter(|track| track.is_audio()).count(), 1);
    assert_eq!(mp4::read_chapters(&output).expect("chapters").len(), 2);

    // The background carries the picture, so no part of the frame is a black
    // bar.
    let (width, height, luma) = first_picture(&output);
    assert_eq!((width, height), (240, 240));
    for row in 0..height {
        let line = &luma[row * width..(row + 1) * width];
        assert!(
            line.iter().any(|value| *value > 8),
            "row {row} of the result is a black bar"
        );
    }
}

#[test]
fn a_movie_can_be_reframed_with_a_chosen_output_size_and_a_chosen_cut() {
    let work = work_dir("chosen");
    let source = movie(&work);
    let output = work.join("chosen.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source":source,
            "output":output,
            "aspect":"9:16",
            "output_width":1080,
            "output_height":1920,
            "tracking_speed":0.6,
            "smoothing":0.3,
            "safe_margin":0.1,
            "keyframes":[{"time_ms":0,"center_x":0.25,"center_y":0.5,"width":0.5,"height":0.5}],
        }),
    );
    assert_eq!(receipt["width"], 1080);
    assert_eq!(receipt["height"], 1920);
    assert_eq!(receipt["aspect"], "9:16");
    assert_eq!(receipt["settings"]["tracking_speed"], 0.6);
    assert_eq!(receipt["settings"]["smoothing"], 0.3);
    assert_eq!(receipt["settings"]["safe_margin"], 0.1);
    assert_eq!(
        receipt["settings"]["keyframes"].as_array().unwrap().len(),
        1
    );

    let tracks = mp4::read_tracks(&output).expect("result tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (1080, 1920));
    assert_eq!(tracks.iter().filter(|track| track.is_audio()).count(), 1);
    assert_eq!(mp4::read_chapters(&output).expect("chapters").len(), 2);
}

/// A real movie that holds two sound tracks.
///
/// Each track carries its own language, so the finished file can be checked
/// for both of them and not only for their number.
fn two_sound_track_movie(work: &Path) -> PathBuf {
    use disc_library::media_pipeline::ac3;
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Writer};
    use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

    let width = 64usize;
    let height = 32usize;
    let frames = 4u64;
    let path = work.join("two-tracks.mp4");
    let mut encoder = RealH264Encoder::new(width, height, 25, 400);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer = Mp4Writer::create(
        &path,
        width as u32,
        height as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .expect("writer");
    writer.set_video_config(encoder.avcc_record());
    let english = writer.add_audio(AudioTrackSpec::ac3("Stereo", *b"eng", 48_000, 2));
    let french = writer.add_audio(AudioTrackSpec::ac3("Stereo", *b"fra", 48_000, 2));
    for index in 0..frames {
        let luma = vec![40 + (index as u8) * 30; width * height];
        let chroma = vec![128; (width / 2) * (height / 2)];
        let (picture, _) = encoder.encode_yuv420p(
            &topology,
            &luma,
            &chroma,
            &chroma,
            index * 40_000,
            index == 0,
        );
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .expect("picture");
    }
    let sound = ac3::generate_ac3_stream(frames as usize, ac3::Ac3Role::Main);
    for track in [english, french] {
        writer.set_audio_frame_samples(track, 1536);
        for index in 0..frames as usize {
            writer
                .write_audio_sample(track, &sound[index * 768..(index + 1) * 768])
                .expect("sound");
        }
    }
    writer.finish().expect("finish");
    path
}

#[test]
fn every_sound_track_of_the_source_reaches_the_reframed_movie() {
    let work = work_dir("tracks");
    let source = two_sound_track_movie(&work);
    let before = mp4::read_tracks(&source).expect("source tracks");
    let languages: Vec<_> = before
        .iter()
        .filter(|track| track.is_audio())
        .map(|track| track.language)
        .collect();
    assert_eq!(languages.len(), 2, "the source holds two sound tracks");

    let output = work.join("tracks.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":output,"aspect":"9:16"}),
    );
    assert_eq!(receipt["audio_tracks"], 2);

    let after = mp4::read_tracks(&output).expect("result tracks");
    let carried: Vec<_> = after
        .iter()
        .filter(|track| track.is_audio())
        .map(|track| track.language)
        .collect();
    assert_eq!(
        carried, languages,
        "every sound track of the source reaches the finished file"
    );
}

#[test]
fn a_reframe_without_a_file_is_refused() {
    let work = work_dir("refused");
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--auto-reframe")
        .arg(json!({"output":work.join("out.mp4")}).to_string())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.contains("source") || message.contains("Source"),
        "the refusal must name what is missing: {message}"
    );
}

#[test]
fn a_request_that_names_another_field_is_refused_by_name() {
    let work = work_dir("unknown-field");
    let source = movie(&work);
    let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--auto-reframe")
        .arg(
            json!({
                "source": source,
                "output": work.join("out.mp4"),
                "smoothingg": 0.5,
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert!(!output.status.success());
    let message = String::from_utf8_lossy(&output.stderr);
    assert!(
        message.to_ascii_lowercase().contains("unknown") && message.contains("smoothingg"),
        "the refusal must name the field: {message}"
    );
}

/// The served MCP surface, so the operation can be proved over the wire.
struct Mcp {
    port: u16,
    key: String,
    data: PathBuf,
    child: Child,
}

impl Mcp {
    /// Start the server on a free loopback port.
    ///
    /// The MCP door is a saved setting, so the settings file is written with
    /// the switch on, and the bearer key appears once the server has
    /// configured itself.
    fn start() -> Mcp {
        let data = work_dir("mcp");
        // The settings file is line based and the tenth line is the MCP
        // switch.
        fs::write(
            data.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .expect("the settings file is written");
        let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
        let port = listener.local_addr().expect("the port is reported").port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        assert!(
            line.contains(&format!("127.0.0.1:{port}")),
            "the server serves on its own port: {line}"
        );
        let mut key = String::new();
        for _ in 0..200 {
            if let Ok(text) = fs::read_to_string(data.join("server.key")) {
                key = text.trim().to_string();
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        assert!(
            !key.is_empty(),
            "the bearer key is written once the server is ready"
        );
        Mcp {
            port,
            key,
            data,
            child,
        }
    }

    /// One JSON-RPC request, answered with its parsed body.
    fn post(&self, body: &Value) -> Value {
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let payload = body.to_string();
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a whole HTTP message");
        serde_json::from_slice(&raw[split + 4..]).unwrap_or_else(|error| {
            panic!(
                "the response parses: {error}: {}",
                String::from_utf8_lossy(&raw[split + 4..])
            )
        })
    }
}

impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = fs::remove_dir_all(&self.data);
    }
}

#[test]
fn the_operation_answers_over_the_rpc_surface() {
    let work = work_dir("rpc");
    let source = movie(&work);
    let server = Mcp::start();

    // The operation is in the tool catalog with the schema it reads.
    let listed = server.post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    let tools = listed["result"]["tools"]
        .as_array()
        .expect("the tool list is an array");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "auto_reframe")
        .expect("the operation is in the catalog");
    let schema = &tool["inputSchema"];
    assert_eq!(schema["oneOf"][0]["required"], json!(["source", "output"]));
    assert_eq!(
        schema["oneOf"][1]["properties"]["input"]["anyOf"][0]["required"],
        json!(["source", "output"])
    );
    assert_eq!(
        schema["properties"]["aspect"]["enum"],
        json!(["9:16", "1:1", "4:5", "16:9", "3:4", "4:3", "21:9", "2:3"])
    );
    // The served schema is the one the engine is held to.
    assert_eq!(schema["properties"]["source"]["minLength"], json!(1));
    assert_eq!(
        schema["properties"]["tracking_speed"]["maximum"],
        json!(1.0)
    );
    assert!(
        schema["properties"]["output_width"]
            .get("maximum")
            .is_none(),
        "output_width must not carry a hard dimension cap: {}",
        schema["properties"]["output_width"]
    );
    assert!(
        schema["properties"]["output_height"]
            .get("maximum")
            .is_none(),
        "output_height must not carry a hard dimension cap: {}",
        schema["properties"]["output_height"]
    );
    for key in [
        "container",
        "bitrate_kbps",
        "blur_radius",
        "tightest_share",
        "subject_share",
        "grid_columns",
        "grid_cell_min",
        "grid_cell_max",
        "skin_cb_min",
        "skin_cb_max",
        "skin_cr_min",
        "skin_cr_max",
        "histogram_bins",
        "histogram_sample_limit",
        "motion_weight",
        "saliency_weight",
        "person_weight",
        "center_prior",
        "cut_distance_percent",
        "cut_change_percent",
        "cut_block_level",
    ] {
        assert!(
            schema["properties"].get(key).is_some(),
            "RPC schema must expose {key}"
        );
    }
    assert_eq!(
        schema["properties"]["keyframes"]["items"]["required"],
        json!(["time_ms", "center_x", "center_y", "width", "height"])
    );

    // The call reframes the picture and answers with the receipt.
    let output = work.join("rpc.mp4");
    let called = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {"input": {
                "source": source,
                "output": output,
                "aspect": "9:16",
            }},
        },
    }));
    let result = &called["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "the call succeeds: {}",
        result["content"][0]["text"]
    );
    let receipt = &result["structuredContent"];
    assert_eq!(receipt["aspect"], "9:16");
    assert_eq!(receipt["width"], 134);
    assert_eq!(receipt["height"], 240);
    let tracks = mp4::read_tracks(&output).expect("the finished file");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the picture");
    assert_eq!((video.width, video.height), (134, 240));

    // The named form answers too, and the served schema is the one that
    // decides what the named form may carry.
    let named_output = work.join("named.mp4");
    let named = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {
                "source": source,
                "output": named_output,
                "aspect": "1:1",
            },
        },
    }));
    let named_result = &named["result"];
    assert_ne!(
        named_result["isError"],
        json!(true),
        "the named call succeeds: {}",
        named_result["content"][0]["text"]
    );
    assert_eq!(named_result["structuredContent"]["aspect"], "1:1");

    // A named call that names a shape the schema does not carry is refused.
    let refused = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {
                "source": source,
                "output": work.join("refused.mp4"),
                "aspect": "9x16",
            },
        },
    }));
    assert_eq!(
        refused["result"]["isError"],
        json!(true),
        "the served schema refuses a shape it does not carry: {refused}"
    );
    assert!(
        refused["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .contains("Invalid aspect"),
        "the refusal names the field: {refused}"
    );
}

#[test]
fn the_operation_is_a_setting_that_can_be_described_and_saved() {
    let work = work_dir("settings");
    let described = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-describe")
        .output()
        .unwrap();
    assert!(described.status.success());
    let rows: Value =
        serde_json::from_slice(&described.stdout).expect("the settings are described");
    let row = rows
        .as_array()
        .expect("the settings are a list")
        .iter()
        .find(|row| row["key"] == "auto_reframe")
        .expect("the operation is described as a setting");
    assert!(
        row["label"]
            .as_str()
            .unwrap_or_default()
            .contains("Reframe"),
        "the row names the operation: {row}"
    );

    // A saved default that names a shape the engine knows is kept.
    let saved = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(r#"auto_reframe={"aspect":"1:1","smoothing":0.5}"#)
        .output()
        .unwrap();
    assert!(saved.status.success());
    let row: Value = serde_json::from_slice(&saved.stdout).expect("the saved default is answered");
    assert_eq!(row["value"], json!(r#"{"aspect":"1:1","smoothing":0.5}"#));

    // A default the engine cannot use is refused by name.
    let refused = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(r#"auto_reframe={"smoothing":"quick"}"#)
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("smoothing"),
        "the refusal must name the field: {message}"
    );
}

#[test]
fn aspect_ratio_is_preserved_when_explicit_dimensions_conflict() {
    let work = work_dir("aspect-240x240");
    let source = movie(&work);
    let output = work.join("vertical-bounded.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": source,
            "output": output,
            "aspect": "9:16",
            "output_width": 240,
            "output_height": 240,
        }),
    );

    // Output must honor 9:16 inside the 240x240 bounding dimensions (134x240),
    // never stretch into a 240x240 square.
    let tracks = mp4::read_tracks(&output).expect("result tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    assert_eq!((video.width, video.height), (134, 240));
    assert_eq!(receipt["width"], 134);
    assert_eq!(receipt["height"], 240);
    assert_eq!(receipt["aspect"], "9:16");
    assert_eq!(receipt["shape"], "Vertical");
    assert_eq!(receipt["container"], "mp4");
    assert_eq!(receipt["audio_tracks"], 1);
    assert_eq!(receipt["chapters"], 2);

    // Product --probe must agree with the receipt.
    let probed = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--probe")
        .arg(&output)
        .output()
        .unwrap();
    assert!(
        probed.status.success(),
        "--probe failed: {}",
        String::from_utf8_lossy(&probed.stderr)
    );
    let probe_text = String::from_utf8_lossy(&probed.stdout);
    assert!(
        probe_text.contains("(134, 240)"),
        "probe must report actual 134x240 size: {probe_text}"
    );

    let (width, height, luma) = first_picture(&output);
    assert_eq!((width, height), (134, 240));
    for row in 0..height {
        let line = &luma[row * width..(row + 1) * width];
        assert!(
            line.iter().any(|value| *value > 8),
            "row {row} of the result is a black bar"
        );
    }
}

#[test]
fn mkv_output_writes_real_matroska_and_unsupported_containers_fail_explicitly() {
    let work = work_dir("mkv-output");
    let source = movie(&work);
    let output = work.join("claimed-matroska.mkv");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": source,
            "output": output,
            "aspect": "1:1",
        }),
    );

    // Verify true Matroska EBML header (1A 45 DF A3), never MP4 ftyp.
    let bytes = fs::read(&output).expect("read mkv");
    assert!(bytes.len() > 16, "mkv file must be non-empty");
    assert_eq!(
        &bytes[0..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "MKV output must begin with EBML header, not MP4"
    );
    assert_ne!(&bytes[4..8], b"ftyp", "MKV output must not be an MP4 file");

    // Demux Matroska tracks and chapters directly.
    let demuxed = mkv::read_mkv_media(&output).expect("demux mkv");
    let video = demuxed
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("mkv video track");
    assert_eq!((video.width, video.height), (240, 240));
    let video_blocks = demuxed
        .blocks
        .iter()
        .filter(|b| b.track_number == video.track_number)
        .count();
    assert_eq!(video_blocks, 12);
    let audio_count = demuxed.tracks.iter().filter(|t| t.track_type == 2).count();
    assert_eq!(audio_count, 1);
    assert_eq!(demuxed.chapters.len(), 2);
    assert_eq!(demuxed.chapters[0].label, "Opening");
    assert_eq!(demuxed.chapters[1].label, "Middle");

    assert_eq!(receipt["container"], "mkv");
    assert_eq!(receipt["width"], 240);
    assert_eq!(receipt["height"], 240);
    assert_eq!(receipt["frames"], 12);
    assert_eq!(receipt["audio_tracks"], 1);
    assert_eq!(receipt["chapters"], 2);

    // Also verify two-track audio languages survive into MKV output.
    let multi_source = two_sound_track_movie(&work);
    let multi_mkv = work.join("two-tracks.mkv");
    let multi_receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": multi_source,
            "output": multi_mkv,
            "aspect": "9:16",
            "container": "mkv",
        }),
    );
    assert_eq!(multi_receipt["container"], "mkv");
    assert_eq!(multi_receipt["audio_tracks"], 2);
    let multi_demuxed = mkv::read_mkv_media(&multi_mkv).expect("demux multi-track mkv");
    let langs: Vec<[u8; 3]> = multi_demuxed
        .tracks
        .iter()
        .filter(|t| t.track_type == 2)
        .map(|t| t.language)
        .collect();
    assert_eq!(langs, vec![*b"eng", *b"fra"]);

    // Contradictory container/extension and unsupported extensions fail explicitly
    // without creating any output file.
    let mismatched = work.join("mismatch.mkv");
    let fail_mismatch = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--auto-reframe")
        .arg(
            json!({
                "source": source,
                "output": mismatched,
                "container": "mp4",
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert!(!fail_mismatch.status.success());
    assert!(!mismatched.exists());

    let unsupported = work.join("unsupported.avi");
    let fail_unsupported = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--auto-reframe")
        .arg(
            json!({
                "source": source,
                "output": unsupported,
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert!(!fail_unsupported.status.success());
    assert!(!unsupported.exists());
    let stderr = String::from_utf8_lossy(&fail_unsupported.stderr);
    assert!(
        stderr.contains("Unsupported output container") && stderr.contains(".avi"),
        "expected explicit unsupported container error, got: {stderr}"
    );
}

/// Real H.264 MP4 fixture with distinct left (skin-tone) and right (bright luma) subjects.
fn dual_cue_movie(work: &Path) -> PathBuf {
    use disc_library::media_pipeline::compute::ComputeTopology;
    use disc_library::media_pipeline::h264::RealH264Encoder;
    use disc_library::media_pipeline::mp4::Mp4Writer;
    use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};

    let width = 320usize;
    let height = 240usize;
    let frames = 4u64;
    let path = work.join("dual-cue.mp4");
    let mut encoder = RealH264Encoder::new(width, height, 25, 1200);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut writer = Mp4Writer::create(
        &path,
        width as u32,
        height as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .expect("writer");
    writer.set_video_config(encoder.avcc_record());
    for index in 0..frames {
        let mut y = vec![50u8; width * height];
        let mut u = vec![128u8; (width / 2) * (height / 2)];
        let mut v = vec![128u8; (width / 2) * (height / 2)];
        // Right side: bright high-contrast block (luma 230).
        for row in 40..200 {
            for col in 220..300 {
                y[row * width + col] = 230;
            }
        }
        // Left side: warm skin-tone patch (moderate luma 90, Cb=98, Cr=154).
        for row in 40..200 {
            for col in 20..100 {
                y[row * width + col] = 90;
            }
        }
        for row in 20..100 {
            for col in 10..50 {
                let idx = row * (width / 2) + col;
                u[idx] = 98;
                v[idx] = 154;
            }
        }
        let (picture, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, index * 40_000, index == 0);
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .expect("picture");
    }
    writer.finish().expect("finish");
    path
}

#[test]
fn detector_parameters_are_runtime_configurable_on_real_video_and_uncapped() {
    let work = work_dir("detector-tuning");
    let source = dual_cue_movie(&work);

    // Run 1: person-weighted detector picks the left skin-tone subject (darker luma ~90).
    let skin_out = work.join("skin-weighted.mp4");
    let skin_receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": source,
            "output": skin_out,
            "aspect": "9:16",
            "tracking_speed": 1.0,
            "smoothing": 0.0,
            "tightest_share": 0.50,
            "subject_share": 0.45,
            "grid_columns": 40,
            "grid_cell_min": 4,
            "grid_cell_max": 0,
            "skin_cb_min": 80,
            "skin_cb_max": 120,
            "skin_cr_min": 138,
            "skin_cr_max": 170,
            "histogram_bins": 64,
            "histogram_sample_limit": 0,
            "motion_weight": 0.0,
            "saliency_weight": 0.0,
            "person_weight": 4.0,
            "center_prior": 0.0,
            "cut_distance_percent": 60,
            "cut_change_percent": 35,
            "cut_block_level": 16,
            "bitrate_kbps": 1000,
        }),
    );
    assert_eq!(skin_receipt["settings"]["person_weight"], 4.0);
    assert_eq!(skin_receipt["settings"]["grid_cell_max"], 0);
    assert_eq!(skin_receipt["settings"]["histogram_sample_limit"], 0);

    // Run 2: saliency-weighted detector picks the right bright contrast block (luma ~230).
    let sal_out = work.join("saliency-weighted.mp4");
    let sal_receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": source,
            "output": sal_out,
            "aspect": "9:16",
            "tracking_speed": 1.0,
            "smoothing": 0.0,
            "tightest_share": 0.50,
            "subject_share": 0.45,
            "grid_columns": 40,
            "grid_cell_min": 4,
            "grid_cell_max": 0,
            "motion_weight": 0.0,
            "saliency_weight": 4.0,
            "person_weight": 0.0,
            "center_prior": 0.0,
            "bitrate_kbps": 1000,
        }),
    );
    assert_eq!(sal_receipt["settings"]["saliency_weight"], 4.0);

    let (_, _, skin_y) = first_picture(&skin_out);
    let (_, _, sal_y) = first_picture(&sal_out);
    let skin_mean: f64 = skin_y.iter().map(|&v| f64::from(v)).sum::<f64>() / skin_y.len() as f64;
    let sal_mean: f64 = sal_y.iter().map(|&v| f64::from(v)).sum::<f64>() / sal_y.len() as f64;
    assert!(
        sal_mean > skin_mean + 30.0,
        "runtime detector weights must change the reframed crop on real video: sal_mean={sal_mean:.1}, skin_mean={skin_mean:.1}"
    );

    // Settings persistence accepts uncapped dimensions (> 8192x4320) and detector tuning.
    let saved = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(
            r#"auto_reframe={"output_width":15360,"output_height":8640,"tightest_share":0.3,"motion_weight":2.5,"grid_cell_max":0,"container":"mkv"}"#,
        )
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "uncapped dimensions and detector defaults must save cleanly: {}",
        String::from_utf8_lossy(&saved.stderr)
    );
}

/// Every picture of a movie, as the decoder gives them back.
fn pictures(path: &Path) -> Vec<(usize, usize, Vec<u8>)> {
    let tracks = mp4::read_tracks(path).expect("read_tracks");
    let video = tracks.iter().find(|track| track.is_video()).expect("video");
    let mut decoder = h264::BaselineH264Decoder::from_avcc(&video.avcc_record).expect("decoder");
    let mut file = fs::File::open(path).unwrap();
    let mut frames = Vec::new();
    for index in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, index).expect("sample");
        let picture = decoder.decode_avcc_sample(&sample).expect("decode");
        frames.push((picture.width, picture.height, picture.y));
    }
    frames
}

/// A reframe request for one picture, with the cue weights added to it.
fn weighted_request(source: &Path, output: &Path, weights: &Value) -> Value {
    let mut request = json!({
        "source": source,
        "output": output,
        "aspect": "9:16",
        "tracking_speed": 1.0,
        "smoothing": 0.0,
    });
    let extra = weights
        .as_object()
        .expect("the weights are an object")
        .clone();
    request
        .as_object_mut()
        .expect("the request is an object")
        .extend(extra);
    request
}

#[test]
fn a_huge_cue_weight_reframes_the_same_movie_as_an_ordinary_weight() {
    let work = work_dir("huge-weight");
    let source = dual_cue_movie(&work);

    // The ordinary weights: the motion cue leads, the person cue follows.
    let ordinary = json!({
        "motion_weight": 1.0,
        "saliency_weight": 0.7,
        "person_weight": 1.8,
    });
    let ordinary_out = work.join("ordinary.mp4");
    let ordinary_receipt = call(
        &work,
        "auto_reframe",
        weighted_request(&source, &ordinary_out, &ordinary),
    );

    // The same weights, written at a size no double would hold. The relation
    // between the cues is the same, so the cut must be the same.
    let scale = 2f64.powi(1000);
    let huge = json!({
        "motion_weight": 1.0 * scale,
        "saliency_weight": 0.7 * scale,
        "person_weight": 1.8 * scale,
    });
    let huge_out = work.join("huge.mp4");
    let huge_receipt = call(
        &work,
        "auto_reframe",
        weighted_request(&source, &huge_out, &huge),
    );

    // The weights are kept as they were written: nothing is quietly capped.
    assert_eq!(ordinary_receipt["settings"]["person_weight"], 1.8);
    assert_eq!(huge_receipt["settings"]["motion_weight"], 1.0 * scale);
    assert_eq!(huge_receipt["settings"]["person_weight"], 1.8 * scale);

    // The shares of the cues are the same for both, so the picture is cut in
    // the same place.
    for key in ["motion", "saliency", "person"] {
        let ordinary_share = ordinary_receipt["cue_weights"][key]
            .as_f64()
            .unwrap_or_default();
        let huge_share = huge_receipt["cue_weights"][key]
            .as_f64()
            .unwrap_or_default();
        assert!(
            ordinary_share.is_finite() && huge_share.is_finite(),
            "the shares must be numbers: {key}"
        );
        assert!(
            (ordinary_share - huge_share).abs() < 1e-9,
            "the share of the {key} cue must be kept: {ordinary_share} against {huge_share}"
        );
    }
    assert_eq!(
        ordinary_receipt["cue_weights"]["peak"],
        json!(1.8),
        "the ordinary weights are read from the largest of them"
    );
    assert_eq!(
        huge_receipt["cue_weights"]["peak"],
        json!(1.8 * scale),
        "the huge weights are read from the largest of them"
    );

    // Both movies are written, both hold the shape that was asked for, and
    // every picture of one is the picture of the other.
    let ordinary_frames = pictures(&ordinary_out);
    let huge_frames = pictures(&huge_out);
    assert_eq!(ordinary_frames.len(), huge_frames.len());
    assert!(!ordinary_frames.is_empty(), "the movie must hold pictures");
    for (index, (ordinary_frame, huge_frame)) in
        ordinary_frames.iter().zip(huge_frames.iter()).enumerate()
    {
        assert_eq!(
            (ordinary_frame.0, ordinary_frame.1),
            (huge_frame.0, huge_frame.1),
            "picture {index} must be the same size"
        );
        assert_eq!(
            ordinary_frame.2, huge_frame.2,
            "picture {index} must be cut in the same place"
        );
    }
    assert_eq!(
        ordinary_receipt["width"], huge_receipt["width"],
        "the written width must be the same"
    );
    assert_eq!(
        ordinary_receipt["average_tightness"], huge_receipt["average_tightness"],
        "the cut must be as tight in both"
    );
}

#[test]
fn the_largest_cue_weight_the_product_accepts_cannot_overflow_the_cut() {
    let work = work_dir("largest-weight");
    let source = dual_cue_movie(&work);

    // The largest weight a double holds, on every cue at once.
    let output = work.join("largest.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({
            "source": source,
            "output": output,
            "aspect": "9:16",
            "motion_weight": 1e308,
            "saliency_weight": 1e308,
            "person_weight": 1e308,
        }),
    );

    // The weights are kept as they were written, and the shares the scoring
    // used are numbers.
    assert_eq!(receipt["settings"]["motion_weight"], 1e308);
    for key in ["motion", "saliency", "person"] {
        let share = receipt["cue_weights"][key].as_f64().unwrap_or_default();
        assert!(
            share.is_finite(),
            "the share of the {key} cue must be a number"
        );
        assert!(
            (0.0..=1.0).contains(&share),
            "the share must lie inside a double"
        );
    }
    assert_eq!(receipt["cue_weights"]["motion"], 1.0);

    // The movie is written and holds the shape that was asked for.
    let tracks = mp4::read_tracks(&output).expect("the finished file");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the picture");
    assert_eq!((video.width, video.height), (134, 240));
    assert!(!video.sizes.is_empty(), "the movie must hold pictures");
    assert!(
        receipt["average_tightness"].as_f64().unwrap_or_default() > 0.0,
        "the cut must have been measured: {receipt}"
    );
}

#[test]
fn an_unusable_cue_weight_is_refused_and_the_rest_carries_on() {
    let work = work_dir("bad-weight");
    let source = dual_cue_movie(&work);

    // A weight that cannot be used is refused by name, and nothing is written.
    let refused_output = work.join("refused.mp4");
    let refused = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--auto-reframe")
        .arg(
            json!({
                "source": source,
                "output": refused_output,
                "motion_weight": -1.0,
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert!(
        !refused.status.success(),
        "a negative weight must be refused"
    );
    let message = String::from_utf8_lossy(&refused.stderr);
    assert!(
        message.contains("motion_weight"),
        "the refusal must name the field: {message}"
    );
    assert!(
        !refused_output.exists(),
        "a refused reframe must not write a file"
    );

    // The operation itself still works after the refusal.
    let output = work.join("after.mp4");
    let receipt = call(
        &work,
        "auto_reframe",
        json!({"source":source,"output":output,"aspect":"1:1"}),
    );
    assert_eq!(receipt["width"], 240);
    assert_eq!(receipt["height"], 240);
    assert!(output.exists(), "the reframe must still write its file");

    // A saved default that cannot be used is refused, and the default that
    // was already saved stays as it was.
    let saved = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(r#"auto_reframe={"motion_weight":2.5}"#)
        .output()
        .unwrap();
    assert!(saved.status.success());
    let refused_save = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(r#"auto_reframe={"person_weight":-2}"#)
        .output()
        .unwrap();
    assert!(
        !refused_save.status.success(),
        "a weight that cannot be used must not be saved"
    );
    let message = String::from_utf8_lossy(&refused_save.stderr);
    assert!(
        message.contains("person_weight"),
        "the refusal must name the field: {message}"
    );
    let fetched = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-get")
        .arg("auto_reframe")
        .output()
        .unwrap();
    assert!(fetched.status.success());
    let stored: Value = serde_json::from_slice(&fetched.stdout).expect("the setting is answered");
    let stored = stored
        .get("value")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        stored.contains("2.5"),
        "the saved default must be left as it was: {stored}"
    );
}

#[test]
fn the_cue_weights_are_served_and_saved_the_same_way() {
    let work = work_dir("served-weight");
    let source = dual_cue_movie(&work);
    let server = Mcp::start();

    // The served schema carries the cue weights without a ceiling.
    let listed = server.post(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list"}));
    let schema = listed["result"]["tools"]
        .as_array()
        .expect("the tool list is an array")
        .iter()
        .find(|tool| tool["name"] == "auto_reframe")
        .expect("the operation is in the catalog")["inputSchema"]
        .clone();
    for key in ["motion_weight", "saliency_weight", "person_weight"] {
        assert!(
            schema["properties"][key].get("maximum").is_none(),
            "{key} must not carry a ceiling: {}",
            schema["properties"][key]
        );
        assert_eq!(schema["properties"][key]["minimum"], json!(0.0));
    }

    // The served operation reframes with a huge weight and answers with the
    // shares it used.
    let output = work.join("served.mp4");
    let called = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {
                "source": source,
                "output": output,
                "aspect": "9:16",
                "motion_weight": 1e308,
            },
        },
    }));
    let result = &called["result"];
    assert_ne!(
        result["isError"],
        json!(true),
        "the call succeeds: {}",
        result["content"][0]["text"]
    );
    let receipt = &result["structuredContent"];
    assert_eq!(receipt["settings"]["motion_weight"], 1e308);
    assert_eq!(receipt["cue_weights"]["motion"], 1.0);
    assert!(receipt["cue_weights"]["person"]
        .as_f64()
        .unwrap_or_default()
        .is_finite());
    let tracks = mp4::read_tracks(&output).expect("the finished file");
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .expect("the picture");
    assert_eq!((video.width, video.height), (134, 240));

    // A weight that cannot be used is refused over the wire, and the server
    // keeps serving.
    let refused = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {
                "source": source,
                "output": work.join("refused.mp4"),
                "motion_weight": -1.0,
            },
        },
    }));
    assert_eq!(
        refused["result"]["isError"],
        json!(true),
        "the served call refuses a weight it cannot use: {refused}"
    );
    let text = refused["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default()
        .to_owned();
    assert!(
        text.contains("motion_weight"),
        "the refusal must name the field: {text}"
    );
    assert!(
        !work.join("refused.mp4").exists(),
        "a refused call must not write a file"
    );

    // The next call is answered, so the refusal stayed with the one call.
    let after = server.post(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "auto_reframe",
            "arguments": {
                "source": source,
                "output": work.join("after.mp4"),
                "aspect": "1:1",
            },
        },
    }));
    assert_ne!(
        after["result"]["isError"],
        json!(true),
        "the server keeps serving: {}",
        after["result"]["content"][0]["text"]
    );
    assert_eq!(after["result"]["structuredContent"]["width"], 240);

    // The saved default holds a weight of any size, and gives it back as it
    // was written.
    let saved = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-set")
        .arg(r#"auto_reframe={"motion_weight":1e308}"#)
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "a weight of any size must save: {}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let fetched = Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env("DISC_LIBRARY_DATA", &work)
        .arg("--settings-get")
        .arg("auto_reframe")
        .output()
        .unwrap();
    assert!(fetched.status.success());
    let row: Value = serde_json::from_slice(&fetched.stdout).expect("the setting is answered");
    assert_eq!(row["value"], json!(r#"{"motion_weight":1e308}"#));
}
