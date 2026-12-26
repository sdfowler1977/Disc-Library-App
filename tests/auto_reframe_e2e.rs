//! The automatic reframe, end to end.
//!
//! The test builds a real movie with a picture, a sound track and chapter
//! markers, reframes it through the command line, and reads the result back.
//! Nothing here is stubbed: the movie is decoded, cut and written by the
//! product's own engine.

use disc_library::media_pipeline::{h264, mp4};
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
    assert_eq!(receipt["settings"]["keyframes"].as_array().unwrap().len(), 1);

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
        let (picture, _) =
            encoder.encode_yuv420p(&topology, &luma, &chroma, &chroma, index * 40_000, index == 0);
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
        message.contains("unknown field") && message.contains("smoothingg"),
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
        let port = listener
            .local_addr()
            .expect("the port is reported")
            .port();
        drop(listener);
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--serve")
            .arg(port.to_string())
            .env("DISC_LIBRARY_DATA", &data)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("the server starts");
        let mut stdout = BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout.read_line(&mut line).expect("the address line arrives");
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
        assert!(!key.is_empty(), "the bearer key is written once the server is ready");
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
        stream.write_all(head.as_bytes()).expect("the request is sent");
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
    assert_eq!(schema["required"], json!(["source", "output"]));
    assert_eq!(
        schema["properties"]["aspect"]["enum"],
        json!(["9:16", "1:1", "4:5", "16:9", "3:4", "4:3", "21:9", "2:3"])
    );
    // The served schema is the one the engine is held to.
    assert_eq!(schema["properties"]["source"]["minLength"], json!(1));
    assert_eq!(schema["properties"]["tracking_speed"]["maximum"], json!(1.0));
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
    let video = tracks.iter().find(|track| track.is_video()).expect("the picture");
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
    let rows: Value = serde_json::from_slice(&described.stdout).expect("the settings are described");
    let row = rows
        .as_array()
        .expect("the settings are a list")
        .iter()
        .find(|row| row["key"] == "auto_reframe")
        .expect("the operation is described as a setting");
    assert!(
        row["label"].as_str().unwrap_or_default().contains("Reframe"),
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
