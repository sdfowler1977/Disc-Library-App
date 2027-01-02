//! Public command and served request coverage using real coded video and audio.
//! The source contains no subtitles, region suggestions or embedded text.
use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

const NAME: &str = "live_private_data_redaction";
const W: usize = 320;
const H: usize = 112;
const DURATIONS: [u32; 4] = [30, 50, 35, 45];

struct Folder(PathBuf);
impl Folder {
    fn new(tag: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "redaction-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd
    }
    fn cli(&self, action: &str, request: Value) -> Result<Value, String> {
        let out = self
            .command()
            .args([
                "--live-private-data-redaction",
                action,
                &request.to_string(),
            ])
            .output()
            .unwrap();
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr).to_string());
        }
        Ok(serde_json::from_slice(&out.stdout).unwrap())
    }
    fn movie(&self) -> PathBuf {
        let path = self.0.join("source.mp4");
        let mut topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        topology.default_workers = 2;
        let mut cfg = H264EncoderConfig::new(W, H, 25, 0);
        cfg.rate_control = RateControlMode::Lossless;
        cfg.keyframe_interval = 1;
        cfg.b_frames = 0;
        let mut encoder = RealH264Encoder::with_config(cfg);
        let mut writer =
            Mp4Writer::create(&path, W as u32, H as u32, 25, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        writer.set_picture_rate(1000, DURATIONS[0]).unwrap();
        writer.set_color_info(1, 1, 1, false);
        let audio = AacEncoder::new(48_000, 2, 128);
        let track = writer.add_audio(AudioTrackSpec::aac(
            "Sound",
            *b"eng",
            48000,
            2,
            audio.audio_specific_config(),
        ));
        // SBR extension present with sbrPresentFlag off. Playback still uses
        // the original LC stream, and the complete descriptor must survive.
        writer
            .set_aac_config(track, &[0x11, 0x90, 0x56, 0xe5, 0])
            .unwrap();
        let pcm: Vec<_> = (0..8192)
            .flat_map(|i| {
                let v = ((i as f32 * 0.0576).sin() * 8000.0) as i16;
                [v, -v]
            })
            .collect();
        for encoded in audio.encode_pcm(&pcm, 0) {
            writer.write_audio_sample(track, &encoded.data).unwrap();
        }
        let chroma = vec![128; W * H / 4];
        let mut time = 0;
        for (i, &duration) in DURATIONS.iter().enumerate() {
            let mut canvas = vec![0x00e0e0e0; W * H];
            let offset = 10 + 8 * i as i32;
            for (row, text) in [
                "user@example.org",
                "202-555-0147",
                "4111 1111 1111 1111",
                "PROJECT 213",
            ]
            .iter()
            .enumerate()
            {
                disc_library::ui_font::draw_text(
                    &mut canvas,
                    W as i32,
                    H as i32,
                    offset,
                    6 + row as i32 * 26,
                    W as i32 - offset,
                    18,
                    text,
                    18,
                    false,
                    0x00222222,
                    0,
                );
            }
            let y: Vec<_> = canvas.iter().map(|p| *p as u8).collect();
            let (pic, _) = encoder
                .try_encode_yuv420p(&topology, &y, &chroma, &chroma, time, true)
                .unwrap();
            writer
                .write_video_sample(&pic.avcc_sample, pic.keyframe)
                .unwrap();
            time += u64::from(duration) * 1000;
        }
        writer.set_video_durations(&DURATIONS).unwrap();
        writer.finish().unwrap();
        path
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decode(path: &Path) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut file = File::open(path).unwrap();
    let tracks = mp4::read_tracks(path).unwrap();
    assert_eq!(tracks.len(), 2);
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!((video.width as usize, video.height as usize), (W, H));
    assert_eq!(video.sample_durations, DURATIONS);
    assert_eq!(video.timescale, 1000);
    assert_eq!(audio.aac_config(), &[0x11, 0x90, 0x56, 0xe5, 0]);
    assert_eq!(
        (audio.channels, audio.sample_rate, audio.language),
        (2, 48000, *b"eng")
    );
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let frames = (0..video.sizes.len())
        .map(|i| {
            let sample = mp4::read_sample(&mut file, video, i).unwrap();
            decoder.decode_avcc_sample(&sample).unwrap().y.to_vec()
        })
        .collect();
    let sound = (0..audio.sizes.len())
        .map(|i| mp4::read_sample(&mut file, audio, i).unwrap())
        .collect();
    (frames, sound)
}

fn verify_movie(source: &Path, output: &Path, enabled: [bool; 3]) {
    let (raw, sound) = decode(source);
    let (redacted, after) = decode(output);
    assert_eq!(redacted.len(), DURATIONS.len());
    assert!(!sound.is_empty());
    assert_eq!(sound, after);
    for (i, (before, frame)) in raw.iter().zip(&redacted).enumerate() {
        // Every foreground pixel of each enabled category must be covered,
        // including the newly exposed edges as the text moves.
        for (row, masked) in enabled.into_iter().chain([false]).enumerate() {
            let mut ink = 0;
            for y in 6 + row * 26..24 + row * 26 {
                for x in 0..W {
                    let p = y * W + x;
                    if before[p] < 140 {
                        ink += 1;
                        if masked {
                            assert!(
                                frame[p] <= 18,
                                "frame {i}, row {row}, ({x},{y}) = {}",
                                frame[p]
                            );
                        }
                    }
                    if !masked {
                        assert_eq!(frame[p], before[p], "frame {i}, ({x},{y})");
                    }
                }
            }
            assert!(ink > 25);
        }
        assert_eq!(frame[0], before[0]);
    }
}

struct Server {
    child: Child,
    port: u16,
    key: String,
}
impl Server {
    fn start(dir: &Folder) -> Self {
        fs::write(
            dir.0.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let port = TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = dir
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            port,
            key: String::new(),
        };
        let mut banner = String::new();
        BufReader::new(server.child.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert!(banner.starts_with("http://127.0.0.1:"), "{banner}");
        server.key = fs::read_to_string(dir.0.join("server.key")).unwrap();
        server
    }
    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,self.key.trim(),body.len(),body).unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();
        let split = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let response: Value = serde_json::from_slice(&bytes[split + 4..]).unwrap();
        assert!(response.get("error").is_none(), "{response}");
        response["result"].clone()
    }
    fn request(&self, args: Value, success: bool) -> Value {
        let reply = self.rpc("tools/call", json!({"name":NAME,"arguments":args}));
        assert_eq!(reply["isError"], !success, "{reply}");
        if success {
            reply["structuredContent"].clone()
        } else {
            reply
        }
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn cli_redacts_moving_private_text_and_preserves_playback() {
    let dir = Folder::new("cli");
    let source = dir.movie();
    let output = dir.0.join("movie.mp4");
    let original = fs::read(&source).unwrap();
    let preview = dir.0.join("frame.png");
    let frame = dir
        .cli(
            "preview",
            json!({"source":source,"output":preview,"frame":2,"workers":3}),
        )
        .unwrap();
    assert_eq!(frame["frames"], 1);
    assert_eq!(frame["frames_redacted"], 1, "{frame}");
    assert!(fs::read(&preview)
        .unwrap()
        .starts_with(b"\x89PNG\r\n\x1a\n"));
    let report = dir
        .cli(
            "apply",
            json!({"source":source,"output":output,"workers":3}),
        )
        .unwrap();
    for kind in ["emails", "phones", "cards", "frames", "frames_redacted"] {
        assert_eq!(report[kind], 4, "{kind} in {report}");
    }
    assert_eq!(report["audio_tracks"], 1);
    assert_eq!(report["workers"], 3);
    assert!(!report.to_string().contains("example.org"));
    verify_movie(&source, &output, [true; 3]);
    let completed = fs::read(&output).unwrap();
    assert!(dir
        .cli("apply", json!({"source":source,"output":output}))
        .is_err());
    assert!(dir
        .cli(
            "apply",
            json!({"source":source,"output":source,"overwrite":true})
        )
        .is_err());
    assert!(dir
        .cli(
            "preview",
            json!({"source":source,"output":preview,"overwrite":true,"frame":4})
        )
        .is_err());
    assert!(dir
        .cli(
            "apply",
            json!({"source":dir.0.join("missing.mp4"),"output":output,"overwrite":true})
        )
        .is_err());
    // Out-of-frame and partially overlapping regions clip cleanly to frame bounds
    // as documented instead of aborting export.
    let clipped_out = dir.0.join("clipped.mp4");
    let clipped_report = dir
        .cli(
            "apply",
            json!({"source":source,"output":clipped_out,"workers":2,
            "emails":false,"phones":false,"cards":false,"padding":0,
            "regions":[
                {"x":500,"y":0,"width":5,"height":5,"start_ms":30},
                {"x":312,"y":10,"width":24,"height":16,"start_ms":0,"end_ms":30}
            ]}),
        )
        .unwrap();
    assert_eq!(clipped_report["regions"], 1, "{clipped_report}");
    assert_eq!(clipped_report["frames_redacted"], 1, "{clipped_report}");
    let (clipped_frames, _) = decode(&clipped_out);
    assert!(clipped_frames[0][14 * W + 316] <= 18);
    assert!(clipped_frames[0][14 * W + 311] > 180);

    // Scoped failure preserves existing output and leaves no staged temporary file.
    let before = fs::read_dir(&dir.0).unwrap().count();
    let bad_source = dir.0.join("corrupt.mp4");
    fs::write(&bad_source, &original[..original.len().min(64)]).unwrap();
    let err = dir
        .cli(
            "apply",
            json!({"source":bad_source,"output":output,"overwrite":true,"workers":2}),
        )
        .unwrap_err();
    assert!(!err.trim().is_empty(), "{err}");
    let _ = fs::remove_file(&bad_source);
    assert_eq!(fs::read_dir(&dir.0).unwrap().count(), before);
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&output).unwrap(), completed);
}

#[test]
fn served_redaction_configuration_failure_isolation_and_export() {
    let dir = Folder::new("served");
    let source = dir.movie();
    let output = dir.0.join("protected.mov");
    let server = Server::start(&dir);
    let listing = server.rpc("tools/list", json!({}));
    let tool = listing["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == NAME)
        .expect("redaction tool");
    let props = &tool["inputSchema"]["properties"];
    for field in [
        "action",
        "source",
        "output",
        "frame",
        "emails",
        "cards",
        "phones",
        "enabled",
        "protected_windows",
        "regions",
        "style",
        "color",
        "padding",
        "strength",
        "min_height",
        "tolerance",
        "contrast",
        "workers",
        "bitrate_kbps",
        "overwrite",
    ] {
        assert!(!props[field].is_null(), "{field}");
    }
    let cfg = server.request(
        json!({"action":"configure","enabled":true,"protected_windows":["slides",4321],
        "workers":2,"phones":false,"style":"solid"}),
        true,
    );
    assert_eq!(cfg["protected_windows"], 2);
    assert_eq!(cfg["enabled"], true);
    let saved = dir.cli("status", json!({})).unwrap();
    assert_eq!(saved["phones"], false);
    assert_eq!(saved["workers"], 2);
    assert_eq!(saved["enabled"], true);
    fs::write(&output, b"keep").unwrap();
    server.request(json!({"action":"apply","source":dir.0.join("absent.mov"),"output":output,"overwrite":true}),false);
    server.request(json!({"action":"configure","unexpected":true}), false);
    server.request(json!({"action":"configure","style":"bad"}), false);
    server.request(
        json!({"action":"apply","source":source,"output":output,"overwrite":true,"frame":3}),
        false,
    );
    server.request(
        json!({"action":"configure","regions":[{"x":0,"y":2,"width":3,"height":7,"unknown":1}]}),
        false,
    );
    server.request(
        json!({"action":"configure","regions":[{"x":0,"y":2,"width":3,"height":7,"start_ms":50,"end_ms":50}]}),
        false,
    );
    server.request(
        json!({"action":"configure","regions":[{"x":0,"y":2,"width":3,"height":7,"end_ms":0}]}),
        false,
    );
    assert_eq!(fs::read(&output).unwrap(), b"keep");
    assert!(
        server.rpc("tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len()
            > 1
    );
    let report = server.request(
        json!({"input":{"action":"apply","source":source,"output":output,"overwrite":true}}),
        true,
    );
    assert_eq!(report["phones"], 0);
    assert_eq!(report["cards"], 4, "{report}");
    assert_eq!(report["workers"], 2);
    verify_movie(&source, &output, [true, false, true]);
    let cleared = server.request(
        json!({"action":"configure","protected_windows":[],"enabled":false}),
        true,
    );
    assert_eq!(cleared["protected_windows"], 0);
    assert_eq!(dir.cli("status", json!({})).unwrap()["enabled"], false);
}

#[test]
fn timed_regions_use_display_time_and_keep_unselected_pixels() {
    let dir = Folder::new("timeline");
    let source = dir.movie();
    let output = dir.0.join("timed.mp4");
    let report = dir
        .cli(
            "apply",
            json!({"source":source,"output":output,
        "emails":false,"phones":false,"cards":false,"padding":0,"color":"#ffffff",
        "regions":[{"x":20,"y":4,"width":28,"height":20,"start_ms":30,"end_ms":80}]}),
        )
        .unwrap();
    assert_eq!(report["regions"], 1, "{report}");
    assert_eq!(
        report["workers"],
        disc_library::memory_budget::host_cpu_cores()
    );
    let (raw, _) = decode(&source);
    let (result, _) = decode(&output);
    for i in 0..4 {
        if i == 1 {
            assert!(result[i][10 * W + 35] >= 234);
            assert_eq!(result[i][10 * W + 48], raw[i][10 * W + 48]);
        } else {
            assert_eq!(result[i], raw[i]);
        }
    }
}

#[test]
fn rgba_precision_and_opacity_survive_the_movie_path() {
    let dir = Folder::new("precision");
    let source = dir.0.join("rgba.mov");
    let output = dir.0.join("masked.mov");
    let mut writer = Mp4Writer::create(&source, 32, 24, 24, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_picture_rate(24000, 1001).unwrap();
    writer.set_color_info(1, 1, 1, true);
    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
    let mut original = Vec::new();
    for i in 0..32 * 24u16 {
        for channel in [40000 + i, 53921 - i, 12345 + i, 1099 + i] {
            original.extend_from_slice(&channel.to_be_bytes());
        }
    }
    for _ in 0..2 {
        writer.write_video_sample(&original, true).unwrap();
    }
    writer.finish().unwrap();
    let report = dir
        .cli(
            "apply",
            json!({"source":source,"output":output,"color":"#123456",
        "emails":false,"cards":false,"phones":false,"workers":2,"padding":0,
        "regions":[{"x":8,"y":8,"width":8,"height":8}]}),
        )
        .unwrap();
    assert_eq!(report["frames_redacted"], 2);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = &tracks[0];
    assert_eq!(video.codec, "b64a");
    assert_eq!(video.sample_durations, [1001, 1001]);
    assert_eq!(video.timescale, 24000);
    assert_eq!(video.color_nclx, Some((1, 1, 1, true)));
    let mut file = File::open(&output).unwrap();
    for i in 0..2 {
        let sample = mp4::read_sample(&mut file, video, i).unwrap();
        assert_eq!(sample.len(), original.len());
        for (index, pixel) in sample.chunks_exact(8).enumerate() {
            let (x, y) = (index % 32, index / 32);
            if (8..16).contains(&x) && (8..16).contains(&y) {
                assert_eq!(pixel, [255, 255, 0x12, 0x12, 0x34, 0x34, 0x56, 0x56]);
            } else {
                assert_eq!(pixel, &original[index * 8..index * 8 + 8]);
            }
        }
    }
}

#[test]
fn cli_redacts_short_pans_and_international_email_in_coded_video() {
    let dir = Folder::new("short-pans");
    let source = dir.0.join("pans.mp4");
    let output = dir.0.join("pans-redacted.mp4");
    let mut topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    topology.default_workers = 2;
    let mut cfg = H264EncoderConfig::new(W, H, 25, 0);
    cfg.rate_control = RateControlMode::Lossless;
    cfg.keyframe_interval = 1;
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer =
        Mp4Writer::create(&source, W as u32, H as u32, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(1000, DURATIONS[0]).unwrap();
    writer.set_color_info(1, 1, 1, false);
    let audio = AacEncoder::new(48_000, 2, 128);
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        48000,
        2,
        audio.audio_specific_config(),
    ));
    writer
        .set_aac_config(track, &[0x11, 0x90, 0x56, 0xe5, 0])
        .unwrap();
    let pcm: Vec<_> = (0..8192)
        .flat_map(|i| {
            let v = ((i as f32 * 0.0576).sin() * 8000.0) as i16;
            [v, -v]
        })
        .collect();
    for encoded in audio.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(track, &encoded.data).unwrap();
    }
    let chroma = vec![128; W * H / 4];
    let mut time = 0;
    for (i, &duration) in DURATIONS.iter().enumerate() {
        let mut canvas = vec![0x00e0e0e0; W * H];
        let offset = 10 + 6 * i as i32;
        for (row, text) in [
            "josé@büro.de",
            "4111 1111 10",
            "4111 1111 112",
            "PROJECT 213",
        ]
        .iter()
        .enumerate()
        {
            disc_library::ui_font::draw_text(
                &mut canvas,
                W as i32,
                H as i32,
                offset,
                6 + row as i32 * 26,
                W as i32 - offset,
                18,
                text,
                18,
                false,
                0x00222222,
                0,
            );
        }
        let y: Vec<_> = canvas.iter().map(|p| *p as u8).collect();
        let (pic, _) = encoder
            .try_encode_yuv420p(&topology, &y, &chroma, &chroma, time, true)
            .unwrap();
        writer
            .write_video_sample(&pic.avcc_sample, pic.keyframe)
            .unwrap();
        time += u64::from(duration) * 1000;
    }
    writer.set_video_durations(&DURATIONS).unwrap();
    writer.finish().unwrap();

    // Cards and emails enabled, phones explicitly disabled: both 10- and 11-digit
    // ISO/IEC 7812-1 PANs and the internationalized UTF-8 email must be masked.
    let report = dir
        .cli(
            "apply",
            json!({"source":source,"output":output,"emails":true,"phones":false,"cards":true,"workers":2}),
        )
        .unwrap();
    assert_eq!(report["emails"], 4, "{report}");
    assert_eq!(report["phones"], 0, "{report}");
    assert_eq!(report["cards"], 8, "{report}");
    assert_eq!(report["frames"], 4, "{report}");
    assert_eq!(report["frames_redacted"], 4, "{report}");
    verify_movie(&source, &output, [true, true, true]);
}

#[test]
fn guided_live_capture_clips_out_of_frame_regions_and_redacts_every_frame() {
    let dir = Folder::new("guided-live");
    let source = dir.0.join("live_source.mp4");
    let out_dir = dir.0.join("captures");
    fs::create_dir(&out_dir).unwrap();

    const GW: usize = 640;
    const GH: usize = 360;
    let mut topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    topology.default_workers = 2;
    let mut cfg = H264EncoderConfig::new(GW, GH, 25, 0);
    cfg.rate_control = RateControlMode::Lossless;
    cfg.keyframe_interval = 1;
    cfg.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        &source,
        GW as u32,
        GH as u32,
        25,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(encoder.avcc_record());
    writer.set_picture_rate(1000, 40).unwrap();
    writer.set_color_info(1, 1, 1, false);

    let chroma = vec![128; GW * GH / 4];
    let lines = [
        "user@example.org",
        "202-555-0147",
        "4111 1111 1111 1111",
        "ORDER 12345",
        "EXAMPLE.ORG",
    ];
    for i in 0..8usize {
        let mut canvas = vec![0x00e0e0e0u32; GW * GH];
        // Shift text horizontally each frame so every frame has distinct pixels and motion.
        let offset = 24 + (i as i32) * 18;
        for (row, text) in lines.iter().enumerate() {
            disc_library::ui_font::draw_text(
                &mut canvas,
                GW as i32,
                GH as i32,
                offset,
                24 + row as i32 * 64,
                GW as i32 - offset - 8,
                22,
                text,
                22,
                false,
                0x00303030,
                0,
            );
        }
        let y: Vec<u8> = canvas.iter().map(|p| *p as u8).collect();
        let (pic, _) = encoder
            .try_encode_yuv420p(&topology, &y, &chroma, &chroma, i as u64 * 40_000, true)
            .unwrap();
        writer
            .write_video_sample(&pic.avcc_sample, pic.keyframe)
            .unwrap();
    }
    writer.set_video_durations(&[40; 8]).unwrap();
    writer.finish().unwrap();

    // Enable live redaction with all three text categories AND an out-of-frame region.
    let cfg_resp = dir
        .cli(
            "configure",
            json!({
                "enabled": true,
                "emails": true,
                "phones": true,
                "cards": true,
                "style": "solid",
                "color": "#000000",
                "regions": [{"x": 700, "y": 0, "width": 5, "height": 5}],
                "workers": 0
            }),
        )
        .unwrap();
    assert_eq!(cfg_resp["enabled"], true);

    let duration_ms = if cfg!(debug_assertions) {
        "8000"
    } else {
        "1500"
    };
    let out = dir
        .command()
        .args([
            "--guided",
            "record",
            "--source",
            source.to_str().unwrap(),
            "--directory",
            out_dir.to_str().unwrap(),
            "--duration-ms",
            duration_ms,
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "guided record with live OCR + out-of-frame region failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: Value = serde_json::from_slice(&out.stdout).unwrap();
    eprintln!("guided-live summary ({duration_ms}ms): {summary}");
    let rec_path = PathBuf::from(summary["output"].as_str().unwrap());
    assert!(rec_path.is_file(), "recording missing: {summary}");
    let rec_frames = summary["frames"].as_u64().unwrap_or(0);
    let min_frames = if cfg!(debug_assertions) { 1 } else { 8 };
    assert!(
        rec_frames >= min_frames,
        "expected at least {min_frames} recorded frames: {summary}"
    );

    // Decode every recorded frame and verify all 3 private bands are masked on
    // every frame while both ordinary lines remain unmasked.
    let tracks = mp4::read_tracks(&rec_path).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let vw = video.width as usize;
    let vh = video.height as usize;
    let mut decoder = BaselineH264Decoder::from_avcc(&video.avcc_record).unwrap();
    let mut file = File::open(&rec_path).unwrap();
    assert!(!video.sizes.is_empty());
    for i in 0..video.sizes.len() {
        let sample = mp4::read_sample(&mut file, video, i).unwrap();
        let y_plane = decoder.decode_avcc_sample(&sample).unwrap().y;
        for row in 0..5usize {
            let y0 = (20 + row * 64) * vh / GH;
            let y1 = ((54 + row * 64) * vh / GH).min(vh);
            let mut near_black = 0usize;
            for y in y0..y1 {
                for x in 0..vw {
                    if y_plane[y * vw + x] <= 24 {
                        near_black += 1;
                    }
                }
            }
            if row < 3 {
                assert!(
                    near_black > 500,
                    "frame {i} private band {row} was not redacted (near_black={near_black})"
                );
            } else {
                assert_eq!(
                    near_black, 0,
                    "frame {i} ordinary band {row} had unexpected black mask (near_black={near_black})"
                );
            }
        }
    }
}
