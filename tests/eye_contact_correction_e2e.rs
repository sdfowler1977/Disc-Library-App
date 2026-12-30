// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! The only process launched here is the application under test.
#[path = "support/gaze_movie.rs"]
mod material;
use disc_library::media_pipeline::{
    aac_lc::decode_audio_with_rate,
    active_topology,
    h264::RealH264Encoder,
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{self, read_sample, read_tracks, Mp4Writer},
    types::MediaTags,
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, Picture, YuvPicture};
use material::{
    gaze::{portrait, EYES, H, ROW, W},
    movie, POSES, TICKS,
};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

fn directory(label: &str) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("eye-contact-{label}-{}", std::process::id()));
    fs::create_dir_all(&path).unwrap();
    path
}

fn product(home: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .current_dir(home)
        .env("DISC_LIBRARY_DATA", home)
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_DATA_HOME", home.join("data"));
    command
}

fn cli(home: &Path, args: &[&str], success: bool) -> String {
    let output = product(home).args(args).output().unwrap();
    let message = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.status.success(), success, "{args:?} {message}");
    message
}

fn moving_iris(sample: &[u8], cx: i32) -> f64 {
    let (mut mass, mut sum) = (0., 0.);
    for dy in -5..=5 {
        for dx in -13..=13 {
            let i = 8 * ((ROW + dy) as usize * W + (cx + dx) as usize);
            let darkness = (54. - f64::from(sample[i + 4])).max(0.);
            mass += darkness;
            sum += f64::from(dx) * darkness;
        }
    }
    sum / mass
}

fn verify_movie(source: &Path, output: &Path) {
    let layout = |path: &Path| {
        let bytes = fs::read(path).unwrap();
        let after = |kind: &[u8; 4], offset, len| {
            let start = bytes.windows(4).position(|v| v == kind).unwrap() + 4 + offset;
            bytes[start..start + len].to_vec()
        };
        (
            after(b"tkhd", 40, 44),
            after(b"pasp", 0, 8),
            after(b"fiel", 0, 2),
        )
    };
    assert_eq!(layout(source), layout(output));
    let (a, b) = (read_tracks(source).unwrap(), read_tracks(output).unwrap());
    assert_eq!(a.len(), 3);
    assert_eq!(a.len(), b.len());
    assert_eq!(
        mp4::read_mp4_title(output).unwrap().as_deref(),
        Some("Camera study")
    );
    assert_eq!(mp4::read_chapters(output).unwrap()[0].label, "Reading");
    let (mut first, mut second) = (File::open(source).unwrap(), File::open(output).unwrap());
    for (before, after) in a.iter().zip(&b) {
        assert_eq!(before.codec, after.codec);
        assert_eq!(before.timescale, after.timescale);
        assert_eq!(before.sample_durations, after.sample_durations);
        assert_eq!(before.start_delay_ms, after.start_delay_ms);
        if before.is_video() {
            assert_eq!(after.sample_durations, TICKS);
            assert_eq!((after.width, after.height), (W as u32, H as u32));
            assert_eq!(after.color_description, before.color_description);
            for (i, (dx, _, gap)) in POSES.into_iter().enumerate() {
                let original = read_sample(&mut first, before, i).unwrap();
                let result = read_sample(&mut second, after, i).unwrap();
                if gap <= 3 || i == 3 {
                    assert_eq!(original == result, true, "Unexpected change in picture {i}");
                }
                if gap == 7 && dx != 0 {
                    for cx in EYES {
                        let initial = moving_iris(&original, cx);
                        let final_pos = moving_iris(&result, cx);
                        assert!(
                            initial.abs() > 3. && final_pos.abs() < initial.abs() * 0.6,
                            "{i} {cx} {initial} -> {final_pos}"
                        );
                    }
                }
                for (j, (a, b)) in original
                    .chunks_exact(8)
                    .zip(result.chunks_exact(8))
                    .enumerate()
                {
                    assert_eq!(&a[..2], &b[..2]);
                    if (j as i32 / W as i32 - ROW).abs() > 7
                        || EYES.iter().all(|x| (j as i32 % W as i32 - x).abs() > 16)
                    {
                        assert_eq!(a, b);
                    }
                }
            }
        } else {
            assert_eq!(before.language, after.language);
            assert_eq!(before.enabled, after.enabled);
            assert_eq!(before.media_start, after.media_start);
            let mut units = Vec::new();
            for i in 0..before.sizes.len() {
                let p = read_sample(&mut second, after, i).unwrap();
                assert_eq!(read_sample(&mut first, before, i).unwrap(), p);
                units.push(p);
            }
            if after.codec == "mp4a" {
                assert_eq!(before.aac_config().len(), 5);
                assert_eq!(before.aac_config(), after.aac_config());
                let pcm = decode_audio_with_rate(&units, 2, 48000).unwrap();
                assert!(pcm.iter().any(|s| s.abs() > 0.02));
            } else {
                assert!(after
                    .read_pcm_samples(&mut second)
                    .unwrap()
                    .iter()
                    .any(|s| s.abs() > 0.02));
            }
        }
    }
}

const REQUEST: &str =
    r#"{"source":"source.mov","output":"result.mov","workers":2,"blink_sensitivity":0.22}"#;
#[test]
fn eye_contact_cli_corrects_pixels_preserves_audio_clock_alpha_and_handles_scoped_errors() {
    let home = directory("movie");
    let (source, out) = (home.join("source.mov"), home.join("result.mov"));
    movie(&source);
    // Model a display-only half turn from a camera held upside down.
    let mut before = fs::read(&source).unwrap();
    let matrix = before.windows(4).position(|v| v == b"tkhd").unwrap() + 44;
    for (offset, scalar) in [(0, -1), (16, -1), (24, W as i32), (28, H as i32)] {
        before[matrix + offset..matrix + offset + 4].copy_from_slice(&(scalar << 16).to_be_bytes());
    }
    fs::write(&source, &before).unwrap();
    fs::write(&out, b"old movie").unwrap();
    let op = "--eye-contact-correction";
    let result = cli(&home, &[op, "correct", REQUEST], true);
    assert!(
        result.contains("\"corrected_frames\":3") && result.contains("\"blink_frames\":2"),
        "{result}"
    );
    verify_movie(&source, &out);
    let prior = fs::read(&out).unwrap();
    for body in [
        r#"{"source":"missing.mov","output":"result.mov"}"#,
        r#"{"source":"source.mov","output":"result.mov","gaze_pitch_high":2}"#,
        r#"{"source":"source.mov","output":"result.mov","workers":1.5}"#,
        r#"{"source":"source.mov","output":"result.mov","blink_sensitivity":-1}"#,
        r#"{"source":"source.mov","output":"result.mov","unknown":1}"#,
        r#"{"source":"source.mov","output":"source.mov"}"#,
        r#"{"source":"source.mov","output":"result.mov","action":"analyze"}"#,
    ] {
        cli(&home, &[op, body], false);
        assert!(fs::read(&out).unwrap() == prior);
        assert!(fs::read(&source).unwrap() == before);
    }
    // Damage a late picture inside the file. A started write must roll back.
    let tracks = read_tracks(&source).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut short = before;
    short.truncate(*video.offsets.last().unwrap() as usize + 24);
    fs::write(&source, short).unwrap();
    cli(&home, &[op, REQUEST], false);
    assert!(fs::read(&out).unwrap() == prior);
    assert!(fs::read_dir(&home).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
}

#[test]
fn eye_contact_cli_persisted_tuning_yolo_and_explicit_overrides() {
    let home = directory("settings");
    movie(&home.join("source.mov"));
    let op = "--eye-contact-correction";
    for invalid in [
        r#"eye_contact_correction={"source":"other.mov"}"#,
        r#"eye_contact_correction={"gaze_yaw_low":36}"#,
        r#"eye_contact_correction={"temporal_smoothing":-1}"#,
    ] {
        cli(&home, &["--settings-set", invalid], false);
    }
    cli(
        &home,
        &[
            "--settings-set",
            r#"eye_contact_correction={"workers":1,"correction_strength":0.0}"#,
        ],
        true,
    );
    let one = cli(&home, &[op, "analyze", r#"{"source":"source.mov"}"#], true);
    assert!(
        one.contains("\"eligible_frames\":0") && one.contains("\"workers\":1"),
        "{one}"
    );
    cli(&home, &["--settings-set", "memory_budget.mode=yolo"], true);
    let result = cli(
        &home,
        &[
            op,
            r#"{"source":"source.mov","output":"result.mov","workers":2,"correction_strength":1,"blink_sensitivity":0.22}"#,
        ],
        true,
    );
    assert!(result.contains("\"workers\":2"), "{result}");
    verify_movie(&home.join("source.mov"), &home.join("result.mov"));
    let auto = cli(
        &home,
        &[op, "analyze", r#"{"source":"source.mov","workers":0}"#],
        true,
    );
    let cores = std::thread::available_parallelism().unwrap();
    assert!(auto.contains(&format!("\"workers\":{cores}")), "{auto}");
    let live = cli(
        &home,
        &[
            op,
            "live",
            r#"{"live_enabled":true,"workers":2,"correction_strength":0.67}"#,
        ],
        true,
    );
    assert!(live.contains("\"live_enabled\":true"), "{live}");
    let saved = cli(&home, &[op, "analyze", r#"{"source":"source.mov"}"#], true);
    assert!(saved.contains("\"correction_strength\":0.67"), "{saved}");
}

#[test]
fn eye_contact_h264_and_high_depth_hevc_are_decodable_with_source_color_and_cadence() {
    let home = directory("codec");
    for depth in [8u8, 10] {
        let input = home.join("source.mp4");
        let mut writer =
            Mp4Writer::create(&input, W as u32, H as u32, 30, &MediaTags::default(), &[]).unwrap();
        writer.set_picture_rate(30000, 1001).unwrap();
        let color = if depth == 8 {
            ColorMetadata::bt709()
        } else {
            ColorMetadata::bt2020_pq()
        };
        writer.set_color_info(
            color.primaries,
            color.transfer_characteristics,
            color.matrix_coefficients,
            color.full_range,
        );
        let chroma = ChromaSubsampling::Yuv420;
        let mut avc = RealH264Encoder::new(W, H, 30, 12000);
        let hevc =
            HevcPrecisionIntraEncoder::new(W, H, (30000, 1001), depth, chroma, color).unwrap();
        if depth == 8 {
            writer.set_video_config(avc.avcc_record());
        } else {
            writer.set_video_codec(*b"hvc1", *b"hvcC", hevc.hvcc());
        }
        let mut originals = Vec::new();
        for (index, (x, y, gap)) in POSES[..3].iter().copied().enumerate() {
            let rgb = portrait(x, y, gap)
                .chunks_exact(4)
                .flat_map(|p| [p[2], p[1], p[0]])
                .collect::<Vec<_>>();
            let picture = Picture::from_rgb24(W, H, &rgb).unwrap();
            let frame = YuvPicture::from_picture(&picture, depth, chroma, color);
            if depth == 8 {
                let (y, u, v) = frame.to_yuv420p8();
                let (p, _) = avc.encode_yuv420p(
                    &active_topology(false),
                    &y,
                    &u,
                    &v,
                    index as u64 * 33367,
                    true,
                );
                writer.write_video_sample(&p.avcc_sample, true).unwrap();
            } else {
                writer
                    .write_video_sample(&hevc.encode_idr_hvcc(&frame).unwrap(), true)
                    .unwrap();
            }
            originals.push(frame);
        }
        writer.finish().unwrap();
        let reply = cli(
            &home,
            &[
                "--eye_contact_correction",
                r#"{"source":"source.mp4","output":"result.mp4"}"#,
            ],
            true,
        );
        assert!(reply.contains("\"corrected_frames\":2"), "{reply}");
        let path = home.join("result.mp4");
        let tracks = read_tracks(&path).unwrap();
        let track = &tracks[0];
        assert_eq!(track.timescale, 30_000);
        assert_eq!(track.sample_durations, [1001; 3]);
        let mut file = File::open(&path).unwrap();
        let packets = (0..3)
            .map(|i| read_sample(&mut file, track, i).unwrap())
            .collect::<Vec<_>>();
        let (w, h, decoded) = decode_hvcc_precision(&track.avcc_record, &packets).unwrap();
        assert_eq!((w, h, decoded.len()), (W, H, 3));
        assert_eq!(decoded[0].bit_depth, depth);
        assert_eq!(decoded[0].color, color);
        if depth == 10 {
            assert!(decoded[1].y == originals[1].y());
            assert!(decoded[1].cb == originals[1].cb());
            assert!(decoded[1].cr == originals[1].cr());
            assert!(decoded[0].y != originals[0].y());
        }
    }
}

struct Server {
    child: Child,
    port: u16,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(home: &Path) -> Self {
        // Enable MCP in this isolated profile. Connections default to off.
        fs::write(
            home.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = product(home)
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
        server.key = fs::read_to_string(home.join("server.key")).unwrap();
        server
    }
    fn rpc(&self, method: &str, params: &str) -> String {
        let body = format!(r#"{{"jsonrpc":"2.0","id":7,"method":"{method}","params":{params}}}"#);
        let response = self.post(&body);
        response.split_once("\r\n\r\n").unwrap().1.to_string()
    }
    fn post(&self, body: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",self.port,self.key.trim(),body.len(),body).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }
    fn call(&self, args: &str) -> String {
        self.rpc(
            "tools/call",
            &format!(r#"{{"name":"eye_contact_correction","arguments":{args}}}"#),
        )
    }
}

#[test]
fn eye_contact_served_rpc_isolates_missing_input_then_processes_a_real_movie() {
    let home = directory("server");
    movie(&home.join("source.mov"));
    fs::write(home.join("result.mov"), b"prior").unwrap();
    let server = Server::start(&home);
    let tools = server.rpc("tools/list", "{}");
    assert!(
        tools.contains("\"name\":\"eye_contact_correction\"") && tools.contains("gaze_pitch_high")
    );
    let err = server.call(r#"{"source":"missing.mov","output":"result.mov"}"#);
    assert!(
        err.contains("\"isError\":true") && err.contains("source"),
        "{err}"
    );
    assert_eq!(fs::read(home.join("result.mov")).unwrap(), b"prior");
    assert!(server.rpc("ping", "{}").contains("\"result\":{}"));
    let reply = server.call(REQUEST);
    assert!(
        reply.contains("\"isError\":false") && reply.contains("\"blink_frames\":2"),
        "{reply}"
    );
    verify_movie(&home.join("source.mov"), &home.join("result.mov"));
    let second = server.call(r#"{"input":{"action":"analyze","source":"result.mov"}}"#);
    assert!(
        second.contains("\"isError\":false") && second.contains("\"frames\":6"),
        "{second}"
    );
}

#[test]
fn eye_contact_served_cancellation_during_export_preserves_the_existing_movie() {
    let home = directory("cancellation");
    let source = home.join("source.mov");
    let output = home.join("result.mov");
    movie(&output);
    let prior = fs::read(&output).unwrap();
    let tracks = read_tracks(&output).unwrap();
    let frame = read_sample(&mut File::open(&output).unwrap(), &tracks[0], 0).unwrap();
    let mut writer =
        Mp4Writer::create(&source, W as u32, H as u32, 30, &MediaTags::default(), &[]).unwrap();
    writer.set_video_codec(*b"b64a", [0; 4], vec![]);
    writer.set_video_sample_depth(64);
    for _ in 0..96 {
        writer.write_video_sample(&frame, true).unwrap();
    }
    writer.finish().unwrap();
    let server = Server::start(&home);
    let staged = || {
        fs::read_dir(&home).unwrap().any(|e| {
            e.unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".result.mov.tmp-")
        })
    };
    std::thread::scope(|scope| {
        let request = scope.spawn(|| server.call(REQUEST));
        // Wait until publication has actually begun staging, independently
        // of how long it takes this machine to schedule the request.
        let start = std::time::Instant::now();
        while !staged() && !request.is_finished() && start.elapsed() < Duration::from_secs(60) {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(staged(), "The export must reach the writer");
        let reply = server.post(
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":7}}"#,
        );
        assert!(reply.starts_with("HTTP/1.1 202"), "{reply}");
        let cancelled = request.join().unwrap();
        assert!(
            cancelled.contains("\"isError\":true") && cancelled.contains("cancelled"),
            "{cancelled}"
        );
    });
    assert!(!staged());
    assert!(fs::read(&output).unwrap() == prior);
    let next = server.call(r#"{"action":"analyze","source":"result.mov"}"#);
    assert!(
        next.contains("\"isError\":false") && next.contains("\"frames\":6"),
        "{next}"
    );
}
