//! File-level tests. The host encoder only prepares test input. The child
//! application performs all probing, decoding, encoding and publication.
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Output, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn workspace() -> PathBuf {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("bloat/tmp")
        .join(format!(
            "movies-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
    fs::create_dir_all(&root).unwrap();
    root
}

fn command(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", root)
        .env("CUDA_VISIBLE_DEVICES", "");
    cmd
}
fn success(result: Output) -> Value {
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    serde_json::from_slice(&result.stdout).unwrap()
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
    fn start(root: &Path) -> Self {
        let mut rows = [""; 11];
        rows[9] = "true";
        fs::write(root.join("settings"), rows.join("\n")).unwrap();
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = command(root)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut address = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut address)
            .unwrap();
        let mut server = Self {
            child,
            port,
            key: String::new(),
        };
        assert_eq!(address.trim(), format!("http://127.0.0.1:{port}/mcp"));
        server.key = fs::read_to_string(root.join("harness-v2.key")).unwrap();
        server
    }
    fn call(&self, name: &str, arguments: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":name,"arguments":arguments}}).to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(3600)))
            .unwrap();
        write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",self.port,self.key.trim(),body.len()).unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        let value: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(value["result"].is_object(), "{value}");
        value["result"].clone()
    }
}

fn delivery(
    root: &Path,
    source: &Path,
    server: &Server,
    expected: (&str, &str),
    frames: usize,
    size: (u32, u32),
    languages: &[&str],
) {
    let probe = success(command(root).arg("--probe").arg(source).output().unwrap());
    assert_eq!(probe["container"], expected.0);
    assert_eq!(probe["codec"], expected.1);
    assert_eq!(
        server.call("movie_probe", json!({"source":source}))["structuredContent"],
        probe
    );
    let name = source.file_name().unwrap().to_string_lossy();
    let cli = root.join(format!("{name}.mp4"));
    let rpc = root.join(format!("{name}-served.mp4"));
    let result = success(
        command(root)
            .arg("--transcode")
            .arg(source)
            .arg(&cli)
            .output()
            .unwrap(),
    );
    let reply = server.call("movie_convert", json!({"source":source,"output":rpc}));
    assert_eq!(reply["isError"], false, "{reply}");
    for receipt in [&result, &reply["structuredContent"]] {
        assert_eq!(receipt["frames"], frames);
        assert_eq!(receipt["bitrate_kbps"], 4500);
        assert_eq!(receipt["width"], size.0);
        assert_eq!(receipt["height"], size.1);
        assert_eq!(receipt["output_container"], "mp4");
    }
    assert_eq!(fs::read(&cli).unwrap(), fs::read(&rpc).unwrap());
    let movie = success(command(root).arg("--probe").arg(&cli).output().unwrap());
    assert_eq!(movie["samples"], frames);
    assert_eq!(movie["codec"], "h264");
    assert_eq!(movie["audio"].as_array().unwrap().len(), languages.len());
    for (i, &language) in languages.iter().enumerate() {
        assert_eq!(movie["audio"][i]["language"], language);
        assert_eq!(movie["audio"][i]["default"], i == 0);
        assert!(movie["audio"][i]["samples"].as_u64().unwrap() > 0);
    }
    let reference = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
        .arg(&cli)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        reference.status.success(),
        "{}",
        String::from_utf8_lossy(&reference.stderr)
    );
    assert_eq!(
        reference.stdout.len(),
        size.0 as usize * size.1 as usize * 3 * frames
    );
    // Compare displayed pixels after the additional lossy encode. A valid
    // sample count alone would miss damaged or out-of-order B pictures.
    let original_rgb = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
        .arg(source)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ])
        .output()
        .unwrap();
    assert!(
        original_rgb.status.success(),
        "{}",
        String::from_utf8_lossy(&original_rgb.stderr)
    );
    assert_eq!(original_rgb.stdout.len(), reference.stdout.len());
    let mut squares = 0u128;
    let mut peak = 0;
    for (&a, &b) in original_rgb.stdout.iter().zip(&reference.stdout) {
        let difference = a.abs_diff(b);
        squares += u128::from(difference).pow(2);
        peak = peak.max(difference);
    }
    let psnr = 10.0 * (255.0_f64.powi(2) * reference.stdout.len() as f64 / squares as f64).log10();
    println!(
        "{} MP4 delivery RGB PSNR {psnr:.3} dB maximum difference {peak}",
        source.display()
    );
    assert!(psnr >= 32.0 && peak <= 64, "MP4 picture mismatch");
    for index in 0..languages.len() {
        let decoded = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
            .arg(&cli)
            .args([
                "-map",
                &format!("0:a:{index}"),
                "-ac",
                "1",
                "-f",
                "s16le",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        // The fixtures start with French followed by English. Check the
        // carried sound as well as the language tag after the track reorder.
        let tones = if expected.0 == "avi" {
            [442., 635.]
        } else {
            [660., 420.]
        };
        let amplitude = |hz: f64| {
            let mut sine = 0.0;
            let mut cosine = 0.0;
            for (i, pair) in decoded.stdout.chunks_exact(2).enumerate() {
                let sample = f64::from(i16::from_le_bytes([pair[0], pair[1]]));
                let (s, c) = (std::f64::consts::TAU * hz * i as f64 / 48000.).sin_cos();
                sine += s * sample;
                cosine += c * sample;
            }
            sine.hypot(cosine)
        };
        assert!(
            amplitude(tones[index]) > 10. * amplitude(tones[1 - index]),
            "Missing or swapped soundtrack {index} in {}",
            source.display()
        );
    }
    let original = fs::read(&cli).unwrap();
    assert!(!command(root)
        .arg("--convert")
        .arg(source)
        .arg(&cli)
        .output()
        .unwrap()
        .status
        .success());
    assert_eq!(fs::read(cli).unwrap(), original);
}

#[test]
fn movie_delivery_and_failure_isolation() {
    let root = workspace();
    let server = Server::start(&root);
    success(
        command(&root)
            .args(["--settings-set", "movie.bitrate_kbps=4500"])
            .output()
            .unwrap(),
    );
    for (extension, container) in [
        ("mp4", "mp4"),
        ("ts", "mpegts"),
        ("m2ts", "m2ts"),
        ("asf", "asf"),
    ] {
        let source = root.join(format!("source.{extension}"));
        let mut prep = Command::new("ffmpeg");
        prep.args([
            "-nostdin",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=420:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-metadata:s:a:0",
            "language=fra",
            "-metadata:s:a:1",
            "language=eng",
            "-threads",
            "2",
        ]);
        if container == "asf" {
            prep.args(["-c:v", "wmv2", "-g", "1", "-c:a", "pcm_s16le"]);
        } else {
            prep.args([
                "-c:v",
                "libx264",
                "-profile:v",
                "high",
                "-c:a",
                if container == "mp4" { "aac" } else { "ac3" },
            ]);
        }
        if container == "m2ts" {
            prep.args(["-mpegts_m2ts_mode", "1"]);
        }
        assert!(prep.arg(&source).status().unwrap().success());
        for ext in ["mkv", "mov", "wmv"] {
            let target = root.join(format!("invalid.{ext}"));
            let failure = command(&root)
                .arg("--convert")
                .arg(&source)
                .arg(&target)
                .output()
                .unwrap();
            assert!(
                !failure.status.success()
                    && String::from_utf8_lossy(&failure.stderr).contains("MP4")
            );
            assert_eq!(
                server.call("movie_convert", json!({"source":source,"output":target}))["isError"],
                true
            );
            assert!(!target.exists());
        }
        delivery(
            &root,
            &source,
            &server,
            (container, if container == "asf" { "wmv2" } else { "h264" }),
            5,
            (64, 48),
            &["eng", "fra"],
        );
    }
    assert!(!fs::read_dir(root)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".movie-")));
}

#[test]
fn hevc_wmv2_and_predicted_avi() {
    let root = workspace();
    let server = Server::start(&root);
    success(
        command(&root)
            .args(["--settings-set", "movie.bitrate_kbps=4500"])
            .output()
            .unwrap(),
    );
    let hevc = root.join("texture.mp4");
    let main_hevc = root.join("main.mp4");
    let wmv2 = root.join("moving.wmv");
    let avi = root.join("moving.avi");
    let prepare = |args: &[&str], path: &Path| {
        let output = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-f", "lavfi", "-i"])
            .args(args)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    };
    prepare(
        &[
            "testsrc2=size=64x48:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=420:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-metadata:s:a:0",
            "language=fra",
            "-metadata:s:a:1",
            "language=eng",
            "-c:a",
            "aac",
            "-threads",
            "1",
            "-c:v",
            "libx265",
            "-preset",
            "ultrafast",
            "-x265-params",
            "ctu=16:pools=1:frame-threads=1:log-level=error:sao=1:deblock=1:keyint=1",
            "-tag:v",
            "hvc1",
        ],
        &hevc,
    );
    prepare(
        &[
            "testsrc2=size=64x48:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=420:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-metadata:s:a:0",
            "language=fra",
            "-metadata:s:a:1",
            "language=eng",
            "-threads",
            "2",
            "-c:v",
            "libx265",
            "-x265-params",
            "pools=2:frame-threads=1:log-level=error",
            "-c:a",
            "aac",
        ],
        &main_hevc,
    );
    prepare(
        &[
            "testsrc2=size=64x48:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=420:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=660:sample_rate=48000:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-metadata:s:a:0",
            "language=fra",
            "-metadata:s:a:1",
            "language=eng",
            "-threads",
            "2",
            "-c:v",
            "wmv2",
            "-c:a",
            "pcm_s16le",
            "-f",
            "asf",
        ],
        &wmv2,
    );
    prepare(
        &[
            "testsrc2=size=64x48:rate=5:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=635:sample_rate=48000:duration=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=442:sample_rate=48000:duration=1",
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-map",
            "2:a",
            "-threads",
            "2",
            "-c:v",
            "mpeg4",
            "-bf",
            "2",
            "-c:a",
            "pcm_s16le",
        ],
        &avi,
    );
    // The fixture encoder leaves wLanguage unset. Supply the two LANGIDs
    // in the AVI stream headers, leaving the compressed media unchanged.
    let mut bytes = fs::read(&avi).unwrap();
    let headers: Vec<_> = bytes
        .windows(12)
        .enumerate()
        .filter(|(_, b)| &b[..4] == b"strh" && &b[8..] == b"auds")
        .map(|(offset, _)| offset + 8 + 14)
        .collect();
    assert_eq!(headers.len(), 2);
    for (offset, lang) in headers.into_iter().zip([0x040cu16, 0x0409]) {
        bytes[offset..offset + 2].copy_from_slice(&lang.to_le_bytes());
    }
    fs::write(&avi, bytes).unwrap();
    delivery(
        &root,
        &hevc,
        &server,
        ("mp4", "hevc"),
        5,
        (64, 48),
        &["eng", "fra"],
    );
    delivery(
        &root,
        &main_hevc,
        &server,
        ("mp4", "hevc"),
        5,
        (64, 48),
        &["eng", "fra"],
    );
    delivery(
        &root,
        &wmv2,
        &server,
        ("asf", "wmv2"),
        5,
        (64, 48),
        &["eng", "fra"],
    );
    delivery(
        &root,
        &avi,
        &server,
        ("avi", "mpeg4"),
        5,
        (64, 48),
        &["eng", "fra"],
    );
    let library = root.join("movies");
    fs::create_dir(&library).unwrap();
    for (file, title) in [(&hevc, "Texture"), (&avi, "Motion")] {
        let import = command(&root)
            .arg("--import")
            .arg(file)
            .arg(&library)
            .args(["source", "--cpu", "--name", title])
            .output()
            .unwrap();
        assert!(
            import.status.success(),
            "{}",
            String::from_utf8_lossy(&import.stderr)
        );
        assert!(library.join(format!("{title}.mp4")).is_file());
    }
}

#[test]
#[ignore = "Needs the recorded AVC sequence in MP4 and transport packets in bloat/samples"]
fn recorded_avc_delivery() {
    fn presentation_times(path: &Path) -> Vec<i64> {
        let decoded = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
            .arg(path)
            .args([
                "-map",
                "0:v:0",
                "-fps_mode",
                "passthrough",
                "-enc_time_base",
                "1:90000",
                "-f",
                "framecrc",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        String::from_utf8(decoded.stdout)
            .unwrap()
            .lines()
            .filter(|line| !line.starts_with('#'))
            .map(|line| line.split(',').nth(2).unwrap().trim().parse().unwrap())
            .collect()
    }
    let root = workspace();
    let server = Server::start(&root);
    success(
        command(&root)
            .args(["--settings-set", "movie.bitrate_kbps=4500"])
            .output()
            .unwrap(),
    );
    for (name, container) in [
        ("camera.mp4", "mp4"),
        ("camera.m2ts", "m2ts"),
        ("packets.ts", "mpegts"),
        ("variable.mp4", "mp4"),
    ] {
        let source = Path::new("bloat/samples").join(name);
        delivery(
            &root,
            &source,
            &server,
            (container, "h264"),
            10,
            (320, 240),
            &[],
        );
        // This recording has a longer display interval in both transports.
        // Comparing only frame count and average rate misses a shifted picture.
        let source_times = presentation_times(&source);
        assert_eq!(source_times.len(), 10);
        assert_eq!(
            presentation_times(&root.join(format!("{name}.mp4"))),
            source_times,
            "{name}"
        );
    }
}

#[test]
#[ignore = "Needs the recorded VC-1 intra pictures with both soundtracks in bloat/samples"]
fn recorded_asf_delivery() {
    let root = workspace();
    let server = Server::start(&root);
    success(
        command(&root)
            .args(["--settings-set", "movie.bitrate_kbps=4500"])
            .output()
            .unwrap(),
    );
    delivery(
        &root,
        Path::new("bloat/samples/keys.wmv"),
        &server,
        ("asf", "wmv3"),
        2,
        (320, 240),
        &["eng", "fra"],
    );
    let source = root.join("predicted.wmv");
    let prepared = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-i"])
        .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/standard/movie.wmv"))
        .args(["-map", "0:v:0", "-frames:v", "3", "-c:v", "copy", "-an", "-f", "asf"])
        .arg(&source).output().unwrap();
    assert!(prepared.status.success(), "{}", String::from_utf8_lossy(&prepared.stderr));
    delivery(&root, &source, &server, ("asf", "wmv3"), 3, (320, 240), &[]);

}

#[test]
fn real_movie_corpus() {
    let root = workspace();
    let server = Server::start(&root);
    success(
        command(&root)
            .args(["--settings-set", "movie.bitrate_kbps=4500"])
            .output()
            .unwrap(),
    );
    let mut failures = Vec::new();
    let intake = success(
        command(&root)
            .args(["--intake", "bloat/samples", "--no-recursive"])
            .output()
            .unwrap(),
    );
    for (file, container, codec, frames, width, height) in [
        ("high.mp4", "mp4", "h264", 5, 64, 48),
        ("camera.mp4", "mp4", "h264", 10, 320, 240),
        ("camera.m2ts", "m2ts", "h264", 10, 320, 240),
        ("packets.ts", "mpegts", "h264", 10, 320, 240),
        ("complex.mp4", "mp4", "hevc", 5, 64, 48),
        ("filtered.mp4", "mp4", "hevc", 5, 64, 48),
        ("main.mp4", "mp4", "hevc", 5, 64, 48),
        ("transport.m2ts", "m2ts", "h264", 5, 64, 48),
        ("tagged.wmv", "asf", "wmv2", 5, 64, 48),
        ("key.wmv", "asf", "wmv3", 1, 320, 240),
        ("video.wmv", "asf", "wmv2", 5, 64, 48),
        ("animation.bk2", "bink", "KB2g", 490, 1024, 576),
        ("pictures.avi", "avi", "mpeg4", 5, 64, 48),
    ] {
        let source = Path::new("bloat/samples").join(file);
        let surveyed = intake["entries"]
            .as_array()
            .unwrap()
            .iter()
            .find(|record| {
                record["path"]
                    .as_str()
                    .is_some_and(|p| Path::new(p) == source)
            })
            .unwrap_or_else(|| panic!("File missing from intake: {file}"));
        assert_eq!(surveyed["video"]["width"], width);
        assert_eq!(surveyed["video"]["height"], height);
        let cli = root.join(format!("{file}.mp4"));
        let rpc = root.join(format!("{file}.served.mp4"));
        let probe = success(command(&root).arg("--probe").arg(&source).output().unwrap());
        assert_eq!(probe["codec"], codec);
        assert_eq!(probe["container"], container);
        assert_eq!(probe["width"], width);
        assert_eq!(probe["height"], height);
        assert_eq!(
            server.call("movie_probe", json!({"source":source}))["structuredContent"],
            probe
        );
        let result = command(&root)
            .arg("--convert")
            .arg(&source)
            .arg(&cli)
            .output()
            .unwrap();
        let reply = server.call("movie_convert", json!({"source":source,"output":rpc}));
        println!("{file} {probe} {reply}");
        if !result.status.success() {
            assert_eq!(reply["isError"], true);
            assert!(!cli.exists() && !rpc.exists());
            failures.push(format!(
                "{file} {}",
                String::from_utf8_lossy(&result.stderr)
            ));
            continue;
        }
        let receipt = success(result);
        assert_eq!(receipt["frames"], frames);
        assert_eq!(receipt["bitrate_kbps"], 4500);
        assert_eq!(receipt["output_container"], "mp4");
        assert_eq!(reply["structuredContent"]["frames"], frames);
        assert_eq!(fs::read(cli).unwrap(), fs::read(rpc).unwrap());
        if file == "animation.bk2" {
            compare_bink_delivery(&source, &root.join(format!("{file}.mp4")));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn compare_bink_delivery(source: &Path, output: &Path) {
    let reference = Path::new(env!("CARGO_MANIFEST_DIR")).join("bloat/reference/animation.rgb");
    let published = success(
        command(output.parent().unwrap())
            .arg("--probe")
            .arg(output)
            .output()
            .unwrap(),
    );
    assert_eq!(published["samples"], 490);
    assert_eq!(published["codec"], "h264");
    assert_eq!(published["audio"].as_array().unwrap().len(), 1);
    assert_eq!(published["audio"][0]["default"], true);
    assert!(published["audio"][0]["samples"].as_u64().unwrap() > 0);

    // Read one RGB picture at a time; the full sequence is over 800 MB.
    let mut reference = std::io::BufReader::new(fs::File::open(&reference).unwrap_or_else(|_| {
        panic!(
            "Independent RGB reference required: {}",
            reference.display()
        )
    }));
    let frame_bytes = 1024 * 576 * 3;
    let mut expected = vec![0; frame_bytes];
    let mut actual = vec![0; frame_bytes];
    let mut decoder = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
        .arg(&output)
        .args([
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut decoded = decoder.stdout.take().unwrap();
    let mut squares = 0u128;
    let mut peak = 0u8;
    for frame in 0..490 {
        reference.read_exact(&mut expected).unwrap();
        decoded.read_exact(&mut actual).unwrap();
        for (&a, &b) in actual.iter().zip(&expected) {
            let delta = a.abs_diff(b);
            peak = peak.max(delta);
            squares += u128::from(delta).pow(2);
        }
        if frame % 100 == 0 {
            println!("Compared Bink picture {frame}");
        }
    }
    let mut tail = [0];
    assert_eq!(reference.read(&mut tail).unwrap(), 0);
    assert_eq!(decoded.read(&mut tail).unwrap(), 0);
    assert!(decoder.wait().unwrap().success());
    let psnr = 10.0 * (255.0_f64.powi(2) * (490 * frame_bytes) as f64 / squares as f64).log10();
    println!("Bink MP4 RGB PSNR {psnr:.3} dB, maximum difference {peak}");
    assert!(
        psnr >= 32.0 && peak <= 64,
        "Bink MP4 differs from independent RGB pictures"
    );

    let audio = |path: &Path| {
        let decoded = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
            .arg(path)
            .args([
                "-map", "0:a:0", "-ss", "10", "-t", "1", "-ac", "1", "-ar", "48000", "-f", "s16le",
                "-",
            ])
            .output()
            .unwrap();
        assert!(
            decoded.status.success(),
            "{}",
            String::from_utf8_lossy(&decoded.stderr)
        );
        decoded
            .stdout
            .chunks_exact(2)
            .map(|p| f64::from(i16::from_le_bytes([p[0], p[1]])))
            .collect::<Vec<_>>()
    };
    let original = audio(&source);
    let carried = audio(&output);
    assert!(original.len() >= 24000 && carried.len() >= 24000);
    assert_eq!(original.len(), carried.len(), "Soundtrack duration differs at 10s");
    let (mut cross, mut power_a, mut power_b) = (0.0, 0.0, 0.0);
    for (&a, &b) in original.iter().zip(&carried) {
        cross += a * b;
        power_a += a * a;
        power_b += b * b;
    }
    assert!(power_a > 0.0 && power_b > 0.0, "Soundtrack comparison requires non-silent audio");
    let correlation = cross / (power_a * power_b).sqrt();
    println!("Bink carried audio zero-lag correlation at 10s {correlation:.6}");
    assert!(
        correlation > 0.95,
        "Published AAC does not preserve the source soundtrack timing"
    );
}

#[test]
fn movie_audio_outlasts_pictures() {
    movie_audio_tail("compressed.mp4", "libx264", "aac");
}

#[test]
fn movie_pcm_audio_readback_timing() {
    movie_audio_tail("soundtrack.wmv", "wmv2", "pcm_s16le");
}

fn movie_audio_tail(name: &str, video_codec: &str, audio_codec: &str) {
    let root = workspace();
    let source = root.join(name);
    let prepared = Command::new("ffmpeg")
        .args(["-nostdin", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x48:rate=5:duration=0.4", "-f", "lavfi", "-i",
            "sine=frequency=660:sample_rate=48000:duration=1", "-map", "0:v:0",
            "-map", "1:a:0", "-threads", "2", "-c:v", video_codec, "-g", "1",
            "-c:a", audio_codec])
        .arg(&source).output().unwrap();
    assert!(prepared.status.success(), "{}", String::from_utf8_lossy(&prepared.stderr));
    let decode = |path: &Path| {
        let decoded = Command::new("ffmpeg")
            .args(["-nostdin", "-loglevel", "error", "-xerror", "-i"])
            .arg(path).args(["-map", "0:a:0", "-ac", "1", "-ar", "48000", "-f", "s16le", "-"])
            .output().unwrap();
        assert!(decoded.status.success(), "{}", String::from_utf8_lossy(&decoded.stderr));
        decoded.stdout.chunks_exact(2)
            .map(|p| f64::from(i16::from_le_bytes([p[0], p[1]])))
            .collect::<Vec<_>>()
    };
    let original = decode(&source);
    assert!(original.len() >= 48000);
    let mut input = source;
    for output_name in ["delivered.mp4", "readback.mp4"] {
        let output = root.join(output_name);
        let result = success(command(&root).arg("--transcode").arg(&input).arg(&output).output().unwrap());
        assert_eq!(result["frames"], 2);
        let carried = decode(&output);
        // A full final AAC packet may contain padding; real samples must survive.
        assert!(carried.len() >= 48000, "{output_name}: only {} audio frames", carried.len());
        assert!(carried.len() <= original.len() + 1024, "{output_name}: unexpected audio extension");
        let (mut cross, mut a_power, mut b_power) = (0.0, 0.0, 0.0);
        for (&a, &b) in original[43200..48000].iter().zip(&carried[43200..48000]) {
            cross += a * b;
            a_power += a * a;
            b_power += b * b;
        }
        assert!(a_power > 0.0 && b_power > 0.0);
        let correlation = cross / (a_power * b_power).sqrt();
        println!("{name} {output_name}: {} audio frames, tail correlation {correlation:.6}", carried.len());
        assert!(correlation > 0.95, "{output_name}: missing or shifted soundtrack tail");
        input = output;
    }
}
