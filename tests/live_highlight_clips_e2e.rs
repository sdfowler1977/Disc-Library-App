//! Public CLI and served operations against playable pictures and sound.
//! Only the product executable runs. Decode every output picture in process.
use disc_library::media_pipeline::{
    analysis,
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer, PcmDepth},
    types::{MarkerKind, MemoryPolicy},
    MarkerSpan, MediaTags,
};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("highlights-{label}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(path.join("clips")).unwrap();
        Self(path)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("XDG_DATA_HOME", &self.0)
            .args(["--accelerator", "cpu"]);
        cmd
    }
    fn cli(&self, args: &[&str], success: bool) -> String {
        let result = self.command().args(args).output().unwrap();
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        assert_eq!(result.status.success(), success, "{args:?} {text}");
        text
    }
    fn file(&self, path: &str) -> PathBuf {
        self.0.join(path)
    }
    fn movie(&self) {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut config = H264EncoderConfig::new(96, 64, 10, 0);
        config.rate_control = RateControlMode::Lossless;
        let mut enc = RealH264Encoder::with_config(config);
        let chapters = [MarkerSpan {
            start_ms: 500,
            end_ms: 1200,
            kind: MarkerKind::Chapter,
            label: "Point".into(),
        }];
        let mut writer = Mp4Writer::create_exclusive(
            &self.file("input.mov"),
            96,
            64,
            10,
            &MediaTags::default(),
            &chapters,
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        writer.set_color_info(1, 1, 1, false);
        writer.set_picture_rate(1000, 100).unwrap();
        let main = writer.add_audio(AudioTrackSpec::pcm(
            "Mix",
            *b"eng",
            48000,
            2,
            PcmDepth::Bits16,
        ));
        let other = writer.add_audio(AudioTrackSpec::pcm(
            "Side",
            *b"fra",
            44100,
            1,
            PcmDepth::Bits24,
        ));
        writer.set_audio_default(main, false);
        writer.set_audio_default(other, true);
        let chroma = vec![128; 48 * 32];
        for n in 0..24 {
            let pixels = (0..96 * 64)
                .map(|i| (i % 96 / 4) as u8 + if n < 18 { 20 } else { 200 })
                .collect::<Vec<_>>();
            let (frame, _) = enc
                .try_encode_yuv420p(&topo, &pixels, &chroma, &chroma, n * 100000, true)
                .unwrap();
            writer.write_video_sample(&frame.avcc_sample, true).unwrap();
            let volume = if matches!(n, 4 | 7) { 24576 } else { 128 };
            let samples = (0..4800)
                .flat_map(|i| {
                    let sample = (if i % 100 < 50 { volume } else { -volume }) as f32 / 32768.0;
                    [sample, -sample]
                })
                .collect::<Vec<_>>();
            writer.write_pcm_samples(main, &samples).unwrap();
            writer
                .write_pcm_samples(other, &vec![(n as f32 + 1.0) / 8388608.0; 4410])
                .unwrap();
        }
        writer.finish().unwrap();
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn decode(path: &Path) -> Vec<u8> {
    let tracks = mp4::read_tracks(path).unwrap();
    let mut first = Vec::new();
    analysis::stream_ordered_avc_frames_from_software(
        &mut File::open(path).unwrap(),
        &tracks[0],
        0,
        |_, frame| {
            first.push(frame.y[0]);
            Ok(true)
        },
    )
    .unwrap();
    assert!(!first.is_empty());
    assert_eq!(first.len(), tracks[0].sizes.len());
    first
}

#[test]
fn live_highlight_clips_cli_preserves_timeline_sound_and_crop() {
    let dir = Scratch::new("cli");
    dir.movie();
    dir.cli(&["--settings-set",r#"live_highlight_clips={"workers":1,"pre_roll_ms":200,"post_roll_ms":200,"merge_gap_ms":300,"orientation":"portrait"}"#],true);
    let result = dir.cli(
        &[
            "--live-highlight-clips",
            "process",
            r#"{"source":"input.mov","output":"clips","orientation":"landscape","workers":3}"#,
        ],
        true,
    );
    for value in [r#""clip_count":2"#, r#""events":3"#, r#""workers_used":3"#] {
        assert!(result.contains(value), "{result}");
    }
    let path = dir.file("clips/Highlight-200.mov");
    assert_eq!(decode(&path), vec![20; 8]);
    let tracks = mp4::read_tracks(&path).unwrap();
    assert_eq!(tracks.len(), 3);
    let video = &tracks[0];
    assert_eq!((video.width, video.height, video.timescale), (96, 64, 1000));
    assert_eq!(video.sample_durations, vec![100; 8]);
    assert_eq!(video.color_nclx, Some((1, 1, 1, false)));
    let mut file = File::open(&path).unwrap();
    assert!(!tracks[1].enabled && tracks[2].enabled);
    let pcm = tracks[1].read_pcm_samples(&mut file).unwrap();
    assert_eq!(pcm.len(), 38400 * 2);
    assert_eq!(&pcm[19200..19202], &[0.75, -0.75]);
    assert_eq!(tracks[2].language, *b"fra");
    assert_eq!(tracks[2].sample_rate, 44100);
    assert_eq!(tracks[2].pcm.unwrap().depth, PcmDepth::Bits24);
    let aux = tracks[2].read_pcm_samples(&mut file).unwrap();
    assert_eq!((aux.len(), aux[0]), (35280, 3.0 / 8388608.0));
    let chapter = mp4::read_chapters(&path).unwrap().remove(0);
    assert_eq!((chapter.start_ms, chapter.label.as_str()), (300, "Point"));
    assert_eq!(
        decode(&dir.file("clips/Highlight-1600.mov")),
        [20, 20, 200, 200, 200]
    );
    let later = mp4::read_chapters(&dir.file("clips/Highlight-1600.mov")).unwrap();
    assert_eq!((later[0].start_ms, later[0].label.as_str()), (0, "Point"));
    let result=dir.cli(&["--live-highlight-clips",r#"{"source":"input.mov","output":"clips","prefix":"Vertical","focus_x":1.0,"visual_weight":0,"yolo":true}"#],true);
    assert!(result.contains(r#""workers":1"#), "{result}");
    let portrait = dir.file("clips/Vertical-200.mov");
    assert_eq!(decode(&portrait), [35; 8]);
    let tracks = mp4::read_tracks(&portrait).unwrap();
    assert_eq!((tracks[0].width, tracks[0].height), (36, 64));
    assert_eq!(
        tracks[1]
            .read_pcm_samples(&mut File::open(portrait).unwrap())
            .unwrap(),
        pcm
    );
}

#[test]
fn live_highlight_clips_failed_batch_reverts_its_own_publications_and_rejects_invalid_defaults() {
    let dir = Scratch::new("collision");
    dir.movie();
    let existing = dir.file("clips/Highlight-1600.mov");
    fs::write(&existing, b"existing clip").unwrap();
    let result=dir.cli(&["--live-highlight-clips",r#"{"source":"input.mov","output":"clips","pre_roll_ms":200,"post_roll_ms":200,"merge_gap_ms":300}"#],false);
    assert!(result.contains("1600.mov"), "{result}");
    assert_eq!(fs::read(&existing).unwrap(), b"existing clip");
    assert_eq!(fs::read_dir(dir.file("clips")).unwrap().count(), 1);
    for bad in [
        r#"{"action":"start"}"#,
        r#"{"source":"missing.mov"}"#,
        r#"{"output":"clips"}"#,
        r#"{"baseline_ms":0}"#,
        r#"{"workers":-3}"#,
        r#"{"orientation":"wide"}"#,
        r#"{"sensitivity":1.1}"#,
        r#"{"audio_weight":0,"visual_weight":0}"#,
        r#"{"prefix":"../escape"}"#,
    ] {
        dir.cli(
            &["--settings-set", &format!("live_highlight_clips={bad}")],
            false,
        );
    }
    dir.cli(
        &[
            "--live-highlight-clips",
            r#"{"source":"missing.mov","output":"clips"}"#,
        ],
        false,
    );
    dir.cli(
        &[
            "--live-highlight-clips",
            r#"{"action":"start","output":"clips"}"#,
        ],
        false,
    );
    dir.cli(
        &["--live-highlight-clips", r#"{"action":"stop","workers":3}"#],
        false,
    );
    assert_eq!(fs::read(&existing).unwrap(), b"existing clip");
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
    fn start(dir: &Scratch) -> Self {
        fs::write(dir.file("settings"), "\n\n\n\n\n\n\n\n\ntrue").unwrap();
        let port = TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut child = dir
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.contains("/mcp"), "{line}");
        let key = fs::read_to_string(dir.file("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        Self { child, port, key }
    }
    fn rpc(&self, method: &str, params: &str) -> String {
        let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#);
        let mut socket = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(90)))
            .unwrap();
        write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",self.port,self.key,body.len(),body).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        response.split_once("\r\n\r\n").unwrap().1.to_owned()
    }
    fn call(&self, tool: &str, params: &str, ok: bool) -> String {
        let result = self.rpc(
            "tools/call",
            &format!(r#"{{"name":"{tool}","arguments":{params}}}"#),
        );
        assert_eq!(result.contains(r#""isError":true"#), !ok, "{tool} {result}");
        if ok {
            assert!(result.contains("\"structuredContent\""), "{tool} {result}");
        }
        result
    }
    fn highlights(&self, params: &str) -> String {
        self.call("live_highlight_clips", params, true)
    }
    fn wait(&self, condition: impl Fn(&str) -> bool) -> String {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let state = self.highlights(r#"{"action":"status"}"#);
            if condition(&state) {
                return state;
            }
            assert!(
                !state.contains(r#""state":"failed""#) && Instant::now() < deadline,
                "{state}"
            );
            std::thread::sleep(Duration::from_millis(35));
        }
    }
}

#[test]
fn live_highlight_clips_served_file_error_is_local_then_processes_both_rpc_shapes() {
    let dir = Scratch::new("rpc");
    dir.movie();
    let server = Server::start(&dir);
    let catalog = server.rpc("tools/list", "{}");
    assert!(catalog.contains(r#""name":"live_highlight_clips""#));
    let error = server.call(
        "live_highlight_clips",
        r#"{"source":"absent.mov","output":"clips"}"#,
        false,
    );
    assert!(error.contains("absent.mov"), "{error}");
    server.call("studio_status", "{}", true);
    for args in [
        r#"{"action":"process","source":"input.mov","output":"clips","workers":2,"pre_roll_ms":0,"post_roll_ms":0,"merge_gap_ms":0,"audio_weight":0}"#,
        r#"{"input":{"source":"input.mov","output":"clips","sensitivity":0,"workers":1}}"#,
    ] {
        let result = server.highlights(args);
        assert!(result.contains(r#""state":"complete""#), "{result}");
    }
    assert_eq!(decode(&dir.file("clips/Highlight-1800.mov")), [200]);
    assert_eq!(fs::read_dir(dir.file("clips")).unwrap().count(), 1);
    server.call(
        "live_highlight_clips",
        r#"{"action":"process","source":"input.mov","output":"clips","unknown":true}"#,
        false,
    );
    server.highlights(r#"{"action":"status"}"#);
}

fn live_scene(dir: &Scratch) -> Server {
    let server = Server::start(dir);
    for pair in [
        r#"{"key":"capture.mode","value":"professional"}"#,
        r#"{"key":"cap.pro.fps","value":10}"#,
        r#"{"key":"enc.force_software","value":true}"#,
        r#"{"key":"output.replay_buffer_enabled","value":false}"#,
    ] {
        server.call("settings.set", pair, true);
    }
    server.call(
        "scene_new",
        r#"{"name":"Clips","width":96,"height":64}"#,
        true,
    );
    server.call("source_switch", r#"{"kind":"color","id":"black"}"#, true);
    server
}

#[test]
fn live_highlight_clips_served_capture_movie_plays_before_capture_stops() {
    let dir = Scratch::new("capture");
    let server = live_scene(&dir);
    server.call("capture_start", r#"{"name":"program"}"#, true);
    fs::write(
        dir.file("studio.peer"),
        format!("127.0.0.1:{}\n{}\n", server.port, server.key),
    )
    .unwrap();
    let started = dir.cli(&[
        "--studio", "studio.peer", "live_highlight_clips",
        r#"{"action":"start","feed":"capture","output":"clips","workers":2,"pre_roll_ms":250,"post_roll_ms":200,"merge_gap_ms":100,"audio_weight":0}"#,
    ], true);
    assert!(started.contains(r#""state":"running""#), "{started}");
    server.call(
        "live_highlight_clips",
        r#"{"action":"start","output":"clips"}"#,
        false,
    );
    server.wait(|s| s.contains(r#""workers_used":2"#));
    server.call("source_switch", r#"{"kind":"color","id":"white"}"#, true);
    let status = server.wait(|s| s.contains(r#""clip_count":1"#));
    assert!(status.contains(r#""state":"running""#), "{status}");
    let path = fs::read_dir(dir.file("clips"))
        .unwrap()
        .filter_map(Result::ok)
        .find(|e| e.file_name().to_string_lossy().starts_with("Highlight-"))
        .unwrap()
        .path();
    let y = decode(&path);
    assert!(y[0] < 60 && y.last().unwrap() > &190, "{y:?}");
    let tracks = mp4::read_tracks(&path).unwrap();
    assert_eq!(tracks.len(), 2);
    assert!(tracks[1].duration_ticks > 0);
    let before = fs::read(&path).unwrap();
    let state = server.highlights(r#"{"action":"stop"}"#);
    assert!(state.contains(r#""state":"stopped""#), "{state}");
    server.highlights(r#"{"action":"start","output":"clips","prefix":"Cancelled","post_roll_ms":60000,"workers":1,"audio_weight":0}"#);
    server.wait(|s| s.contains(r#""workers_used":1"#));
    server.call("source_switch", r#"{"kind":"color","id":"000000"}"#, true);
    server.wait(|s| s.contains(r#""pending":true"#));
    let state = server.highlights(r#"{"action":"cancel"}"#);
    assert!(state.contains(r#""state":"cancelled""#), "{state}");
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(fs::read_dir(dir.file("clips")).unwrap().count(), 1);
    server.call("capture_stop", "{}", true);
}

#[test]
fn live_highlight_clips_served_stream_delivers_while_on_air_and_drains_at_stop() {
    use disc_library::transport_rist::{RistConfig, RistLivePacket, RistReceiver, RistRole};
    let dir = Scratch::new("stream");
    let server = live_scene(&dir);
    let mut receiver = RistReceiver::open(
        RistRole::Listener,
        "127.0.0.1:0".parse().unwrap(),
        None,
        RistConfig {
            buffer_ms: 30,
            ..RistConfig::default()
        },
    )
    .unwrap();
    let address = receiver.local_addr().unwrap();
    let listener = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(60);
        while Instant::now() < deadline && !receiver.peer_sent_bye() {
            for (_, _, message) in receiver
                .receive_messages(Duration::from_millis(20))
                .unwrap()
            {
                if let Ok(packet) = RistLivePacket::decode(&message) {
                    if matches!(packet.kind, 1 | 2) && !packet.payload.is_empty() {
                        return receiver;
                    }
                }
            }
        }
        panic!("No stream picture received");
    });
    server.call(
        "stream_start",
        &format!(r#"{{"endpoint":"rist://{address}?profile=main&buffer=30"}}"#),
        true,
    );
    server.highlights(r#"{"action":"start","feed":"stream","output":"clips","workers":2,"orientation":"portrait","pre_roll_ms":200,"post_roll_ms":100,"merge_gap_ms":0,"audio_weight":0}"#);
    server.wait(|s| s.contains(r#""workers_used":2"#));
    server.call("source_switch", r#"{"kind":"color","id":"white"}"#, true);
    let status = server.wait(|s| s.contains(r#""clip_count":1"#));
    assert!(status.contains(r#""state":"running""#), "{status}");
    let path = fs::read_dir(dir.file("clips"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let video = decode(&path);
    assert!(video[0] < 60 && video.last().unwrap() > &190, "{video:?}");
    let tracks = mp4::read_tracks(&path).unwrap();
    assert_eq!((tracks[0].width, tracks[0].height), (36, 64));
    let _listener = listener.join().unwrap();
    server.call("stream_stop", "{}", true);
    let status = server.wait(|s| s.contains(r#""state":"stopped""#));
    assert!(status.contains(r#""clip_count":1"#), "{status}");
}
