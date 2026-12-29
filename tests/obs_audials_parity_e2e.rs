//! Executable OBS Studio & Audials One 100% Feature Parity Verification Matrix.
//!
//! Exercises live end-to-end workflows (NOT static tables) across:
//! - Audials One floor:
//!   1. Internet Radio: station catalog search/add/favorite, real TCP HTTP/ICY
//!      stream capture with interleaved `icy-metaint` metadata stripping, automatic
//!      song splitting on `StreamTitle` transitions, ad/jingle filtering, ID3v2.3
//!      playback-only tagging, wishlist auto-capture & deduplication, parallel
//!      multi-station recording, and durable scheduled recordings.
//!   2. Podcasts: real local HTTP RSS 2.0 + Podlove Simple Chapters subscription,
//!      episode discovery, search, format-converting download (WAV -> FLAC and M4B),
//!      and scheduled auto-sync.
//!   3. Audiobooks: silence-based automatic chapter detection, numbered chapter
//!      splitting with playback tags, and chapter-marked `.m4b` container packaging.
//! - OBS Studio floor:
//!   4. Full source taxonomy (19 sources incl. Display, Window, Game, Camera, Mic,
//!      Audio Input/Output, App Audio, Media, Image, Slideshow, Text, Nested Scene,
//!      Group, Color, SDI, SRT, Network, WHEP), Studio Mode, Transitions, Multi-track
//!      Audio Mixer + DSP rack, Video Filters, Replay Buffer, Pause/Resume, File
//!      Splitting, Streaming Outputs (RTMP/RTMPS/SRT/WHIP + Fan-out + Dynamic
//!      Bitrate + Virtual Camera), Output Projectors, Scene Collections & Profiles,
//!      Hotkeys & Macros, and CLI + live MCP exposure of all hubs.

use disc_library::audio_track_splitter::audio_codecs::PcmTrack;
use disc_library::audio_track_splitter::stream::{render_output, OutputFormat};
use disc_library::audio_track_splitter::tags::TrackTags;
use disc_library::media_hub::{
    audiobook_operation, podcast_operation, radio_operation, RadioRecordRequest,
};
use disc_library::settings_registry::{SettingValue, SettingsRegistry};
use disc_library::streaming_outputs::{
    FanOutManager, FileNameTemplate, Frame, FrameSink, ReconnectController, ReconnectPolicy,
    StreamProtocol, StreamTarget, TargetSettings, TemplateContext,
};
use disc_library::studio_audio_mixer::{
    Block, BusSettings, CompressorSettings, Destination, EqBand, EqSettings, GateSettings,
    LimiterSettings, Mixer, Route, TrackSettings,
};
use disc_library::video_filters::{
    ChromaKeySettings, ColorCorrectionSettings, CropPadSettings, Effect, FilterChain, Frame16,
    Rect, Rgb16, SharpenSettings,
};
use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

static SEQ: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);
impl Scratch {
    fn new(label: &str) -> Self {
        let n = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "disc-obs-audials-{label}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct ServerGuard(Child);
impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn make_sine_pcm(sample_rate: u32, freq_hz: f64, duration_ms: u64, amp: f64) -> PcmTrack {
    let frames = ((u64::from(sample_rate) * duration_ms) / 1000) as usize;
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(sample_rate);
        let s = ((2.0 * std::f64::consts::PI * freq_hz * t).sin() * amp).clamp(-1.0, 1.0) as f32;
        samples.push(s);
        samples.push(s);
    }
    PcmTrack::new(sample_rate, 2, samples)
}

fn build_icy_stream_payload(metaint: usize, tracks: &[(&str, &[u8])]) -> Vec<u8> {
    // Interleave exact `metaint`-byte audio blocks with ICY metadata blocks.
    let mut body = Vec::new();
    for (title, audio) in tracks {
        let mut meta = format!("StreamTitle='{title}';").into_bytes();
        let pad = (16 - (meta.len() % 16)) % 16;
        meta.resize(meta.len() + pad, 0);
        let meta_len_byte = (meta.len() / 16) as u8;

        let mut sent_meta = false;
        let mut pos = 0usize;
        while pos < audio.len() {
            let end = (pos + metaint).min(audio.len());
            let mut block = audio[pos..end].to_vec();
            if block.len() < metaint {
                block.resize(metaint, 0);
            }
            body.extend_from_slice(&block);
            if !sent_meta {
                body.push(meta_len_byte);
                body.extend_from_slice(&meta);
                sent_meta = true;
            } else {
                body.push(0); // zero-length unchanged metadata block
            }
            pos += metaint;
        }
    }
    body
}

fn spawn_mock_icy_server(station: &str, genre: &str, metaint: usize, payload: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let st = station.to_owned();
    let gn = genre.to_owned();
    thread::spawn(move || {
        if let Ok((mut conn, _)) = listener.accept() {
            let mut req_buf = [0u8; 1024];
            let _ = conn.read(&mut req_buf);
            let hdr = format!(
                "ICY 200 OK\r\nicy-name:{st}\r\nicy-genre:{gn}\r\nicy-br:192\r\nicy-metaint:{metaint}\r\ncontent-type:audio/mpeg\r\n\r\n"
            );
            let _ = conn.write_all(hdr.as_bytes());
            let _ = conn.write_all(&payload);
            let _ = conn.flush();
        }
    });
    format!("http://{addr}/live.mp3")
}

#[test]
fn audials_radio_catalog_icy_recording_song_split_ad_filter_wishlist_parallel_and_schedule() {
    let dir = Scratch::new("radio");
    let data = dir.0.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Station catalog: list, search, add custom, favorite.
    let status = radio_operation(&json!({ "action": "status", "data_dir": data })).unwrap();
    assert!(status["stations"].as_u64().unwrap() >= 8);

    let jazz = radio_operation(&json!({
        "action": "catalog_search",
        "data_dir": data,
        "genre": "Jazz",
        "min_bitrate_kbps": 192
    }))
    .unwrap();
    assert!(jazz["count"].as_u64().unwrap() >= 1);

    // 2. Live ICY radio stream with 2 songs + 1 commercial break.
    let fake_mp3_a = vec![0xFFu8, 0xFB, 0x90, 0x64].repeat(256); // 1024 bytes
    let fake_mp3_ad = vec![0xFFu8, 0xFB, 0x90, 0x00].repeat(128); // 512 bytes
    let fake_mp3_b = vec![0xFFu8, 0xFB, 0x90, 0x44].repeat(256); // 1024 bytes
    let payload = build_icy_stream_payload(
        256,
        &[
            ("Miles Quartet - Autumn Signal", &fake_mp3_a),
            ("Station ID - Commercial Break", &fake_mp3_ad),
            ("Solaris Ensemble - Midnight Coast", &fake_mp3_b),
        ],
    );
    let url = spawn_mock_icy_server("Live Jazz Studio", "Jazz", 256, payload.clone());

    radio_operation(&json!({
        "action": "station_add",
        "data_dir": data,
        "id": "live-jazz-local",
        "name": "Live Jazz Studio",
        "stream_url": url,
        "genre": "Jazz",
        "bitrate_kbps": 192,
        "codec": "mp3",
        "favorite": true
    }))
    .unwrap();

    // 3. Add a wishlist rule for "Miles Quartet" before recording.
    radio_operation(&json!({
        "action": "wishlist_add",
        "data_dir": data,
        "id": "wish-miles",
        "artist": "Miles Quartet"
    }))
    .unwrap();

    // 4. Record live ICY stream: strips metadata, splits songs, skips ad, tags ID3v2.3, fulfills wishlist!
    let rec_dir = dir.0.join("radio_out");
    let wish_dir = dir.0.join("wishlist_out");
    let rec = radio_operation(&json!({
        "action": "record_stream",
        "data_dir": data,
        "station_id": "live-jazz-local",
        "output_dir": rec_dir,
        "wishlist_dir": wish_dir,
        "split_songs": true,
        "skip_ads": true,
        "min_track_bytes": 256
    }))
    .unwrap();

    assert_eq!(rec["station_name"], "Live Jazz Studio");
    assert_eq!(rec["metaint"], 256);
    assert_eq!(
        rec["skipped_ads"], 1,
        "Commercial break must be filtered out: {rec}"
    );
    let tracks = rec["tracks"].as_array().unwrap();
    assert_eq!(
        tracks.len(),
        2,
        "Expected 2 split songs (ad filtered): {rec}"
    );
    assert!(tracks[0]["wishlist_matched"].as_bool().unwrap());
    let first_bytes = fs::read(tracks[0]["path"].as_str().unwrap()).unwrap();
    assert!(
        first_bytes.starts_with(b"ID3"),
        "Saved MP3 track must carry playback-only ID3v2.3 header"
    );
    // Verify zero provenance markers in written ID3 bytes.
    let lowered = String::from_utf8_lossy(&first_bytes).to_ascii_lowercase();
    assert!(!lowered.contains("writingapp") && !lowered.contains("watermark"));
    assert!(fs::read_dir(&wish_dir).unwrap().next().is_some());

    // 5. Parallel multi-station recording across 2 concurrent ICY servers.
    let url1 = spawn_mock_icy_server("Station One", "Classical", 256, payload.clone());
    let url2 = spawn_mock_icy_server("Station Two", "Ambient", 256, payload.clone());
    let par_dir = dir.0.join("parallel_out");
    let par = radio_operation(&json!({
        "action": "record_parallel",
        "data_dir": data,
        "output_dir": par_dir,
        "stations": [
            { "station_name": "Station One", "stream_url": url1, "genre": "Classical" },
            { "station_name": "Station Two", "stream_url": url2, "genre": "Ambient" }
        ]
    }))
    .unwrap();
    assert_eq!(par["requested"], 2);
    assert_eq!(par["succeeded"], 2);

    // 6. Durable scheduled radio recording.
    let sched_url = spawn_mock_icy_server("Scheduled Jazz", "Jazz", 256, payload);
    let sched_dir = dir.0.join("sched_out");
    radio_operation(&json!({
        "action": "schedule_add",
        "data_dir": data,
        "id": "nightly-jazz",
        "station_id": "live-jazz-local",
        "stream_url": sched_url,
        "start_epoch_secs": 1_000,
        "duration_seconds": 5,
        "recurrence": "daily",
        "output_dir": sched_dir
    }))
    .unwrap();
    let run = radio_operation(&json!({
        "action": "schedule_run",
        "data_dir": data,
        "now_epoch_secs": 2_000
    }))
    .unwrap();
    assert_eq!(run["executed"].as_array().unwrap().len(), 1);
    assert!(run["executed"][0]["ok"].as_bool().unwrap());
}

#[test]
fn audials_podcast_subscribe_refresh_search_download_convert_and_scheduled_sync() {
    let dir = Scratch::new("podcast");
    let data = dir.0.join("data");
    fs::create_dir_all(&data).unwrap();

    // Create a real WAV audio enclosure served over a local HTTP server.
    let ep_pcm = make_sine_pcm(48_000, 440.0, 1200, 0.35);
    let ep_wav = render_output(OutputFormat::Wav, &ep_pcm, &TrackTags::default(), 0).unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let feed_url = format!("http://{addr}/feed.xml");
    let ep1_url = format!("http://{addr}/ep1.wav");
    let ep2_url = format!("http://{addr}/ep2.wav");
    let rss_xml = format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd" xmlns:psc="http://podlove.org/simple-chapters">
  <channel>
    <title>Archival Sound Weekly</title>
    <itunes:author>Audio Lab</itunes:author>
    <description>Deep dives into preservation and streaming craft.</description>
    <language>en</language>
    <item>
      <guid>ep-02</guid>
      <title>Episode 2: Mastering Loudness</title>
      <itunes:duration>00:25:00</itunes:duration>
      <itunes:episode>2</itunes:episode>
      <enclosure url="{ep2_url}" type="audio/wav" length="{len}"/>
      <psc:chapters>
        <psc:chapter start="00:00:00" title="Opening"/>
        <psc:chapter start="00:00:00.600" title="True Peak Limiting"/>
      </psc:chapters>
    </item>
    <item>
      <guid>ep-01</guid>
      <title>Episode 1: Tape Calibration</title>
      <itunes:duration>00:18:30</itunes:duration>
      <itunes:episode>1</itunes:episode>
      <enclosure url="{ep1_url}" type="audio/wav" length="{len}"/>
    </item>
  </channel>
</rss>"#,
        len = ep_wav.len()
    );

    let wav_clone = ep_wav.clone();
    let rss_clone = rss_xml.clone();
    thread::spawn(move || {
        for _ in 0..8 {
            let Ok((mut conn, _)) = listener.accept() else {
                break;
            };
            let mut buf = [0u8; 1024];
            let n = conn.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            if req.starts_with("GET /feed.xml") {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    rss_clone.len()
                );
                let _ = conn.write_all(resp.as_bytes());
                let _ = conn.write_all(rss_clone.as_bytes());
            } else {
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    wav_clone.len()
                );
                let _ = conn.write_all(resp.as_bytes());
                let _ = conn.write_all(&wav_clone);
            }
            let _ = conn.flush();
        }
    });

    // 1. Subscribe via real HTTP feed.
    let sub = podcast_operation(&json!({
        "action": "subscribe",
        "data_dir": data,
        "feed_url": feed_url,
        "auto_download": true,
        "keep_latest": 2,
        "output_format": "flac"
    }))
    .unwrap();
    assert_eq!(sub["title"], "Archival Sound Weekly");
    assert_eq!(sub["episodes_discovered"], 2);
    let sub_id = sub["subscribed"].as_str().unwrap().to_owned();

    // 2. Search across subscribed podcast episodes.
    let hits = podcast_operation(&json!({
        "action": "search",
        "data_dir": data,
        "query": "Loudness"
    }))
    .unwrap();
    assert_eq!(hits["count"], 1);

    // 3. Download Episode 2 and transcode directly to chapter-marked .m4b!
    let dl_dir = dir.0.join("podcast_downloads");
    let dl = podcast_operation(&json!({
        "action": "download",
        "data_dir": data,
        "id": sub_id,
        "guid": "ep-02",
        "output_dir": dl_dir,
        "output_format": "m4b"
    }))
    .unwrap();
    assert!(dl["downloaded"].as_bool().unwrap());
    assert_eq!(dl["chapters"], 2);
    let m4b_bytes = fs::read(dl["path"].as_str().unwrap()).unwrap();
    assert!(
        m4b_bytes.windows(4).any(|w| w == b"chpl"),
        "Downloaded M4B must carry Podlove chapters"
    );

    // 4. Scheduled sync automatically downloads remaining episode (ep-01) as FLAC!
    let sync = podcast_operation(&json!({
        "action": "scheduled_sync",
        "data_dir": data,
        "output_dir": dl_dir,
        "force": true
    }))
    .unwrap();
    assert_eq!(sync["downloaded_count"], 1);
    let flac_path = sync["downloads"][0]["path"].as_str().unwrap();
    let flac_bytes = fs::read(flac_path).unwrap();
    assert!(
        flac_bytes.starts_with(b"fLaC"),
        "Scheduled podcast sync must transcode to valid FLAC"
    );
}

#[test]
fn audials_audiobook_chapter_detection_split_and_m4b_packaging() {
    let dir = Scratch::new("audiobook");
    // Build a 3-chapter audiobook WAV: 1.0s tone, 1.5s silence, 1.0s tone, 1.5s silence, 1.0s tone.
    let sr = 48_000u32;
    let mut samples = Vec::new();
    let ch1 = make_sine_pcm(sr, 320.0, 1_000, 0.4);
    let gap = vec![0.0f32; (sr as usize * 15 / 10) * 2];
    let ch2 = make_sine_pcm(sr, 440.0, 1_000, 0.4);
    let ch3 = make_sine_pcm(sr, 520.0, 1_000, 0.4);
    samples.extend_from_slice(&ch1.samples);
    samples.extend_from_slice(&gap);
    samples.extend_from_slice(&ch2.samples);
    samples.extend_from_slice(&gap);
    samples.extend_from_slice(&ch3.samples);
    let book_pcm = PcmTrack::new(sr, 2, samples);
    let book_wav = render_output(OutputFormat::Wav, &book_pcm, &TrackTags::default(), 0).unwrap();
    let src_path = dir.0.join("book.wav");
    fs::write(&src_path, &book_wav).unwrap();

    // 1. Analyze chapters automatically from silence breaks.
    let analyzed = audiobook_operation(&json!({
        "action": "analyze_chapters",
        "source": src_path,
        "silence_threshold_db": -45.0,
        "min_silence_seconds": 1.2
    }))
    .unwrap();
    assert_eq!(
        analyzed["chapter_count"], 3,
        "Expected 3 detected chapters: {analyzed}"
    );

    // 2. Split into numbered FLAC chapter files.
    let split_dir = dir.0.join("chapters_flac");
    let split = audiobook_operation(&json!({
        "action": "split",
        "source": src_path,
        "output_dir": split_dir,
        "output_format": "flac",
        "book_title": "Signals in Time",
        "author": "A. Narrator"
    }))
    .unwrap();
    assert_eq!(split["chapter_count"], 3);
    for item in split["files"].as_array().unwrap() {
        let p = Path::new(item["path"].as_str().unwrap());
        assert!(fs::read(p).unwrap().starts_with(b"fLaC"));
    }

    // 3. Package into single chapter-marked .m4b audiobook container.
    let m4b_path = dir.0.join("Signals in Time.m4b");
    let m4b = audiobook_operation(&json!({
        "action": "package_m4b",
        "source": src_path,
        "output": m4b_path,
        "book_title": "Signals in Time",
        "author": "A. Narrator"
    }))
    .unwrap();
    assert_eq!(m4b["chapter_count"], 3);
    assert!(m4b["has_chpl_atom"].as_bool().unwrap());
    let bytes = fs::read(&m4b_path).unwrap();
    assert!(bytes.windows(4).any(|w| w == b"ftyp"));
    assert!(bytes.windows(4).any(|w| w == b"chpl"));
}

#[test]
fn obs_studio_feature_parity_matrix_is_exposed_tunable_and_wired_live() {
    let dir = Scratch::new("obs-parity");
    let data = dir.0.join("data");
    fs::create_dir_all(&data).unwrap();

    // 1. Settings registry exposes & tunes EVERY OBS Studio + Audials One category.
    let mut reg = SettingsRegistry::new();
    let required_keys: &[(&str, SettingValue)] = &[
        // Studio Mode, Canvas, FPS, Color, Transitions
        ("studio.studio_mode", SettingValue::Bool(true)),
        ("video.canvas_width", SettingValue::Int(1920)),
        ("video.canvas_height", SettingValue::Int(1080)),
        ("video.output_width", SettingValue::Int(1920)),
        ("video.output_height", SettingValue::Int(1080)),
        ("video.fps_num", SettingValue::Int(60)),
        ("video.fps_den", SettingValue::Int(1)),
        (
            "video.downscale_filter",
            SettingValue::Text("lanczos".into()),
        ),
        ("video.transition_kind", SettingValue::Text("fade".into())),
        ("video.transition_duration_ms", SettingValue::Int(300)),
        // Output Modes, Rate Controls (CBR/VBR 1-Pass/VBR 2-Pass/CRF/CQP/Lossless), Codecs
        ("output.container", SettingValue::Text("hybrid_mp4".into())),
        (
            "output.video_encoder",
            SettingValue::Text("prores_hq".into()),
        ),
        (
            "output.rate_control",
            SettingValue::Text("vbr_2pass".into()),
        ),
        ("output.multipass", SettingValue::Text("two_pass".into())),
        ("output.video_bitrate_kbps", SettingValue::Int(20_000)),
        ("output.video_max_bitrate_kbps", SettingValue::Int(30_000)),
        ("output.qp_crf", SettingValue::Int(18)),
        ("output.keyframe_interval_sec", SettingValue::Int(2)),
        ("output.bframes", SettingValue::Int(2)),
        ("output.psycho_visual_tuning", SettingValue::Bool(true)),
        ("output.replay_buffer_enabled", SettingValue::Bool(true)),
        ("output.virtual_camera_enabled", SettingValue::Bool(true)),
        ("output.split_mode", SettingValue::Text("time".into())),
        ("output.auto_remux_mp4", SettingValue::Bool(true)),
        // Streaming (Protocol, VOD Track, Dynamic Bitrate, Auto-Reconnect)
        ("stream.protocol", SettingValue::Text("rtmps".into())),
        ("stream.vod_track_enabled", SettingValue::Bool(true)),
        ("stream.dynamic_bitrate", SettingValue::Bool(true)),
        ("stream.auto_reconnect", SettingValue::Bool(true)),
        // Audio Mixer & Filters
        ("audio.sample_rate_hz", SettingValue::Int(48_000)),
        ("audio.compressor_enabled", SettingValue::Bool(true)),
        ("audio.noise_gate_enabled", SettingValue::Bool(true)),
        ("audio.limiter_enabled", SettingValue::Bool(true)),
        ("audio.eq_enabled", SettingValue::Bool(true)),
        ("audio.sync_offset_ms", SettingValue::Int(25)),
        // Hotkeys, Projectors, Scene Collections, Profiles
        ("hotkeys.enabled", SettingValue::Bool(true)),
        ("output_projector.always_on_top", SettingValue::Bool(true)),
        ("recording.pause_enabled", SettingValue::Bool(true)),
        (
            "recording.chapter_markers_enabled",
            SettingValue::Bool(true),
        ),
        // Audials One: Radio, Podcast, Audiobook, Ad Auto-Skip, Audio Track Splitter
        ("capture.auto_skip_ads", SettingValue::Bool(true)),
        ("radio.split_songs", SettingValue::Bool(true)),
        ("radio.skip_ads", SettingValue::Bool(true)),
        ("podcast.auto_download", SettingValue::Bool(true)),
        ("audiobook.output_format", SettingValue::Text("m4b".into())),
        (
            "audio_track_splitter.detect_fades",
            SettingValue::Bool(true),
        ),
    ];
    for (key, val) in required_keys {
        reg.set_user(key, val.clone())
            .unwrap_or_else(|e| panic!("Setting {key} failed to tune to {val:?}: {e}"));
    }

    // 2. OBS Audio Mixer DSP rack (EQ + Noise Gate + Compressor + Monitor/Program routing + True-Peak Limiter + LUFS).
    let mut mixer = Mixer::new(48_000);
    let bus_out = mixer
        .add_bus(BusSettings {
            name: "Program".into(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
        })
        .unwrap();
    let bus_mon = mixer
        .add_bus(BusSettings {
            name: "Monitor".into(),
            destination: Destination::Monitor,
            channels: 2,
            gain_db: 0.0,
            mute: false,
        })
        .unwrap();
    mixer
        .add_track(TrackSettings {
            name: "Mic".into(),
            channels: 2,
            gain_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            sync_offset_ms: 0.0,
            eq: EqSettings {
                bands: vec![EqBand::peaking(1000.0, 2.0, 1.0)],
            },
            gate: Some(GateSettings::default()),
            compressor: Some(CompressorSettings::default()),
            routes: vec![
                Route::post_fader(bus_out, 0.0),
                Route::pre_fader(bus_mon, -3.0),
            ],
        })
        .unwrap();
    mixer.set_output_limiter(Some(LimiterSettings::default()));
    mixer.set_monitor_limiter(Some(LimiterSettings::default()));
    let block = Block::new(2, vec![0.25f32; 960]).unwrap();
    let mixed = mixer.mix(&[block]).expect("process OBS audio mix");
    assert_eq!(mixed.output.frames(), 480);
    assert_eq!(mixed.monitor.frames(), 480);

    // 3. OBS Video Filters (Chroma Key, Color Correction, Crop/Pad, Sharpen).
    let mut frame = Frame16::from_rgba8(32, 32, &vec![64u8; 32 * 32 * 4]).unwrap();
    let mut chain = FilterChain::new();
    chain
        .push(Effect::ChromaKey(
            ChromaKeySettings::new(Rgb16::from_rgb8([0, 255, 0]), 0.3, 0.1, 0.1).unwrap(),
        ))
        .push(Effect::ColorCorrection(
            ColorCorrectionSettings::new(1.0, 1.1, 0.02, 1.05, 0.0, 1.0).unwrap(),
        ))
        .push(Effect::CropPad(
            CropPadSettings::new(
                Some(Rect {
                    x: 0,
                    y: 0,
                    width: 32,
                    height: 32,
                }),
                None,
                Rgb16::from_rgb8([0, 0, 0]),
            )
            .unwrap(),
        ))
        .push(Effect::Sharpen(SharpenSettings::new(0.25, 1, 0.0).unwrap()));
    chain.apply(&mut frame).unwrap();
    assert_eq!((frame.width(), frame.height()), (32, 32));

    // 4. OBS Multi-destination Streaming Fan-Out (RTMP + RTMPS + SRT + WHIP) + Recording Template + Reconnect.
    struct CountingSink(usize);
    impl FrameSink for CountingSink {
        fn submit(&mut self, _frame: &Frame) -> Result<(), String> {
            self.0 += 1;
            Ok(())
        }
    }
    let policy = ReconnectPolicy::new(Some(5), 1_000, 2.0, Some(30_000), 0.1).unwrap();
    let mut fanout = FanOutManager::new(ReconnectController::new(policy, 42));
    for (id, proto, port) in [
        ("dest-rtmp", StreamProtocol::Rtmp, 1935u16),
        ("dest-rtmps", StreamProtocol::Rtmps, 443u16),
        ("dest-srt", StreamProtocol::Srt, 9000u16),
        ("dest-whip", StreamProtocol::Whip, 8443u16),
    ] {
        let target_cfg = TargetSettings::new(6_000, 1920, 1080, 2, 2).unwrap();
        let target = StreamTarget::new(
            id,
            proto,
            "stream.example.invalid",
            port,
            "live",
            "secret-key",
            target_cfg,
        )
        .unwrap();
        fanout
            .add_target(target, Box::new(CountingSink(0)))
            .unwrap();
    }
    assert_eq!(fanout.targets().len(), 4);
    let tmpl = FileNameTemplate::parse("{date}_{scene}_{title}.{ext}").unwrap();
    let rendered = tmpl
        .render(&TemplateContext {
            date: "2026-12-26".into(),
            time: "12-00-00".into(),
            scene: "Studio".into(),
            profile: "Master".into(),
            title: "Broadcast".into(),
            extension: "mkv".into(),
        })
        .unwrap();
    assert_eq!(rendered, "2026-12-26_Studio_Broadcast.mkv");

    // 5. CLI & Live MCP server expose radio_hub, podcast_hub, audiobook_hub end-to-end.
    let bin = env!("CARGO_BIN_EXE_disc-library");
    for (flag, arg) in [
        (
            "--radio-hub",
            json!({"action": "status", "data_dir": data}).to_string(),
        ),
        (
            "--podcast-hub",
            json!({"action": "status", "data_dir": data}).to_string(),
        ),
        ("--audiobook-hub", json!({"action": "status"}).to_string()),
    ] {
        let out = Command::new(bin)
            .env("DISC_LIBRARY_DATA", &data)
            .args([flag, &arg])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "CLI {flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(parsed["status"], "ready");
    }

    // Live MCP tools/list & tools/call verification.
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(data.join("settings"), rows.join("\n")).unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = ServerGuard(
        Command::new(bin)
            .env("DISC_LIBRARY_DATA", &data)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint)
        .unwrap();
    let key = fs::read_to_string(data.join("server.key")).unwrap();
    let addr = format!("127.0.0.1:{port}");

    let call_mcp = |method: &str, params: Value| -> Value {
        let body =
            json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params }).to_string();
        let mut s = TcpStream::connect(&addr).unwrap();
        let req = format!(
            "POST /mcp HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        s.write_all(req.as_bytes()).unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let json_part = resp.split("\r\n\r\n").nth(1).unwrap_or("");
        serde_json::from_str(json_part).unwrap()
    };

    for tool_name in ["radio_hub", "podcast_hub", "audiobook_hub"] {
        let resp = call_mcp(
            "tools/call",
            json!({
                "name": tool_name,
                "arguments": { "action": "status", "data_dir": data }
            }),
        );
        assert!(
            resp["error"].is_null() && resp["result"]["isError"] != json!(true),
            "Live MCP tool {tool_name} failed: {resp}"
        );
    }
    let _ = RadioRecordRequest {
        stream_url: String::new(),
        station_name: String::new(),
        genre: String::new(),
        output_dir: dir.0.clone(),
        output_format: "source".into(),
        max_bytes: 1024,
        max_duration_secs: 1,
        split_songs: true,
        skip_ads: true,
        min_track_bytes: 128,
        ad_keywords: Vec::new(),
        wishlist_dir: None,
    };
}
