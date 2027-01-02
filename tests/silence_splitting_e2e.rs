//! Exercise the shipped CLI and a paired loopback server, then reopen media
//! through the product readers and decode its actual audio and pictures.
#[path = "support/recorded_break.rs"]
mod fixture;
#[path = "support/movie_rpc.rs"]
mod rpc;

use disc_library::audio_track_splitter::stream;
use disc_library::media_pipeline::{
    aac::AacEncoder,
    aac_lc::AacLcStreamDecoder,
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    process::{Command, Output},
    sync::atomic::{AtomicUsize, Ordering},
};

struct Job(PathBuf);
impl Job {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "silence-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(dir.parent().unwrap()).unwrap();
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("XDG_DATA_HOME", &self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, action: &str, fields: Value) -> Value {
        let out = self.run(&["--silence-splitting", action, &fields.to_string()]);
        assert!(
            out.status.success(),
            "{} {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn bad(&self, action: &str, fields: Value) {
        let out = self.run(&["--silence-splitting", action, &fields.to_string()]);
        assert!(!out.status.success(), "unexpected success {fields}");
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn stereo_tracks_exact_samples_padding_and_worker_counts() {
    let job = Job::new();
    let source = job.0.join("concert.wav");
    let original = fixture::recording(&source, true);
    let output = job.0.join("tracks");
    let result = job.ok(
        "split",
        json!({"source":source,"output":output,"threshold_db":-50.25,
        "min_silence_ms":1000,"min_segment_ms":2000,"keep_silence_ms":125}),
    );
    assert_eq!(
        result["workers"],
        std::thread::available_parallelism().unwrap().get()
    );
    assert_eq!(result["segment_count"], 3);
    for (i, (start, end)) in [(0, 41000), (47000, 129000), (135000, 176000)]
        .into_iter()
        .enumerate()
    {
        let row = &result["segments"][i];
        assert_eq!(row["start_frame"], start);
        assert_eq!(row["end_frame"], end);
        let bytes = fs::read(row["path"].as_str().unwrap()).unwrap();
        assert_eq!(bytes[44..], original[44 + 4 * start..44 + 4 * end]);
        let track = stream::read_wav(&bytes).unwrap();
        assert_eq!(
            (track.frames(), track.channels, track.sample_rate),
            (end - start, 2, 8000)
        );
    }
    assert_eq!(fs::read(&source).unwrap(), original);
    let explicit = std::thread::available_parallelism().unwrap().get() + 1;
    let single = job.ok("analyze", json!({"source":source,"workers":1}));
    let multi = job.ok("analyze", json!({"source":source,"workers":explicit}));
    assert_eq!(multi["workers"], explicit);
    assert_eq!(multi["segments"], single["segments"]);
    assert_eq!(multi["silences"], single["silences"]);
    let long = job.ok("analyze", json!({"source":source,"min_silence_ms":1001}));
    assert_eq!(long["segment_count"], 1);
    let merged = job.ok("analyze", json!({"source":source,"min_segment_ms":6000}));
    assert_eq!(merged["segment_count"], 1);
    assert_eq!(merged["segments"][0]["frames"], 176000);
    assert!(job
        .run(&["--settings-set", "memory_budget.mode=yolo"])
        .status
        .success());
    let auto = job.ok("analyze", json!({"source":source}));
    assert_eq!(auto["workers"], result["workers"]);
    assert_eq!(auto["silences"], single["silences"]);
    let specified = job.ok("analyze", json!({"source":source,"workers":explicit}));
    assert_eq!(specified["workers"], explicit);
    assert_eq!(specified["segments"], single["segments"]);
}

#[test]
fn real_speech_decodes_and_exports_without_a_second_lossy_encode() {
    let job = Job::new();
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    let bytes = fs::read(&source).unwrap();
    let reference = stream::decode_input(stream::InputFormat::Mp3, &bytes, &source).unwrap();
    assert!(reference.frames() > reference.sample_rate as usize);
    let file = job.0.join("speech.wav");
    let result = job.ok(
        "trim",
        json!({"source":source,"output":file,"min_silence_ms":250,"keep_silence_ms":50}),
    );
    let audio = stream::read_wav(&fs::read(&file).unwrap()).unwrap();
    let segment = &result["segments"][0];
    let a = segment["start_frame"].as_u64().unwrap() as usize * reference.channels;
    let b = segment["end_frame"].as_u64().unwrap() as usize * reference.channels;
    assert_eq!(audio.channels, reference.channels);
    assert_eq!(audio.sample_rate, reference.sample_rate);
    assert_eq!(audio.samples.len(), b - a);
    assert!(audio
        .samples
        .iter()
        .zip(&reference.samples[a..b])
        .all(|(x, y)| x == y));
    assert!(audio.samples.iter().any(|s| s.abs() > 0.05));
}

#[test]
fn failures_preserve_preexisting_files_and_retry_is_scoped() {
    let job = Job::new();
    let source = job.0.join("input.wav");
    let original = fixture::recording(&source, true);
    let output = job.0.join("tracks");
    fs::create_dir(&output).unwrap();
    let saved = output.join("track-002.wav");
    fs::write(&saved, b"prior recording").unwrap();
    job.bad("split", json!({"source":source,"output":output}));
    assert!(!output.join("track-001.wav").exists());
    job.bad(
        "trim",
        json!({"source":source,"output":source,"overwrite":true}),
    );
    assert_eq!(fs::read(&source).unwrap(), original);
    for invalid in [
        json!({"min_silence_ms":0}),
        json!({"threshold_db":0.2}),
        json!({"workers":-1}),
        json!({"keep_silence_ms":-1}),
        json!({"min_segment_ms":1.1}),
        json!({"audio_track":2}),
        json!({"min_segment_ms":30000}),
        json!({"silnce":true}),
    ] {
        let mut request = json!({"source":source,"output":saved,"overwrite":true});
        request
            .as_object_mut()
            .unwrap()
            .extend(invalid.as_object().unwrap().clone());
        job.bad("trim", request);
    }
    fs::write(&source, &original[..original.len() - 1]).unwrap();
    job.bad(
        "trim",
        json!({"source":source,"output":saved,"overwrite":true}),
    );
    fs::write(&source, &original).unwrap();
    assert_eq!(fs::read(&saved).unwrap(), b"prior recording");
    assert_eq!(
        job.ok(
            "split",
            json!({"source":source,"output":output,"overwrite":true})
        )["segment_count"],
        3
    );
    assert_eq!(fs::read_dir(&output).unwrap().count(), 3);
    assert!(stream::read_wav(&fs::read(saved).unwrap()).is_ok());
}

#[test]
fn settings_and_chapters_keep_source_clock() {
    let job = Job::new();
    let source = job.0.join("side.wav");
    fixture::recording(&source, false);
    for setting in [
        r#"silence_splitting={"keep_silence_ms":40,"threshold_db":-55.25}"#,
        "silence_splitting.min_segment_ms=500",
        "silence_splitting.workers=2",
    ] {
        let out = job.run(&["--settings-set", setting]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    for setting in [
        r#"silence_splitting={"overwrite":true}"#,
        r#"silence_splitting={"min_silence_ms":0}"#,
        "silence_splitting.threshold_db=5",
    ] {
        assert!(!job.run(&["--settings-set", setting]).status.success());
    }
    let chapters = job.0.join("chapters.xml");
    let result = job.ok("chapters", json!({"source":source,"output":chapters}));
    assert_eq!(result["workers"], 2);
    assert_eq!(result["threshold_db"], -55.25);
    assert_eq!(result["min_segment_ms"], 500);
    let xml = fs::read_to_string(chapters).unwrap();
    assert!(xml.contains("<EditionFlagOrdered>1</EditionFlagOrdered>"));
    assert_eq!(xml.matches("<ChapterAtom>").count(), 3);
    assert!(xml.contains("<ChapterTimeStart>00:00:05.960000000</ChapterTimeStart>"));
    assert!(xml.contains("<ChapterTimeEnd>00:00:16.040000000</ChapterTimeEnd>"));
    let chapters = job.0.join("chapters.json");
    let result = job.ok(
        "chapters",
        json!({"source":source,"output":chapters,"workers":3,"keep_silence_ms":0}),
    );
    let doc: Value = serde_json::from_slice(&fs::read(chapters).unwrap()).unwrap();
    assert_eq!(result["workers"], 3);
    assert_eq!(doc["chapters"], result["segments"]);
    assert_eq!(doc["chapters"][1]["start_frame"], 48000);
    assert_eq!(doc["chapters"][2]["end_frame"], 176000);
}

fn movie(path: &Path, compressed: bool, delayed: bool) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 10, 500);
    let mut writer = Mp4Writer::create(path, 64, 48, 10, &MediaTags::default(), &[]).unwrap();
    writer.set_picture_rate(10, 1).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let uv = vec![128; 64 * 48 / 4];
    for i in 0..40 {
        let y: Vec<_> = (0..64 * 48)
            .map(|p| 32 + ((p % 64 + i * 3) % 192) as u8)
            .collect();
        let (packet, _) = encoder.encode_yuv420p(&topology, &y, &uv, &uv, i * 100_000, i % 20 == 0);
        writer
            .write_video_sample(&packet.avcc_sample, packet.keyframe)
            .unwrap();
    }
    let pcm = (0..192000)
        .map(|i| {
            if (19200..76800).contains(&i) || (115200..172800).contains(&i) {
                if i % 96 < 48 {
                    0.25
                } else {
                    -0.25
                }
            } else {
                0.0
            }
        })
        .collect::<Vec<f32>>();
    if compressed {
        let encoder = AacEncoder::new(48000, 1, 128);
        let id = writer.add_audio(AudioTrackSpec::aac(
            "Dialog",
            *b"eng",
            48000,
            1,
            encoder.audio_specific_config(),
        ));
        for p in encoder.encode_pcm(
            &pcm.iter().map(|x| (x * 32768.) as i16).collect::<Vec<_>>(),
            0,
        ) {
            writer
                .write_audio_sample_with_duration(id, &p.data, p.samples_per_channel)
                .unwrap();
        }
    } else {
        let alt = writer.add_audio(AudioTrackSpec::pcm("Commentary", *b"fra", 48000, 1, 16u16));
        writer.write_pcm_samples(alt, &vec![0.125; 192000]).unwrap();
        let id = writer.add_audio(AudioTrackSpec::pcm("Dialog", *b"eng", 48000, 1, 24u16));
        if delayed {
            writer.set_audio_media_start(id, 9600).unwrap();
            writer.set_audio_lead_ms(id, 125);
        }
        writer.write_pcm_samples(id, &pcm).unwrap();
        if !delayed {
            let sub = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
                name: "Captions".into(),
                language_iso639_2: *b"eng",
                width: 64,
                height: 48,
                palette_yuv: [0; 64],
                enabled: true,
            });
            writer
                .write_subtitle_sample(sub, 2200, 1800, b"\0\x06Dialog")
                .unwrap();
        }
    }
    writer.finish().unwrap();
}

fn decode_video(path: &Path, track: &mp4::Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&track.avcc_record).unwrap();
    (0..track.sizes.len())
        .map(|i| {
            let sample = mp4::read_sample(&mut file, track, i).unwrap();
            let frame = decoder.decode_avcc_sample(&sample).unwrap();
            assert_eq!((frame.width, frame.height), (64, 48));
            frame.y
        })
        .collect()
}

#[test]
fn mov_multi_track_exact_pcm_and_inter_picture_preroll() {
    let job = Job::new();
    let source = job.0.join("conversation.mov");
    movie(&source, false, false);
    let original = mp4::read_tracks(&source).unwrap();
    let pictures = decode_video(&source, &original[0]);
    let output = job.0.join("parts");
    assert_eq!(
        job.ok("analyze", json!({"source":source}))["segment_count"],
        1
    );
    let split = job.ok(
        "split",
        json!({"source":source,"output":output,"audio_track":2,
        "min_silence_ms":300,"keep_silence_ms":75,"workers":4}),
    );
    assert_eq!(split["segment_count"], 2, "{split}");
    for (i, start) in [15600usize, 111600].into_iter().enumerate() {
        let path = Path::new(split["files"][i].as_str().unwrap());
        let tracks = mp4::read_tracks(path).unwrap();
        assert_eq!(tracks.len(), 4);
        let frames = decode_video(path, &tracks[0]);
        assert_eq!(tracks[0].movie_timescale, 48000);
        let lengths =
            mp4::sample_edits::presentation_lengths(&mp4::top_level_box(path, b"moov").unwrap())
                .unwrap();
        assert_eq!(lengths, vec![Some(64800); 4]);
        let subtitle = &tracks[3];
        assert_eq!(subtitle.codec, "tx3g");
        assert_eq!(subtitle.language, *b"eng");
        assert_eq!(subtitle.sizes.len(), 1);
        let text = mp4::read_sample(&mut File::open(path).unwrap(), subtitle, 0).unwrap();
        if i == 0 {
            assert_eq!(text, b"\0\0");
            assert_eq!(subtitle.media_start, 15600);
        } else {
            assert_eq!(text, b"\0\x06Dialog");
            assert_eq!(subtitle.media_start, 6000);
        }
        let video = &tracks[0];
        assert_eq!(video.timescale, 48000);
        assert!(video.sample_durations.iter().all(|&d| d == 4800));
        assert_eq!(video.media_start % 4800, start as u64 % 4800);
        let visible = (video.media_start * 10 / u64::from(video.timescale)) as usize;
        assert_eq!(frames[visible], pictures[start / 4800]);
        assert_eq!(
            frames.last().unwrap(),
            &pictures[(start + 64800 - 1) / 4800]
        );
        for n in [1, 2] {
            let pcm = tracks[n]
                .read_pcm_samples_f64(&mut File::open(path).unwrap())
                .unwrap();
            let before = original[n]
                .read_pcm_samples_f64(&mut File::open(&source).unwrap())
                .unwrap();
            assert_eq!(tracks[n].language, original[n].language);
            assert_eq!(tracks[n].codec, original[n].codec);
            assert_eq!(tracks[n].sample_rate, 48000);
            assert_eq!(pcm.len(), 64800);
            assert!(pcm.iter().eq(&before[start..start + 64800]));
        }
    }
}

#[test]
fn delayed_dialog_and_unscored_picture_edges_stay_on_the_movie_clock() {
    let job = Job::new();
    let source = job.0.join("offset.mov");
    movie(&source, false, true);
    let split = job.ok(
        "split",
        json!({"source":source,"output":job.0.join("parts"),
        "audio_track":2, "min_segment_ms":0,"min_silence_ms":150,"keep_silence_ms":0}),
    );
    assert_eq!(split["segment_count"], 2, "{split}");
    assert_eq!(split["silences"][0]["start_frame"], 6000);
    assert_eq!(split["silences"][0]["end_frame"], 15600);
    assert_eq!(split["segments"][0]["start_frame"], 0);
    assert_eq!(split["segments"][0]["end_frame"], 73200);
    assert_eq!(split["segments"][1]["start_frame"], 111600);
    assert_eq!(split["segments"][1]["end_frame"], 192000);
    let original = mp4::read_tracks(&source).unwrap()[2]
        .read_pcm_samples_f64(&mut File::open(&source).unwrap())
        .unwrap();
    for (i, range) in [9600..76800, 115200..192000].into_iter().enumerate() {
        let path = Path::new(split["files"][i].as_str().unwrap());
        let tracks = mp4::read_tracks(path).unwrap();
        assert_eq!(tracks[2].edit_delay_ticks, if i == 0 { 6000 } else { 0 });
        let pcm = tracks[2]
            .read_pcm_samples_f64(&mut File::open(path).unwrap())
            .unwrap();
        assert!(pcm.iter().eq(&original[range]));
        assert!(!decode_video(path, &tracks[0]).is_empty());
        let preview = job.ok(
            "analyze",
            json!({"source":path,"audio_track":2,
            "min_segment_ms":0,"min_silence_ms":150,"keep_silence_ms":0}),
        );
        assert_eq!(preview["segment_count"], 1);
        assert_eq!(preview["source_frames"], split["segments"][i]["frames"]);
    }
}

#[test]
fn served_rpc_real_aac_video_and_missing_source_recovery() {
    let job = Job::new();
    let source = job.0.join("speech.mp4");
    movie(&source, true, false);
    rpc::enable_mcp_settings(&job.0);
    let (_server, port, key) = rpc::start_serve(&job.0);
    let listed = rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = listed["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|x| x["name"] == "silence_splitting")
        .unwrap();
    assert_eq!(
        tool["inputSchema"]["properties"]["threshold_db"]["maximum"],
        0
    );
    let output = job.0.join("parts");
    let args = json!({"source":source,"output":output,"action":"split","workers":3,"min_silence_ms":250,"threshold_db":-35,"keep_silence_ms":100});
    let split = rpc::tool_call(port, &key, "silence_splitting", json!({"input":args}));
    assert_eq!(split["segment_count"], 2, "{split}");
    assert_eq!(split["workers"], 3);
    let decode = |path: &Path, audio: &mp4::Mp4Track| {
        assert_eq!(audio.codec, "mp4a");
        let mut decoder = AacLcStreamDecoder::new(1, 48000).unwrap();
        let mut samples = Vec::new();
        let mut file = File::open(path).unwrap();
        for i in 0..audio.sizes.len() {
            decoder
                .decode_frame(
                    &mp4::read_sample(&mut file, audio, i).unwrap(),
                    &mut samples,
                )
                .unwrap();
        }
        samples
    };
    let reference = decode(&source, &mp4::read_tracks(&source).unwrap()[1]);
    // The encoder emitted only complete transform blocks. The final 512
    // frames of the original picture have no audio and must stay that way.
    assert_eq!(reference.len(), 192000 - 512);
    for (i, path) in split["files"].as_array().unwrap().iter().enumerate() {
        let path = Path::new(path.as_str().unwrap());
        let tracks = mp4::read_tracks(path).unwrap();
        assert!(!decode_video(path, &tracks[0]).is_empty());
        let audio = &tracks[1];
        let samples = decode(path, audio);
        let offset = audio.media_start as usize;
        let row = &split["segments"][i];
        let start = row["start_frame"].as_u64().unwrap() as usize;
        let frames = row["frames"].as_u64().unwrap();
        let lengths =
            mp4::sample_edits::presentation_lengths(&mp4::top_level_box(path, b"moov").unwrap())
                .unwrap();
        let audio_frames = (frames as usize).min(reference.len() - start);
        assert_eq!(lengths, [Some(frames), Some(audio_frames as u64)]);
        let presented = &samples[offset..offset + audio_frames];
        assert!(presented.iter().any(|s| s.abs() > 0.1));
        assert!(presented.iter().eq(&reference[start..start + audio_frames]));
    }
    let saved = Path::new(split["files"][0].as_str().unwrap());
    let original = fs::read(saved).unwrap();
    // The RPC helper uses request id 1. Keep cancelling this request until
    // it returns, including when the notification races initial registration.
    std::thread::scope(|scope| {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        use std::time::Duration;
        let call = scope.spawn(|| {
            rpc::rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":"silence_splitting",
                "arguments":{"action":"trim","source":source,"output":saved,"overwrite":true}}),
            )
        });
        let message =
            json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
                .to_string();
        while !call.is_finished() {
            let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
            socket
                .set_read_timeout(Some(Duration::from_secs(30)))
                .unwrap();
            write!(socket, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{message}", message.len()).unwrap();
            let mut reply = String::new();
            socket.read_to_string(&mut reply).unwrap();
            assert_eq!(reply.split_whitespace().nth(1), Some("202"));
            std::thread::sleep(Duration::from_millis(5));
        }
        let response = call.join().unwrap();
        assert_eq!(response["isError"], true, "{response}");
        assert!(
            response["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("cancelled"),
            "{response}"
        );
    });
    assert_eq!(fs::read(saved).unwrap(), original);
    let failure = rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":"silence_splitting",
        "arguments":{"action":"trim","source":job.0.join("missing.mp4"),"output":saved,"overwrite":true}}),
    );
    assert_eq!(failure["isError"], true, "{failure}");
    assert!(failure["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("Cannot open"));
    assert_eq!(fs::read(saved).unwrap(), original);
    assert_eq!(rpc::rpc_call(port, &key, "ping", json!({})), json!({}));
    let again = rpc::tool_call(
        port,
        &key,
        "silence_splitting",
        json!({"source":source,"min_silence_ms":250,"threshold_db":-35}),
    );
    assert_eq!(
        again["segments"][0]["start_frame"],
        split["segments"][0]["start_frame"]
    );
    assert!(
        rpc::rpc_call(port, &key, "tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len()
            > 1
    );
}

#[test]
fn float64_edge_trim_retains_low_bits_and_interior_pause() {
    let job = Job::new();
    let source = job.0.join("room.wav");
    let output = job.0.join("edit.wav");
    let mut wave = Vec::from(*b"RIFF");
    wave.extend((36u32 + 44100 * 8).to_le_bytes());
    wave.extend(b"WAVEfmt ");
    wave.extend(16u32.to_le_bytes());
    wave.extend(3u16.to_le_bytes());
    wave.extend(1u16.to_le_bytes());
    wave.extend(44100u32.to_le_bytes());
    wave.extend((44100u32 * 8).to_le_bytes());
    wave.extend(8u16.to_le_bytes());
    wave.extend(64u16.to_le_bytes());
    wave.extend(b"data");
    wave.extend((44100u32 * 8).to_le_bytes());
    for i in 0..44100 {
        let amplitude = if (5001..15000).contains(&i) || (26000..38999).contains(&i) {
            0.25000000000001
        } else {
            0.000000001
        };
        let value: f64 = if i % 64 < 32 { amplitude } else { -amplitude };
        wave.extend(value.to_le_bytes());
    }
    fs::write(&source, &wave).unwrap();
    let request = json!({"source":source,"output":output,"min_silence_ms":100,
        "min_segment_ms":0,"keep_silence_ms":1,"threshold_db":-96.0});
    let result = job.ok("trim", request.clone());
    assert_eq!(result["segment_count"], 1);
    assert_eq!(result["segments"][0]["start_frame"], 4957);
    assert_eq!(result["segments"][0]["end_frame"], 39043);
    let out = fs::read(&output).unwrap();
    assert_eq!(&out[20..36], &wave[20..36]);
    assert_eq!(&out[36..40], b"fact");
    assert_eq!(&out[56..], &wave[44 + 4957 * 8..44 + 39043 * 8]);
    for invalid in [0.0, f64::NAN] {
        for sample in wave[44..].chunks_exact_mut(8) {
            sample.copy_from_slice(&invalid.to_le_bytes());
        }
        fs::write(&source, &wave).unwrap();
        let mut next = request.clone();
        next["overwrite"] = json!(true);
        next["min_silence_ms"] = json!(1500);
        job.bad("trim", next);
        assert_eq!(fs::read(&output).unwrap(), out);
    }
}
