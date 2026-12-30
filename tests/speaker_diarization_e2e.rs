//! Real recorded speech through the shipped command, settings and served tool.
//! The media fixtures use only the library's own readers, encoder and muxer.
use disc_library::{
    audio_codecs::mpeg_audio::decode_mpeg_audio,
    audio_track_splitter::stream::read_wav,
    captions_engine::{parse_srt, parse_vtt},
    media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        mkv::{extract_mkv_video, write_mkv, MkvAudioTrack, MkvPacket, MkvVideoTrack},
        types::MemoryPolicy,
    },
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

const RATE: usize = 16000;
const OP: &str = "speaker_diarization";
struct Scratch(PathBuf);
impl Scratch {
    fn new(name: &str) -> Self {
        let path = Path::new("bloat/tmp").join(format!(
            "speakers-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn process(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd
    }

    fn run(&self, args: &[&str]) -> Value {
        let result = self.process().args(args).output().unwrap();
        assert!(
            result.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    }

    fn analyze(&self, input: Value) -> Value {
        self.run(&["--speaker-diarization", &input.to_string()])
    }

    fn error(&self, args: &[&str]) -> String {
        let result = self.process().args(args).output().unwrap();
        assert!(!result.status.success(), "Unexpected success: {args:?}");
        String::from_utf8(result.stderr).unwrap()
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn speech() -> &'static Vec<f32> {
    static SPEECH: OnceLock<Vec<f32>> = OnceLock::new();
    SPEECH.get_or_init(|| {
        let [a, b] = ["english_speech", "english_speech_alt"].map(|clip| {
            let bytes = fs::read(format!("tests/fixtures/spoken_language/{clip}.mp3")).unwrap();
            let decoded = decode_mpeg_audio(&bytes).unwrap();
            assert_eq!((decoded.channels, decoded.sample_rate), (1, RATE as u32));
            decoded.samples
        });
        let mut samples = Vec::new();
        for start in [1, 7] {
            for reader in [&a, &b] {
                samples.extend_from_slice(&reader[start * RATE..(start + 4) * RATE]);
                samples.resize(samples.len() + RATE, 0.);
            }
        }
        samples
    })
}

// Nontrivial low bits and a trailing ancillary chunk detect any re-encoding,
// shortened track or lost metadata in the aligned exports.
fn wave(dir: &Scratch, seconds: usize) -> PathBuf {
    let mut wav = Vec::from(*b"RIFF\0\0\0\0WAVEfmt ");
    let n = RATE * seconds;
    wav.extend(16u32.to_le_bytes());
    wav.extend(3u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend((RATE as u32).to_le_bytes());
    wav.extend((RATE as u32 * 16).to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(64u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(((n * 16) as u32).to_le_bytes());
    for &x in &speech()[..n] {
        for gain in [1.000000000003f64, 0.999999999997] {
            wav.extend((f64::from(x) * gain).to_le_bytes());
        }
    }
    wav.extend(b"JUNK\x04\x00\x00\x00test");
    let len = (wav.len() - 8) as u32;
    wav[4..8].copy_from_slice(&len.to_le_bytes());
    let path = dir.0.join("readers.wav");
    fs::write(&path, wav).unwrap();
    path
}

fn voice_clip(name: &str) -> Vec<f32> {
    let bytes = fs::read(format!("tests/fixtures/spoken_language/{name}.mp3")).unwrap();
    let decoded = decode_mpeg_audio(&bytes).unwrap();
    assert_eq!((decoded.channels, decoded.sample_rate), (1, RATE as u32));
    decoded.samples
}

fn overlapping_wave(dir: &Scratch) -> PathBuf {
    let a = voice_clip("english_speech");
    let b = voice_clip("english_speech_alt");
    let mut channels = Vec::new();
    for &sample in &a[RATE..5 * RATE] {
        channels.extend_from_slice(&[sample, 0.0]);
    }
    for (&left, &right) in a[5 * RATE..9 * RATE].iter().zip(&b[RATE..5 * RATE]) {
        channels.extend_from_slice(&[left * 0.5, right * 0.5]);
    }
    for &sample in &b[5 * RATE..9 * RATE] {
        channels.extend_from_slice(&[0.0, sample]);
    }

    let data_bytes = channels.len() * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((36 + data_bytes) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&(RATE as u32).to_le_bytes());
    wav.extend_from_slice(&((RATE * 4) as u32).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for sample in channels {
        let pcm = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        wav.extend_from_slice(&pcm.to_le_bytes());
    }
    let path = dir.0.join("overlapping-readers.wav");
    fs::write(&path, wav).unwrap();
    path
}

fn mock_chat_peer(replies: Vec<&'static str>) -> (u16, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let peer = std::thread::spawn(move || {
        for reply in replies {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut content_length = 0usize;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                if let Some((name, value)) = line.split_once(':') {
                    if name.eq_ignore_ascii_case("content-length") {
                        content_length = value.trim().parse().unwrap();
                    }
                }
            }
            let mut body = vec![0; content_length];
            reader.read_exact(&mut body).unwrap();
            let response = json!({"choices":[{"message":{"content":reply}}]}).to_string();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response.len(),
                response
            )
            .unwrap();
            stream.flush().unwrap();
        }
    });
    (port, peer)
}

#[test]
fn recorded_dialogue_labels_cues_and_preserves_every_selected_sample() {
    let dir = Scratch::new("dialogue");
    let source = wave(&dir, 20);
    let before = fs::read(&source).unwrap();
    let subtitles = dir.0.join("words.srt");
    let original="1\n00:00:01,020 --> 00:00:02,585\nFirst speaker\nsecond line\n\n2\n00:00:04,200 --> 00:00:04,800\n[Pause]\n\n3\n00:00:06,100 --> 00:00:07,095\nOther speaker\n\n4\n00:00:10,500 --> 00:00:12,115\nFirst again\n";
    fs::write(&subtitles, original).unwrap();
    let output = dir.0.join("labeled.srt");
    let tracks = dir.0.join("tracks");
    let report = dir.0.join("turns.json");
    let response = dir.analyze(
        json!({"source":source,"subtitles":subtitles,"output":output,
        "tracks_dir":tracks,"report":report,"workers":3}),
    );
    assert_eq!(response["speaker_count"], 2, "{response}");
    assert_eq!(response["ai"]["status"], "provider_not_configured");
    let execution = &response["execution"];
    assert!(
        execution["distance_kernels"].as_u64().unwrap() > 0,
        "{execution}"
    );
    assert_eq!(
        execution["vector_kernels"].as_u64().unwrap()
            + execution["scalar_kernels"].as_u64().unwrap(),
        execution["distance_kernels"].as_u64().unwrap(),
        "{execution}"
    );
    assert_ne!(execution["vector_backend"], "not_used");
    assert_eq!(response["workers_used"], 3);
    assert_eq!(response["frames"], RATE * 20);
    assert_eq!(response["selected_speakers"], json!([1, 2]));
    assert_eq!(
        serde_json::from_slice::<Value>(&fs::read(report).unwrap()).unwrap(),
        response
    );
    let old = parse_srt(original).unwrap();
    let labeled = parse_srt(&fs::read_to_string(&output).unwrap()).unwrap();
    assert_eq!(labeled.len(), old.len());
    for (i, prefix) in ["[Speaker 1] ", "", "[Speaker 2] ", "[Speaker 1] "]
        .into_iter()
        .enumerate()
    {
        assert_eq!(labeled[i].text, format!("{prefix}{}", old[i].text));
        assert_eq!(
            (labeled[i].start_ms, labeled[i].end_ms),
            (old[i].start_ms, old[i].end_ms)
        );
    }
    assert_eq!(fs::read_to_string(&subtitles).unwrap(), original);
    assert_eq!(fs::read(&source).unwrap(), before);
    let mut owners = vec![0u64; RATE * 20];
    for turn in response["segments"].as_array().unwrap() {
        let start = turn["start_frame"].as_u64().unwrap() as usize;
        let end = turn["end_frame"].as_u64().unwrap() as usize;
        assert!(start < end && owners[start..end].iter().all(|&id| id == 0));
        owners[start..end].fill(turn["speaker"].as_u64().unwrap());
    }
    assert_eq!(
        [2, 7, 12, 15].map(|s| owners[s * RATE + RATE / 2]),
        [1, 2, 1, 2]
    );
    for id in [1, 2] {
        let rendered = fs::read(tracks.join(format!("speaker-{id}.wav"))).unwrap();
        assert_eq!(&rendered[..44], &before[..44]);
        assert_eq!(&rendered[before.len() - 12..], &before[before.len() - 12..]);
        let audio = read_wav(&rendered).unwrap();
        assert_eq!(
            (audio.channels, audio.sample_rate, audio.samples.len()),
            (2, RATE as u32, owners.len() * 2)
        );
        assert!(audio.samples.iter().any(|x| x.abs() > 0.1));
        for (index, &owner) in owners.iter().enumerate() {
            let i = 44 + 16 * index;
            let expected = if owner == id {
                &before[i..i + 16]
            } else {
                &[0; 16][..]
            };
            assert_eq!(&rendered[i..i + 16], expected, "track {id} frame {index}");
        }
    }
    let selected = dir.0.join("only");
    let filtered=dir.analyze(json!({"source":source,"speakers":"2","tracks_dir":selected,"output":dir.0.join("other.vtt"),"workers":1}));
    assert_eq!(filtered["tracks"].as_array().unwrap().len(), 1);
    assert_eq!(filtered["selected_speakers"], json!([2]));
    assert!(!selected.join("speaker-1.wav").exists());
    assert_eq!(
        fs::read(selected.join("speaker-2.wav")).unwrap(),
        fs::read(tracks.join("speaker-2.wav")).unwrap()
    );
    let cues = parse_vtt(&fs::read_to_string(dir.0.join("other.vtt")).unwrap()).unwrap();
    assert!(!cues.is_empty() && cues.iter().all(|c| c.text == "[Speaker 2]"));
}

#[test]
fn overlapping_recorded_speakers_are_returned_as_concurrent_turn_members() {
    let dir = Scratch::new("overlap");
    let source = overlapping_wave(&dir);
    let response = dir.analyze(json!({
        "source":source,
        "speaker_count":2,
        "workers":2
    }));
    assert_eq!(response["speaker_count"], 2, "{response}");
    let overlap_start = 4 * RATE;
    let overlap_end = 8 * RATE;
    let turns = response["segments"].as_array().unwrap();
    assert!(
        turns.iter().any(|turn| {
            let start = turn["start_frame"].as_u64().unwrap() as usize;
            let end = turn["end_frame"].as_u64().unwrap() as usize;
            start < overlap_end
                && overlap_start < end
                && turn["speakers"]
                    .as_array()
                    .is_some_and(|speakers| speakers.len() == 2)
        }),
        "{response}"
    );
}

#[test]
fn accepted_provider_refinement_reenters_the_deterministic_public_operation() {
    let dir = Scratch::new("provider");
    let source = wave(&dir, 4);
    let (port, peer) = mock_chat_peer(vec![
        r#"{"sensitivity":0.8}"#,
        "The proposed sensitivity is consistent with the measured speech activity.",
        r#"{"sensitivity":0.82,"window_ms":1300}"#,
    ]);
    fs::write(
        dir.0.join("providers.json"),
        json!({
            "enabled":true,
            "providers":[{
                "id":"local-peer",
                "kind":"chat",
                "url":format!("http://127.0.0.1:{port}"),
                "model":"local",
                "capabilities":["text"]
            }]
        })
        .to_string(),
    )
    .unwrap();

    let result = dir.analyze(json!({
        "source":source,
        "speaker_count":1,
        "workers":2,
        "ai_assist":true,
        "ai_proposal_acceptance":true
    }));
    peer.join().unwrap();
    assert_eq!(result["ai"]["status"], "accepted", "{result}");
    assert_eq!(result["ai"]["accepted"], true);
    assert_eq!(result["ai"]["applied_parameters"]["sensitivity"], 0.82);
    assert_eq!(result["effective_settings"]["sensitivity"], 0.82);
    assert_eq!(result["effective_settings"]["window_ms"], 1300);
    assert_eq!(result["speaker_count"], 1);
}

fn movie(dir: &Scratch) -> PathBuf {
    let path = dir.0.join("discussion.mkv");
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(64, 48, 4, 256);
    let mut packets = Vec::new();
    for i in 0..17u64 {
        let y: Vec<_> = (0..64 * 48)
            .map(|j| 16 + ((j / 64 + i * 4) % 180) as u8)
            .collect();
        let (frame, _) =
            encoder.encode_yuv420p(&cpu, &y, &[96; 768], &[144; 768], i * 250000, i == 0);
        packets.push(MkvPacket {
            timestamp_ms: i * 250,
            duration_ms: 250,
            keyframe: frame.keyframe,
            data: frame.avcc_sample,
        });
    }
    let video = MkvVideoTrack {
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: encoder.avcc_record(),
        width: 64,
        height: 48,
        fps: (4, 1),
        packets,
    };
    let audio = [false, true].map(|voice| {
        let packets = speech()[..4 * RATE]
            .chunks(RATE / 4)
            .enumerate()
            .map(|(i, block)| {
                let data = block
                    .iter()
                    .flat_map(|&x| {
                        if voice {
                            ((x * 28000.) as i16).to_le_bytes()
                        } else {
                            [0, 0]
                        }
                    })
                    .collect();
                MkvPacket {
                    timestamp_ms: 250 + i as u64 * 250,
                    duration_ms: 250,
                    keyframe: true,
                    data,
                }
            })
            .collect();
        MkvAudioTrack {
            codec_id: "A_PCM/INT/LIT".into(),
            codec_private: vec![],
            sample_rate: RATE as u32,
            channels: 1,
            bit_depth: 16,
            language: if voice { *b"eng" } else { *b"fra" },
            name: String::new(),
            default_track: !voice,
            codec_delay_ns: 0,
            packets,
        }
    });
    write_mkv(&path, Some(&video), &audio).unwrap();
    let extracted = extract_mkv_video(&path).unwrap().unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&extracted.codec_private).unwrap();
    assert_eq!(extracted.packets.len(), 17);
    for p in extracted.packets {
        let picture = decoder.decode_avcc_sample(&p.data).unwrap();
        assert_eq!((picture.width, picture.height), (64, 48));
    }
    path
}

#[test]
fn playable_movie_keeps_its_physical_track_order_delay_and_picture() {
    let dir = Scratch::new("video");
    let source = movie(&dir);
    let before = fs::read(&source).unwrap();
    let first = dir.analyze(json!({"source":source}));
    assert_eq!(first["video"], true);
    assert_eq!(first["language"], "fra");
    assert_eq!(first["speaker_count"], 0);
    let stems = dir.0.join("audio");
    let response=dir.analyze(json!({"source":source,"track":1,"speaker_count":1,"resource_mode":"yolo","tracks_dir":stems}));
    assert_eq!(response["language"], "eng");
    assert_eq!(
        response["workers_used"],
        std::thread::available_parallelism().unwrap().get().min(400)
    );
    assert_eq!(response["delay_frames"], RATE / 4);
    assert!(response["segments"][0]["start_ms"].as_u64().unwrap() >= 250);
    let audio = read_wav(&fs::read(stems.join("speaker-1.wav")).unwrap()).unwrap();
    assert_eq!(audio.samples.len(), RATE * 4 + RATE / 4);
    assert!(audio.samples[..RATE / 4].iter().all(|x| *x == 0.));
    assert!(audio.samples.iter().any(|x| x.abs() > 0.1));
    assert_eq!(fs::read(source).unwrap(), before);
}

#[test]
fn movie_edit_trims_preroll_on_the_source_sample_clock() {
    use disc_library::media_pipeline::mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer};
    let dir = Scratch::new("edits");
    let video = extract_mkv_video(&movie(&dir)).unwrap().unwrap();
    let path = dir.0.join("interview.mov");
    let mut writer = Mp4Writer::create(&path, 64, 48, 4, &Default::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(video.codec_private);
    let track = writer.add_audio(AudioTrackSpec::pcm("Voice", *b"eng", RATE as u32, 1, 16));
    let trim = RATE / 4;
    writer.set_audio_media_start(track, trim as u64).unwrap();
    for packet in video.packets {
        writer
            .write_video_sample(&packet.data, packet.keyframe)
            .unwrap();
    }
    let pcm: Vec<i16> = speech()[..4 * RATE + 2 * trim]
        .iter()
        .map(|&x| (x * 28000.) as i16)
        .collect();
    for chunk in pcm.chunks(1024) {
        let bytes: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
        writer
            .write_audio_sample_with_duration(track, &bytes, chunk.len() as u32)
            .unwrap();
    }
    writer.finish().unwrap();
    let before = fs::read(&path).unwrap();
    let stems = dir.0.join("tracks");
    let response = dir.analyze(json!({"source":path,"speaker_count":1,"tracks_dir":stems}));
    assert_eq!(response["video"], true);
    assert_eq!(response["trim_frames"], trim);
    assert_eq!(response["frames"], pcm.len() - trim);
    let audio = read_wav(&fs::read(stems.join("speaker-1.wav")).unwrap()).unwrap();
    assert_eq!(audio.samples.len(), pcm.len() - trim);
    let mut expected = vec![0.0; pcm.len() - trim];
    for turn in response["segments"].as_array().unwrap() {
        let range = turn["start_frame"].as_u64().unwrap() as usize
            ..turn["end_frame"].as_u64().unwrap() as usize;
        for i in range {
            expected[i] = f32::from(pcm[i + trim]) / 32768.0;
        }
    }
    assert!(expected.iter().any(|x| x.abs() > 0.1));
    assert!(audio.samples.iter().zip(expected).all(|(&x, y)| x == y));
    assert_eq!(fs::read(path).unwrap(), before);
}

#[test]
fn saved_defaults_explicit_workers_and_scoped_invalid_requests() {
    let dir = Scratch::new("settings");
    let source = wave(&dir, 4);
    for change in [
        "speaker_diarization.workers=3",
        "speaker_diarization.sensitivity=0.6",
        "speaker_diarization.resource_mode=yolo",
        r#"speaker_diarization={"speaker_count":1,"gap_ms":310}"#,
    ] {
        dir.run(&["--settings-set", change]);
    }
    for invalid in [
        "speaker_diarization.speakers=0",
        "speaker_diarization.sensitivity=2",
        r#"speaker_diarization={"tracks_dir":"wrong"}"#,
        r#"speaker_diarization={"min_speech_ms":0}"#,
    ] {
        dir.error(&["--settings-set", invalid]);
    }
    let result = dir.analyze(json!({"source":source}));
    assert_eq!(result["workers_used"], 3);
    assert_eq!(result["settings"]["sensitivity"], 0.6);
    assert_eq!(result["settings"]["gap_ms"], 310);
    assert_eq!(result["resource_mode"], "yolo");
    for bad in [
        json!({"unknown":true}),
        json!({"sensitivity":1.5}),
        json!({"track":1}),
        json!({"speakers":"8"}),
        json!({"speakers":"2,0"}),
        json!({"workers":-1}),
        json!({"window_ms":0}),
        json!({"resource_mode":"bogus"}),
    ] {
        let mut input = bad;
        input["source"] = json!(source);
        dir.error(&["--speaker-diarization", &input.to_string()]);
    }
    let above_host = std::thread::available_parallelism().unwrap().get() + 1;
    let explicit =
        dir.analyze(json!({"source":source,"workers":above_host,"gap_ms":120,"sensitivity":0.3}));
    assert_eq!(explicit["workers"], above_host);
    assert_eq!(explicit["workers_used"], above_host.min(400));
    assert_eq!(explicit["settings"]["gap_ms"], 120);
    assert_eq!(explicit["settings"]["sensitivity"], 0.3);
}

#[test]
fn malformed_wave_clocks_and_partial_or_ambiguous_frames_are_local_errors() {
    let dir = Scratch::new("malformed");
    let source = wave(&dir, 4);
    let original = fs::read(&source).unwrap();
    let report = dir.0.join("old.json");
    fs::write(&report, "previous").unwrap();
    let analyze = json!({"source":source,"report":report,"overwrite":true}).to_string();
    for (offset, bytes) in [
        (24, 0u32.to_le_bytes().to_vec()),
        (32, 8u16.to_le_bytes().to_vec()),
        (40, ((4 * RATE * 16 - 1) as u32).to_le_bytes().to_vec()),
        (original.len() - 12, b"data".to_vec()),
    ] {
        let mut invalid = original.clone();
        invalid[offset..offset + bytes.len()].copy_from_slice(&bytes);
        fs::write(&source, invalid).unwrap();
        let error = dir.error(&["--speaker-diarization", &analyze]);
        assert!(error.contains("wave"), "{error}");
        assert_eq!(fs::read_to_string(&report).unwrap(), "previous");
    }
    fs::write(&source, original).unwrap();
    assert_eq!(
        dir.run(&["--speaker-diarization", &analyze])["speaker_count"],
        1
    );
}

#[test]
fn invalid_source_alias_and_late_export_failure_do_not_replace_any_file() {
    let dir = Scratch::new("rollback");
    let source = wave(&dir, 4);
    let original = fs::read(&source).unwrap();
    let captions = dir.0.join("existing.vtt");
    fs::write(&captions, b"existing subtitles").unwrap();
    let stems = dir.0.join("old");
    fs::create_dir(&stems).unwrap();
    let track = stems.join("speaker-1.wav");
    fs::write(&track, b"existing audio").unwrap();
    let invalid = dir.0.join("bad.wav");
    fs::write(&invalid, b"RIFFxxxxWAVEtruncated").unwrap();
    for src in [dir.0.join("missing.wav"), invalid, source.clone()] {
        let input = json!({"source":src,"output":captions,"report":source,"tracks_dir":stems,"overwrite":true,"speaker_count":1});
        dir.error(&["--speaker-diarization", &input.to_string()]);
        assert_eq!(fs::read(&track).unwrap(), b"existing audio");
        assert_eq!(fs::read(&captions).unwrap(), b"existing subtitles");
        assert_eq!(fs::read(&source).unwrap(), original);
    }
    let input = json!({"source":source,"output":captions});
    dir.error(&["--speaker-diarization", &input.to_string()]);
    assert_eq!(fs::read(&captions).unwrap(), b"existing subtitles");
    assert!(!fs::read_dir(&dir.0)
        .unwrap()
        .chain(fs::read_dir(&stems).unwrap())
        .any(|p| p
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".speaker-")));
}

struct Server {
    child: Child,
    address: String,
    token: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Server {
    fn open(dir: &Scratch) -> Self {
        fs::write(
            dir.0.join("settings"),
            ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
        )
        .unwrap();
        let address = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let mut server = Self {
            child: dir
                .process()
                .args(["--serve", &address.port().to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
            address: address.to_string(),
            token: String::new(),
        };
        let mut line = String::new();
        BufReader::new(server.child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert_eq!(line.trim(), format!("http://{address}/mcp"));
        server.token = fs::read_to_string(dir.0.join("server.key")).unwrap();
        server
    }
    fn rpc(&self, method: &str, params: Value) -> Value {
        let mut stream = TcpStream::connect(&self.address).unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(120)))
            .unwrap();
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.address,self.token.trim(),body.len()).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let data: Value = serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert!(data.get("error").is_none(), "{data}");
        data["result"].clone()
    }

    fn call(&self, args: Value) -> Value {
        self.rpc("tools/call", json!({"name":OP,"arguments":args}))
    }
}

#[test]
fn served_rpc_exposes_the_panel_and_recovers_locally_from_a_missing_file() {
    let dir = Scratch::new("served");
    let source = wave(&dir, 4);
    let base = json!({"source":source,"speaker_count":1,"workers":2});
    let expected = dir.analyze(base.clone());
    let server = Server::open(&dir);
    let tools = server.rpc("tools/list", json!({}));
    let entry = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == OP)
        .unwrap();
    let props = entry["inputSchema"]["properties"].as_object().unwrap();
    assert_eq!(entry["inputSchema"]["additionalProperties"], false);
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let fields = widget["controls"][OP]["fields"].as_array().unwrap();
    assert_eq!(fields.len() + 1, props.len());
    for field in fields {
        assert!(
            props.contains_key(field.as_str().unwrap().split(':').next().unwrap()),
            "{field}"
        );
    }
    let direct = server.call(base.clone());
    assert_eq!(direct["isError"], false, "{direct}");
    assert_eq!(direct["structuredContent"], expected);
    let path = dir.0.join("served.vtt");
    fs::write(&path, "previous").unwrap();
    let failed = server
        .call(json!({"input":{"source":dir.0.join("missing.mkv"),"output":path,"overwrite":true}}));
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed.to_string().contains("missing.mkv"));
    assert_eq!(fs::read_to_string(&path).unwrap(), "previous");
    let other = server.rpc(
        "tools/call",
        json!({"name":"memory_budget","arguments":{"action":"status"}}),
    );
    assert_eq!(other["isError"], false, "{other}");
    let recovered=server.call(json!({"input":json!({"source":source,"speaker_count":1,"output":path,"overwrite":true}).to_string()}));
    assert_eq!(recovered["isError"], false, "{recovered}");
    assert_eq!(
        recovered["structuredContent"]["segments"],
        expected["segments"]
    );
    assert!(fs::read_to_string(path).unwrap().contains("[Speaker 1]"));
}
