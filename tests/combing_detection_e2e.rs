//! Playback-level checks with the product's own muxers, encoders and decoders.
//! Each process has fresh settings and no external declaration or report files.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::media_pipeline::{
    aac::AacEncoder,
    active_topology,
    h264::{BaselineH264Decoder, H264EncoderConfig, RateControlMode, RealH264Encoder},
    hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{Duration, Instant},
};

const FLAG: &str = "--combing-detection";
const NAME: &str = "combing_detection";
const W: usize = 96;
const H: usize = 64;
const TIMES: [u32; 8] = [40, 20, 60, 30, 50, 20, 40, 60];

struct Reel(PathBuf);
impl Reel {
    fn new(label: &str) -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("field-{label}-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn source(&self) -> PathBuf {
        self.0.join("fields.mp4")
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .current_dir(&self.0)
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("HOME", &self.0)
            .env("XDG_CONFIG_HOME", &self.0)
            .env("XDG_CACHE_HOME", &self.0)
            .env("XDG_DATA_HOME", &self.0)
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?} {} {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn analyze(&self, mut params: Value) -> Value {
        params["source"] = json!(self.source());
        self.success(&[FLAG, "analyze", &params.to_string()])
    }
    fn movie(&self, repeats: usize) {
        let mut config = H264EncoderConfig::new(W, H, 25, 0);
        config.rate_control = RateControlMode::Lossless;
        let mut enc = RealH264Encoder::with_config(config);
        let cpu = active_topology(false);
        let mut writer = Mp4Writer::create(
            &self.source(),
            W as u32,
            H as u32,
            25,
            &Default::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        writer.set_color_info(1, 1, 1, false);
        writer.set_picture_rate(1000, 40).unwrap();
        let audio = AacEncoder::new(48000, 2, 192);
        if repeats == 1 {
            for (language, hz) in [(*b"eng", 440.0), (*b"fra", 660.0)] {
                let index = writer.add_audio(AudioTrackSpec::aac(
                    "",
                    language,
                    48000,
                    2,
                    audio.audio_specific_config(),
                ));
                writer.set_audio_default(index, language == *b"fra");
                let pcm: Vec<i16> = (0..15 * 1024)
                    .flat_map(|i| {
                        let sample = ((i as f64 * hz * std::f64::consts::TAU / 48000.0).sin()
                            * 12000.0) as i16;
                        [sample, -sample]
                    })
                    .collect();
                for packet in audio.encode_pcm(&pcm, 0) {
                    writer
                        .write_audio_sample_with_duration(
                            index,
                            &packet.data,
                            packet.samples_per_channel,
                        )
                        .unwrap();
                }
            }
        }
        let uv = vec![128; W * H / 4];
        let mut packets = Vec::new();
        for i in 0..TIMES.len() {
            let (frame, _) = enc
                .try_encode_yuv420p(&cpu, &pixels(i), &uv, &uv, i as u64 * 40000, true)
                .unwrap();
            packets.push(frame.avcc_sample);
        }
        for _ in 0..repeats {
            for packet in &packets {
                writer.write_video_sample(packet, true).unwrap();
            }
        }
        writer.set_video_durations(&TIMES.repeat(repeats)).unwrap();
        writer.finish().unwrap();
    }
}
impl Drop for Reel {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pixels(frame: usize) -> Vec<u8> {
    (0..W * H)
        .map(|i| {
            let (x, y) = (i % W, i / W);
            let left = (52..62).contains(&x);
            let right = (70..80).contains(&x);
            match frame {
                1 | 2 if (12..28).contains(&x) && (8..48).contains(&y) && y % 2 == 0 => 220,
                4 if left => 220,
                5 if left || right => 120,
                6 if right => 220,
                _ => 20,
            }
        })
        .collect()
}

#[test]
fn cli_preview_matches_real_vfr_samples_audio_and_report() {
    let reel = Reel::new("preview");
    reel.movie(1);
    let output = reel.0.join("annotated.mp4");
    let report = reel.0.join("review.json");
    let request = json!({"source":reel.source(),"output":output,"report":report,"workers":3,
        "outline_width":2,"min_duration_ms":20});
    let result = reel.success(&[FLAG, "preview", &request.to_string()]);
    assert_eq!(
        result,
        serde_json::from_slice::<Value>(&fs::read(&report).unwrap()).unwrap()
    );
    assert_eq!(result["combed_frames"], 2, "{result}");
    assert_eq!(result["blended_frames"], 1);
    assert_eq!(result["affected_frames"], 3);
    assert_eq!(result["findings"][0]["timestamp_ms"], 40.0);
    assert_eq!(result["findings"][1]["timestamp_ms"], 60.0);
    assert_eq!(result["findings"][0]["regions"][0]["duration_ms"], 80.0);
    assert_eq!(result["findings"][2]["frame"], 5);
    assert_eq!(result["findings"][2]["timestamp_ms"], 200.0);
    let patches = result["findings"][2]["regions"].as_array().unwrap();
    assert_eq!(patches.len(), 2);
    for (patch, left) in patches.iter().zip([52, 70]) {
        assert_eq!(patch["artifact"], "blended_fields");
        assert_eq!(patch["x"], left);
        assert_eq!(patch["width"], 10);
    }
    let before = mp4::read_tracks(&reel.source()).unwrap();
    let after = mp4::read_tracks(&output).unwrap();
    assert_eq!(after.len(), 3);
    let mut source = File::open(reel.source()).unwrap();
    let mut preview = File::open(&output).unwrap();
    for (a, b) in before.iter().zip(&after) {
        assert_eq!(a.timescale, b.timescale);
        assert_eq!(a.sample_durations, b.sample_durations);
        assert_eq!(a.language, b.language);
        assert_eq!(a.enabled, b.enabled);
        assert_eq!(a.media_start, b.media_start);
        assert_eq!(a.edit_delay_ticks, b.edit_delay_ticks);
        if a.is_video() {
            assert_eq!((b.width, b.height), (W as u32, H as u32));
            assert_eq!(a.color_description, b.color_description);
            assert_eq!(b.sample_durations, TIMES);
            let mut decoder = BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap();
            for i in 0..b.sizes.len() {
                let packet = mp4::read_sample(&mut preview, b, i).unwrap();
                let frame = decoder.decode_avcc_sample(&packet).unwrap();
                assert_eq!((frame.width, frame.height), (W, H));
                match i {
                    1 | 2 => {
                        assert!(frame.v[10 * (W / 2) + 6] > 190, "Missing red outline");
                        assert_eq!(frame.y[20 * W + 20], 220);
                    }
                    5 => {
                        assert!(frame.v[10 * (W / 2) + 26] < 55, "Missing cyan outline");
                        assert_eq!(frame.y[20 * W + 56], 120);
                    }
                    _ => assert_eq!(frame.y, pixels(i)),
                }
            }
        } else {
            assert!(a.is_audio() && !a.sizes.is_empty());
            assert_eq!(
                (a.channels, a.sample_rate, a.audio_specific_config),
                (b.channels, b.sample_rate, b.audio_specific_config)
            );
            for i in 0..a.sizes.len() {
                assert_eq!(
                    mp4::read_sample(&mut source, a, i).unwrap(),
                    mp4::read_sample(&mut preview, b, i).unwrap()
                );
            }
        }
    }
}

#[test]
fn reordered_samples_keep_the_first_presentation_offset_and_display_order() {
    let reel = Reel::new("reorder");
    reel.movie(1);
    let tracks = mp4::read_tracks(&reel.source()).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let mut original = File::open(reel.source()).unwrap();
    let source = reel.0.join("reordered.mp4");
    let output = reel.0.join("display.mp4");
    let mut writer =
        Mp4Writer::create(&source, W as u32, H as u32, 25, &Default::default(), &[]).unwrap();
    writer.set_video_config(video.avcc_record.clone());
    writer.set_picture_rate(1000, 40).unwrap();
    writer.set_video_delay_ms(35).unwrap();
    for (index, offset) in [(0, 0), (3, 2), (1, -1), (2, -1)] {
        let packet = mp4::read_sample(&mut original, video, index).unwrap();
        writer.write_video_sample_at(&packet, true, offset).unwrap();
    }
    writer.finish().unwrap();
    // Unsigned composition offsets add a one-frame lead to the 35 ms delay.
    let result = reel.success(&[
        FLAG,
        &json!({"source":source, "output":output,
        "min_duration_ms":80, "workers":2})
        .to_string(),
    ]);
    assert_eq!(result["first_timestamp_ms"], 75.0);
    assert_eq!(result["affected_frames"], 2);
    for (i, ms) in [115.0, 155.0].into_iter().enumerate() {
        let finding = &result["findings"][i];
        assert_eq!(finding["frame"], i + 1);
        assert_eq!(finding["timestamp_ms"], ms);
        assert_eq!(finding["regions"][0]["end_ms"], 195.0);
    }
    let preview = mp4::read_tracks(&output).unwrap();
    assert_eq!(preview[0].composition_offsets, [75; 4]);
    let mut file = File::open(output).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&preview[0].avcc_record).unwrap();
    for i in 0..4 {
        let bytes = mp4::read_sample(&mut file, &preview[0], i).unwrap();
        let frame = decoder.decode_avcc_sample(&bytes).unwrap();
        assert_eq!(frame.y[20 * W + 20], pixels(i)[20 * W + 20]);
    }
}

#[test]
fn persisted_controls_request_precedence_and_uncapped_workers() {
    let reel = Reel::new("defaults");
    reel.movie(1);
    let auto = reel.analyze(json!({}));
    let all = std::thread::available_parallelism().unwrap().get();
    assert_eq!(auto["workers"], all);
    assert_eq!(auto["affected_frames"], 3);
    let wide = all + 3;
    for workers in [1, wide] {
        let run = reel.success(&[
            "--yolo",
            FLAG,
            &json!({"source":reel.source(),"workers":workers}).to_string(),
        ]);
        assert_eq!(run["workers"], workers);
        assert_eq!(run["findings"], auto["findings"]);
    }
    let yolo = reel.success(&["--yolo", FLAG, &json!({"source":reel.source()}).to_string()]);
    assert_eq!(yolo["workers"], all);
    for assignment in [
        r#"combing_detection={"min_duration_ms":21,"workers":3,"sensitivity":0.8}"#,
        "combing_detection.region_x=10",
        "combing_detection.region_width=24",
    ] {
        let out = reel.run(&["--settings-set", assignment]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let crop = reel.analyze(json!({}));
    assert_eq!(crop["workers"], 3);
    assert_eq!(crop["region"]["x"], 10);
    assert_eq!(crop["settings"]["sensitivity"], 0.8);
    assert_eq!(crop["affected_frames"], 2);
    let filtered = reel.analyze(json!({"min_duration_ms":81,"workers":1}));
    assert_eq!(filtered["affected_frames"], 0);
    assert_eq!(filtered["workers"], 1);
    let blends = reel.analyze(
        json!({"region_x":51,"region_width":0,"region_y":8,"region_height":18,
        "artifacts":"blended_fields","min_duration_ms":0}),
    );
    assert_eq!(blends["affected_frames"], 1);
    assert_eq!(blends["findings"][0]["regions"][0]["height"], 18);
    for invalid in [
        "combing_detection.sensitivity=-0.1",
        "combing_detection.min_pixels=0",
        r#"combing_detection={"report":"hidden.json"}"#,
        r#"combing_detection={"overwrite":true}"#,
    ] {
        assert!(
            !reel.run(&["--settings-set", invalid]).status.success(),
            "{invalid}"
        );
    }
}

#[test]
fn invalid_inputs_destinations_and_aliases_do_not_replace_files() {
    let reel = Reel::new("guard");
    reel.movie(1);
    let source = reel.source();
    let original = fs::read(&source).unwrap();
    let output = reel.0.join("existing.mp4");
    let report = reel.0.join("stored.json");
    fs::write(&output, b"old preview").unwrap();
    fs::write(&report, b"old report").unwrap();
    let alias = reel.0.join("alias.mp4");
    fs::hard_link(&source, &alias).unwrap();
    for fields in [
        json!({"source":"missing.mp4"}),
        json!({"source":report}),
        json!({"region_width":W+1}),
        json!({"region_y":u64::MAX}),
        json!({"sensitivity":1.2}),
        json!({"min_pixels":0}),
        json!({"min_duration_ms":-1}),
        json!({"workers":-1}),
        json!({"outline_width":0}),
        json!({"output":alias}),
        json!({"report":source}),
        json!({"report":output}),
        json!({"report":reel.0}),
        json!({"output":"bad.txt"}),
        json!({"overwrite":false}),
        json!({"unknown_parameter":1}),
        json!({"action":"analyze"}),
    ] {
        let mut request = json!({"source":source,"output":output,"report":report,"overwrite":true,"action":"preview"});
        request
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let failed = reel.run(&[FLAG, &request.to_string()]);
        assert!(!failed.status.success(), "{request}");
        assert!(!String::from_utf8_lossy(&failed.stderr).contains("panicked"));
        assert_eq!(fs::read(&source).unwrap(), original);
        assert_eq!(fs::read(&output).unwrap(), b"old preview");
        assert_eq!(fs::read(&report).unwrap(), b"old report");
    }
    let good = reel.success(&[
        FLAG,
        &json!({"source":source,"output":output,"report":report,"overwrite":true}).to_string(),
    ]);
    assert_eq!(good["affected_frames"], 3);
    assert_eq!(good["action"], "preview");
    assert!(mp4::read_tracks(&output).is_ok());
    assert!(fs::read_dir(&reel.0).unwrap().all(|f| !f
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
}

#[test]
fn matroska_review_retains_irregular_picture_intervals_and_aac_packets() {
    use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
    let reel = Reel::new("matroska");
    reel.movie(1);
    let tracks = mp4::read_tracks(&reel.source()).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    let mut raw = File::open(reel.source()).unwrap();
    let source = reel.0.join("recording.mkv");
    let output = reel.0.join("preview.mov");
    let specs = [
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: video.avcc_record.clone(),
            language: *b"und",
            name: String::new(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: W as u32,
                height: H as u32,
                default_duration_ns: 60_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_AAC".into(),
            codec_private: audio.aac_config().to_vec(),
            language: *b"spa",
            name: "Sound".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 48000,
                channels: 2,
            },
        },
    ];
    let mut writer = MkvWriter::create(&source, "", &specs).unwrap();
    let (mut time, mut sample) = (0, 0);
    for (i, duration) in TIMES.into_iter().enumerate() {
        let bytes = mp4::read_sample(&mut raw, video, i).unwrap();
        writer.write_block(1, time, true, &bytes).unwrap();
        time += u64::from(duration);
        while sample < audio.sizes.len() && (sample as u64 * 1024 / 48) < time {
            let bytes = mp4::read_sample(&mut raw, audio, sample).unwrap();
            writer
                .write_block(2, sample as u64 * 1024 / 48, true, &bytes)
                .unwrap();
            sample += 1;
        }
    }
    writer.finish(Some(time)).unwrap();
    let run = reel.success(&[
        FLAG,
        &json!({"source":source,"output":output,"workers":3}).to_string(),
    ]);
    assert_eq!(run["affected_frames"], 3);
    assert_eq!(run["findings"][2]["timestamp_ms"], 200.0);
    let result = mp4::read_tracks(&output).unwrap();
    let movie = result.iter().find(|t| t.is_video()).unwrap();
    for (actual, expected) in movie.sample_durations.iter().zip(TIMES) {
        assert_eq!(*actual * 1000, expected * movie.timescale);
    }
    let sound = result.iter().find(|t| t.is_audio()).unwrap();
    assert_eq!(sound.language, *b"spa");
    assert_eq!(sound.sizes, audio.sizes);
    let mut preview = File::open(output).unwrap();
    for i in 0..sample {
        assert_eq!(
            mp4::read_sample(&mut preview, sound, i).unwrap(),
            mp4::read_sample(&mut raw, audio, i).unwrap()
        );
    }
}

#[test]
fn high_precision_preview_preserves_ten_bit_fields_and_colour() {
    let reel = Reel::new("precision");
    let color = ColorMetadata {
        primaries: 9,
        transfer_characteristics: 16,
        matrix_coefficients: 9,
        full_range: false,
    };
    let chroma = ChromaSubsampling::Yuv420;
    let encoder = HevcPrecisionIntraEncoder::new(W, H, (30000, 1001), 10, chroma, color).unwrap();
    let mut writer = Mp4Writer::create(
        &reel.source(),
        W as u32,
        H as u32,
        30,
        &Default::default(),
        &[],
    )
    .unwrap();
    writer.set_picture_rate(30000, 1001).unwrap();
    writer.set_color_info(9, 16, 9, false);
    writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
    for i in 0..4 {
        let y = pixels(i)
            .into_iter()
            .map(|s| u16::from(s) * 4 + 1)
            .collect();
        let p = YuvPicture::new(
            W as u32,
            H as u32,
            10,
            chroma,
            color,
            y,
            vec![512; W * H / 4],
            vec![512; W * H / 4],
            None,
        )
        .unwrap();
        writer
            .write_video_sample(&encoder.encode_idr_hvcc(&p).unwrap(), true)
            .unwrap();
    }
    writer.finish().unwrap();
    let output = reel.0.join("review.mov");
    let run = reel.success(&[
        FLAG,
        "preview",
        &json!({"source":reel.source(),"output":output}).to_string(),
    ]);
    assert_eq!(run["combed_frames"], 2, "{run}");
    assert_eq!(run["bit_depth"], 10);
    let tracks = mp4::read_tracks(&output).unwrap();
    assert_eq!(tracks.len(), 1);
    let v = &tracks[0];
    assert_eq!(v.timescale, 30000);
    assert_eq!(v.sample_durations, [1001; 4]);
    assert_eq!(v.color_nclx, Some((9, 16, 9, false)));
    let mut file = File::open(&output).unwrap();
    let bytes: Vec<_> = (0..4)
        .map(|i| mp4::read_sample(&mut file, v, i).unwrap())
        .collect();
    let (_, _, frames) = decode_hvcc_precision(&v.avcc_record, &bytes).unwrap();
    assert_eq!(frames.len(), 4);
    assert_eq!(frames[1].bit_depth, 10);
    assert_eq!(frames[1].y[20 * W + 20], 881);
    assert_ne!(frames[1].y[20 * W + 12], 881);
    assert_eq!(frames[0].y[20 * W + 12], 81);
}

#[test]
fn planar_sixteen_bit_reviews_open_in_the_player_without_losing_samples() {
    use disc_library::preview_media_io::{read_source_frame, FrameSelector};
    let reel = Reel::new("planar");
    for (codec, samples) in [
        (*b"P016", W * H / 4),
        (*b"Y216", W * H / 2),
        (*b"Y416", W * H),
    ] {
        let name = std::str::from_utf8(&codec).unwrap();
        let source = reel.0.join(format!("{name}.mov"));
        let output = reel.0.join(format!("{name}-review.mov"));
        let mut writer =
            Mp4Writer::create(&source, W as u32, H as u32, 25, &Default::default(), &[]).unwrap();
        writer.set_video_codec(codec, [0; 4], Vec::new());
        writer.set_color_info(1, 1, 1, false);
        for i in 0..3 {
            let bytes = pixels(i)
                .into_iter()
                .map(|v| u16::from(v) * 256 + 9)
                .chain(std::iter::repeat_n(32768, samples * 2))
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>();
            writer.write_video_sample(&bytes, true).unwrap();
        }
        writer.finish().unwrap();
        let receipt = reel.success(&[
            FLAG,
            &json!({"source":source,"output":output,"workers":2}).to_string(),
        ]);
        assert_eq!(receipt["preview_codec"], name);
        assert_eq!(receipt["combed_frames"], 2);
        let track = &mp4::read_tracks(&output).unwrap()[0];
        let bytes = mp4::read_sample(&mut File::open(&output).unwrap(), track, 1).unwrap();
        let j = (20 * W + 20) * 2;
        assert_eq!(&bytes[j..j + 2], &(220u16 * 256 + 9).to_le_bytes());
        let selected = FrameSelector {
            frame: Some(1),
            ..Default::default()
        };
        let frame = read_source_frame(&output, &selected, 0).unwrap();
        assert_eq!(frame.bit_depth, 16);
        let k = (20 * W + 12) * 4;
        assert!(
            frame.rgba16[k] > 64000 && frame.rgba16[k + 1] < 1024 && frame.rgba16[k + 2] < 1024
        );
    }
}

#[test]
fn elementary_stream_preview_decodes_the_entire_clip() {
    let reel = Reel::new("elementary");
    let source = reel.0.join("clip.m2v");
    fs::write(
        &source,
        generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            frame_count: 5,
            aspect: VideoAspect::Ratio4x3,
            telecined: false,
            letterboxed: false,
            luma_level: 155,
        }),
    )
    .unwrap();
    let output = reel.0.join("playback.mp4");
    let preview = reel.success(&[FLAG, &json!({"source":source,"output":output}).to_string()]);
    assert_eq!(preview["frames"], 5);
    assert_eq!(preview["audio_tracks"], 0);
    let again = reel.success(&[FLAG, "analyze", &json!({"source":output}).to_string()]);
    assert_eq!(again["frames"], 5);
    assert_eq!(again["duration_ms"], preview["duration_ms"]);
}

#[test]
fn served_rpc_reports_regions_then_recovers_after_a_missing_source() {
    let reel = Reel::new("served");
    reel.movie(1);
    movie_rpc::enable_mcp_settings(&reel.0);
    let (_server, port, key) = movie_rpc::start_serve(&reel.0);
    let tools = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == NAME)
        .unwrap();
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["sensitivity"]["maximum"], 1);
    assert_eq!(props["min_pixels"]["minimum"], 1);
    assert_eq!(props["workers"]["minimum"], 0);
    let request = json!({"source":reel.source(),"min_duration_ms":21,"workers":2});
    let result = movie_rpc::tool_call(port, &key, NAME, request.clone());
    assert_eq!(result["affected_frames"], 2);
    assert_eq!(result["findings"], reel.analyze(request)["findings"]);
    let output = reel.0.join("preview.mp4");
    fs::write(&output, b"unchanged").unwrap();
    let bad = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{
            "source":reel.0.join("missing.mp4"),"action":"preview","output":output,"overwrite":true
        }}),
    );
    assert_eq!(bad["isError"], true, "{bad}");
    assert!(bad["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("source"));
    assert_eq!(fs::read(&output).unwrap(), b"unchanged");
    assert_eq!(
        movie_rpc::rpc_call(port, &key, "ping", json!({})),
        json!({})
    );
    let status = movie_rpc::tool_call(port, &key, "memory_budget", json!({"action":"status"}));
    assert!(status.is_object());
    let again = movie_rpc::tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":reel.source(),
        "action":"preview","output":output,"artifacts":"blended_fields","overwrite":true}}),
    );
    assert_eq!(again["blended_frames"], 1);
    assert_eq!(again["combed_frames"], 0);
    assert!(mp4::read_tracks(&output).is_ok());
}

#[test]
fn served_cancel_during_export_preserves_both_old_files() {
    let reel = Reel::new("cancel");
    reel.movie(64);
    movie_rpc::enable_mcp_settings(&reel.0);
    let (_server, port, key) = movie_rpc::start_serve(&reel.0);
    let output = reel.0.join("preview.mp4");
    let report = reel.0.join("report.json");
    fs::write(&output, b"original movie").unwrap();
    fs::write(&report, b"original report").unwrap();
    let args = json!({"action":"preview","source":reel.source(),"output":output,
        "report":report,"overwrite":true,"workers":2});
    let token = key.clone();
    let job = std::thread::spawn(move || {
        movie_rpc::rpc_call(
            port,
            &token,
            "tools/call",
            json!({"name":NAME,"arguments":args}),
        )
    });
    let start = Instant::now();
    while !fs::read_dir(&reel.0).unwrap().any(|e| {
        e.unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".preview.mp4.tmp-")
    }) {
        assert!(
            start.elapsed() < Duration::from_secs(40) && !job.is_finished(),
            "Preview stage never appeared"
        );
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let message =
        json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})
            .to_string();
    write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{message}",message.len()).unwrap();
    stream.read_to_end(&mut Vec::new()).unwrap();
    let answer = job.join().unwrap();
    assert_eq!(answer["isError"], true);
    assert!(answer["content"][0]["text"]
        .as_str()
        .unwrap()
        .to_lowercase()
        .contains("cancel"));
    assert_eq!(fs::read(&output).unwrap(), b"original movie");
    assert_eq!(fs::read(&report).unwrap(), b"original report");
    assert!(fs::read_dir(&reel.0).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .contains(".tmp-")));
    assert_eq!(
        movie_rpc::rpc_call(port, &key, "ping", json!({})),
        json!({})
    );
}
