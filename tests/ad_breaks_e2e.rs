//! The executable, product codecs and synthetic recordings are the only inputs.
#[path = "support/recorded_break.rs"]
mod fixture;
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{BaselineH264Decoder, RealH264Encoder},
    mp4::{self, Mp4Writer},
    mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    path::PathBuf,
    process::{Command, Output},
};

struct Job(PathBuf);
impl Job {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "chapter-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .env("XDG_DATA_HOME", &self.0)
            .args(args)
            .output()
            .unwrap()
    }
    fn ok(&self, args: &[&str]) -> Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{args:?} {} {}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        );
        serde_json::from_slice(&out.stdout)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&out.stdout)))
    }
    fn operation(&self, action: &str, v: Value) -> Value {
        self.ok(&["--ad-breaks", action, &v.to_string()])
    }
}
impl Drop for Job {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn automatic_podcast_edit_preserves_stereo_words_and_retimes_chapters() {
    let job = Job::new("audio");
    let source = job.0.join("source.wav");
    let input = fixture::recording(&source, true);
    let scan = job.operation("analyze", json!({"source":source}));
    assert_eq!(
        scan["proposed_cuts"],
        json!([{"start_ms":5500,"end_ms":16500}]),
        "{scan}"
    );
    for cue in ["level", "silence", "spectrum"] {
        assert!(scan["breaks"][0]["cues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == cue));
    }
    assert_eq!(scan["markers"][1]["at_ms"], 5500);
    assert_eq!(scan["markers"][2]["at_ms"], 16500);
    assert!(!job.0.join("source.clean.wav").exists());
    let clean = job.operation("auto", json!({"source":source}));
    let target = job.0.join("source.clean.wav");
    assert_eq!(clean["output"], json!(target));
    let actual = fs::read(&target).unwrap();
    assert_eq!(actual.len(), 44 + 11000 * 32);
    assert_eq!(&actual[44..44 + 5500 * 32], &input[44..44 + 5500 * 32]);
    assert_eq!(&actual[44 + 5500 * 32..], &input[44 + 16500 * 32..]);
    assert_eq!(fs::read(&source).unwrap(), input);
    let sidecar: Value =
        serde_json::from_slice(&fs::read(clean["sidecar"].as_str().unwrap()).unwrap()).unwrap();
    assert_eq!(sidecar["duration_ms"], 11000);
    assert_eq!(sidecar["markers"].as_array().unwrap().len(), 2);
    assert_eq!(sidecar["markers"][1]["at_ms"], 5500);
    let later = job.operation(
        "export",
        json!({"source":source,"output":job.0.join("adjusted.wav"),
        "cuts":[{"start_ms":6000,"end_ms":16000}],"markers":[{"at_ms":18000,"label":"Return"}]}),
    );
    assert_eq!(later["duration_ms"], 12000);
    let markers = later["markers"].as_array().unwrap();
    assert_eq!(markers.last().unwrap()["at_ms"], 8000);
    assert_eq!(markers.last().unwrap()["label"], "Return");
    let again = job.run(&["--ad-breaks", "auto", &json!({"source":source}).to_string()]);
    assert!(!again.status.success());
    assert_eq!(actual, fs::read(target).unwrap());
}

#[test]
fn quiet_program_is_split_but_never_deleted_and_settings_are_overridable() {
    let job = Job::new("settings");
    let source = job.0.join("concert.wav");
    let bytes = fixture::recording(&source, false);
    let settings = job.ok(&["--settings-describe"]);
    let fields = settings.as_array().unwrap();
    for key in [
        "ad_breaks",
        "ad_breaks.silence_db",
        "ad_breaks.logo_percent",
        "ad_breaks.score",
    ] {
        assert!(fields.iter().any(|v| v["key"] == key), "{key}");
    }
    job.ok(&["--settings-set", "ad_breaks.silence_ms=1200"]);
    let muted = job.operation("analyze", json!({"source":source}));
    assert_eq!(muted["gaps"], json!([]));
    let sidecar = job.0.join("chapters.json");
    let markers = job.operation(
        "chapters",
        json!({"source":source,"output":sidecar,"silence_ms":500}),
    );
    assert_eq!(markers["breaks"], json!([]));
    assert_eq!(markers["markers"].as_array().unwrap().len(), 3);
    assert!(sidecar.is_file());
    let target = job.0.join("unchanged.wav");
    for invalid in [
        json!({"score":101}),
        json!({"typo":12}),
        json!({"max_ad_ms":1000}),
        json!({"cuts":[{"start_ms":1,"end_ms":100},{"start_ms":50,"end_ms":120}]}),
        json!({"cuts":[{"start_ms":0,"end_ms":22000}]}),
        json!({"cuts":[{"start_ms":5,"end_ms":800}],"markers":[{"at_ms":10,"label":"Gone"}]}),
    ] {
        let mut request = json!({"source":source,"output":target});
        request
            .as_object_mut()
            .unwrap()
            .extend(invalid.as_object().unwrap().clone());
        let out = job.run(&["--ad-breaks", "export", &request.to_string()]);
        assert!(!out.status.success(), "{request}");
        assert!(!target.exists());
    }
    let final_copy = job.operation(
        "auto",
        json!({"source":source,"output":target,"silence_ms":500}),
    );
    assert_eq!(final_copy["cuts"], json!([]));
    assert_eq!(fs::read(target).unwrap(), bytes);
}

#[test]
fn video_black_gaps_and_logo_loss_copy_exact_samples_and_embed_chapters() {
    let job = Job::new("movie");
    let source = job.0.join("source.mp4");
    let (w, h) = (80, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 4, 500);
    let chapters = [MarkerSpan {
        start_ms: 18000,
        end_ms: 22000,
        kind: MarkerKind::Chapter,
        label: "Finale".into(),
    }];
    let mut writer = Mp4Writer::create(
        &source,
        w as u32,
        h as u32,
        4,
        &MediaTags::default(),
        &chapters,
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    // Two separate sound tracks, with packet clocks that do not divide a
    // picture interval. Their payloads and descriptions must both survive.
    let audio = disc_library::media_pipeline::aac::AacEncoder::new(48000, 1, 96);
    let pcm: Vec<i16> = (0..1032 * 1024)
        .map(|i| if i % 64 < 32 { 2500 } else { -2500 })
        .collect();
    let packets = audio.encode_pcm(&pcm, 0);
    for language in [*b"eng", *b"fra"] {
        let id = writer.add_audio(mp4::AudioTrackSpec::aac(
            "Sound",
            language,
            48000,
            1,
            audio.audio_specific_config(),
        ));
        for packet in &packets {
            writer
                .write_audio_sample_with_duration(id, &packet.data, packet.samples_per_channel)
                .unwrap();
        }
    }
    let uv = vec![128; w * h / 4];
    for i in 0..88 {
        let black = matches!(i,20..=23|64..=67);
        let advert = (24..64).contains(&i);
        let mut y = vec![
            if black {
                16
            } else if advert {
                if i / 5 % 2 == 0 {
                    70
                } else {
                    190
                }
            } else {
                115
            };
            w * h
        ];
        if !black && !advert {
            for row in 0..12 {
                for col in 0..20 {
                    y[row * w + col] = if col % 2 == 0 { 220 } else { 40 };
                }
            }
        }
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250000, i % 2 == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    let result = job.operation("auto", json!({"source":source}));
    let cuts = result["cuts"].as_array().unwrap();
    assert_eq!(cuts.len(), 1, "{result}");
    let start = cuts[0]["start_ms"].as_u64().unwrap();
    let end = cuts[0]["end_ms"].as_u64().unwrap();
    assert!(
        (5000..6000).contains(&start) && (16000..17000).contains(&end),
        "{result}"
    );
    assert!(
        result["breaks"][0]["cues"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "logo"),
        "{result}"
    );
    let target = job.0.join("source.clean.mp4");
    let saved = disc_library::live_chapter_markers::read_chapters(&target).unwrap();
    assert!(
        saved
            .iter()
            .any(|c| c.label == "Finale" && c.start_ms == 18000 - (end - start)),
        "{saved:?}"
    );
    let original = mp4::read_tracks(&source).unwrap();
    let kept_tracks = mp4::read_tracks(&target).unwrap();
    assert_eq!(kept_tracks.len(), 3);
    let a = &original[0];
    let b = &kept_tracks[0];
    let mut reader = File::open(&source).unwrap();
    let mut edited = File::open(&target).unwrap();
    for (src, dst) in original[1..].iter().zip(&kept_tracks[1..]) {
        assert_eq!(src.language, dst.language);
        assert_eq!(src.aac_config(), dst.aac_config());
        let time = dst.duration_ticks * 1000 / u64::from(dst.timescale);
        assert!(time.abs_diff(22000 - (end - start)) <= 32);
        let first = (start * 48).div_ceil(1024) as usize;
        let count = src.sizes.len() - dst.sizes.len();
        for i in 0..dst.sizes.len() {
            let from = if i < first { i } else { i + count };
            assert_eq!(
                mp4::read_sample(&mut edited, dst, i).unwrap(),
                mp4::read_sample(&mut reader, src, from).unwrap()
            );
        }
    }
    let impossible = job.0.join("unsafe.mp4");
    let bad = job.run(&[
        "--ad-breaks",
        "export",
        &json!({"source":source,"output":impossible,"snap_ms":0,
        "cuts":[{"start_ms":2345,"end_ms":12543}]})
        .to_string(),
    ]);
    assert!(!bad.status.success() && !impossible.exists());
    assert_eq!(
        job.operation("analyze", json!({"source":target}))["audio"],
        true
    );
    let mut decoder = BaselineH264Decoder::from_avcc(&b.avcc_record).unwrap();
    let kept: Vec<_> = (0..88usize)
        .filter(|&i| !(start..end).contains(&(i as u64 * 250)))
        .collect();
    assert_eq!(b.sizes.len(), kept.len());
    for (j, i) in kept.into_iter().enumerate() {
        let frame = mp4::read_sample(&mut edited, b, j).unwrap();
        assert_eq!(frame, mp4::read_sample(&mut reader, a, i).unwrap());
        assert_eq!(b.sample_durations[j], a.sample_durations[i]);
        let decoded = decoder.decode_avcc_sample(&frame).unwrap();
        assert_eq!((decoded.width, decoded.height), (w, h));
    }
}

#[test]
fn tape_capture_exports_lossless_picture_blocks_and_rebased_manual_mark() {
    let job = Job::new("tape");
    let source = job.0.join("capture.m2v");
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 80,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    fs::write(&source, &bytes).unwrap();
    let out = job.0.join("kept.mkv");
    let result = job.operation(
        "export",
        json!({"source":source,"output":out,
        "cuts":[{"start_ms":400,"end_ms":1200}],"markers":[{"at_ms":1600,"label":"Closing"}]}),
    );
    let demux = disc_library::media_pipeline::mkv::read_mkv_media(&out).unwrap();
    assert_eq!(demux.tracks[0].codec_id, "V_FFV1");
    let reopened = job.operation("analyze", json!({"source":out}));
    assert_eq!(reopened["video"], true);
    assert_eq!(
        reopened["markers"].as_array().unwrap().last().unwrap()["label"],
        "Closing"
    );
    assert!(!demux.blocks.is_empty() && demux.blocks.len() < 80);
    let mut decoder = disc_library::media_pipeline::mpeg2::Mpeg2Reader::new();
    decoder.push(&bytes);
    decoder.finish();
    let seq = disc_library::media_pipeline::mpeg2::find_sequence_header(&bytes).unwrap();
    let start = result["cuts"][0]["start_ms"].as_u64().unwrap();
    let end = result["cuts"][0]["end_ms"].as_u64().unwrap();
    let mut packets = demux.blocks.iter();
    let mut index = 0;
    loop {
        let frames = decoder.next_pictures().unwrap();
        if frames.is_empty() {
            break;
        }
        for f in frames {
            let time = (index * 1000 * u64::from(seq.frame_rate_den)
                + u64::from(seq.frame_rate_num) / 2)
                / u64::from(seq.frame_rate_num);
            index += 1;
            if (start..end).contains(&time) {
                continue;
            }
            let block = packets.next().unwrap();
            assert!(block.keyframe);
            let planes = disc_library::media_pipeline::ffv1::decode_ffv1_frame(
                &demux.tracks[0].codec_private,
                &block.data,
                64,
                48,
            )
            .unwrap();
            assert_eq!(planes, (f.y, f.cb, f.cr));
        }
    }
    assert!(packets.next().is_none());
    // The general decoded path also yields a file the application can read.
    let rgb = job.0.join("pictures.mkv");
    job.operation("export", json!({"source":out,"output":rgb,"cuts":[]}));
    assert_eq!(
        job.operation("analyze", json!({"source":rgb}))["video"],
        true
    );
    assert_eq!(
        demux.chapters.last().unwrap().start_ms,
        result["markers"].as_array().unwrap().last().unwrap()["at_ms"]
            .as_u64()
            .unwrap()
    );
    assert_eq!(fs::read(source).unwrap(), bytes);
}

#[test]
fn television_transport_black_gap_splits_chapters_without_deleting_program() {
    let job = Job::new("transport");
    let source = job.0.join("broadcast.ts");
    // One MPEG-2 program with a one-second blackout. At three macroblock
    // rows the generator's four-row top and bottom bars cover the image.
    let mut pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0];
    for (frame_count, black) in [(90, false), (30, true), (90, false)] {
        let segment = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count,
            telecined: false,
            letterboxed: black,
            luma_level: 100,
        });
        pes.extend_from_slice(&segment[..segment.len() - 4]);
    }
    pes.extend([0, 0, 1, 0xb7]);
    let mut stream = Vec::new();
    let mut packet = |pid: u16, i: usize, bytes: &[u8]| {
        let mut p = [0xffu8; 188];
        p[0] = 0x47;
        p[1] = (pid >> 8) as u8 | if i == 0 { 0x40 } else { 0 };
        p[2] = pid as u8;
        p[3] = 0x30 | (i as u8 & 15);
        p[4] = (183 - bytes.len()) as u8;
        p[5] = 0;
        p[188 - bytes.len()..].copy_from_slice(bytes);
        stream.extend(p);
    };
    packet(
        0,
        0,
        &[0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0],
    );
    packet(
        256,
        0,
        &[
            0, 2, 0xb0, 18, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 2, 0xe1, 1, 0xf0, 0, 0, 0, 0, 0,
        ],
    );
    for (i, chunk) in pes.chunks(183).enumerate() {
        packet(257, i, chunk);
    }
    fs::write(&source, &stream).unwrap();
    let report = job.operation("auto", json!({"source":source}));
    assert_eq!(report["audio"], false);
    assert_eq!(report["cuts"], json!([]));
    assert_eq!(report["gaps"][0]["black"], true, "{report}");
    assert_eq!(report["markers"][1]["at_ms"], 3500);
    let delivery =
        disc_library::media_pipeline::mkv::read_mkv_media(&job.0.join("broadcast.clean.mkv"))
            .unwrap();
    assert_eq!(delivery.blocks.len(), 210);
    assert_eq!(delivery.chapters[1].start_ms, 3500);
    assert_eq!(fs::read(source).unwrap(), stream);
}
