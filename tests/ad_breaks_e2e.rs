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

#[test]
fn mp4_cuts_preserve_trim_and_timeshift_tx3g_and_vobsub_subtitles() {
    let job = Job::new("mp4-subs");
    let source = job.0.join("subtitled.mp4");
    let (w, h) = (80, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 4, 500);
    let mut writer = Mp4Writer::create(
        &source,
        w as u32,
        h as u32,
        4,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    let audio = disc_library::media_pipeline::aac::AacEncoder::new(48000, 1, 96);
    let pcm: Vec<i16> = (0..1032 * 1024)
        .map(|i| if i % 64 < 32 { 2500 } else { -2500 })
        .collect();
    let packets = audio.encode_pcm(&pcm, 0);
    let aid = writer.add_audio(mp4::AudioTrackSpec::aac(
        "English",
        *b"eng",
        48000,
        1,
        audio.audio_specific_config(),
    ));
    for packet in &packets {
        writer
            .write_audio_sample_with_duration(aid, &packet.data, packet.samples_per_channel)
            .unwrap();
    }
    let tx3g_sample = |text: &str| {
        let mut out = Vec::with_capacity(2 + text.len());
        out.extend_from_slice(&(text.len() as u16).to_be_bytes());
        out.extend_from_slice(text.as_bytes());
        out
    };
    let text_sub = writer.add_text_subtitle(mp4::SubtitleTrackSpec {
        name: "English CC".into(),
        language_iso639_2: *b"eng",
        width: w as u32,
        height: h as u32,
        palette_yuv: [0u8; 64],
        enabled: true,
    });
    // Cues: before cut, straddling cut start, inside cut, straddling cut end, after cut.
    writer.write_subtitle_sample(text_sub, 1000, 2000, &tx3g_sample("Before")).unwrap();
    writer.write_subtitle_sample(text_sub, 5000, 2000, &tx3g_sample("TrimStart")).unwrap();
    writer.write_subtitle_sample(text_sub, 8000, 4000, &tx3g_sample("CommercialAd")).unwrap();
    writer.write_subtitle_sample(text_sub, 15500, 2500, &tx3g_sample("TrimEnd")).unwrap();
    writer.write_subtitle_sample(text_sub, 18500, 2000, &tx3g_sample("After")).unwrap();

    let mut palette = [0u8; 64];
    palette[0..4].copy_from_slice(&[0x00, 0xEB, 0x80, 0x80]);
    let vob_sub = writer.add_subtitle(mp4::SubtitleTrackSpec {
        name: "French VobSub".into(),
        language_iso639_2: *b"fra",
        width: w as u32,
        height: h as u32,
        palette_yuv: palette,
        enabled: false,
    });
    let spu_before = vec![0x00, 0x0A, 0x00, 0x04, 0x01, 0x02, 0x03, 0x04, 0x05, 0xFF];
    let spu_ad = vec![0x00, 0x0A, 0x00, 0x04, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF];
    let spu_after = vec![0x00, 0x0A, 0x00, 0x04, 0x11, 0x22, 0x33, 0x44, 0x55, 0xFF];
    writer.write_subtitle_sample(vob_sub, 2000, 1500, &spu_before).unwrap();
    writer.write_subtitle_sample(vob_sub, 9000, 2000, &spu_ad).unwrap();
    writer.write_subtitle_sample(vob_sub, 19000, 1500, &spu_after).unwrap();

    let uv = vec![128; w * h / 4];
    for i in 0..88 {
        let y = vec![115; w * h];
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250000, i % 2 == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();

    let out = job.0.join("clean_subs.mp4");
    let resp = job.operation(
        "export",
        json!({"source":source,"output":out,"cuts":[{"start_ms":5500,"end_ms":16500}]}),
    );
    assert_eq!(resp["duration_ms"], 11000, "{resp}");

    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(tracks.len(), 4, "video + audio + 2 subtitle tracks must survive");
    let mut reader = File::open(&out).unwrap();

    // Verify tx3g timed-text track: intervals trimmed & time-shifted to the millisecond.
    let sub_tx = &tracks[2];
    assert!(sub_tx.is_subtitle() && sub_tx.codec == "tx3g");
    assert_eq!(sub_tx.language, *b"eng");
    let mut tx_cues = Vec::new();
    let mut cursor = 0u64;
    for i in 0..sub_tx.sizes.len() {
        let raw = mp4::read_sample(&mut reader, sub_tx, i).unwrap();
        let dur = u64::from(sub_tx.sample_durations[i]);
        if raw.len() >= 2 {
            let len = u16::from_be_bytes([raw[0], raw[1]]) as usize;
            if len > 0 {
                let txt = String::from_utf8(raw[2..2 + len].to_vec()).unwrap();
                tx_cues.push((cursor, cursor + dur, txt));
            }
        }
        cursor += dur;
    }
    assert_eq!(
        tx_cues,
        vec![
            (1000, 3000, "Before".to_string()),
            (5000, 5500, "TrimStart".to_string()),
            (5500, 7000, "TrimEnd".to_string()),
            (7500, 9500, "After".to_string()),
        ]
    );

    // Verify VobSub track: palette preserved, ad cue dropped, post-cut cue shifted by -11000ms.
    let sub_vob = &tracks[3];
    assert!(sub_vob.is_subtitle() && sub_vob.codec == "mp4s");
    assert_eq!(sub_vob.language, *b"fra");
    assert_eq!(sub_vob.audio_specific_config_raw, palette);
    let mut vob_cues = Vec::new();
    let mut vcursor = 0u64;
    for i in 0..sub_vob.sizes.len() {
        let raw = mp4::read_sample(&mut reader, sub_vob, i).unwrap();
        let dur = u64::from(sub_vob.sample_durations[i]);
        if raw != [0x00, 0x00] {
            vob_cues.push((vcursor, vcursor + dur, raw));
        }
        vcursor += dur;
    }
    assert_eq!(
        vob_cues,
        vec![
            (2000, 3500, spu_before),
            (8000, 9500, spu_after),
        ]
    );

    // Cutting out ALL subtitle cues must still succeed cleanly without dropping the track.
    let all_cut_out = job.0.join("all_subs_cut.mp4");
    job.operation(
        "export",
        json!({"source":source,"output":all_cut_out,"cuts":[{"start_ms":1000,"end_ms":21000}]}),
    );
    let cut_tracks = mp4::read_tracks(&all_cut_out).unwrap();
    assert_eq!(cut_tracks.len(), 4);
    let mut f2 = File::open(&all_cut_out).unwrap();
    for sub in &cut_tracks[2..] {
        assert_eq!(sub.sizes.len(), 1);
        assert_eq!(mp4::read_sample(&mut f2, sub, 0).unwrap(), vec![0x00, 0x00]);
    }
}

#[test]
fn mkv_cuts_preserve_trim_and_timeshift_text_and_pgs_subtitles() {
    use disc_library::media_pipeline::{
        ffv1::Ffv1Encoder,
        mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
    };
    let job = Job::new("mkv-subs");
    let source = job.0.join("subtitled.mkv");
    let (w, h) = (64usize, 48usize);
    let mut enc = Ffv1Encoder::new(w, h);
    let specs = vec![
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_FFV1".into(),
            codec_private: enc.codec_private.clone(),
            language: *b"und",
            name: "Picture".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: w as u32,
                height: h as u32,
                default_duration_ns: 250_000_000,
                colour: Default::default(),
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "S_TEXT/UTF8".into(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "English SRT".into(),
            default_track: false,
            kind: MkvTrackKind::Subtitle,
        },
        MkvTrackSpec {
            track_number: 3,
            codec_id: "S_HDMV/PGS".into(),
            codec_private: Vec::new(),
            language: *b"jpn",
            name: "Japanese PGS".into(),
            default_track: false,
            kind: MkvTrackKind::Subtitle,
        },
    ];
    let mut writer = MkvWriter::create(&source, "Test", &specs).unwrap();
    let y = vec![100u8; w * h];
    let uv = vec![128u8; (w / 2) * (h / 2)];
    let pkt = enc.encode_yuv420p(&y, &uv, &uv);
    // PGS Display Set helper: PCS with `num_objs` + END segment.
    let pgs_ds = |num_objs: u8, tag: u8| -> Vec<u8> {
        let mut pcs = vec![
            0x00, 0x40, 0x00, 0x30, 0x10, 0x00, tag, 0x80, 0x00, 0x00, num_objs,
        ];
        if num_objs > 0 {
            pcs.extend_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x10]);
        }
        let mut ds = Vec::new();
        ds.push(0x16);
        ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
        ds.extend_from_slice(&pcs);
        ds.extend_from_slice(&[0x80, 0x00, 0x00]);
        ds
    };
    let pgs_pre = pgs_ds(1, 1);
    let pgs_clear_in_cut = pgs_ds(0, 2);
    let pgs_ad = pgs_ds(1, 3);
    let pgs_clear_ad = pgs_ds(0, 4);
    let pgs_after = pgs_ds(1, 5);
    let pgs_clear_after = pgs_ds(0, 6);

    for i in 0..80u64 {
        let pts = i * 250;
        writer.write_block(1, pts, true, &pkt).unwrap();
        match pts {
            1000 => writer
                .write_block_with_duration(2, 1000, Some(2000), true, b"Intro")
                .unwrap(),
            4000 => {
                writer
                    .write_block_with_duration(2, 4000, Some(3000), true, b"StraddleStart")
                    .unwrap();
                writer.write_block(3, 4000, true, &pgs_pre).unwrap();
            }
            6000 => writer.write_block(3, 6000, true, &pgs_clear_in_cut).unwrap(),
            8000 => {
                writer
                    .write_block_with_duration(2, 8000, Some(3000), true, b"AdText")
                    .unwrap();
                writer.write_block(3, 8000, true, &pgs_ad).unwrap();
            }
            11000 => writer.write_block(3, 11000, true, &pgs_clear_ad).unwrap(),
            14000 => writer
                .write_block_with_duration(2, 14000, Some(3000), true, b"StraddleEnd")
                .unwrap(),
            17500 => {
                writer
                    .write_block_with_duration(2, 17500, Some(1500), true, b"Finale")
                    .unwrap();
                writer.write_block(3, 17500, true, &pgs_after).unwrap();
            }
            19000 => writer.write_block(3, 19000, true, &pgs_clear_after).unwrap(),
            _ => {}
        }
    }
    writer.finish(Some(20000)).unwrap();

    let out = job.0.join("clean.mkv");
    job.operation(
        "export",
        json!({"source":source,"output":out,"cuts":[{"start_ms":5000,"end_ms":15000}]}),
    );
    let demux = mkv::read_mkv_media(&out).unwrap();
    let sub_tracks: Vec<_> = demux.tracks.iter().filter(|t| t.track_type == 17).collect();
    assert_eq!(sub_tracks.len(), 2, "both MKV subtitle tracks must be preserved");
    assert_eq!(sub_tracks[0].codec_id, "S_TEXT/UTF8");
    assert_eq!(sub_tracks[0].language, *b"eng");
    assert_eq!(sub_tracks[1].codec_id, "S_HDMV/PGS");
    assert_eq!(sub_tracks[1].language, *b"jpn");

    let text_blocks: Vec<_> = demux
        .blocks
        .iter()
        .filter(|b| b.track_number == sub_tracks[0].track_number)
        .map(|b| {
            (
                b.pts_ms,
                b.duration_ms,
                String::from_utf8(b.data.clone()).unwrap(),
            )
        })
        .collect();
    assert_eq!(
        text_blocks,
        vec![
            (1000, Some(2000), "Intro".to_string()),
            (4000, Some(1000), "StraddleStart".to_string()),
            (5000, Some(2000), "StraddleEnd".to_string()),
            (7500, Some(1500), "Finale".to_string()),
        ]
    );

    let pgs_blocks: Vec<_> = demux
        .blocks
        .iter()
        .filter(|b| b.track_number == sub_tracks[1].track_number)
        .map(|b| (b.pts_ms, b.data.clone()))
        .collect();
    assert_eq!(
        pgs_blocks,
        vec![
            (4000, pgs_pre),
            (5000, pgs_clear_ad),
            (7500, pgs_after),
            (9000, pgs_clear_after),
        ],
        "PGS pre-cut cue must clear at cut boundary 5000ms, ad cue must drop, post-cut cue must shift by -10000ms"
    );
}

#[test]
fn mp4_elst_edit_lists_recompute_accurately_without_av_desync() {
    let job = Job::new("mp4-elst");
    let (w, h) = (80, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let audio = disc_library::media_pipeline::aac::AacEncoder::new(48000, 1, 96);
    let pcm: Vec<i16> = (0..1032 * 1024)
        .map(|i| if i % 64 < 32 { 2500 } else { -2500 })
        .collect();
    let packets = audio.encode_pcm(&pcm, 0);

    let write_movie = |path: &std::path::Path,
                       video_delay_ms: u64,
                       audio_lead_ms: u64,
                       audio_media_start: u64| {
        let mut enc = RealH264Encoder::new(w, h, 4, 500);
        let mut writer =
            Mp4Writer::create(path, w as u32, h as u32, 4, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(enc.avcc_record());
        if video_delay_ms > 0 {
            writer.set_video_delay_ms(video_delay_ms).unwrap();
        }
        let aid = writer.add_audio(mp4::AudioTrackSpec::aac(
            "Main",
            *b"eng",
            48000,
            1,
            audio.audio_specific_config(),
        ));
        if audio_lead_ms > 0 {
            writer.set_audio_lead_ms(aid, audio_lead_ms);
        }
        if audio_media_start > 0 {
            writer.set_audio_media_start(aid, audio_media_start).unwrap();
        }
        for packet in &packets {
            writer
                .write_audio_sample_with_duration(aid, &packet.data, packet.samples_per_channel)
                .unwrap();
        }
        let uv = vec![128; w * h / 4];
        for i in 0..88 {
            let y = vec![115; w * h];
            let (sample, _) =
                enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250000, i % 2 == 0);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
        writer.finish().unwrap();
    };

    // Case 1: Audio has 500ms elst empty-edit delay.
    let lead_src = job.0.join("lead500.mp4");
    write_movie(&lead_src, 0, 500, 0);

    // 1a: Leading cut [0, 5000) + second cut [10000, 15000) must clear the old 500ms
    // delay AND not leak a 500ms error into the second cut.
    let lead_cut = job.0.join("lead500_cut.mp4");
    job.operation(
        "export",
        json!({"source":lead_src,"output":lead_cut,
            "cuts":[{"start_ms":0,"end_ms":5000},{"start_ms":10000,"end_ms":15000}]}),
    );
    let tracks = mp4::read_tracks(&lead_cut).unwrap();
    let (mclock, edits) = mp4::read_track_edits(&lead_cut).unwrap();
    let (a_start, a_delay_ticks) = edits[1];
    let a_delay_ms = a_delay_ticks * 1000 / mclock;
    assert!(
        a_delay_ms <= 25 && a_start < 1024,
        "stale 500ms elst delay must be cleared on leading cut: media_start={a_start}, delay_ms={a_delay_ms}"
    );
    let v_dur_ms = tracks[0].duration_ticks * 1000 / u64::from(tracks[0].timescale);
    let a_play_ms = (tracks[1].duration_ticks - a_start) * 1000 / u64::from(tracks[1].timescale)
        + a_delay_ms;
    // Original audio ran 500ms..22512ms (ending ~512ms past 22000ms video), so after
    // removing 10000ms from both tracks, audio end must stay ~512ms past video (not 1012ms or 12ms!).
    assert!(
        v_dur_ms == 12000 && a_play_ms.abs_diff(12512) <= 32,
        "A/V duration mismatch after dual cut on 500ms-lead source: v={v_dur_ms}ms a={a_play_ms}ms"
    );

    // 1b: Partial cut [0, 500) shorter than 1000ms audio lead shrinks elst delay to 500ms.
    let lead1000_src = job.0.join("lead1000.mp4");
    write_movie(&lead1000_src, 0, 1000, 0);
    let partial_cut = job.0.join("lead1000_partial.mp4");
    job.operation(
        "export",
        json!({"source":lead1000_src,"output":partial_cut,"cuts":[{"start_ms":0,"end_ms":500}]}),
    );
    let (mclock2, edits2) = mp4::read_track_edits(&partial_cut).unwrap();
    assert_eq!(edits2[1].0, 0);
    assert_eq!(
        edits2[1].1 * 1000 / mclock2,
        500,
        "1000ms elst delay minus 500ms leading cut must become 500ms"
    );

    // Case 2: Audio has 500ms elst media_start (24000 ticks at 48kHz).
    let trim_src = job.0.join("trim500.mp4");
    write_movie(&trim_src, 0, 0, 24000);

    // 2a: Leading cut [0, 5000) drops the pre-roll + first 5s; elst media_start must NOT
    // re-apply 24000 ticks (which would drop an extra 500ms and desync by 500ms).
    let trim_lead = job.0.join("trim500_lead.mp4");
    job.operation(
        "export",
        json!({"source":trim_src,"output":trim_lead,"cuts":[{"start_ms":0,"end_ms":5000}]}),
    );
    let t_tracks = mp4::read_tracks(&trim_lead).unwrap();
    let (tmclock, tedits) = mp4::read_track_edits(&trim_lead).unwrap();
    let (ta_start, ta_delay) = tedits[1];
    let ta_delay_ms = ta_delay * 1000 / tmclock;
    assert!(
        ta_start < 1024 && ta_delay_ms <= 25,
        "stale 24000-tick media_start must be cleared on leading cut: start={ta_start}, delay_ms={ta_delay_ms}"
    );
    let ta_play_ms =
        (t_tracks[1].duration_ticks - ta_start) * 1000 / u64::from(t_tracks[1].timescale)
            + ta_delay_ms;
    // Original audio playable length was 22016 - 500 = 21516ms; minus 5000ms cut = 16516ms.
    assert!(
        ta_play_ms.abs_diff(16516) <= 32,
        "audio playable duration after 500ms media_start + 5s leading cut must be ~16516ms, got {ta_play_ms}ms"
    );

    // 2b: Mid-movie cut [5000, 15000) keeps sample 0, so elst media_start=24000 stays intact.
    let trim_mid = job.0.join("trim500_mid.mp4");
    job.operation(
        "export",
        json!({"source":trim_src,"output":trim_mid,"cuts":[{"start_ms":5000,"end_ms":15000}]}),
    );
    let (_, mid_edits) = mp4::read_track_edits(&trim_mid).unwrap();
    assert_eq!(mid_edits[1], (24000, 0));

    // Case 3: Video has 500ms presentation delay via set_video_delay_ms(500).
    let vdel_src = job.0.join("vdelay500.mp4");
    write_movie(&vdel_src, 500, 0, 0);
    let vdel_cut = job.0.join("vdelay500_lead.mp4");
    job.operation(
        "export",
        json!({"source":vdel_src,"output":vdel_cut,"cuts":[{"start_ms":0,"end_ms":5000}]}),
    );
    let v_tracks = mp4::read_tracks(&vdel_cut).unwrap();
    let (vmclock, vedits) = mp4::read_track_edits(&vdel_cut).unwrap();
    // Video kept[0] was at original 5000ms (dts=4500ms, ctts=+500ms); elst must cancel ctts
    // so output frame 0 displays at 0ms (not +500ms!).
    let v_ctts0 = v_tracks[0].composition_offsets.first().copied().unwrap_or(0) as i64;
    let v_first_pts_ticks =
        (vedits[0].1 as i64 * i64::from(v_tracks[0].timescale) / vmclock as i64) + v_ctts0
            - vedits[0].0 as i64;
    assert_eq!(
        v_first_pts_ticks, 0,
        "output video frame 0 must display at 0ms after leading cut, got {v_first_pts_ticks} ticks"
    );
    let v_reanalyze = job.operation("analyze", json!({"source":vdel_cut}));
    assert_eq!(v_reanalyze["duration_ms"], 17500);
}

#[test]
fn multi_gap_commercial_pod_exceeding_six_gaps_is_detected_and_cut() {
    let job = Job::new("multigap-pod");
    let source = job.0.join("pod.wav");
    // 10s program, 9 x 9s commercials separated by 10 x 1s silence gaps (91s pod, 10 gaps),
    // then 10s returning program -> total 111s.
    let sr = 8000u32;
    let total_s = 111u32;
    let frames = total_s * sr;
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + frames * 4).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes());
    wav.extend(2u16.to_le_bytes());
    wav.extend(sr.to_le_bytes());
    wav.extend((sr * 4).to_le_bytes());
    wav.extend(4u16.to_le_bytes());
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend((frames * 4).to_le_bytes());
    for i in 0..frames {
        let s = i / sr;
        let is_gap = s >= 10 && s <= 100 && (s - 10) % 10 == 0;
        let is_ad = (10..100).contains(&s) && !is_gap;
        let sample: i16 = if is_gap {
            0
        } else if is_ad {
            if i % 4 < 2 { 20000 } else { -20000 }
        } else if i % 64 < 32 {
            2500
        } else {
            -2500
        };
        wav.extend(sample.to_le_bytes());
        wav.extend((-sample).to_le_bytes());
    }
    fs::write(&source, &wav).unwrap();

    let result = job.operation("auto", json!({"source":source}));
    assert_eq!(result["gaps"].as_array().unwrap().len(), 10, "{result}");
    assert_eq!(
        result["cuts"],
        json!([{"start_ms":10500,"end_ms":100500}]),
        "entire 10-gap commercial pod must be removed without dropping past 6 gaps: {result}"
    );
    assert_eq!(result["duration_ms"], 21000);
}

#[test]
fn transport_stream_pgs_subtitles_are_preserved_and_shifted_across_cuts() {
    let job = Job::new("ts-pgs-subs");
    let source = job.0.join("broadcast_pgs.ts");
    let segment = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 150,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    let make_pes = |stream_id: u8, pts_90k: u64, body: &[u8]| -> Vec<u8> {
        let mut pes = Vec::with_capacity(14 + body.len());
        pes.extend_from_slice(&[0, 0, 1, stream_id, 0, 0, 0x80, 0x80, 5]);
        pes.push(0x21 | (((pts_90k >> 30) as u8 & 0x07) << 1));
        pes.push((pts_90k >> 22) as u8);
        pes.push(0x01 | (((pts_90k >> 15) as u8 & 0x7F) << 1));
        pes.push((pts_90k >> 7) as u8);
        pes.push(0x01 | (((pts_90k as u8) & 0x7F) << 1));
        pes.extend_from_slice(body);
        pes
    };
    let pgs_ds = |num_objs: u8, tag: u8| -> Vec<u8> {
        let mut pcs = vec![
            0x00, 0x40, 0x00, 0x30, 0x10, 0x00, tag, 0x80, 0x00, 0x00, num_objs,
        ];
        if num_objs > 0 {
            pcs.extend_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x10]);
        }
        let mut ds = Vec::new();
        ds.push(0x16);
        ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
        ds.extend_from_slice(&pcs);
        ds.extend_from_slice(&[0x80, 0x00, 0x00]);
        ds
    };
    let mut stream = Vec::new();
    let mut cc = [0u8; 4096];
    let mut emit_ts = |pid: u16, payload: &[u8]| {
        for (i, chunk) in payload.chunks(183).enumerate() {
            let mut p = [0xffu8; 188];
            p[0] = 0x47;
            p[1] = (pid >> 8) as u8 | if i == 0 { 0x40 } else { 0 };
            p[2] = pid as u8;
            let c = cc[pid as usize] & 15;
            cc[pid as usize] = cc[pid as usize].wrapping_add(1);
            let pad = 184 - chunk.len();
            if pad == 0 {
                p[3] = 0x10 | c;
                p[4..].copy_from_slice(chunk);
            } else {
                p[3] = 0x30 | c;
                p[4] = (pad - 1) as u8;
                if pad > 1 {
                    p[5] = 0;
                }
                p[188 - chunk.len()..].copy_from_slice(chunk);
            }
            stream.extend(p);
        }
    };
    // PAT -> PMT PID 0x0100
    emit_ts(
        0,
        &[0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0],
    );
    // PMT -> MPEG-2 Video PID 0x0101 + HDMV PGS Subtitle (0x90) PID 0x0102 (eng)
    let mut sec = vec![
        0x02, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0xE1, 0x01, 0xF0, 0x00,
        0x02, 0xE1, 0x01, 0xF0, 0x00,
        0x90, 0xE1, 0x02, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00,
        0, 0, 0, 0,
    ];
    let slen = (sec.len() - 3) as u16;
    sec[1] = 0xB0 | ((slen >> 8) as u8 & 0x0F);
    sec[2] = slen as u8;
    let mut pmt = vec![0u8];
    pmt.extend_from_slice(&sec);
    emit_ts(0x0100, &pmt);

    let vpes = make_pes(0xE0, 90_000, &segment);
    emit_ts(0x0101, &vpes);
    let ds_before = pgs_ds(1, 1);
    let ds_clear = pgs_ds(0, 2);
    let ds_in_cut = pgs_ds(1, 3);
    let ds_clear_in_cut = pgs_ds(0, 4);
    let ds_after = pgs_ds(1, 5);
    // Origin PTS is 90_000 (1000ms): emit cues at +500ms, +1000ms (clear),
    // +2000ms..+3000ms (entirely inside cut), +4000ms (after cut).
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 500 * 90, &ds_before));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 1000 * 90, &ds_clear));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 2000 * 90, &ds_in_cut));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 3000 * 90, &ds_clear_in_cut));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 4000 * 90, &ds_after));
    fs::write(&source, &stream).unwrap();

    let out = job.0.join("cut_pgs.mkv");
    let resp = job.operation(
        "export",
        json!({"source":source,"output":out,"cuts":[{"start_ms":1500,"end_ms":3500}]}),
    );
    let cut_len = resp["cuts"][0]["end_ms"].as_u64().unwrap()
        - resp["cuts"][0]["start_ms"].as_u64().unwrap();
    let demux = disc_library::media_pipeline::mkv::read_mkv_media(&out).unwrap();
    let sub = demux
        .tracks
        .iter()
        .find(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
        .expect("transport stream PGS subtitle track must be preserved in MKV export");
    assert_eq!(sub.language, *b"eng");
    let sub_blocks: Vec<_> = demux
        .blocks
        .iter()
        .filter(|b| b.track_number == sub.track_number)
        .map(|b| (b.pts_ms, b.data.clone()))
        .collect();
    assert_eq!(
        sub_blocks,
        vec![
            (500, ds_before),
            (1000, ds_clear),
            (4000 - cut_len, ds_after),
        ]
    );
}

#[test]
fn transport_stream_split_and_late_psi_pgs_subtitles_survive_export() {
    let job = Job::new("ts-late-split-pgs");
    let source = job.0.join("late_split_pgs.ts");
    let segment = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 150,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    let make_pes = |stream_id: u8, pts_90k: u64, body: &[u8]| -> Vec<u8> {
        let mut pes = Vec::with_capacity(14 + body.len());
        pes.extend_from_slice(&[0, 0, 1, stream_id, 0, 0, 0x80, 0x80, 5]);
        pes.push(0x21 | (((pts_90k >> 30) as u8 & 0x07) << 1));
        pes.push((pts_90k >> 22) as u8);
        pes.push(0x01 | (((pts_90k >> 15) as u8 & 0x7F) << 1));
        pes.push((pts_90k >> 7) as u8);
        pes.push(0x01 | (((pts_90k as u8) & 0x7F) << 1));
        pes.extend_from_slice(body);
        pes
    };
    let pgs_ds = |num_objs: u8, tag: u8| -> Vec<u8> {
        let mut pcs = vec![
            0x00, 0x40, 0x00, 0x30, 0x10, 0x00, tag, 0x80, 0x00, 0x00, num_objs,
        ];
        if num_objs > 0 {
            pcs.extend_from_slice(&[0x00, 0x01, 0x00, 0x00, 0x00, 0x10, 0x00, 0x10]);
        }
        let mut ds = Vec::new();
        ds.push(0x16);
        ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
        ds.extend_from_slice(&pcs);
        ds.extend_from_slice(&[0x80, 0x00, 0x00]);
        ds
    };
    let mut stream = Vec::with_capacity(9 * 1024 * 1024);
    // Place > 8 MiB of leading null TS packets (PID 0x1FFF) before PAT and split PMT.
    let mut null_pkt = [0xffu8; 188];
    null_pkt[0] = 0x47;
    null_pkt[1] = 0x1F;
    null_pkt[2] = 0xFF;
    null_pkt[3] = 0x10;
    for _ in 0..46_000 {
        stream.extend_from_slice(&null_pkt);
    }

    let mut cc = [0u8; 4096];
    let mut emit_ts = |pid: u16, payload: &[u8]| {
        for (i, chunk) in payload.chunks(184).enumerate() {
            let mut p = [0xffu8; 188];
            p[0] = 0x47;
            p[1] = ((pid >> 8) as u8 & 0x1F) | if i == 0 { 0x40 } else { 0 };
            p[2] = pid as u8;
            let c = cc[pid as usize] & 15;
            cc[pid as usize] = cc[pid as usize].wrapping_add(1);
            let pad = 184 - chunk.len();
            if pad == 0 {
                p[3] = 0x10 | c;
                p[4..].copy_from_slice(chunk);
            } else {
                p[3] = 0x30 | c;
                p[4] = (pad - 1) as u8;
                if pad > 1 {
                    p[5] = 0;
                }
                p[188 - chunk.len()..].copy_from_slice(chunk);
            }
            stream.extend_from_slice(&p);
        }
    };

    // PAT -> PMT PID 0x0100
    emit_ts(
        0,
        &[0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0],
    );
    // Multi-packet (>200 byte) PMT spanning 2 TS packets with continuation support
    let mut prog_desc = Vec::new();
    for _ in 0..8 {
        prog_desc.push(0x05);
        prog_desc.push(20);
        prog_desc.extend_from_slice(b"HDMV0123456789ABCDEF");
    }
    let info_len = prog_desc.len() as u16;
    let mut sec = vec![
        0x02,
        0xB0,
        0x00,
        0x00,
        0x01,
        0xC1,
        0x00,
        0x00,
        0xE1,
        0x01,
        0xF0 | ((info_len >> 8) as u8 & 0x0F),
        info_len as u8,
    ];
    sec.extend_from_slice(&prog_desc);
    sec.extend_from_slice(&[
        0x02, 0xE1, 0x01, 0xF0, 0x00,
        0x90, 0xE1, 0x02, 0xF0, 0x06, 0x0A, 0x04, b'f', b'r', b'a', 0x00,
        0, 0, 0, 0,
    ]);
    let slen = (sec.len() - 3) as u16;
    sec[1] = 0xB0 | ((slen >> 8) as u8 & 0x0F);
    sec[2] = slen as u8;
    let mut pmt = vec![0u8];
    pmt.extend_from_slice(&sec);
    emit_ts(0x0100, &pmt);

    emit_ts(0x0101, &make_pes(0xE0, 90_000, &segment));
    let ds_before = pgs_ds(1, 1);
    let ds_clear = pgs_ds(0, 2);
    let ds_after = pgs_ds(1, 3);
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 500 * 90, &ds_before));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 1000 * 90, &ds_clear));
    emit_ts(0x0102, &make_pes(0xBD, 90_000 + 4000 * 90, &ds_after));
    fs::write(&source, &stream).unwrap();

    let out = job.0.join("late_split_cut.mkv");
    let resp = job.operation(
        "export",
        json!({"source":source,"output":out,"cuts":[{"start_ms":1500,"end_ms":3500}]}),
    );
    let cut_len = resp["cuts"][0]["end_ms"].as_u64().unwrap()
        - resp["cuts"][0]["start_ms"].as_u64().unwrap();
    let demux = disc_library::media_pipeline::mkv::read_mkv_media(&out).unwrap();
    let sub = demux
        .tracks
        .iter()
        .find(|t| t.track_type == 17 && t.codec_id == "S_HDMV/PGS")
        .expect("late/split PSI PGS subtitle track must be discovered and preserved");
    assert_eq!(sub.language, *b"fra");
    let sub_blocks: Vec<_> = demux
        .blocks
        .iter()
        .filter(|b| b.track_number == sub.track_number)
        .map(|b| (b.pts_ms, b.data.clone()))
        .collect();
    assert_eq!(
        sub_blocks,
        vec![
            (500, ds_before),
            (1000, ds_clear),
            (4000 - cut_len, ds_after),
        ]
    );
}

#[test]
fn corrupt_transport_pgs_subtitle_stream_surfaces_error_instead_of_silently_omitting() {
    let job = Job::new("ts-corrupt-pgs");
    let source = job.0.join("corrupt_pgs.ts");
    let segment = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 90,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    let make_pes = |stream_id: u8, pts_90k: u64, body: &[u8]| -> Vec<u8> {
        let mut pes = Vec::with_capacity(14 + body.len());
        pes.extend_from_slice(&[0, 0, 1, stream_id, 0, 0, 0x80, 0x80, 5]);
        pes.push(0x21 | (((pts_90k >> 30) as u8 & 0x07) << 1));
        pes.push((pts_90k >> 22) as u8);
        pes.push(0x01 | (((pts_90k >> 15) as u8 & 0x7F) << 1));
        pes.push((pts_90k >> 7) as u8);
        pes.push(0x01 | (((pts_90k as u8) & 0x7F) << 1));
        pes.extend_from_slice(body);
        pes
    };
    let mut stream = Vec::new();
    let mut cc = [0u8; 4096];
    let mut emit_ts = |pid: u16, payload: &[u8]| {
        for (i, chunk) in payload.chunks(183).enumerate() {
            let mut p = [0xffu8; 188];
            p[0] = 0x47;
            p[1] = (pid >> 8) as u8 | if i == 0 { 0x40 } else { 0 };
            p[2] = pid as u8;
            let c = cc[pid as usize] & 15;
            cc[pid as usize] = cc[pid as usize].wrapping_add(1);
            let pad = 184 - chunk.len();
            if pad == 0 {
                p[3] = 0x10 | c;
                p[4..].copy_from_slice(chunk);
            } else {
                p[3] = 0x30 | c;
                p[4] = (pad - 1) as u8;
                if pad > 1 {
                    p[5] = 0;
                }
                p[188 - chunk.len()..].copy_from_slice(chunk);
            }
            stream.extend(p);
        }
    };
    emit_ts(
        0,
        &[0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0],
    );
    let mut sec = vec![
        0x02, 0xB0, 0x00, 0x00, 0x01, 0xC1, 0x00, 0x00, 0xE1, 0x01, 0xF0, 0x00,
        0x02, 0xE1, 0x01, 0xF0, 0x00,
        0x90, 0xE1, 0x02, 0xF0, 0x06, 0x0A, 0x04, b'e', b'n', b'g', 0x00,
        0, 0, 0, 0,
    ];
    let slen = (sec.len() - 3) as u16;
    sec[1] = 0xB0 | ((slen >> 8) as u8 & 0x0F);
    sec[2] = slen as u8;
    let mut pmt = vec![0u8];
    pmt.extend_from_slice(&sec);
    emit_ts(0x0100, &pmt);
    emit_ts(0x0101, &make_pes(0xE0, 90_000, &segment));
    // Valid PES framing carrying a corrupt/truncated PGS segment so footage::read
    // succeeds while read_transport_subtitles must surface the PGS error.
    emit_ts(
        0x0102,
        &make_pes(0xBD, 90_000 + 500 * 90, &[0x16, 0x00, 0x40, 0x00, 0x40]),
    );
    fs::write(&source, &stream).unwrap();

    let out = job.0.join("must_not_exist.mkv");
    let res = job.run(&[
        "--ad-breaks",
        "export",
        &json!({"source":source,"output":out,"cuts":[{"start_ms":500,"end_ms":1500}]}).to_string(),
    ]);
    assert!(
        !res.status.success(),
        "corrupt PGS subtitle stream must fail instead of silently omitting subtitles"
    );
    assert!(!out.exists(), "output file must not be written on subtitle error");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        stderr.contains("PGS"),
        "error output should mention PGS subtitle failure, got: {stderr}"
    );
}

#[test]
fn ad_break_beyond_3600000_ms_is_accepted_and_detected_e2e() {
    let job = Job::new("long-ad-break");
    // Verify settings registry accepts max_ad_ms > 3,600,000 ms and 0 (unlimited) with clean audit.
    job.ok(&["--settings-set", "ad_breaks.max_ad_ms=7200000"]);
    assert_eq!(
        job.ok(&["--settings-get", "ad_breaks.max_ad_ms"])["value"],
        json!(7200000)
    );
    job.ok(&["--settings-set", "ad_breaks.max_ad_ms=0"]);
    assert_eq!(
        job.ok(&["--settings-get", "ad_breaks.max_ad_ms"])["value"],
        json!(0)
    );
    assert!(
        disc_library::settings_registry::SettingsRegistry::new()
            .audit()
            .is_empty(),
        "settings audit must stay clean"
    );

    // Synthesize a 62-minute (3,722,000 ms) mono 16-bit WAV at 1280 Hz (~9.5 MB)
    // containing a 3,661,000 ms (> 3,600,000 ms) commercial break between two 1s silence gaps.
    let source = job.0.join("long_break.wav");
    let sr = 1280u32;
    let total_s = 3722u32;
    let frames = total_s * sr;
    let data_bytes = frames * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for s in 0..total_s {
        let is_gap = s == 30 || s == 3691;
        let is_ad = (31..3691).contains(&s);
        for i in 0..sr {
            let sample: i16 = if is_gap {
                0
            } else if is_ad {
                if i % 4 < 2 { 22000 } else { -22000 }
            } else if i % 64 < 32 {
                2500
            } else {
                -2500
            };
            wav.extend_from_slice(&sample.to_le_bytes());
        }
    }
    fs::write(&source, &wav).unwrap();

    // Default uncapped max_ad_ms (0) detects the > 3,600,000 ms commercial break.
    let scan = job.operation("analyze", json!({"source":source}));
    assert_eq!(
        scan["proposed_cuts"],
        json!([{"start_ms":30500,"end_ms":3691500}]),
        "ad break beyond 3,600,000 ms must be detected: {scan}"
    );

    // Explicit max_ad_ms > 3,600,000 ms also succeeds and detects the same break.
    let explicit = job.operation(
        "analyze",
        json!({"source":source,"max_ad_ms":4500000}),
    );
    assert_eq!(
        explicit["proposed_cuts"],
        json!([{"start_ms":30500,"end_ms":3691500}]),
        "explicit max_ad_ms beyond 3,600,000 ms must be accepted and honored: {explicit}"
    );
}

#[test]
fn mp4_final_cut_ending_at_video_duration_preserves_longer_audio_tail() {
    let job = Job::new("mp4-audio-tail");
    let source = job.0.join("long_tail.mp4");
    let (w, h) = (80, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 4, 500);
    let mut writer = Mp4Writer::create(
        &source,
        w as u32,
        h as u32,
        4,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());

    // Video: 88 frames @ 4 fps = 22,000 ms.
    // Audio: 1172 AAC packets @ 48 kHz (1024 samples/packet) = ~25,003 ms
    // (~3,003 ms audio tail extending beyond the 22,000 ms video duration).
    let audio = disc_library::media_pipeline::aac::AacEncoder::new(48000, 1, 96);
    let total_packets = 1172usize;
    let pcm: Vec<i16> = (0..total_packets * 1024)
        .map(|i| {
            let ms = i * 1000 / 48000;
            if ms < 16000 {
                if i % 64 < 32 { 2500 } else { -2500 }
            } else if ms < 22000 {
                0
            } else if i % 16 < 8 {
                12000
            } else {
                -12000
            }
        })
        .collect();
    let packets = audio.encode_pcm(&pcm, 0);
    assert_eq!(packets.len(), total_packets);
    let aid = writer.add_audio(mp4::AudioTrackSpec::aac(
        "Main",
        *b"eng",
        48000,
        1,
        audio.audio_specific_config(),
    ));
    for packet in &packets {
        writer
            .write_audio_sample_with_duration(aid, &packet.data, packet.samples_per_channel)
            .unwrap();
    }
    let uv = vec![128; w * h / 4];
    for i in 0..88 {
        let y = vec![if i < 64 { 115 } else { 40 }; w * h];
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250000, i % 2 == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();

    // Cut the final 6 seconds of video: half-open [16000, 22000).
    // Audio beyond 22000 ms is outside [16000, 22000) and must be preserved.
    let out = job.0.join("long_tail.clean.mp4");
    let resp = job.operation(
        "export",
        json!({"source": source, "output": out, "cuts": [{"start_ms": 16000, "end_ms": 22000}]}),
    );
    assert_eq!(resp["source_ms"], 22000, "{resp}");
    assert_eq!(resp["duration_ms"], 16000, "{resp}");

    let src_tracks = mp4::read_tracks(&source).unwrap();
    let dst_tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(dst_tracks.len(), 2);

    let (src_v, dst_v) = (&src_tracks[0], &dst_tracks[0]);
    let (src_a, dst_a) = (&src_tracks[1], &dst_tracks[1]);

    // Video trimmed to 64 frames (16,000 ms), decodable and byte-exact.
    assert_eq!(dst_v.sizes.len(), 64);
    let v_dur_ms = dst_v.duration_ticks * 1000 / u64::from(dst_v.timescale);
    assert_eq!(v_dur_ms, 16000);
    let mut src_file = File::open(&source).unwrap();
    let mut dst_file = File::open(&out).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&dst_v.avcc_record).unwrap();
    for i in 0..64 {
        let frame = mp4::read_sample(&mut dst_file, dst_v, i).unwrap();
        assert_eq!(frame, mp4::read_sample(&mut src_file, src_v, i).unwrap());
        let decoded = decoder.decode_avcc_sample(&frame).unwrap();
        assert_eq!((decoded.width, decoded.height), (w, h));
    }

    // Audio preserves 0..16000 ms (750 packets) plus the ~3003 ms tail past 22000 ms (~140 packets).
    let src_a_ms = src_a.duration_ticks * 1000 / u64::from(src_a.timescale);
    let dst_a_ms = dst_a.duration_ticks * 1000 / u64::from(dst_a.timescale);
    assert!(
        dst_a_ms.abs_diff(src_a_ms - 6000) <= 32,
        "final cut ending at video duration must preserve ~3s audio tail: src_a={src_a_ms}ms dst_a={dst_a_ms}ms"
    );
    let pre_count = (16000usize * 48).div_ceil(1024); // 750 exact packets at 16,000 ms
    let tail_count = dst_a.sizes.len() - pre_count;
    assert!(
        tail_count >= 138,
        "expected ~140 tail AAC packets beyond 22000ms, got {tail_count} (total={})",
        dst_a.sizes.len()
    );
    for i in 0..pre_count {
        assert_eq!(
            mp4::read_sample(&mut dst_file, dst_a, i).unwrap(),
            mp4::read_sample(&mut src_file, src_a, i).unwrap(),
            "pre-cut audio sample {i} mismatch"
        );
    }
    let tail_src_start = src_a.sizes.len() - tail_count;
    for j in 0..tail_count {
        assert_eq!(
            mp4::read_sample(&mut dst_file, dst_a, pre_count + j).unwrap(),
            mp4::read_sample(&mut src_file, src_a, tail_src_start + j).unwrap(),
            "post-video audio tail sample {j} mismatch"
        );
    }

    // Also verify audio extending past video duration via elst lead delay survives a final cut.
    let lead_src = job.0.join("lead_tail.mp4");
    let mut enc2 = RealH264Encoder::new(w, h, 4, 500);
    let mut writer2 = Mp4Writer::create(
        &lead_src,
        w as u32,
        h as u32,
        4,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer2.set_video_config(enc2.avcc_record());
    let aid2 = writer2.add_audio(mp4::AudioTrackSpec::aac(
        "Lead",
        *b"eng",
        48000,
        1,
        audio.audio_specific_config(),
    ));
    writer2.set_audio_lead_ms(aid2, 500);
    for packet in &packets[..1032] {
        writer2
            .write_audio_sample_with_duration(aid2, &packet.data, packet.samples_per_channel)
            .unwrap();
    }
    for i in 0..88 {
        let y = vec![115; w * h];
        let (sample, _) = enc2.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250000, i % 2 == 0);
        writer2
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer2.finish().unwrap();

    let lead_out = job.0.join("lead_tail.clean.mp4");
    job.operation(
        "export",
        json!({"source": lead_src, "output": lead_out, "cuts": [{"start_ms": 16000, "end_ms": 22000}]}),
    );
    let lead_tracks = mp4::read_tracks(&lead_out).unwrap();
    let (mclock, edits) = mp4::read_track_edits(&lead_out).unwrap();
    let (a_start, a_delay_ticks) = edits[1];
    let a_delay_ms = a_delay_ticks * 1000 / mclock;
    let lead_v_ms = lead_tracks[0].duration_ticks * 1000 / u64::from(lead_tracks[0].timescale);
    let lead_a_play_ms =
        (lead_tracks[1].duration_ticks - a_start) * 1000 / u64::from(lead_tracks[1].timescale)
            + a_delay_ms;
    // Original audio ran 500..22516 ms; removing [16000, 22000) keeps 500..16516 ms (516 ms tail).
    assert_eq!(lead_v_ms, 16000);
    assert!(
        lead_a_play_ms.abs_diff(16516) <= 32,
        "elst-delayed audio tail beyond video duration must survive final cut: v={lead_v_ms}ms a={lead_a_play_ms}ms"
    );
}

#[test]
fn uncapped_silence_black_and_repeat_thresholds_work_end_to_end_on_real_media() {
    let job = Job::new("uncapped-thresholds");

    // 1. CLI settings describe retains defaults and reports unbounded upper limits.
    let described = job.ok(&["--settings-describe"]);
    let rows = described.as_array().unwrap();
    for (key, default_val) in [
        ("ad_breaks.silence_ms", 600),
        ("ad_breaks.black_ms", 300),
        ("ad_breaks.repeat_ms", 2500),
    ] {
        let entry = rows
            .iter()
            .find(|v| v["key"] == key)
            .unwrap_or_else(|| panic!("missing {key} in --settings-describe"));
        assert_eq!(entry["default"], json!(default_val), "{key} default");
        assert_eq!(entry["value"], json!(default_val), "{key} initial value");
    }

    // 2. CLI settings accept > 60,000 ms (silence_ms, black_ms) and > 30,000 ms (repeat_ms),
    //    while still refusing values below their lower bounds.
    for (key, high_val, low_val) in [
        ("ad_breaks.silence_ms", 65_000, 99),
        ("ad_breaks.black_ms", 65_000, 99),
        ("ad_breaks.repeat_ms", 35_000, 499),
    ] {
        let bad = job.run(&["--settings-set", &format!("{key}={low_val}")]);
        assert!(!bad.status.success(), "{key}={low_val} must be rejected");
        job.ok(&["--settings-set", &format!("{key}={high_val}")]);
        assert_eq!(
            job.ok(&["--settings-get", key])["value"],
            json!(high_val),
            "{key} must persist {high_val}"
        );
    }

    // 3. Real WAV with a 30s silence gap and a 70s silence gap + a 40s repeated audio sequence:
    //    with silence_ms=65000 and repeat_ms=35000, only the 70s quiet gap qualifies and
    //    the 40s repeated sequence triggers repetition detection.
    let wav_source = job.0.join("long_gaps_and_repeat.wav");
    let sr = 1280u32;
    let total_s = 190u32;
    let frames = total_s * sr;
    let data_bytes = frames * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * 2).to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    // Timeline (190s):
    //   0..10s: program tone
    //  10..40s: 30s silence (< 65,000 ms)
    //  40..80s: 40s varying sequence A (first occurrence)
    //  80..150s: 70s silence (>= 65,000 ms)
    // 150..190s: 40s varying sequence A (second occurrence)
    for s in 0..total_s {
        for i in 0..sr {
            let sample: i16 = if (10..40).contains(&s) || (80..150).contains(&s) {
                0
            } else if (40..80).contains(&s) || (150..190).contains(&s) {
                let rel = if s < 80 { s - 40 } else { s - 150 };
                let amp = 4000 + ((rel % 9) as i16) * 2000;
                let period = 4 + (rel % 7) * 4;
                if i % period < period / 2 { amp } else { -amp }
            } else if i % 64 < 32 {
                2500
            } else {
                -2500
            };
            wav.extend_from_slice(&sample.to_le_bytes());
        }
    }
    fs::write(&wav_source, &wav).unwrap();

    let wav_scan = job.operation(
        "analyze",
        json!({"source": wav_source, "silence_ms": 65000, "repeat_ms": 35000}),
    );
    assert_eq!(wav_scan["thresholds"]["silence_ms"], 65000);
    assert_eq!(wav_scan["thresholds"]["repeat_ms"], 35000);
    let wav_gaps = wav_scan["gaps"].as_array().unwrap();
    assert_eq!(
        wav_gaps.len(),
        1,
        "silence_ms=65000 must ignore 30s quiet gap and detect 70s quiet gap: {wav_scan}"
    );
    assert_eq!(wav_gaps[0]["start_ms"], 80_000);
    assert_eq!(wav_gaps[0]["end_ms"], 150_000);

    // 4. Real H.264 MP4 (1 fps, 150s) with a 30s black stretch and a 70s black stretch:
    //    black_ms=65000 ignores the 30s black run and detects only the 70s black run.
    let mp4_source = job.0.join("long_black.mp4");
    let (w, h) = (64, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 1, 200);
    let mut writer = Mp4Writer::create(
        &mp4_source,
        w as u32,
        h as u32,
        1,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    let uv = vec![128u8; w * h / 4];
    let bright_y = vec![140u8; w * h];
    let black_y = vec![16u8; w * h];
    for s in 0..150u64 {
        let is_black = (10..40).contains(&s) || (50..120).contains(&s);
        let y = if is_black { &black_y } else { &bright_y };
        let (sample, _) = enc.encode_yuv420p(&cpu, y, &uv, &uv, s * 1_000_000, s % 2 == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();

    let mp4_scan = job.operation(
        "analyze",
        json!({"source": mp4_source, "black_ms": 65000}),
    );
    assert_eq!(mp4_scan["thresholds"]["black_ms"], 65000);
    let mp4_gaps = mp4_scan["gaps"].as_array().unwrap();
    assert_eq!(
        mp4_gaps.len(),
        1,
        "black_ms=65000 must ignore 30s black run and detect 70s black run: {mp4_scan}"
    );
    assert_eq!(mp4_gaps[0]["black"], true);
    assert_eq!(mp4_gaps[0]["start_ms"], 50_000);
    assert_eq!(mp4_gaps[0]["end_ms"], 120_000);

    // 5. Real WAV with two 40s repeated sequences separated by a 1s silence gap and flanked
    //    by quiet program: repeat_ms=35000 is honored and detects the repeated commercial cue!
    let repeat_wav = job.0.join("repeat_break.wav");
    let total_r = 120u32;
    let r_data = total_r * sr * 2;
    let mut rwav = Vec::with_capacity(44 + r_data as usize);
    rwav.extend_from_slice(b"RIFF");
    rwav.extend_from_slice(&(36 + r_data).to_le_bytes());
    rwav.extend_from_slice(b"WAVEfmt ");
    rwav.extend_from_slice(&16u32.to_le_bytes());
    rwav.extend_from_slice(&1u16.to_le_bytes());
    rwav.extend_from_slice(&1u16.to_le_bytes());
    rwav.extend_from_slice(&sr.to_le_bytes());
    rwav.extend_from_slice(&(sr * 2).to_le_bytes());
    rwav.extend_from_slice(&2u16.to_le_bytes());
    rwav.extend_from_slice(&16u16.to_le_bytes());
    rwav.extend_from_slice(b"data");
    rwav.extend_from_slice(&r_data.to_le_bytes());
    // 0..10s program, 10..11s silence, 11..51s 40s repeated spot, 51..52s silence,
    // 52..62s program, 62..63s silence, 63..103s same 40s repeated spot, 103..104s silence, 104..120s program
    for s in 0..total_r {
        for i in 0..sr {
            let sample: i16 = if matches!(s, 10 | 51 | 62 | 103) {
                0
            } else if (11..51).contains(&s) || (63..103).contains(&s) {
                let rel = if s < 51 { s - 11 } else { s - 63 };
                let amp = 3000 + ((rel % 8) as i16) * 2000;
                let period = 8 + (rel % 5) * 4;
                if i % period < period / 2 { amp } else { -amp }
            } else if i % 64 < 32 {
                2500
            } else {
                -2500
            };
            rwav.extend_from_slice(&sample.to_le_bytes());
        }
    }
    fs::write(&repeat_wav, &rwav).unwrap();

    // Reset silence_ms back to default so the 1s gaps delimit the 40s repeated spots.
    job.ok(&["--settings-set", "ad_breaks.silence_ms=600"]);
    let rep_scan = job.operation(
        "analyze",
        json!({"source": repeat_wav, "repeat_ms": 35000}),
    );
    assert_eq!(rep_scan["thresholds"]["repeat_ms"], 35000);
    let breaks = rep_scan["breaks"].as_array().unwrap();
    assert!(
        !breaks.is_empty()
            && breaks.iter().any(|b| b["cues"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c == "repeat")),
        "repeat_ms=35000 must detect the 40s repeated spots with 'repeat' cue: {rep_scan}"
    );
}
