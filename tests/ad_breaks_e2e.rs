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
        if sub.codec == "tx3g" {
            assert_eq!(sub.sample_durations, [2000], "Clear the entire retained timeline");
        }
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

fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

fn mp4_full_box(tag: &[u8; 4], version: u8, flags: u32, body: &[u8]) -> Vec<u8> {
    let mut full = Vec::with_capacity(4 + body.len());
    full.push(version);
    full.extend_from_slice(&flags.to_be_bytes()[1..]);
    full.extend_from_slice(body);
    mp4_box(tag, &full)
}

fn avcc_nal(nal: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + nal.len());
    out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
    out.extend_from_slice(nal);
    out
}

fn rbsp_to_ebsp_nal(header: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + rbsp.len() + 4);
    out.push(header);
    let mut zeros = 0usize;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
    out
}

fn sei_nal_from_messages(messages: &[(u32, &[u8])]) -> Vec<u8> {
    let mut rbsp = Vec::new();
    for &(mut ptype, payload) in messages {
        while ptype >= 255 {
            rbsp.push(0xFF);
            ptype -= 255;
        }
        rbsp.push(ptype as u8);
        let mut psize = payload.len();
        while psize >= 255 {
            rbsp.push(0xFF);
            psize -= 255;
        }
        rbsp.push(psize as u8);
        rbsp.extend_from_slice(payload);
    }
    rbsp.push(0x80);
    rbsp_to_ebsp_nal(0x06, &rbsp)
}

/// Build a minimal finalized H.264 MP4 whose video samples are written verbatim
/// (allowing tests to construct realistic external inputs carrying encoder SEI
/// or forbidden NAL units that `Mp4Writer` itself refuses to emit).
fn write_raw_h264_mp4(
    path: &std::path::Path,
    width: u16,
    height: u16,
    fps: u32,
    avcc_record: &[u8],
    samples: &[Vec<u8>],
    hdlr_name: &str,
    compressor_name: Option<&str>,
) {
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isomiso2avc1mp41");
    let timescale = fps * 1000;
    let sample_delta = 1000u32;
    let total_ticks = samples.len() as u32 * sample_delta;
    let duration_ms = (samples.len() as u32) * 1000 / fps;

    let mut mdat_body = Vec::new();
    for s in samples {
        mdat_body.extend_from_slice(s);
    }
    let mdat = mp4_box(b"mdat", &mdat_body);
    let mdat_payload_offset = (ftyp.len() + 8) as u32;

    // mvhd (version 0, deliberately non-zero creation/mod timestamps to verify sanitization)
    let mut mvhd_body = Vec::new();
    mvhd_body.extend_from_slice(&123456u32.to_be_bytes()); // creation_time
    mvhd_body.extend_from_slice(&654321u32.to_be_bytes()); // modification_time
    mvhd_body.extend_from_slice(&1000u32.to_be_bytes()); // timescale
    mvhd_body.extend_from_slice(&duration_ms.to_be_bytes());
    mvhd_body.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate
    mvhd_body.extend_from_slice(&0x0100u16.to_be_bytes()); // volume
    mvhd_body.extend_from_slice(&[0u8; 10]); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        mvhd_body.extend_from_slice(&v.to_be_bytes());
    }
    mvhd_body.extend_from_slice(&[0u8; 24]); // pre_defined
    mvhd_body.extend_from_slice(&2u32.to_be_bytes()); // next_track_ID
    let mvhd = mp4_full_box(b"mvhd", 0, 0, &mvhd_body);

    // tkhd (version 0, flags=3)
    let mut tkhd_body = Vec::new();
    tkhd_body.extend_from_slice(&111u32.to_be_bytes()); // creation_time
    tkhd_body.extend_from_slice(&222u32.to_be_bytes()); // modification_time
    tkhd_body.extend_from_slice(&1u32.to_be_bytes()); // track_ID
    tkhd_body.extend_from_slice(&0u32.to_be_bytes()); // reserved
    tkhd_body.extend_from_slice(&duration_ms.to_be_bytes());
    tkhd_body.extend_from_slice(&[0u8; 8]); // reserved
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // layer
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // alternate_group
    tkhd_body.extend_from_slice(&0i16.to_be_bytes()); // volume
    tkhd_body.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        tkhd_body.extend_from_slice(&v.to_be_bytes());
    }
    tkhd_body.extend_from_slice(&(u32::from(width) << 16).to_be_bytes());
    tkhd_body.extend_from_slice(&(u32::from(height) << 16).to_be_bytes());
    let tkhd = mp4_full_box(b"tkhd", 0, 3, &tkhd_body);

    // mdhd
    let mut mdhd_body = Vec::new();
    mdhd_body.extend_from_slice(&333u32.to_be_bytes());
    mdhd_body.extend_from_slice(&444u32.to_be_bytes());
    mdhd_body.extend_from_slice(&timescale.to_be_bytes());
    mdhd_body.extend_from_slice(&total_ticks.to_be_bytes());
    mdhd_body.extend_from_slice(&0x55C4u16.to_be_bytes()); // und
    mdhd_body.extend_from_slice(&0u16.to_be_bytes());
    let mdhd = mp4_full_box(b"mdhd", 0, 0, &mdhd_body);

    // hdlr
    let mut hdlr_body = Vec::new();
    hdlr_body.extend_from_slice(&0u32.to_be_bytes());
    hdlr_body.extend_from_slice(b"vide");
    hdlr_body.extend_from_slice(&[0u8; 12]);
    hdlr_body.extend_from_slice(hdlr_name.as_bytes());
    hdlr_body.push(0);
    let hdlr = mp4_full_box(b"hdlr", 0, 0, &hdlr_body);

    // stsd -> avc1 -> avcC
    let mut vis = Vec::new();
    vis.extend_from_slice(&[0u8; 6]);
    vis.extend_from_slice(&1u16.to_be_bytes());
    vis.extend_from_slice(&[0u8; 16]);
    vis.extend_from_slice(&width.to_be_bytes());
    vis.extend_from_slice(&height.to_be_bytes());
    vis.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    vis.extend_from_slice(&0x0048_0000u32.to_be_bytes());
    vis.extend_from_slice(&0u32.to_be_bytes());
    vis.extend_from_slice(&1u16.to_be_bytes());
    let mut comp = [0u8; 32];
    if let Some(cname) = compressor_name {
        let bytes = cname.as_bytes();
        let len = bytes.len().min(31);
        comp[0] = len as u8;
        comp[1..1 + len].copy_from_slice(&bytes[..len]);
    }
    vis.extend_from_slice(&comp);
    vis.extend_from_slice(&0x0018u16.to_be_bytes());
    vis.extend_from_slice(&(-1i16).to_be_bytes());
    vis.extend_from_slice(&mp4_box(b"avcC", avcc_record));
    let avc1 = mp4_box(b"avc1", &vis);
    let mut stsd_body = Vec::new();
    stsd_body.extend_from_slice(&1u32.to_be_bytes());
    stsd_body.extend_from_slice(&avc1);
    let stsd = mp4_full_box(b"stsd", 0, 0, &stsd_body);

    // stts
    let mut stts_body = Vec::new();
    stts_body.extend_from_slice(&1u32.to_be_bytes());
    stts_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    stts_body.extend_from_slice(&sample_delta.to_be_bytes());
    let stts = mp4_full_box(b"stts", 0, 0, &stts_body);

    // stss (every frame is IDR in this fixture)
    let mut stss_body = Vec::new();
    stss_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for i in 0..samples.len() {
        stss_body.extend_from_slice(&(i as u32 + 1).to_be_bytes());
    }
    let stss = mp4_full_box(b"stss", 0, 0, &stss_body);

    // stsc
    let mut stsc_body = Vec::new();
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    stsc_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    stsc_body.extend_from_slice(&1u32.to_be_bytes());
    let stsc = mp4_full_box(b"stsc", 0, 0, &stsc_body);

    // stsz
    let mut stsz_body = Vec::new();
    stsz_body.extend_from_slice(&0u32.to_be_bytes());
    stsz_body.extend_from_slice(&(samples.len() as u32).to_be_bytes());
    for s in samples {
        stsz_body.extend_from_slice(&(s.len() as u32).to_be_bytes());
    }
    let stsz = mp4_full_box(b"stsz", 0, 0, &stsz_body);

    // stco
    let mut stco_body = Vec::new();
    stco_body.extend_from_slice(&1u32.to_be_bytes());
    stco_body.extend_from_slice(&mdat_payload_offset.to_be_bytes());
    let stco = mp4_full_box(b"stco", 0, 0, &stco_body);

    let mut stbl_body = Vec::new();
    stbl_body.extend_from_slice(&stsd);
    stbl_body.extend_from_slice(&stts);
    stbl_body.extend_from_slice(&stss);
    stbl_body.extend_from_slice(&stsc);
    stbl_body.extend_from_slice(&stsz);
    stbl_body.extend_from_slice(&stco);
    let stbl = mp4_box(b"stbl", &stbl_body);

    let vmhd = mp4_full_box(b"vmhd", 0, 1, &[0u8; 8]);
    let url = mp4_full_box(b"url ", 0, 1, &[]);
    let mut dref_body = Vec::new();
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dref = mp4_full_box(b"dref", 0, 0, &dref_body);
    let dinf = mp4_box(b"dinf", &dref);

    let mut minf_body = Vec::new();
    minf_body.extend_from_slice(&vmhd);
    minf_body.extend_from_slice(&dinf);
    minf_body.extend_from_slice(&stbl);
    let minf = mp4_box(b"minf", &minf_body);

    let mut mdia_body = Vec::new();
    mdia_body.extend_from_slice(&mdhd);
    mdia_body.extend_from_slice(&hdlr);
    mdia_body.extend_from_slice(&minf);
    let mdia = mp4_box(b"mdia", &mdia_body);

    let mut trak_body = Vec::new();
    trak_body.extend_from_slice(&tkhd);
    trak_body.extend_from_slice(&mdia);
    let trak = mp4_box(b"trak", &trak_body);

    let mut moov_body = Vec::new();
    moov_body.extend_from_slice(&mvhd);
    moov_body.extend_from_slice(&trak);
    let moov = mp4_box(b"moov", &moov_body);

    let mut file = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len());
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&mdat);
    file.extend_from_slice(&moov);
    fs::write(path, file).unwrap();
}

#[test]
fn mp4_sample_copy_strips_non_playback_h264_sei_rebuilds_sizes_and_keeps_user_chapters() {
    let job = Job::new("mp4-sei-strip");
    let source = job.0.join("source.mp4");
    let (w, h) = (64, 48);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, 2, 300);
    let uv = vec![128u8; w * h / 4];

    // 1. Exact reproduction: one-frame H.264 MP4 carrying a user_data_unregistered
    //    SEI NAL with the encoder string "FFmpeg", plus playback pic_timing SEI.
    let mut y0 = vec![120u8; w * h];
    for row in 0..16 {
        for col in 0..16 {
            y0[row * w + col] = 210;
        }
    }
    let (frame0, _) = enc.encode_yuv420p(&cpu, &y0, &uv, &uv, 0, true);
    let unreg_payload = b"0123456789abcdefFFmpeg Lavc x264 signature\x00\x00\x01tail";
    let unreg_sei = sei_nal_from_messages(&[(5, unreg_payload)]);
    let playback_sei = sei_nal_from_messages(&[(1, &[0x11, 0x22])]);
    let mut dirty_sample0 = Vec::new();
    dirty_sample0.extend_from_slice(&avcc_nal(&unreg_sei));
    dirty_sample0.extend_from_slice(&avcc_nal(&playback_sei));
    dirty_sample0.extend_from_slice(&frame0.avcc_sample);

    write_raw_h264_mp4(
        &source,
        w as u16,
        h as u16,
        2,
        &enc.avcc_record(),
        &[dirty_sample0.clone()],
        "FFmpeg VideoHandler",
        Some("x264 encoder"),
    );
    let src_bytes = fs::read(&source).unwrap();
    assert!(
        src_bytes.windows(6).any(|win| win == b"FFmpeg"),
        "source fixture must contain FFmpeg SEI"
    );

    let auto = job.operation("auto", json!({"source": source}));
    let clean_path = job.0.join("source.clean.mp4");
    assert_eq!(auto["output"], json!(clean_path));
    let clean_bytes = fs::read(&clean_path).unwrap();
    assert!(
        !clean_bytes.windows(6).any(|win| win == b"FFmpeg"),
        "clean copy must not retain FFmpeg encoder signature"
    );
    assert!(
        !clean_bytes.windows(4).any(|win| win == b"Lavc"),
        "clean copy must not retain Lavc encoder signature"
    );
    assert!(
        !clean_bytes.windows(4).any(|win| win == b"x264"),
        "clean copy must not retain x264 encoder signature"
    );
    disc_library::media_pipeline::metadata::verify_clean_metadata(&clean_bytes)
        .expect("clean copy container metadata must be clean");

    // Verify rebuilt sample table sizes and playable H.264 bitstream.
    let tracks = mp4::read_tracks(&clean_path).unwrap();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].sizes.len(), 1);
    assert!(
        (tracks[0].sizes[0] as usize) < dirty_sample0.len(),
        "rebuilt stsz sample size must reflect stripped SEI bytes"
    );
    let mut reader = File::open(&clean_path).unwrap();
    let out_sample = mp4::read_sample(&mut reader, &tracks[0], 0).unwrap();
    disc_library::media_pipeline::h264::verify_avcc_sample_clean(&out_sample)
        .expect("output video sample must pass H.264 cleanliness validation");
    assert!(
        out_sample.windows(2).any(|win| win == &[0x11, 0x22]),
        "playback pic_timing SEI should be preserved"
    );
    let mut dec = BaselineH264Decoder::from_avcc(&tracks[0].avcc_record).unwrap();
    let decoded = dec.decode_avcc_sample(&out_sample).unwrap();
    assert_eq!((decoded.width, decoded.height), (w, h));

    // 2. Multi-frame MP4 with mixed-message SEI (playback + unregistered in the
    //    same SEI NAL), an explicit cut, and user-supplied chapter markers
    //    (which must be preserved verbatim even if the user names them freely).
    let multi_source = job.0.join("multi.mp4");
    let mut enc2 = RealH264Encoder::new(w, h, 2, 300);
    let mut multi_samples = Vec::new();
    for i in 0..8u64 {
        let luma = if (2..4).contains(&i) { 16 } else { 100 + (i as u8) * 10 };
        let y = vec![luma; w * h];
        let (f, _) = enc2.encode_yuv420p(&cpu, &y, &uv, &uv, i * 500_000, true);
        let mixed_sei = sei_nal_from_messages(&[
            (1, &[0x33, i as u8]),
            (5, b"fedcba9876543210FFmpeg-multi-frame-signature"),
        ]);
        let mut s = avcc_nal(&mixed_sei);
        s.extend_from_slice(&f.avcc_sample);
        multi_samples.push(s);
    }
    write_raw_h264_mp4(
        &multi_source,
        w as u16,
        h as u16,
        2,
        &enc2.avcc_record(),
        &multi_samples,
        "VideoHandler",
        None,
    );
    let multi_out = job.0.join("multi.clean.mp4");
    let exported = job.operation(
        "export",
        json!({
            "source": multi_source,
            "output": multi_out,
            "cuts": [{"start_ms": 1000, "end_ms": 2000}],
            "markers": [
                {"at_ms": 0, "label": "Opening Act"},
                {"at_ms": 2500, "label": "After Break"}
            ]
        }),
    );
    assert_eq!(exported["output"], json!(multi_out));
    let multi_bytes = fs::read(&multi_out).unwrap();
    assert!(
        !multi_bytes.windows(6).any(|win| win == b"FFmpeg"),
        "multi-frame clean export must strip mixed-NAL FFmpeg SEI"
    );
    disc_library::media_pipeline::metadata::verify_clean_metadata(&multi_bytes)
        .expect("multi-frame export metadata must be clean");
    let saved_chapters = disc_library::live_chapter_markers::read_chapters(&multi_out).unwrap();
    assert!(
        saved_chapters.iter().any(|c| c.start_ms == 0 && c.label == "Opening Act"),
        "user-supplied chapter 1 must be preserved: {saved_chapters:?}"
    );
    assert!(
        saved_chapters.iter().any(|c| c.start_ms == 1500 && c.label == "After Break"),
        "user-supplied chapter 2 must be retimed and preserved: {saved_chapters:?}"
    );
    let multi_tracks = mp4::read_tracks(&multi_out).unwrap();
    assert_eq!(multi_tracks[0].sizes.len(), 6);
    let mut mreader = File::open(&multi_out).unwrap();
    let mut mdec = BaselineH264Decoder::from_avcc(&multi_tracks[0].avcc_record).unwrap();
    for idx in 0..6 {
        let sample = mp4::read_sample(&mut mreader, &multi_tracks[0], idx).unwrap();
        disc_library::media_pipeline::h264::verify_avcc_sample_clean(&sample)
            .unwrap_or_else(|e| panic!("sample {idx} failed clean check: {e}"));
        assert!(
            sample.windows(1).any(|win| win == &[0x33]),
            "playback SEI message inside mixed SEI NAL should be preserved on sample {idx}"
        );
        let pic = mdec.decode_avcc_sample(&sample).unwrap();
        assert_eq!((pic.width, pic.height), (w, h));
    }

    // 3. A source sample carrying a forbidden non-playback NAL type (type 19
    //    auxiliary coded picture) cannot be silently copied and must be rejected
    //    without leaving a partial output file behind.
    let bad_source = job.0.join("forbidden_nal.mp4");
    let bad_out = job.0.join("forbidden_nal.clean.mp4");
    let forbidden_nal = rbsp_to_ebsp_nal(0x13, b"FFmpeg-forbidden-nal\x80");
    let mut bad_sample = avcc_nal(&forbidden_nal);
    bad_sample.extend_from_slice(&frame0.avcc_sample);
    write_raw_h264_mp4(
        &bad_source,
        w as u16,
        h as u16,
        2,
        &enc.avcc_record(),
        &[bad_sample],
        "VideoHandler",
        None,
    );
    let rejected = job.run(&[
        "--ad-breaks",
        "export",
        &json!({"source": bad_source, "output": bad_out, "cuts": []}).to_string(),
    ]);
    assert!(
        !rejected.status.success(),
        "export with forbidden NAL type must fail"
    );
    assert!(
        !bad_out.exists(),
        "rejected export must not leave an output file on disk"
    );

    // 4. Explicit user-supplied chapter titles are kept verbatim while
    //    encoder SEI, provenance handler names, and compressor strings are
    //    stripped from the exported movie.
    let titled_out = job.0.join("user_chapter.mp4");
    let titled = job.operation(
        "export",
        json!({
            "source": source,
            "output": titled_out,
            "cuts": [],
            "markers": [{"at_ms": 0, "label": "Director's Commentary: AC/DC Live"}]
        }),
    );
    assert_eq!(titled["output"], json!(titled_out));
    let titled_bytes = fs::read(&titled_out).unwrap();
    assert!(
        !titled_bytes.windows(6).any(|win| win == b"FFmpeg"),
        "exported file must not retain FFmpeg SEI or handler provenance"
    );
    disc_library::media_pipeline::metadata::verify_clean_metadata(&titled_bytes)
        .expect("exported file with user-supplied chapter must be clean");
    let titled_chapters = disc_library::live_chapter_markers::read_chapters(&titled_out).unwrap();
    assert_eq!(titled_chapters.len(), 1);
    assert_eq!(titled_chapters[0].label, "Director's Commentary: AC/DC Live");
    let titled_tracks = mp4::read_tracks(&titled_out).unwrap();
    let mut treader = File::open(&titled_out).unwrap();
    let titled_sample = mp4::read_sample(&mut treader, &titled_tracks[0], 0).unwrap();
    disc_library::media_pipeline::h264::verify_avcc_sample_clean(&titled_sample)
        .expect("video sample must be clean");

    // 5. Non-4-byte AVCC NAL length prefixes (lengthSizeMinusOne = 1 => 2-byte)
    //    must strip non-playback SEI, preserve 2-byte prefixes, and decode cleanly.
    let len2_source = job.0.join("len2.mp4");
    let mut avcc2 = enc.avcc_record();
    avcc2[4] = (avcc2[4] & 0xFC) | 1; // nal_length_size = 2
    let mut len2_sample = Vec::new();
    let push_len2 = |dst: &mut Vec<u8>, nal: &[u8]| {
        dst.extend_from_slice(&(nal.len() as u16).to_be_bytes());
        dst.extend_from_slice(nal);
    };
    push_len2(&mut len2_sample, &unreg_sei);
    // Re-frame frame0.avcc_sample from 4-byte prefixes to 2-byte prefixes.
    let mut p = 0usize;
    while p + 4 <= frame0.avcc_sample.len() {
        let nlen = u32::from_be_bytes(frame0.avcc_sample[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        push_len2(&mut len2_sample, &frame0.avcc_sample[p..p + nlen]);
        p += nlen;
    }
    write_raw_h264_mp4(
        &len2_source,
        w as u16,
        h as u16,
        2,
        &avcc2,
        &[len2_sample.clone()],
        "VideoHandler",
        None,
    );
    let len2_out = job.0.join("len2.clean.mp4");
    job.operation(
        "export",
        json!({"source": len2_source, "output": len2_out, "cuts": []}),
    );
    let len2_bytes = fs::read(&len2_out).unwrap();
    assert!(
        !len2_bytes.windows(6).any(|win| win == b"FFmpeg"),
        "2-byte-length AVCC copy must strip FFmpeg SEI"
    );
    disc_library::media_pipeline::metadata::verify_clean_metadata(&len2_bytes)
        .expect("2-byte-length AVCC export metadata must be clean");
    let len2_tracks = mp4::read_tracks(&len2_out).unwrap();
    assert!((len2_tracks[0].sizes[0] as usize) < len2_sample.len());
    let mut l2reader = File::open(&len2_out).unwrap();
    let l2sample = mp4::read_sample(&mut l2reader, &len2_tracks[0], 0).unwrap();
    disc_library::media_pipeline::h264::verify_avcc_sample_clean_with_len_size(&l2sample, 2)
        .expect("2-byte-length output sample must be clean");
    let mut l2dec = BaselineH264Decoder::from_avcc(&len2_tracks[0].avcc_record).unwrap();
    let l2pic = l2dec.decode_avcc_sample(&l2sample).unwrap();
    assert_eq!((l2pic.width, l2pic.height), (w, h));
}

#[test]
fn snap_ms_above_30000_is_accepted_and_applied_to_long_gop_mp4() {
    let job = Job::new("snap-uncapped");
    let source = job.0.join("long_gop.mp4");
    let (w, h) = (32usize, 32usize);
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut cfg = disc_library::media_pipeline::h264::H264EncoderConfig::new(w, h, 1, 200);
    cfg.keyframe_interval = 45;
    let mut enc = RealH264Encoder::with_config(cfg);
    let mut writer = Mp4Writer::create(
        &source,
        w as u32,
        h as u32,
        1,
        &MediaTags::default(),
        &[],
    )
    .unwrap();
    writer.set_video_config(enc.avcc_record());
    let y = vec![120u8; w * h];
    let uv = vec![128u8; w * h / 4];
    let mut keyframes = Vec::new();
    for i in 0..90u64 {
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i * 1_000_000, i == 0 || i == 45);
        if sample.keyframe {
            keyframes.push(i * 1000);
        }
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    writer.finish().unwrap();
    assert_eq!(
        keyframes,
        vec![0, 45_000],
        "long-GOP fixture must place sync samples 45,000 ms apart"
    );

    // 1. Live ad skipping and post-capture clean copy remain opt-in (default false).
    for opt_in_key in ["capture.auto_skip_ads", "capture.clean_copy"] {
        let got = job.ok(&["--settings-get", opt_in_key]);
        assert_eq!(got["value"], json!(false), "{opt_in_key} must default to false");
        assert_eq!(got["default"], json!(false), "{opt_in_key} default must be false");
    }

    // 2. CLI settings accept snap_ms > 30,000 with no fixed ceiling and reject negative values.
    let described = job.ok(&["--settings-describe"]);
    let snap_desc = described
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["key"] == "ad_breaks.snap_ms")
        .expect("ad_breaks.snap_ms descriptor must exist");
    assert_eq!(snap_desc["default"], json!(2000), "{snap_desc}");
    assert!(
        snap_desc.get("max").is_none_or(Value::is_null),
        "ad_breaks.snap_ms must not advertise a fixed maximum: {snap_desc}"
    );
    assert!(
        !job.run(&["--settings-set", "ad_breaks.snap_ms=-1"])
            .status
            .success(),
        "negative snap_ms must still be rejected"
    );
    let set_large = job.ok(&["--settings-set", "ad_breaks.snap_ms=400000"]);
    assert_eq!(set_large["value"], json!(400_000));
    let set_40k = job.ok(&["--settings-set", "ad_breaks.snap_ms=40000"]);
    assert_eq!(set_40k["value"], json!(40_000));
    let got_40k = job.ok(&["--settings-get", "ad_breaks.snap_ms"]);
    assert_eq!(got_40k["value"], json!(40_000));

    // 3. A cut ending at 80,000 ms needs a 35,000 ms snap back to the 45,000 ms keyframe:
    //    explicit snap_ms=30000 refuses without creating output, while snap_ms=40000 succeeds.
    let refused_out = job.0.join("refused_30k.mp4");
    let refused = job.run(&[
        "--ad-breaks",
        "export",
        &json!({
            "source": source,
            "output": refused_out,
            "snap_ms": 30_000,
            "cuts": [{"start_ms": 5_000, "end_ms": 80_000}]
        })
        .to_string(),
    ]);
    assert!(
        !refused.status.success(),
        "snap_ms=30000 must refuse a 35,000 ms sync distance"
    );
    assert!(
        !refused_out.exists(),
        "refused export must not leave an output file"
    );

    let explicit_out = job.0.join("snapped_explicit_40k.mp4");
    let explicit = job.operation(
        "export",
        json!({
            "source": source,
            "output": explicit_out,
            "snap_ms": 40_000,
            "cuts": [{"start_ms": 5_000, "end_ms": 80_000}]
        }),
    );
    assert_eq!(explicit["thresholds"]["snap_ms"], json!(40_000), "{explicit}");
    assert_eq!(
        explicit["cuts"],
        json!([{"start_ms": 5_000, "end_ms": 45_000}]),
        "cut end must snap 35,000 ms to the 45,000 ms keyframe: {explicit}"
    );
    assert_eq!(explicit["duration_ms"], json!(50_000));
    let explicit_tracks = mp4::read_tracks(&explicit_out).unwrap();
    assert_eq!(explicit_tracks[0].sizes.len(), 50);
    let mut reader = File::open(&explicit_out).unwrap();
    let mut dec = BaselineH264Decoder::from_avcc(&explicit_tracks[0].avcc_record).unwrap();
    for idx in 0..explicit_tracks[0].sizes.len() {
        let sample = mp4::read_sample(&mut reader, &explicit_tracks[0], idx).unwrap();
        let pic = dec.decode_avcc_sample(&sample).unwrap();
        assert_eq!((pic.width, pic.height), (w, h));
    }

    // 4. Omitting snap_ms from the operation request inherits the saved 40,000 ms setting.
    let saved_out = job.0.join("snapped_from_settings_40k.mp4");
    let from_settings = job.operation(
        "export",
        json!({
            "source": source,
            "output": saved_out,
            "cuts": [{"start_ms": 5_000, "end_ms": 80_000}]
        }),
    );
    assert_eq!(
        from_settings["thresholds"]["snap_ms"],
        json!(40_000),
        "{from_settings}"
    );
    assert_eq!(
        from_settings["cuts"],
        json!([{"start_ms": 5_000, "end_ms": 45_000}]),
        "{from_settings}"
    );
    assert!(saved_out.is_file());
    assert_eq!(mp4::read_tracks(&saved_out).unwrap()[0].sizes.len(), 50);
}

#[test]
fn long_recordings_stream_within_bounded_working_memory_across_wav_mp4_and_mkv() {
    use disc_library::media_pipeline::{
        ffv1::Ffv1Encoder,
        mkv::{self, MkvTrackKind, MkvTrackSpec, MkvWriter},
    };
    use std::io::{BufWriter, Write};

    let job = Job::new("streaming-long-recordings");

    // 1. Write a real 180-second 48 kHz stereo 16-bit WAV file (~34.6 MB on disk,
    //    ~69 MB if decoded wholly as f32) by streaming directly to disk:
    //    - 0..74s:   calm low-frequency program (out-of-phase stereo)
    //    - 74..75s:  1s silence gap
    //    - 75..105s: 30s louder high-frequency commercial break
    //    - 105..106s: 1s silence gap
    //    - 106..180s: returning program
    let wav_path = job.0.join("long_broadcast.wav");
    let sr = 48_000u32;
    let total_secs = 180u32;
    let total_frames = u64::from(sr) * u64::from(total_secs);
    let data_bytes = (total_frames * 4) as u32;
    {
        let mut w = BufWriter::new(File::create(&wav_path).unwrap());
        w.write_all(b"RIFF").unwrap();
        w.write_all(&(36u32 + data_bytes).to_le_bytes()).unwrap();
        w.write_all(b"WAVEfmt ").unwrap();
        w.write_all(&16u32.to_le_bytes()).unwrap();
        w.write_all(&1u16.to_le_bytes()).unwrap();
        w.write_all(&2u16.to_le_bytes()).unwrap();
        w.write_all(&sr.to_le_bytes()).unwrap();
        w.write_all(&(sr * 4).to_le_bytes()).unwrap();
        w.write_all(&4u16.to_le_bytes()).unwrap();
        w.write_all(&16u16.to_le_bytes()).unwrap();
        w.write_all(b"data").unwrap();
        w.write_all(&data_bytes.to_le_bytes()).unwrap();

        let mut sec_buf = vec![0u8; sr as usize * 4];
        for s in 0..total_secs {
            for i in 0..sr as usize {
                let sample: i16 = if s == 74 || s == 105 {
                    0
                } else if (75..105).contains(&s) {
                    if i % 4 < 2 { 20_000 } else { -20_000 }
                } else if i % 64 < 32 {
                    2_500
                } else {
                    -2_500
                };
                let lo = sample.to_le_bytes();
                let ro = (-sample).to_le_bytes();
                let off = i * 4;
                sec_buf[off] = lo[0];
                sec_buf[off + 1] = lo[1];
                sec_buf[off + 2] = ro[0];
                sec_buf[off + 3] = ro[1];
            }
            w.write_all(&sec_buf).unwrap();
        }
        w.flush().unwrap();
    }
    let wav_disk_bytes = fs::metadata(&wav_path).unwrap().len();
    assert!(wav_disk_bytes > 32 * 1024 * 1024, "source WAV should exceed 32 MiB, got {wav_disk_bytes}");

    let wav_clean = job.0.join("long_broadcast.clean.wav");
    let wav_res = job.operation(
        "auto",
        json!({"source": wav_path, "output": wav_clean}),
    );
    assert_eq!(wav_res["streamed"], json!(true), "WAV must stream: {wav_res}");
    let peak = wav_res["peak_working_bytes"].as_u64().unwrap();
    assert!(
        peak > 0 && peak < wav_disk_bytes / 4,
        "streaming WAV peak working memory ({peak}) must stay far below file size ({wav_disk_bytes})"
    );
    assert_eq!(wav_res["cuts"].as_array().unwrap().len(), 1, "{wav_res}");
    assert_eq!(wav_res["cuts"][0]["start_ms"], 74_500, "{wav_res}");
    assert_eq!(wav_res["cuts"][0]["end_ms"], 105_500, "{wav_res}");
    assert_eq!(wav_res["duration_ms"], 149_000, "{wav_res}");
    let clean_len = fs::metadata(&wav_clean).unwrap().len();
    assert_eq!(
        clean_len,
        44 + 149 * u64::from(sr) * 4,
        "streamed WAV export must have exact retained byte length"
    );

    // 2. Real streamed FFV1 MKV with audio + subtitles cuts cleanly with streamed=true.
    let mkv_path = job.0.join("streamed.mkv");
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
            codec_id: "A_PCM/FLOAT/IEEE".into(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "Main".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: 8_000,
                channels: 1,
            },
        },
    ];
    let mut writer = MkvWriter::create(&mkv_path, "StreamTest", &specs).unwrap();
    let y_prog = vec![120u8; w * h];
    let y_black = vec![16u8; w * h];
    let uv = vec![128u8; (w / 2) * (h / 2)];
    let pkt_prog = enc.encode_yuv420p(&y_prog, &uv, &uv);
    let pkt_black = enc.encode_yuv420p(&y_black, &uv, &uv);
    for i in 0..88u64 {
        let pts = i * 250;
        let sec = pts / 1000;
        let v_pkt = if sec == 5 || sec == 16 { &pkt_black } else { &pkt_prog };
        writer.write_block(1, pts, true, v_pkt).unwrap();
        let mut a_bytes = Vec::with_capacity(2000 * 4);
        for s_idx in 0..2000usize {
            let sample: f32 = if sec == 5 || sec == 16 {
                0.0
            } else if (6..16).contains(&sec) {
                if s_idx % 4 < 2 { 0.7 } else { -0.7 }
            } else if s_idx % 64 < 32 {
                0.08
            } else {
                -0.08
            };
            a_bytes.extend_from_slice(&sample.to_le_bytes());
        }
        writer.write_block(2, pts, true, &a_bytes).unwrap();
    }
    writer.finish(Some(22_000)).unwrap();

    let mkv_clean = job.0.join("streamed.clean.mkv");
    let mkv_res = job.operation("auto", json!({"source": mkv_path, "output": mkv_clean}));
    assert_eq!(mkv_res["streamed"], json!(true), "MKV must stream: {mkv_res}");
    assert_eq!(mkv_res["cuts"].as_array().unwrap().len(), 1, "{mkv_res}");
    assert!(mkv_clean.is_file());
    let demux = mkv::read_mkv_media(&mkv_clean).unwrap();
    assert!(demux.blocks.iter().any(|b| b.track_number == 1));
    assert!(demux.blocks.iter().any(|b| b.track_number == 2));
}

#[test]
fn ad_breaks_cli_configures_chunk_and_working_sizes_and_lifts_million_frame_cap() {
    use std::io::Write;
    let job = Job::new("chunk-sizes-and-1m-cap");
    let wav = job.0.join("real.wav");
    fixture::recording(&wav, true);

    // 1. Settings CLI describes, persists, and validates stream_chunk_bytes and audio_working_bytes.
    let described = job.ok(&["--settings-describe"]);
    for key in ["ad_breaks.stream_chunk_bytes", "ad_breaks.audio_working_bytes"] {
        let desc = described
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["key"] == key)
            .unwrap_or_else(|| panic!("missing settings descriptor {key}"));
        assert_eq!(desc["default"], json!(0));
        assert!(
            desc.get("max").is_none_or(Value::is_null),
            "{key} must not advertise an artificial upper ceiling: {desc}"
        );
        assert!(
            !job.run(&["--settings-set", &format!("{key}=-1")]).status.success(),
            "{key}=-1 must be refused"
        );
    }

    // 2. Explicit CLI override shrinks WAV peak_working_bytes cleanly, and larger override expands it.
    let small = job.operation(
        "analyze",
        json!({
            "source": wav,
            "stream_chunk_bytes": 131_072,
            "audio_working_bytes": 65_536
        }),
    );
    assert_eq!(small["effective_stream_chunk_bytes"], json!(131_072));
    assert_eq!(small["effective_audio_working_bytes"], json!(65_536));
    assert!(
        small["peak_working_bytes"].as_u64().unwrap() <= 65_536,
        "small audio_working_bytes must bound WAV working buffer: {small}"
    );

    // 3. Saved settings > 8 MiB / > 2 MiB are inherited by CLI operations.
    job.ok(&["--settings-set", "ad_breaks.stream_chunk_bytes=16777216"]);
    job.ok(&["--settings-set", "ad_breaks.audio_working_bytes=4194304"]);
    assert_eq!(
        job.ok(&["--settings-get", "ad_breaks.stream_chunk_bytes"])["value"],
        json!(16_777_216)
    );
    assert_eq!(
        job.ok(&["--settings-get", "ad_breaks.audio_working_bytes"])["value"],
        json!(4_194_304)
    );
    let inherited = job.operation("analyze", json!({"source": wav}));
    assert_eq!(inherited["thresholds"]["stream_chunk_bytes"], json!(16_777_216));
    assert_eq!(inherited["thresholds"]["audio_working_bytes"], json!(4_194_304));
    assert_eq!(inherited["effective_stream_chunk_bytes"], json!(16_777_216));
    assert_eq!(inherited["effective_audio_working_bytes"], json!(4_194_304));

    // 4. Under YOLO mode with automatic (0) sizes, default audio working size is NOT clamped to 2 MiB,
    //    and explicit override lifts past the 8 MiB default cleanly.
    job.ok(&["--settings-set", "memory_budget.mode=yolo"]);
    job.ok(&["--settings-set", "ad_breaks.stream_chunk_bytes=0"]);
    job.ok(&["--settings-set", "ad_breaks.audio_working_bytes=0"]);
    let yolo_auto = job.operation("analyze", json!({"source": wav}));
    assert_eq!(yolo_auto["effective_stream_chunk_bytes"], json!(8_388_608));
    assert_eq!(yolo_auto["effective_audio_working_bytes"], json!(8_388_608));
    let yolo_custom = job.operation(
        "analyze",
        json!({
            "source": wav,
            "stream_chunk_bytes": 33_554_432,
            "audio_working_bytes": 16_777_216
        }),
    );
    assert_eq!(yolo_custom["effective_stream_chunk_bytes"], json!(33_554_432));
    assert_eq!(yolo_custom["effective_audio_working_bytes"], json!(16_777_216));

    // 5. Native DISCTAPE with frame_count > 1,000,000 is no longer rejected for frame count:
    //    a truncated 1,000,005-frame file fails truthfully on file length ("cut short"),
    //    never with the old "Capture holds 1000005 pictures" ceiling refusal.
    let truncated_big = job.0.join("over-1m-truncated.disctape");
    {
        let mut f = File::create(&truncated_big).unwrap();
        f.write_all(&disc_library::vhs_restore::CONTAINER_MAGIC).unwrap();
        f.write_all(&disc_library::vhs_restore::CONTAINER_VERSION.to_le_bytes())
            .unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&2u32.to_le_bytes()).unwrap();
        f.write_all(&disc_library::vhs_restore::FieldOrder::Progressive.id().to_le_bytes())
            .unwrap();
        f.write_all(&1_000_005u64.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap();
        f.write_all(&0u32.to_le_bytes()).unwrap();
        f.write_all(&0u64.to_le_bytes()).unwrap();
        f.write_all(&[0u8; 12]).unwrap();
    }
    let trunc_out = job.run(&[
        "--ad-breaks",
        "analyze",
        &json!({"source": truncated_big}).to_string(),
    ]);
    assert!(!trunc_out.status.success());
    let stderr = String::from_utf8_lossy(&trunc_out.stderr);
    assert!(
        stderr.contains("cut short"),
        "truncated >1M-frame tape must fail on truncation, not frame ceiling: {stderr}"
    );
    assert!(
        !stderr.contains("1000005 pictures"),
        "must never refuse on the removed 1,000,000-frame ceiling: {stderr}"
    );
}
