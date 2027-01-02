use super::*;
use crate::overrides::{test_env_lock, TestDataDir};
use disc_library::audio_codecs::{flac, PcmTrack};
use publication::Stage;
use std::fs;

fn sine(freq: f64, phase: f64, frames: usize) -> Soundtrack {
    Soundtrack::new(
        48000,
        1,
        (0..frames)
            .map(|i| {
                ((std::f64::consts::TAU * i as f64 * freq / 48000.0 + phase).sin() * 0.1) as f32
            })
            .collect(),
    )
}

#[test]
fn calibrated_tone_silence_surround_and_peak_are_deterministic() {
    let running = AtomicBool::new(false);
    let t = sine(1000.0, 0.0, 48000);
    let one = analysis::Program::default()
        .measure(&t, false, false, 1, "equal", &running)
        .unwrap();
    let many = analysis::Program::default()
        .measure(&t, false, false, 7, "equal", &running)
        .unwrap();
    assert_eq!(many.threads, 7);
    let short = sine(1000.0, 0.0, 3);
    assert_eq!(
        analysis::Program::default()
            .measure(&short, false, false, 7, "equal", &running)
            .unwrap()
            .threads,
        7
    );
    assert_eq!(one.loudness(), many.loudness());
    assert!((one.loudness().unwrap() + 23.0).abs() < 0.06);
    assert!((one.peak - 0.1).abs() < 1e-7);
    let inter = sine(12000.0, std::f64::consts::FRAC_PI_4, 2400);
    let plain = analysis::Program::default()
        .measure(&inter, false, false, 1, "equal", &running)
        .unwrap();
    let oversampled = analysis::Program::default()
        .measure(&inter, false, true, 3, "equal", &running)
        .unwrap();
    assert!(oversampled.peak > plain.peak * 1.3);
    assert_eq!(
        oversampled.peak,
        analysis::Program::default()
            .measure(&inter, false, true, 1, "equal", &running)
            .unwrap()
            .peak
    );
    let silence = Soundtrack::new(48000, 2, vec![0.0; 9600]);
    let quiet = analysis::Program::default()
        .measure(&silence, false, false, 3, "equal", &running)
        .unwrap();
    assert_eq!(quiet.loudness(), None);
    assert_eq!(gain(-18.0, quiet.loudness()), 0.0);
    let lfe = Soundtrack::new(
        48000,
        6,
        t.samples
            .iter()
            .flat_map(|v| [0., 0., 0., *v, 0., 0.])
            .collect(),
    );
    let trace = analysis::Program::default()
        .measure(&lfe, false, false, 2, "equal", &running)
        .unwrap();
    assert_eq!(trace.loudness(), None);
    assert_eq!(trace.peak, one.peak);
}

#[test]
fn playback_uses_tag_not_new_analysis_and_has_an_explicit_bypass() {
    let saved = Tags {
        track_gain_db: Some(6.020599913279624),
        track_peak: Some(0.1),
        ..Default::default()
    };
    let request = json!({"playback_mode":"album","hardware":false});
    let track = sine(1000.0, 0., 4800);
    let p = playback(&track, saved, &request, &AtomicBool::new(false)).unwrap();
    assert_eq!(p["used"], "track");
    assert_eq!(p["multiplier"], 2.0);
    assert!((p["output_peak"].as_f64().unwrap() - 0.2).abs() < 0.0001);
    let p = playback(
        &track,
        saved,
        &json!({"playback_mode":"off","preamp_db":8,"hardware":false}),
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(p["multiplier"], 1.0);
    let p = playback(&track, Tags::default(), &request, &AtomicBool::new(false)).unwrap();
    assert_eq!(p["used"], "untagged");
}

#[test]
fn cancellation_reaches_the_command_and_preserves_the_destination() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-cancel");
    let src = tmp.path.join("source.flac");
    let dest = tmp.path.join("out.flac");
    let track = sine(1000.0, 0.0, 4800);
    let data = flac::encode_flac(&PcmTrack::new(48000, 1, track.samples)).unwrap();
    fs::write(&src, &data).unwrap();
    fs::write(&dest, b"untouched").unwrap();
    let x = json!({"action":"write","source":src,"output":dest,"overwrite":true,"workers":2});
    let flag = AtomicBool::new(true);
    let e = crate::engine_cli::operation_cancellable("replay_gain_tagging", &x.to_string(), &flag)
        .unwrap_err();
    assert!(e.contains("cancel"), "{e}");
    assert_eq!(fs::read(&dest).unwrap(), b"untouched");
    assert_eq!(fs::read(&src).unwrap(), data);
    flag.store(false, Ordering::Release);
    crate::engine_cli::operation_cancellable("replay_gain_tagging", &x.to_string(), &flag).unwrap();
    assert_eq!(
        flac::decode_flac(&fs::read(dest).unwrap()).unwrap(),
        flac::decode_flac(&data).unwrap()
    );
}

#[test]
fn cancelled_stage_and_late_collision_restore_all_prior_outputs() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-publication");
    let paths = ["prior", "new", "collision"].map(|s| tmp.path.join(s));
    let cancel = AtomicBool::new(false);
    fs::write(&paths[0], b"original").unwrap();
    let mut stages = Vec::new();
    for path in &paths {
        let stage = Stage::new(path, &[], &stages, true, false).unwrap();
        stage.write(b"replacement", &cancel).unwrap();
        stages.push(stage);
    }
    cancel.store(true, Ordering::Release);
    assert!(publication::commit(&mut stages, &cancel).is_err());
    assert!(!paths[1].exists());
    assert_eq!(fs::read(&paths[0]).unwrap(), b"original");
    cancel.store(false, Ordering::Release);
    fs::write(&paths[2], b"other writer").unwrap();
    assert!(publication::commit(&mut stages, &cancel).is_err());
    drop(stages);
    assert_eq!(fs::read(&paths[0]).unwrap(), b"original");
    assert!(!paths[1].exists());
    assert_eq!(fs::read(&paths[2]).unwrap(), b"other writer");
    assert_eq!(fs::read_dir(&tmp.path).unwrap().count(), 2);
}

#[test]
fn arbitrary_track_splits_preserve_continuous_album_loudness() {
    let running = AtomicBool::new(false);
    for rate in [48000, 44100, 11025] {
        let mut samples = Vec::new();
        for i in 0..rate {
            let phase = std::f64::consts::TAU * i as f64 * 997.0 / rate as f64;
            let level = if (0.382..0.406).contains(&(i as f64 / rate as f64)) {
                0.75
            } else {
                0.025
            };
            samples.push((phase.sin() * level) as f32);
        }
        let whole = Soundtrack::new(rate, 1, samples);
        let reference = analysis::Program::default()
            .measure(&whole, false, false, 1, "equal", &running)
            .unwrap();
        let mut album = analysis::Program::default();
        let boundaries = [0, rate / 8, rate * 39 / 100, rate * 43 / 100, rate];
        for pair in boundaries.windows(2) {
            let part = Soundtrack::new(
                rate,
                1,
                whole.samples[pair[0] as usize..pair[1] as usize].to_vec(),
            );
            let track = album.measure(&part, false, false, 3, "equal", &running).unwrap();
            let single = analysis::Program::default()
                .measure(&part, false, false, 1, "equal", &running)
                .unwrap();
            assert_eq!(track.loudness(), single.loudness());
        }
        let difference = album.loudness().unwrap() - reference.loudness().unwrap();
        assert!(
            difference.abs() < 1e-10,
            "{rate} Hz split changed loudness by {difference} LU"
        );
        assert_eq!(album.peak, reference.peak);
    }
}

#[test]
fn distinct_sibling_files_are_not_aliases_while_hard_links_and_replacements_are_blocked() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-identity");
    let track = sine(1000.0, 0.0, 4800);
    let flac_bytes = flac::encode_flac(&PcmTrack::new(48000, 1, track.samples)).unwrap();
    let cancel = AtomicBool::new(false);

    // Distinct files created back-to-back with identical content/timestamps must not collide.
    let src_a = tmp.path.join("a.flac");
    let src_b = tmp.path.join("b.flac");
    let dst_a = tmp.path.join("out_a.flac");
    let dst_b = tmp.path.join("out_b.flac");
    fs::write(&src_a, &flac_bytes).unwrap();
    fs::write(&src_b, &flac_bytes).unwrap();
    fs::write(&dst_a, &flac_bytes).unwrap();
    fs::write(&dst_b, &flac_bytes).unwrap();

    let sources = vec![
        (
            src_a.canonicalize().unwrap(),
            publication::source(&src_a).unwrap(),
        ),
        (
            src_b.canonicalize().unwrap(),
            publication::source(&src_b).unwrap(),
        ),
    ];
    let mut stages = Vec::new();
    for dst in [&dst_a, &dst_b] {
        let stage = Stage::new(dst, &sources, &stages, true, false).unwrap();
        stage.write(b"updated", &cancel).unwrap();
        stages.push(stage);
    }
    publication::commit(&mut stages, &cancel).unwrap();
    assert_eq!(fs::read(&dst_a).unwrap(), b"updated");
    assert_eq!(fs::read(&dst_b).unwrap(), b"updated");
    assert_eq!(fs::read(&src_a).unwrap(), flac_bytes);
    assert_eq!(fs::read(&src_b).unwrap(), flac_bytes);

    // Hard link to a source must be blocked as an alias unless in_place is true.
    let source_alias = tmp.path.join("alias.flac");
    fs::hard_link(&src_a, &source_alias).unwrap();
    let alias_err = Stage::new(&source_alias, &sources, &[], true, false)
        .err()
        .expect("hard-linked output must be rejected as a source alias");
    assert!(alias_err.contains("aliases a source"), "{alias_err}");

    // Hard-linked duplicate album sources must be rejected.
    let dup_source_req = json!({"action":"analyze","sources":[src_a, source_alias]});
    let dup_source_err = operation(&dup_source_req, &cancel)
        .err()
        .expect("hard-linked album sources must be rejected");
    assert!(
        dup_source_err.contains("Duplicate album source"),
        "{dup_source_err}"
    );

    // Hard-linked duplicate album outputs must be rejected.
    let dup_out_1 = tmp.path.join("dup1.flac");
    let dup_out_2 = tmp.path.join("dup2.flac");
    fs::write(&dup_out_1, b"prior-output").unwrap();
    fs::hard_link(&dup_out_1, &dup_out_2).unwrap();
    let first_stage = Stage::new(&dup_out_1, &sources, &[], true, false).unwrap();
    let dup_out_err = Stage::new(&dup_out_2, &sources, &[first_stage], true, false)
        .err()
        .expect("hard-linked album outputs must be rejected");
    assert!(
        dup_out_err.contains("Duplicate album output"),
        "{dup_out_err}"
    );
    assert_eq!(fs::read(&dup_out_1).unwrap(), b"prior-output");

    // Replacing a file with a new file of identical length must fail unchanged().
    let watch = tmp.path.join("watch.bin");
    fs::write(&watch, b"12345678").unwrap();
    let before = publication::source(&watch).unwrap();
    publication::unchanged(&watch, &before).unwrap();
    fs::remove_file(&watch).unwrap();
    fs::write(&watch, b"abcdefgh").unwrap();
    let changed_err = publication::unchanged(&watch, &before)
        .err()
        .expect("replaced file must fail unchanged()");
    assert!(changed_err.contains("File changed"), "{changed_err}");
}

/// One 1 kHz tone on every channel, or on `active` alone when it is set.
fn multichannel_wav(channels: u16, sample_rate: u32, frames: usize, amp: f64, active: Option<usize>) -> Vec<u8> {
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = (frames * usize::from(block_align)) as u32;
    let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    // Standard 16-byte non-extensible PCM fmt chunk (format tag 1, no channel mask).
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    pcm_data(&mut bytes, channels, sample_rate, frames, amp, active);
    bytes
}

/// The same audio inside a WAVEFORMATEXTENSIBLE header whose `dwChannelMask`
/// names every speaker position, so the layout is declared rather than assumed.
fn declared_multichannel_wav(
    channels: u16,
    mask: u32,
    sample_rate: u32,
    frames: usize,
    amp: f64,
    active: Option<usize>,
) -> Vec<u8> {
    let block_align = channels * 2;
    let byte_rate = sample_rate * u32::from(block_align);
    let data_bytes = (frames * usize::from(block_align)) as u32;
    let mut bytes = Vec::with_capacity(68 + data_bytes as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(60 + data_bytes).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&40u32.to_le_bytes());
    bytes.extend_from_slice(&0xfffeu16.to_le_bytes());
    bytes.extend_from_slice(&channels.to_le_bytes());
    bytes.extend_from_slice(&sample_rate.to_le_bytes());
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(&22u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(&mask.to_le_bytes());
    // KSDATAFORMAT_SUBTYPE_PCM.
    bytes.extend_from_slice(&[
        0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b,
        0x71,
    ]);
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_bytes.to_le_bytes());
    pcm_data(&mut bytes, channels, sample_rate, frames, amp, active);
    bytes
}

fn pcm_data(
    bytes: &mut Vec<u8>,
    channels: u16,
    sample_rate: u32,
    frames: usize,
    amp: f64,
    active: Option<usize>,
) {
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(
        &((frames * usize::from(channels) * 2) as u32).to_le_bytes(),
    );
    for frame in 0..frames {
        let s = ((std::f64::consts::TAU * frame as f64 * 1000.0 / f64::from(sample_rate)).sin()
            * amp
            * 32767.0)
            .round() as i16;
        for ch in 0..channels {
            let v = active
                .is_none_or(|only| only == usize::from(ch))
                .then_some(s)
                .unwrap_or(0);
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
}

/// Nine channels carrying one identical tone measure exactly `10 log10 9`
/// louder than the same tone on one channel, because every channel of an
/// undocumented layout carries weight 1.0 and none of them is dropped.
#[test]
fn nine_channel_wav_without_a_layout_measures_every_channel() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-nine-channel");
    let nine_ch = tmp.path.join("nine_ch.wav");
    let mono = tmp.path.join("mono.wav");
    let out = tmp.path.join("nine_ch_tagged.wav");
    let original = multichannel_wav(9, 48_000, 24_000, 0.25, None);
    fs::write(&nine_ch, &original).unwrap();
    fs::write(
        &mono,
        multichannel_wav(1, 48_000, 24_000, 0.25, None),
    )
    .unwrap();
    let cancel = AtomicBool::new(false);

    let ok = operation(
        &json!({"action": "analyze", "source": nine_ch, "workers": 3}),
        &cancel,
    )
    .expect("a nine channel WAV without a declared layout must measure");
    let row = &ok["tracks"][0];
    assert_eq!(row["channels"], 9);
    let nine = row["integrated_lufs"]
        .as_f64()
        .expect("nine channels must report a measured integrated loudness");
    assert!(
        nine.is_finite() && nine > -70.0,
        "nine channels must measure above the absolute gate: {ok}"
    );
    let one = operation(
        &json!({"action": "analyze", "source": mono, "workers": 1}),
        &cancel,
    )
    .expect("the mono reference must measure");
    let plain = one["tracks"][0]["integrated_lufs"].as_f64().unwrap();
    // Nine weighted channels sum to nine times one channel's power.
    let expected = plain + 10.0 * 9f64.log10();
    assert!(
        (nine - expected).abs() < 0.02,
        "every channel must be measured once: {nine} against {expected}"
    );
    let weighting = &row["channel_weighting"];
    assert_eq!(weighting["declared_layout"], false);
    assert_eq!(weighting["mode"], "equal");
    assert_eq!(weighting["channels"], 9);
    assert_eq!(weighting["weight"], 1.0);
    assert_eq!(weighting["dropped_channels"], 0);
    assert!(
        weighting["reference"].as_str().is_some_and(|r| r.contains("BS.1770")),
        "the report must cite what the weighting came from: {weighting}"
    );

    // Writing tags a measured gain, never the 0.00 dB a dropped-channel
    // measurement used to produce.
    let written = operation(
        &json!({"action": "write", "source": nine_ch, "output": out, "workers": 2}),
        &cancel,
    )
    .expect("the nine channel write must succeed");
    let gain = written["tracks"][0]["analysis"]["track_gain_db"]
        .as_f64()
        .expect("a written gain tag");
    assert!(
        (gain - (-18.0 - nine)).abs() < 0.02,
        "the written gain must follow the measurement: {gain}"
    );
    assert!(gain.abs() > 0.5, "a fabricated 0.00 dB is not a measurement: {written}");
    let reread = operation(&json!({"action": "read", "source": out}), &cancel)
        .expect("the tagged output must read back");
    let saved = reread["tracks"][0]["tags"]["track_gain_db"]
        .as_f64()
        .expect("the tag reads back");
    assert!(
        (saved - gain).abs() < 1e-6,
        "the tag must carry the measured gain: {saved} against {gain}"
    );
    assert_eq!(fs::read(&nine_ch).unwrap(), original);
}

/// `require_layout` is the one setting that keeps refusing a track whose
/// header names no channel layout.
#[test]
fn require_layout_still_refuses_a_track_without_a_channel_layout() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-nine-channel-strict");
    let nine_ch = tmp.path.join("nine_ch.wav");
    let out = tmp.path.join("nine_ch_tagged.wav");
    let original = multichannel_wav(9, 48_000, 24_000, 0.25, None);
    fs::write(&nine_ch, &original).unwrap();
    let cancel = AtomicBool::new(false);

    for action in ["analyze", "write"] {
        let req = if action == "write" {
            json!({"action": action, "source": nine_ch, "output": out, "workers": 2,
                "undocumented_channels": "require_layout"})
        } else {
            json!({"action": action, "source": nine_ch, "workers": 2,
                "undocumented_channels": "require_layout"})
        };
        let err = operation(&req, &cancel)
            .err()
            .expect("require_layout must refuse a nine channel WAV with no layout");
        assert!(
            err.contains("9 channels") && err.contains("BS.1770-6"),
            "unexpected error for {action}: {err}"
        );
    }
    assert!(
        !out.exists(),
        "failed write must not create a tagged output"
    );
    assert_eq!(fs::read(&nine_ch).unwrap(), original);

    // Scoped failure isolation: a standard stereo WAV still analyzes cleanly.
    let stereo = tmp.path.join("stereo.wav");
    fs::write(&stereo, multichannel_wav(2, 48_000, 24_000, 0.25, None)).unwrap();
    let ok = operation(
        &json!({"action": "analyze", "source": stereo, "workers": 2,
            "undocumented_channels": "require_layout"}),
        &cancel,
    )
    .expect("a published stereo order needs no declared layout");
    assert!(
        ok["tracks"][0]["integrated_lufs"].as_f64().is_some(),
        "stereo track must report a measured integrated loudness: {ok}"
    );
    assert!(
        ok["tracks"][0].get("channel_weighting").is_none(),
        "a published order is not an undocumented layout: {ok}"
    );
}

/// A declared channel mask keeps its own weights: the nine channel track
/// below names its fourth channel as LFE, so that one channel is excluded
/// from loudness and still reported in true-peak, exactly as before.
#[test]
fn a_declared_channel_mask_keeps_its_own_weights() {
    let _lock = test_env_lock();
    let tmp = TestDataDir::new("gain-nine-channel-declared");
    let declared = tmp.path.join("declared.wav");
    let plain = tmp.path.join("undeclared.wav");
    let mono = tmp.path.join("mono.wav");
    // Bits 0..8 name nine speakers; bit 3 is the low-frequency effects one.
    fs::write(
        &declared,
        declared_multichannel_wav(9, 0x1ff, 48_000, 24_000, 0.25, Some(3)),
    )
    .unwrap();
    fs::write(&plain, multichannel_wav(9, 48_000, 24_000, 0.25, Some(3))).unwrap();
    fs::write(&mono, multichannel_wav(1, 48_000, 24_000, 0.25, Some(0))).unwrap();
    let cancel = AtomicBool::new(false);

    let named = operation(
        &json!({"action": "analyze", "source": declared, "workers": 2}),
        &cancel,
    )
    .expect("a declared nine channel layout must analyze");
    assert_eq!(named["tracks"][0]["integrated_lufs"], Value::Null);
    assert!(
        named["tracks"][0]["channel_weighting"].is_null(),
        "a declared layout is not undocumented: {named}"
    );

    let unnamed = operation(
        &json!({"action": "analyze", "source": plain, "workers": 2}),
        &cancel,
    )
    .expect("the same audio without a layout must measure");
    let row = &unnamed["tracks"][0];
    assert_eq!(row["channel_weighting"]["channels"], 9);
    assert_eq!(row["channel_weighting"]["mode"], "equal");
    let one = operation(
        &json!({"action": "analyze", "source": mono, "workers": 1}),
        &cancel,
    )
    .expect("the mono reference must measure");
    let expected = one["tracks"][0]["integrated_lufs"].as_f64().unwrap();
    assert!(
        (row["integrated_lufs"].as_f64().unwrap() - expected).abs() < 0.02,
        "the one audible channel must be measured once: {unnamed}"
    );
}
