//! Public operation tests. The only executable started here is the product.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;
use disc_library::{
    audio_codecs::{alac, flac, mpeg_audio, PcmTrack},
    media_pipeline::{
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        mkv,
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MediaTags, MemoryPolicy},
    },
};
use movie_rpc::*;
use serde_json::{json, Value};
use std::{
    f64::consts::TAU,
    fs::{self, File},
    io::{Read, Write},
    net::TcpStream,
    path::{Path, PathBuf},
    process::Command,
    time::Duration,
};

const NAME: &str = "audio_bandwidth_extension";
const FLAG: &str = "--audio-bandwidth-extension";

struct Session(PathBuf);

impl Session {
    fn new(label: &str) -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "bandwidth-{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn cli(&self, args: &[&str]) -> Result<Value, String> {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.0)
            .args(args)
            .output()
            .unwrap();
        if !output.status.success() {
            return Err(String::from_utf8_lossy(&output.stderr).into_owned());
        }
        Ok(serde_json::from_slice(&output.stdout).expect("CLI JSON"))
    }
    fn render(&self, input: Value) -> Value {
        self.cli(&[FLAG, &input.to_string()]).unwrap()
    }
    fn source(&self) -> PathBuf {
        let path = self.0.join("input.flac");
        fs::write(&path, flac::encode_flac(&tone(3000., 16000)).unwrap()).unwrap();
        path
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn tone(freq: f64, frames: usize) -> PcmTrack {
    PcmTrack::new(
        16000,
        2,
        (0..frames)
            .flat_map(|i| {
                let t = TAU * i as f64 / 16000.;
                [
                    (0.3 * (t * freq).sin()) as f32,
                    (0.1 * (t * 2000.).cos()) as f32,
                ]
            })
            .collect(),
    )
}

fn level(track: &PcmTrack, channel: usize, freq: f64) -> f64 {
    let (mut x, mut y) = (0., 0.);
    let start = track.frames() / 4;
    let end = track.frames() - start;
    for i in start..end {
        let (s, c) = (TAU * i as f64 * freq / track.sample_rate as f64).sin_cos();
        let v = f64::from(track.samples[i * track.channels + channel]);
        x += s * v;
        y += c * v;
    }
    x.hypot(y) * 2.0 / (end - start) as f64
}

fn flac_output(path: &Path) -> PcmTrack {
    flac::decode_flac(&fs::read(path).unwrap()).unwrap()
}

#[test]
fn cli_extends_above_source_nyquist_and_all_controls_have_effect() {
    let session = Session::new("frequencies");
    let source = session.source();
    let analysis = session
        .cli(&[FLAG, "analyze", &json!({"source":source}).to_string()])
        .unwrap();
    let detected = analysis["tracks"][0]["detected_bandwidth_hz"]
        .as_f64()
        .unwrap();
    assert!((detected - 3000.).abs() < 10., "{analysis}");
    assert_eq!(analysis["tracks"][0]["crossover_hz"], detected);
    let render = |strength: f64, crossover: u32, workers: usize| {
        let path = session
            .0
            .join(format!("out-{strength}-{crossover}-{workers}.flac"));
        let receipt=session.render(json!({"source":source,"output":path,"sample_rate":96000,"strength":strength,
            "crossover_hz":crossover,"workers":workers,"fft_size":4096,"sinc_radius":40,"threshold_db":-50.0,
            "harmonic_decay":1.3,"resource_mode":"yolo"}));
        assert_eq!(receipt["workers"], workers);
        assert_eq!(receipt["workers_used"], workers);
        let data = flac_output(&path);
        assert_eq!(
            (data.sample_rate, data.channels, data.frames()),
            (96000, 2, 96000)
        );
        assert!((level(&data, 0, 3000.) - 0.3).abs() < 0.0002);
        assert!((level(&data, 1, 2000.) - 0.1).abs() < 0.0002);
        assert!(level(&data, 1, 9000.) < 0.00001);
        data
    };
    let full = render(1., 7500, 3);
    let compute = session.render(json!({"source": source, "action":"analyze", "workers":2}));
    assert_eq!(compute["compute"]["backend"], "multicore_cpu");
    assert_eq!(compute["compute"]["device"], "CPU");
    assert!(compute["compute"]["fft_isa"].as_str().is_some());
    assert!(compute["compute"]["policy"].as_str().is_some());
    assert!(compute["compute"]["discovered_accelerators"].is_array());
    assert!(compute["compute"]["cpu_batches_executed"].as_u64().unwrap() >= 1);
    assert_eq!(compute["compute"]["gpu_batches_executed"], 0);
    assert_eq!(compute["compute"]["transfer_bytes"], 0);
    assert!(compute["compute"]["elapsed_ms"].as_f64().unwrap() >= 0.0);
    assert!(compute["compute"]["fallback_reason"].as_str().is_some());
    let energy = level(&full, 0, 9000.);
    assert!(energy > 0.04, "{energy}");
    assert!(level(&full, 0, 6000.) < 0.00001);
    assert_eq!(full.samples, render(1., 7500, 1).samples);
    assert!((level(&render(0.5, 7500, 2), 0, 9000.) - energy / 2.).abs() < 0.00002);
    assert!(level(&render(0., 7500, 2), 0, 9000.) < 0.00001);
    assert!(level(&render(1., 10000, 2), 0, 9000.) < 0.00001);
}

#[test]
fn lossy_delivery_formats_respect_bitrate_and_decode_cleanly() {
    let session = Session::new("lossy-delivery");
    let source = session.source();
    for (ext, bitrate) in [
        ("mp3", 128u32),
        ("mp2", 192),
        ("aac", 128),
        ("ac3", 192),
        ("ogg", 128),
        ("opus", 96),
        ("m4a", 128),
    ] {
        let output = session.0.join(format!("extended.{ext}"));
        let receipt = session.render(json!({
            "source": source,
            "output": output,
            "sample_rate": 48000,
            "strength": 0.6,
            "bitrate_kbps": bitrate,
            "workers": 2
        }));
        assert_eq!(receipt["bitrate_kbps"], bitrate, "{ext}: {receipt}");
        assert_eq!(receipt["format"], ext, "{ext}: {receipt}");
        assert!(
            receipt["bytes"].as_u64().unwrap_or(0) > 1000,
            "{ext}: {receipt}"
        );
        // Re-analyze the delivered lossy file through the product itself to
        // confirm every format decodes cleanly end-to-end.
        let analyzed = session
            .cli(&[FLAG, "analyze", &json!({"source": output}).to_string()])
            .unwrap_or_else(|e| panic!("failed to re-analyze {ext}: {e}"));
        assert_eq!(analyzed["tracks"][0]["channels"], 2, "{ext}: {analyzed}");
        assert_eq!(
            analyzed["tracks"][0]["input_sample_rate"], 48000,
            "{ext}: {analyzed}"
        );
        if ext == "mp3" || ext == "mp2" {
            let decoded = mpeg_audio::decode_mpeg_audio(&fs::read(&output).unwrap()).unwrap();
            assert_eq!((decoded.sample_rate, decoded.channels), (48000, 2));
            assert!(
                decoded.frames() >= 48000,
                "{ext} decoded {} frames",
                decoded.frames()
            );
        }
    }
}

/// Minimal in-house float32 WAV reader for objective wideband evaluation.
fn read_float_wav(path: &Path) -> (u32, usize, Vec<f64>) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0usize;
    let mut bits = 0u16;
    let mut data_slice: &[u8] = &[];
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + size).min(bytes.len())];
        if id == b"fmt " {
            channels = u16::from_le_bytes(body[2..4].try_into().unwrap()) as usize;
            sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            bits = u16::from_le_bytes(body[14..16].try_into().unwrap());
        } else if id == b"data" {
            data_slice = body;
            break;
        }
        pos += 8 + size + (size & 1);
    }
    assert!(sample_rate > 0 && channels > 0 && !data_slice.is_empty());
    let samples: Vec<f64> = match bits {
        32 => data_slice
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        64 => data_slice
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        other => panic!("unexpected WAV bit depth {other}"),
    };
    (sample_rate, channels, samples)
}

/// Pure-Rust radix-2 Cooley-Tukey FFT for objective log-spectral and
/// Bark-scale perceptual distortion measurement against held-out wideband truth.
fn radix2_fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let step = -TAU / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let (s, c) = (step * k as f64).sin_cos();
                let u_re = re[start + k];
                let u_im = im[start + k];
                let v_re = re[start + k + half] * c - im[start + k + half] * s;
                let v_im = re[start + k + half] * s + im[start + k + half] * c;
                re[start + k] = u_re + v_re;
                im[start + k] = u_im + v_im;
                re[start + k + half] = u_re - v_re;
                im[start + k + half] = u_im - v_im;
            }
        }
        len <<= 1;
    }
}

/// Compute (full-band LSD dB, high-band LSD dB above `split_hz`, Bark-scale
/// perceptual critical-band distortion dB) between a candidate signal and
/// held-out wideband ground truth across overlapping Hann frames.
fn wideband_spectral_metrics(
    reference: &[f64],
    candidate: &[f64],
    channels: usize,
    sample_rate: u32,
    split_hz: f64,
) -> (f64, f64, f64) {
    let frames = (reference.len().min(candidate.len())) / channels;
    let n = 512usize;
    let hop = n / 2;
    let half = n / 2 + 1;
    let split_bin =
        ((split_hz * n as f64 / f64::from(sample_rate)).ceil() as usize).clamp(1, half - 1);
    let window: Vec<f64> = (0..n)
        .map(|i| 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos())
        .collect();
    // Map FFT bins to 24 Zwicker critical (Bark) bands (Traunmuller 1990).
    let bark_of = |bin: usize| -> usize {
        let f = bin as f64 * f64::from(sample_rate) / n as f64;
        let z = 26.81 * f / (1960.0 + f) - 0.53;
        (z.floor().max(0.0) as usize).min(23)
    };
    let mut full_sum = 0.0;
    let mut high_sum = 0.0;
    let mut bark_sum = 0.0;
    let mut count = 0usize;
    let floor_power = 1e-10;
    for start in (0..=frames.saturating_sub(n)).step_by(hop) {
        let mut r_re = vec![0.0; n];
        let mut r_im = vec![0.0; n];
        let mut c_re = vec![0.0; n];
        let mut c_im = vec![0.0; n];
        for i in 0..n {
            let idx = (start + i) * channels;
            let mut r_mono = 0.0;
            let mut c_mono = 0.0;
            for ch in 0..channels {
                r_mono += reference[idx + ch];
                c_mono += candidate[idx + ch];
            }
            let scale = window[i] / channels as f64;
            r_re[i] = r_mono * scale;
            c_re[i] = c_mono * scale;
        }
        radix2_fft(&mut r_re, &mut r_im);
        radix2_fft(&mut c_re, &mut c_im);
        let mut full_sq = 0.0;
        let mut high_sq = 0.0;
        let mut ref_bark = [0.0f64; 24];
        let mut cand_bark = [0.0f64; 24];
        let mut bark_used = [false; 24];
        for k in 1..half {
            let rp = (r_re[k] * r_re[k] + r_im[k] * r_im[k]).max(floor_power);
            let cp = (c_re[k] * c_re[k] + c_im[k] * c_im[k]).max(floor_power);
            let diff_db = 10.0 * (rp / cp).log10();
            full_sq += diff_db * diff_db;
            if k >= split_bin {
                high_sq += diff_db * diff_db;
            }
            let b = bark_of(k);
            ref_bark[b] += rp;
            cand_bark[b] += cp;
            bark_used[b] = true;
        }
        full_sum += (full_sq / (half - 1) as f64).sqrt();
        high_sum += (high_sq / (half - split_bin) as f64).sqrt();
        let mut bark_sq = 0.0;
        let mut active_barks = 0usize;
        for b in 0..24 {
            if bark_used[b] {
                let d =
                    10.0 * (ref_bark[b].max(floor_power) / cand_bark[b].max(floor_power)).log10();
                bark_sq += d * d;
                active_barks += 1;
            }
        }
        bark_sum += (bark_sq / active_barks.max(1) as f64).sqrt();
        count += 1;
    }
    let denom = count.max(1) as f64;
    (full_sum / denom, high_sum / denom, bark_sum / denom)
}

#[test]
fn held_out_wideband_speech_and_music_improve_lsd_and_bark_perceptual_metrics() {
    let session = Session::new("wideband-eval");
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/spoken_language");

    // 1. Real recorded wideband speech fixtures (16 kHz truth -> 8 kHz narrowband -> 16 kHz BWE).
    let mut cases: Vec<(String, PathBuf, u32, u32)> = vec![
        (
            "english_speech".into(),
            fixtures.join("english_speech.mp3"),
            16000,
            8000,
        ),
        (
            "english_speech_alt".into(),
            fixtures.join("english_speech_alt.mp3"),
            16000,
            8000,
        ),
    ];

    // 2. Wideband harmonic + broadband-air musical signal (48 kHz truth -> 16 kHz narrowband -> 48 kHz BWE).
    let music_truth_src = session.0.join("music-truth-src.flac");
    let music_frames = 48000usize;
    let mut prng = 0x9e37_79b9_7f4a_7c15u64;
    let music_samples: Vec<f32> = (0..music_frames)
        .flat_map(|i| {
            let t = i as f64 / 48000.0;
            // Rich harmonic chord (440 Hz, 660 Hz, 1320 Hz, 2640 Hz + upper overtones).
            let mut harmonic = 0.0;
            for &(f0, amp) in &[(440.0, 0.22), (660.0, 0.16), (1320.0, 0.12)] {
                for order in 1..=12 {
                    let freq = f0 * order as f64;
                    if freq < 20000.0 {
                        harmonic += amp * (TAU * freq * t).sin() / (order as f64).powf(1.4);
                    }
                }
            }
            // Broadband percussive air envelope (high-hat / cymbal shimmer).
            prng ^= prng << 13;
            prng ^= prng >> 7;
            prng ^= prng << 17;
            let white = ((prng >> 40) as i32 - (1 << 23)) as f64 / (1 << 24) as f64;
            let env = 0.04 * (0.5 + 0.5 * (TAU * 4.0 * t).sin());
            let sample = (harmonic + env * white).clamp(-0.95, 0.95) as f32;
            [sample, sample]
        })
        .collect();
    fs::write(
        &music_truth_src,
        flac::encode_flac(&PcmTrack::new(48000, 2, music_samples)).unwrap(),
    )
    .unwrap();
    cases.push(("wideband_music".into(), music_truth_src, 48000, 16000));

    for (label, source, wb_rate, nb_rate) in cases {
        let split_hz = f64::from(nb_rate) * 0.5;

        // Held-out wideband truth WAV (pure decode, strength=0 at native rate).
        let truth_wav = session.0.join(format!("{label}-truth.wav"));
        session.render(json!({
            "source": source,
            "output": truth_wav,
            "sample_rate": wb_rate,
            "strength": 0.0,
            "workers": 2
        }));

        // Band-limited narrowband degradation via windowed-sinc decimation.
        let narrow_wav = session.0.join(format!("{label}-narrow.wav"));
        session.render(json!({
            "source": truth_wav,
            "output": narrow_wav,
            "sample_rate": nb_rate,
            "strength": 0.0,
            "workers": 2
        }));

        // Unextended baseline: pure band-limited upsampling back to wb_rate.
        let baseline_wav = session.0.join(format!("{label}-baseline.wav"));
        session.render(json!({
            "source": narrow_wav,
            "output": baseline_wav,
            "sample_rate": wb_rate,
            "strength": 0.0,
            "workers": 2
        }));

        // Bandwidth-extended reconstruction at wb_rate.
        let extended_wav = session.0.join(format!("{label}-extended.wav"));
        let receipt = session.render(json!({
            "source": narrow_wav,
            "output": extended_wav,
            "sample_rate": wb_rate,
            "strength": 0.5,
            "workers": 2
        }));
        assert!(
            receipt["tracks"][0]["added_rms"].as_f64().unwrap() > 0.0,
            "{label}: expected nonzero reconstructed high band: {receipt}"
        );

        let (rate_t, ch_t, truth) = read_float_wav(&truth_wav);
        let (rate_b, ch_b, baseline) = read_float_wav(&baseline_wav);
        let (rate_e, ch_e, extended) = read_float_wav(&extended_wav);
        assert_eq!((rate_t, ch_t), (rate_b, ch_b));
        assert_eq!((rate_t, ch_t), (rate_e, ch_e));

        let (base_full, base_hf, base_bark) =
            wideband_spectral_metrics(&truth, &baseline, ch_t, rate_t, split_hz);
        let (ext_full, ext_hf, ext_bark) =
            wideband_spectral_metrics(&truth, &extended, ch_t, rate_t, split_hz);

        assert!(
            ext_hf < base_hf,
            "{label}: expected HF-LSD reduction vs band-limited baseline: extended={ext_hf:.3} dB, baseline={base_hf:.3} dB"
        );
        assert!(
            ext_full < base_full,
            "{label}: expected Full-LSD reduction vs band-limited baseline: extended={ext_full:.3} dB, baseline={base_full:.3} dB"
        );
        assert!(
            ext_bark < base_bark,
            "{label}: expected Bark-scale perceptual distortion reduction vs baseline: extended={ext_bark:.3} dB, baseline={base_bark:.3} dB"
        );
    }
}

#[test]
fn settings_and_real_recorded_speech_preview() {
    let session = Session::new("preview");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/spoken_language/english_speech.mp3");
    session.cli(&["--settings-set",r#"audio_bandwidth_extension={"sample_rate":44100,"strength":0.7,"workers":2,"preview_duration_s":3}"#]).unwrap();
    let output = session.0.join("comparison.wav");
    let receipt = session
        .render(json!({"action":"preview","source":source,"output":output,"preview_start_s":1}));
    assert_eq!(receipt["tracks"][0]["output_frames"], 264600, "{receipt}");
    assert_eq!(receipt["comparison_split_frame"], 132300);
    assert_eq!(receipt["strength"], 0.7);
    assert!(receipt["tracks"][0]["added_rms"].as_f64().unwrap() > 0.);
    let bytes = fs::read(output).unwrap();
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 44100);
    let sound = &bytes[44..];
    assert_ne!(sound[..sound.len() / 2], sound[sound.len() / 2..]);
    for invalid in [
        json!({"source":source}),
        json!({"overwrite":true}),
        json!({"fft_size":123}),
        json!({"strength":1.1}),
        json!({"extra":true}),
    ] {
        assert!(
            session
                .cli(&["--settings-set", &format!("{NAME}={invalid}")])
                .is_err(),
            "{invalid}"
        );
    }
    let explicit=session.render(json!({"source":session.source(),"output":session.0.join("explicit.wav"),"sample_rate":48000}));
    assert_eq!(explicit["sample_rate"], 48000);
    assert_eq!(explicit["workers"], 2);
    assert_eq!(explicit["strength"], 0.7);
}

#[test]
fn scoped_failures_and_overwrite_leave_the_previous_file_untouched() {
    let session = Session::new("scope");
    let source = session.source();
    let output = session.0.join("existing.wav");
    fs::write(&output, b"previous").unwrap();
    let invalid = session.0.join("invalid.wav");
    fs::write(&invalid, b"RIFF\x04\0\0\0WAVE").unwrap();
    for args in [
        json!({"source":source,"output":output}),
        json!({"source":invalid,"output":output,"overwrite":true}),
        json!({"source":source,"output":output,"overwrite":true,"sample_rate":44100,"crossover_hz":22050}),
        json!({"source":source,"output":output,"overwrite":true,"fft_size":0}),
        json!({"source":source,"output":output,"overwrite":true,"strength":-0.1}),
        json!({"source":source,"output":output,"overwrite":true,"worker":3}),
        json!({"source":source,"output":output,"overwrite":true,"sample_rate":u32::MAX}),
        json!({"source":source,"output":output,"overwrite":true,"bitrate_kbps":96}),
    ] {
        assert!(session.cli(&[FLAG, &args.to_string()]).is_err(), "{args}");
        assert_eq!(fs::read(&output).unwrap(), b"previous");
    }
    let restored = session
        .render(json!({"source":source,"output":output,"overwrite":true,"sample_rate":88200}));
    assert_eq!(restored["tracks"][0]["output_frames"], 88200);
    assert_eq!(&fs::read(&output).unwrap()[..4], b"RIFF");
    assert!(!fs::read_dir(&session.0)
        .unwrap()
        .flatten()
        .any(|e| e.file_name().to_string_lossy().starts_with(".bandwidth-")));
}

/// A variable-rate picture and two real, independently decodable tracks. The
/// delayed second track is the default. Languages must stay in physical order.
fn movie(path: &Path) {
    timed_movie(path, false);
}

fn timed_movie(path: &Path, reordered: bool) {
    let mut writer = Mp4Writer::create(path, 64, 32, 10, &MediaTags::default(), &[]).unwrap();
    let mut enc = RealH264Encoder::new(64, 32, 10, 1000);
    writer.set_video_config(enc.avcc_record());
    writer.set_picture_rate(90000, 9000).unwrap();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    for index in 0..4 {
        let (picture, _) = enc.encode_yuv420p(
            &topology,
            &vec![50 + index * 30; 64 * 32],
            &vec![120; 32 * 16],
            &vec![150; 32 * 16],
            u64::from(index) * 100000,
            index == 0,
        );
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .unwrap();
    }
    if reordered {
        writer
            .set_video_timestamps_ms(&[25, 225, 115, 305], &[90, 80, 110, 95])
            .unwrap();
    } else {
        writer
            .set_video_durations(&[8100, 9900, 7200, 10800])
            .unwrap();
    }
    for (i, (freq, lang, name)) in [(2500., *b"fra", "Dialogue"), (3000., *b"eng", "Commentary")]
        .into_iter()
        .enumerate()
    {
        let (cookie, frames) = alac::encode_alac_packets(&tone(freq, 6400 - i * 800)).unwrap();
        let track = writer.add_audio(AudioTrackSpec::alac(name, lang, 16000, 2, cookie));
        writer.set_audio_default(track, i == 1);
        if i == 1 {
            writer.set_audio_lead_ms(track, 50);
        }
        for (packet, duration) in frames {
            writer
                .write_audio_sample_with_duration(track, &packet, duration)
                .unwrap();
        }
    }
    writer.finish().unwrap();
}

#[test]
fn served_movie_preserves_picture_timing_tracks_and_scoped_rpc_failure() {
    let session = Session::new("movie");
    let source = session.0.join("input.mp4");
    movie(&source);
    let target = session.0.join("extended.mp4");
    fs::write(&target, b"prior").unwrap();
    enable_mcp_settings(&session.0);
    let (_guard, port, key) = start_serve(&session.0);
    let catalog = rpc_call(port, &key, "tools/list", json!({}));
    let schema = &catalog["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|v| v["name"] == NAME)
        .unwrap()["inputSchema"];
    for field in [
        "sample_rate",
        "bitrate_kbps",
        "strength",
        "crossover_hz",
        "threshold_db",
        "workers",
        "resource_mode",
        "sinc_radius",
        "fft_size",
        "gpu_fft_threshold",
        "gpu_batch_frames",
        "harmonic_decay",
        "overwrite",
        "preview_track",
        "preview_start_s",
        "preview_duration_s",
    ] {
        assert!(
            schema["properties"].get(field).is_some(),
            "{field}: {schema}"
        );
    }
    let failed = rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name":NAME,"arguments":{"source":session.0.join("missing.wav"),"output":target,"overwrite":true}}),
    );
    assert_eq!(failed["isError"], true, "{failed}");
    assert!(failed["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("missing.wav"));
    assert_eq!(fs::read(&target).unwrap(), b"prior");
    assert_eq!(rpc_call(port, &key, "ping", json!({})), json!({}));
    let probe = rpc_reply(
        port,
        &key,
        NAME,
        json!({"source":source,"action":"analyze"}),
    );
    assert_eq!(
        probe["result"]["tracks"].as_array().map(Vec::len),
        Some(2),
        "{probe}"
    );
    let result = tool_call(
        port,
        &key,
        NAME,
        json!({"input":{"source":source,"output":target,"sample_rate":96000,"strength":0.8,"crossover_hz":7000,"workers":3,"overwrite":true}}),
    );
    assert_eq!(result["video_preserved"], true);
    let src = mp4::read_tracks(&source).unwrap();
    let dst = mp4::read_tracks(&target).unwrap();
    assert_eq!(dst.len(), 3);
    let mut original = File::open(&source).unwrap();
    let mut delivered = File::open(&target).unwrap();
    let mut decoder = BaselineH264Decoder::from_avcc(&dst[0].avcc_record).unwrap();
    assert_eq!((dst[0].width, dst[0].height), (64, 32));
    assert_eq!(dst[0].timescale, src[0].timescale);
    assert_eq!(dst[0].sample_durations, src[0].sample_durations);
    assert_eq!(dst[0].composition_offsets, src[0].composition_offsets);
    for i in 0..4 {
        let sample = mp4::read_sample(&mut delivered, &dst[0], i).unwrap();
        assert_eq!(sample, mp4::read_sample(&mut original, &src[0], i).unwrap());
        decoder.decode_avcc_sample_checked(&sample).unwrap();
    }
    for index in 1..=2 {
        let track = &dst[index];
        let before = &src[index];
        assert_eq!(track.language, before.language);
        assert_eq!(track.name, before.name);
        assert_eq!(track.enabled, before.enabled);
        assert_eq!(track.start_delay_ms, before.start_delay_ms);
        assert_eq!(track.timescale, 96000);
        assert_eq!(track.duration_ticks, before.duration_ticks * 6);
        let packets: Vec<_> = (0..track.sizes.len())
            .map(|i| mp4::read_sample(&mut delivered, track, i).unwrap())
            .collect();
        let pcm = alac::decode_alac_packets(&track.alac_cookie, &packets).unwrap();
        assert_eq!((pcm.sample_rate, pcm.channels), (96000, 2));
        assert!(level(&pcm, 0, if index == 1 { 10000. } else { 9000. }) > 0.01);
    }
}

#[test]
fn matroska_round_trip_retains_delayed_audio_and_variable_picture_timestamps() {
    let session = Session::new("matroska");
    let source = session.0.join("input.mp4");
    movie(&source);
    let first = session.0.join("picture.mkv");
    let next = session.0.join("extended.mkv");
    let tracks = mp4::read_tracks(&source).unwrap();
    let mut original = File::open(&source).unwrap();
    for (input, output, rate) in [(&source, &first, 48000), (&first, &next, 96000)] {
        let result = session
            .render(json!({"source":input, "output":output, "sample_rate":rate, "workers":2}));
        assert_eq!(result["video_preserved"], true);
        assert_eq!(result["tracks"][1]["default"], true);
        let media = mkv::read_mkv_media(output).unwrap();
        assert_eq!(media.tracks.len(), 3);
        for (i, track) in media.tracks.iter().enumerate() {
            let blocks: Vec<_> = media
                .blocks
                .iter()
                .filter(|b| b.track_number == track.track_number)
                .collect();
            if i == 0 {
                assert_eq!((track.width, track.height), (64, 32));
                assert_eq!(
                    blocks.iter().map(|b| b.pts_ms).collect::<Vec<_>>(),
                    [0, 90, 200, 280]
                );
                for (index, block) in blocks.iter().enumerate() {
                    assert_eq!(
                        block.data,
                        mp4::read_sample(&mut original, &tracks[0], index).unwrap()
                    );
                }
            } else {
                assert_eq!(track.sample_rate, rate);
                assert_eq!(track.language, tracks[i].language);
                assert_eq!(blocks[0].pts_ms, tracks[i].start_delay_ms);
                assert_eq!(track.name, tracks[i].name);
            }
        }
    }
    let back = session.0.join("copy.mov");
    session.render(json!({"source":next, "output":back, "sample_rate":44100, "workers":2}));
    let delivered = mp4::read_tracks(&back).unwrap();
    assert_eq!(delivered[0].timescale, 1000);
    assert_eq!(delivered[0].sample_durations, [90, 110, 80, 120]);
    assert!(delivered[0].composition_offsets.iter().all(|&t| t == 0));
    assert_eq!(delivered[2].start_delay_ms, 50);
    assert_eq!(delivered[1].timescale, 44100);
    assert_eq!(delivered[2].timescale, 44100);
}

#[test]
fn picture_edits_and_signed_offsets_survive_container_changes() {
    let session = Session::new("presentation");
    let input = session.0.join("delayed.mp4");
    timed_movie(&input, true);
    let mkv_path = session.0.join("intermediate.mkv");
    let mov = session.0.join("delivered.mov");
    session.render(json!({"source":input, "output":mkv_path, "sample_rate":48000, "workers":2}));
    let video = mkv::extract_mkv_video(&mkv_path).unwrap().unwrap();
    assert_eq!(
        video
            .packets
            .iter()
            .map(|p| p.timestamp_ms)
            .collect::<Vec<_>>(),
        [25, 225, 115, 305]
    );
    session.render(json!({"source":mkv_path, "output":mov, "sample_rate":96000,"workers":2}));
    let tracks = mp4::read_tracks(&mov).unwrap();
    assert_eq!(tracks[0].sample_durations, [90, 110, 80, 95]);
    assert_eq!(tracks[0].composition_offsets, [0, 110, -110, 0]);
    assert_eq!(tracks[0].start_delay_ms, 25);
    assert_eq!(tracks[2].start_delay_ms, 50);
}

#[test]
fn served_cancellation_during_processing_preserves_output_and_allows_retry() {
    let session = Session::new("cancellation");
    enable_mcp_settings(&session.0);
    let (_guard, port, key) = start_serve(&session.0);
    let source = session.source();
    let output = session.0.join("retained.wav");
    fs::write(&output, b"previous delivery").unwrap();
    let args = json!({"source":source,"output":output,"overwrite":true,
        "sample_rate":96001,"workers":1,"sinc_radius":256});
    let result = std::thread::scope(|scope| {
        let call = scope.spawn(|| {
            rpc_call(
                port,
                &key,
                "tools/call",
                json!({"name":NAME,"arguments":args}),
            )
        });
        // Repeat the notification if the request was still being registered.
        while !call.is_finished() {
            std::thread::sleep(Duration::from_millis(25));
            let body = json!({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}).to_string();
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(10)))
                .unwrap();
            write!(stream, "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut response = String::new();
            stream.read_to_string(&mut response).unwrap();
            assert!(response.starts_with("HTTP/1.1 202"), "{response}");
        }
        call.join().unwrap()
    });
    assert_eq!(result["isError"], true, "{result}");
    assert!(
        result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("cancel"),
        "{result}"
    );
    assert_eq!(fs::read(&output).unwrap(), b"previous delivery");
    let retry = tool_call(
        port,
        &key,
        NAME,
        json!({"source":source,"output":output,"overwrite":true,"workers":2}),
    );
    assert_eq!(retry["tracks"][0]["output_frames"], 96000);
    assert_eq!(&fs::read(&output).unwrap()[..4], b"RIFF");
}

#[test]
fn floating_point_bypass_preserves_precision_layout_and_worker_policy() {
    let session = Session::new("precision");
    let source = session.0.join("recording.wav");
    let cpu = std::thread::available_parallelism().unwrap().get();
    let frames = (cpu + 1).max(4096);
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((60 + frames as u32 * 16).to_le_bytes());
    bytes.extend(b"WAVEfmt ");
    bytes.extend(40u32.to_le_bytes());
    bytes.extend(0xfffeu16.to_le_bytes());
    bytes.extend(2u16.to_le_bytes());
    bytes.extend(44100u32.to_le_bytes());
    bytes.extend((44100u32 * 16).to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(64u16.to_le_bytes());
    bytes.extend(22u16.to_le_bytes());
    bytes.extend(64u16.to_le_bytes());
    bytes.extend(3u32.to_le_bytes());
    bytes.extend([3, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    bytes.extend(b"data");
    bytes.extend((frames as u32 * 16).to_le_bytes());
    for frame in 0..frames {
        let level = 0.123456789012345 * (TAU * 1350.0 * frame as f64 / 44100.0).sin();
        bytes.extend(level.to_le_bytes());
        bytes.extend((-level).to_le_bytes());
    }
    fs::write(&source, &bytes).unwrap();
    for (mode, requested) in [("standard", cpu + 1), ("yolo", 0), ("standard", 0)] {
        let output = session.0.join(format!("{mode}-{requested}.wav"));
        let result = session.render(json!({"source":source, "output":output,
            "strength":0,"sample_rate":44100, "workers":requested,"resource_mode":mode}));
        let workers = result["workers"].as_u64().unwrap() as usize;
        if requested != 0 {
            assert_eq!(workers, requested);
        } else if mode == "yolo" {
            assert_eq!(workers, cpu);
        } else {
            assert!(workers >= cpu.min(2));
        }
        assert_eq!(result["workers_used"], workers);
        let actual = fs::read(&output).unwrap();
        assert_eq!(actual.len(), bytes.len());
        assert_eq!(
            actual.iter().zip(&bytes).position(|(a, b)| a != b),
            None,
            "first changed byte"
        );
    }
}

#[test]
fn raw_picture_cannot_be_silently_lost_when_exporting_a_soundtrack() {
    let session = Session::new("picture");
    let input = session.0.join("original.mov");
    let mut writer = Mp4Writer::create(&input, 32, 16, 24, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(mp4::Mp4Brand::QuickTime);
    writer.set_picture_rate(24000, 1001).unwrap();
    writer.set_video_codec(*b"raw ", [0; 4], vec![]);
    writer.set_color_info(1, 1, 1, true);
    let (cookie, packets) = alac::encode_alac_packets(&tone(2710., 2002)).unwrap();
    let track = writer.add_audio(AudioTrackSpec::alac("Sound", *b"eng", 16000, 2, cookie));
    for index in 0..3 {
        writer
            .write_video_sample(&vec![index * 70; 32 * 16 * 3], true)
            .unwrap();
    }
    for (packet, duration) in packets {
        writer
            .write_audio_sample_with_duration(track, &packet, duration)
            .unwrap();
    }
    writer.finish().unwrap();
    let wave = session.0.join("existing.wav");
    fs::write(&wave, b"keep").unwrap();
    assert!(session
        .cli(&[
            FLAG,
            &json!({"source":input,"output":wave,"overwrite":true}).to_string()
        ])
        .is_err());
    assert_eq!(fs::read(&wave).unwrap(), b"keep");
    let output = session.0.join("result.mov");
    let result = session.render(json!({"source":input,"output":output,"sample_rate":48000}));
    assert_eq!(result["video_preserved"], true);
    assert_eq!(result["video_size"], json!([32, 16]));
    let delivered = mp4::read_tracks(&output).unwrap();
    let mut file = File::open(&output).unwrap();
    assert_eq!(delivered[0].codec, "raw ");
    assert_eq!(delivered[0].timescale, 24000);
    assert_eq!(delivered[0].sample_durations, [1001, 1001, 1001]);
    assert_eq!(delivered[1].duration_ticks, 6006);
    for index in 0..3 {
        let sample = mp4::read_sample(&mut file, &delivered[0], index).unwrap();
        assert_eq!(sample, vec![index as u8 * 70; 32 * 16 * 3]);
    }
}

#[test]
fn gpu_dispatch_parameters_are_runtime_configurable_and_truthfully_reported() {
    // Regression: the GPU matrix-DFT threshold and the STFT batch size were
    // fixed constants. Both are runtime-configurable operation parameters now,
    // and the receipt must report the values the run actually used.
    let session = Session::new("gpu-parameters");
    let source = session.source();

    // Normal success operation with explicit runtime parameters. The masked
    // CUDA environment routes to the CPU fallback, which must still carry the
    // requested batch request into the plan receipt.
    let output = session.0.join("explicit.wav");
    let receipt = session.render(json!({
        "source": source,
        "output": output,
        "sample_rate": 48000,
        "gpu_fft_threshold": 8192,
        "gpu_batch_frames": 512,
        "workers": 2
    }));
    assert_eq!(receipt["gpu_fft_threshold"], 8192, "{receipt}");
    assert_eq!(receipt["gpu_batch_frames"], 512, "{receipt}");
    assert_eq!(receipt["compute"]["max_batch"], 512, "{receipt}");
    assert!(receipt["bytes"].as_u64().unwrap_or(0) > 1000, "{receipt}");
    assert_eq!(&fs::read(&output).unwrap()[..4], b"RIFF");

    // Scope-limited failure: a zero threshold is rejected before any work.
    let rejected = session.cli(&[
        FLAG,
        &json!({
            "source": source,
            "output": session.0.join("rejected.wav"),
            "gpu_fft_threshold": 0
        })
        .to_string(),
    ]);
    let error = rejected.unwrap_err();
    assert!(error.contains("gpu_fft_threshold"), "{error}");

    // Registry defaults remain valid operation parameters.
    let defaults = session.render(json!({
        "source": source,
        "output": session.0.join("defaults.wav"),
        "sample_rate": 48000,
        "workers": 2
    }));
    assert_eq!(defaults["gpu_fft_threshold"], 4096, "{defaults}");
    assert_eq!(defaults["gpu_batch_frames"], 0, "{defaults}");
}
