//! End-to-end tests for the in-house SOL (.sol) import.
//!
//! The tests build synthetic SOL files for both header versions and every
//! documented coding, then drive the published operation through the command
//! line and the served RPC: analyze reports, staged publication to .wav,
//! .flac and .m4a, overwrite protection, worker counts, 16-bit byte order,
//! the low-pass filter, and scoped errors for truncated or malformed files.
//! Nothing plays through a speaker and no system volume is touched.

#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const OP: &str = "sol_audio_import";
const RATE: u16 = 22050;

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "sol-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Value {
        let out = self.cli(args);
        assert!(out.status.success(), "{}", message(&out));
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{}", message(&out)))
    }
    fn run(&self, x: Value) -> Value {
        let flag = format!("--{OP}");
        let body = x.to_string();
        self.success(&[&flag, &body])
    }
    fn refusal(&self, x: Value) -> String {
        let flag = format!("--{OP}");
        let body = x.to_string();
        let out = self.cli(&[&flag, &body]);
        assert!(
            !out.status.success(),
            "the request was accepted: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        message(&out)
    }
    fn staged_leftovers(&self) -> Vec<String> {
        fs::read_dir(&self.0)
            .unwrap()
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".sol-"))
            .collect()
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn message(output: &Output) -> String {
    format!(
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
    .trim()
    .to_owned()
}

/// The 13-byte classic AUDHeader: 32-bit payload size at 9, data at 13.
fn classic(version: u8, flags: u8, payload: &[u8]) -> Vec<u8> {
    let mut head = vec![version, 11u8];
    head.extend_from_slice(b"SOL\0");
    head.extend_from_slice(&RATE.to_le_bytes());
    head.push(flags);
    head.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    head.extend_from_slice(payload);
    head
}

/// The 11-byte modern SOL header: 16-bit payload size at 9, data at 11.
fn modern(version: u8, flags: u8, payload: &[u8]) -> Vec<u8> {
    let mut head = vec![version, 11u8];
    head.extend_from_slice(b"SOL\0");
    head.extend_from_slice(&RATE.to_le_bytes());
    head.push(flags);
    head.extend_from_slice(&(payload.len() as u16).to_le_bytes());
    head.extend_from_slice(payload);
    head
}

/// Read a published WAV back: sample rate, channel count and i16 samples.
fn wav(path: &Path) -> (u32, u16, Vec<i16>) {
    let wave = fs::read(path).unwrap_or_else(|e| panic!("{} reads: {e}", path.display()));
    assert_eq!(
        &wave[0..4],
        b"RIFF",
        "{} is not a RIFF file",
        path.display()
    );
    assert_eq!(
        &wave[8..12],
        b"WAVE",
        "{} is not a WAVE file",
        path.display()
    );
    let mut fmt: Option<(u16, u32, u16)> = None;
    let mut data: &[u8] = &[];
    let mut pos = 12usize;
    while pos + 8 <= wave.len() {
        let id = &wave[pos..pos + 4];
        let size = u32::from_le_bytes(wave[pos + 4..pos + 8].try_into().unwrap()) as usize;
        match id {
            b"fmt " => {
                fmt = Some((
                    u16::from_le_bytes(wave[pos + 10..pos + 12].try_into().unwrap()),
                    u32::from_le_bytes(wave[pos + 12..pos + 16].try_into().unwrap()),
                    u16::from_le_bytes(wave[pos + 22..pos + 24].try_into().unwrap()),
                ));
            }
            b"data" => {
                data = &wave[pos + 8..pos + 8 + size.min(wave.len() - pos - 8)];
            }
            _ => {}
        }
        pos += 8 + size + (size & 1);
    }
    let (channels, sample_rate, bits) = fmt.expect("the WAV carries a fmt chunk");
    assert_eq!(bits, 16, "{} is not 16-bit", path.display());
    let samples = data
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]))
        .collect();
    (sample_rate, channels, samples)
}

/// A deterministic 16-bit little-endian payload of `count` mono samples.
fn s16_payload(count: usize) -> Vec<u8> {
    (0..count)
        .map(|i| {
            let sample = ((i as i32) * 977 - 16_000) as i16;
            sample.to_le_bytes().to_vec()
        })
        .flatten()
        .collect()
}

#[test]
fn analyze_reports_both_header_versions_and_every_documented_encoding() {
    let f = Files::new();
    // Classic 0x8D unsigned 8-bit PCM, mono.
    let u8_path = f.file("classic_u8.sol");
    fs::write(&u8_path, classic(0x8D, 0x00, &vec![128u8; 64])).unwrap();
    let r = f.run(json!({"source": u8_path, "action": "analyze"}));
    assert_eq!(r["operation"], OP);
    assert_eq!(r["action"], "analyze");
    assert_eq!(r["version"], 0x8D);
    assert_eq!(r["header_version"], "classic");
    assert_eq!(r["flags"], 0x00);
    assert_eq!(r["sample_rate"], RATE);
    assert_eq!(r["channels"], 1);
    assert_eq!(r["encoding"], "pcm_u8");
    assert_eq!(r["data_start"], 13);
    assert_eq!(r["data_size"], 64);
    assert_eq!(r["frames"], 64);
    assert_eq!(r["duration_ms"], 64 * 1000 / u64::from(RATE));
    assert_eq!(r["pcm_endianness"], "little_endian");
    assert!(r["workers"].as_u64().unwrap_or(0) >= 1);

    // Classic 0x8D old-variant 8-bit DPCM, mono: the decoder emits two
    // samples per payload byte (high nibble first, then the low nibble), so
    // a mono old-DPCM payload of N bytes reports 2N frames.
    let dpcm_old = f.file("classic_dpcm_old.sol");
    fs::write(&dpcm_old, classic(0x8D, 0x01, &vec![0x77u8; 32])).unwrap();
    let r = f.run(json!({"source": dpcm_old, "action": "analyze"}));
    assert_eq!(r["header_version"], "classic");
    assert_eq!(r["version"], 0x8D);
    assert_eq!(r["encoding"], "dpcm8_old");
    assert_eq!(r["channels"], 1);
    assert_eq!(r["data_size"], 32);
    assert_eq!(r["frames"], 64);

    // Modern 0x0D signed 16-bit PCM, mono (0x04 = 16-bit), little-endian reading.
    let s16_le = f.file("modern_s16_le.sol");
    fs::write(&s16_le, modern(0x0D, 0x04, &s16_payload(64))).unwrap();
    let r = f.run(json!({"source": s16_le, "action": "analyze"}));
    assert_eq!(r["header_version"], "modern");
    assert_eq!(r["version"], 0x0D);
    assert_eq!(r["channels"], 1);
    assert_eq!(r["encoding"], "pcm_s16_le");
    assert_eq!(r["data_start"], 11);
    assert_eq!(r["frames"], 64);

    // The same file under the big-endian reading reports the big-endian coding.
    let r = f.run(json!({
        "source": s16_le, "action": "analyze", "pcm_endianness": "big_endian"
    }));
    assert_eq!(r["encoding"], "pcm_s16_be");
    assert_eq!(r["channels"], 1);
    assert_eq!(r["pcm_endianness"], "big_endian");

    // Modern 0x0D new-variant 8-bit DPCM, mono (0x01 = DPCM) and stereo
    // (0x11 = DPCM | stereo).
    let dpcm_new = f.file("modern_dpcm_new.sol");
    fs::write(&dpcm_new, modern(0x0D, 0x01, &vec![0x5Au8; 32])).unwrap();
    let r = f.run(json!({"source": dpcm_new, "action": "analyze"}));
    assert_eq!(r["header_version"], "modern");
    assert_eq!(r["channels"], 1);
    assert_eq!(r["encoding"], "dpcm8_new");
    assert_eq!(r["frames"], 64);

    let dpcm_new_stereo = f.file("modern_dpcm_new_stereo.sol");
    fs::write(&dpcm_new_stereo, modern(0x0D, 0x11, &vec![0x5Au8; 32])).unwrap();
    let r = f.run(json!({"source": dpcm_new_stereo, "action": "analyze"}));
    assert_eq!(r["channels"], 2);
    assert_eq!(r["encoding"], "dpcm8_new");
    assert_eq!(r["frames"], 32);

    // Modern 0x0D 16-bit SOL ADPCM, mono (0x05 = DPCM | 16-bit) and stereo
    // (0x15 = DPCM | 16-bit | stereo).
    let dpcm16_mono = f.file("modern_dpcm16_mono.sol");
    fs::write(&dpcm16_mono, modern(0x0D, 0x05, &vec![0xA5u8; 128])).unwrap();
    let r = f.run(json!({"source": dpcm16_mono, "action": "analyze"}));
    assert_eq!(r["encoding"], "dpcm16");
    assert_eq!(r["channels"], 1);
    assert_eq!(r["frames"], 128);

    let dpcm16 = f.file("modern_dpcm16.sol");
    fs::write(&dpcm16, modern(0x0D, 0x15, &vec![0xA5u8; 128])).unwrap();
    let r = f.run(json!({"source": dpcm16, "action": "analyze"}));
    assert_eq!(r["encoding"], "dpcm16");
    assert_eq!(r["channels"], 2);
    assert_eq!(r["frames"], 64);

    // A stereo unsigned 8-bit classic file (0x10 = stereo) reports two channels
    // and pcm_u8, never mono 16-bit.
    let stereo_u8 = f.file("classic_stereo_u8.sol");
    fs::write(&stereo_u8, classic(0x0D, 0x10, &vec![200u8; 128])).unwrap();
    let r = f.run(json!({"source": stereo_u8, "action": "analyze"}));
    assert_eq!(r["channels"], 2);
    assert_eq!(r["encoding"], "pcm_u8");
    assert_eq!(r["frames"], 64);

    // A classic file larger than 64 KiB matches the exact 32-bit size
    // relationship (dwDataSize + bShift + 2).
    let decisive = classic(0x0D, 0x04, &vec![0x11u8; 70_000]);
    let decisive_path = f.file("classic_decisive.sol");
    fs::write(&decisive_path, &decisive).unwrap();
    let r = f.run(json!({"source": decisive_path, "action": "analyze"}));
    assert_eq!(r["header_version"], "classic");
    assert_eq!(r["data_start"], 13);
    assert_eq!(r["data_size"], 70_000);
    assert_eq!(r["channels"], 1);
    assert_eq!(r["encoding"], "pcm_s16_le");

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn trailing_bytes_past_documented_file_size_are_refused() {
    let f = Files::new();
    // Classic files carrying 1..=4 unexplained trailing bytes are refused.
    for tail in 1usize..=4 {
        let mut bytes = classic(0x0D, 0x04, &s16_payload(16));
        bytes.extend(std::iter::repeat_n(0xEEu8, tail));
        let path = f.file(&format!("classic_trailing_{tail}.sol"));
        fs::write(&path, &bytes).unwrap();
        let err = f.refusal(json!({"source": path, "action": "analyze"}));
        assert!(
            err.contains("Invalid SOL file length"),
            "classic tail {tail}: {err}"
        );
    }

    // Large classic files (> 64 KiB) with trailing bytes are also refused.
    let mut large = classic(0x0D, 0x04, &vec![0x11u8; 70_000]);
    large.extend_from_slice(b"le");
    let large_path = f.file("classic_large_trailing.sol");
    fs::write(&large_path, &large).unwrap();
    let err = f.refusal(json!({"source": large_path, "action": "analyze"}));
    assert!(err.contains("Invalid SOL file length"), "{err}");

    // Modern files with an exact length match succeed even when their payload
    // starts with two zero bytes; adding 1, 3, or 4 trailing bytes is refused.
    let mut payload = vec![0u8, 0];
    payload.extend_from_slice(&[0x11u8; 62]);
    let exact = modern(0x0D, 0x00, &payload);
    let exact_path = f.file("modern_zero_lead_exact.sol");
    fs::write(&exact_path, &exact).unwrap();
    let r = f.run(json!({"source": exact_path, "action": "analyze"}));
    assert_eq!(r["header_version"], "modern");
    assert_eq!(r["data_start"], 11);
    assert_eq!(r["data_size"], 64);

    for tail in [1usize, 3, 4] {
        let mut bytes = modern(0x0D, 0x00, &payload);
        bytes.extend(std::iter::repeat_n(0xEEu8, tail));
        let path = f.file(&format!("modern_zero_lead_tail_{tail}.sol"));
        fs::write(&path, &bytes).unwrap();
        let err = f.refusal(json!({"source": path, "action": "analyze"}));
        assert!(
            err.contains("Invalid SOL file length"),
            "modern tail {tail}: {err}"
        );
    }

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn the_low_pass_filter_is_off_by_default_and_follows_the_reference_formula() {
    let f = Files::new();
    let source = f.file("filter.sol");
    fs::write(&source, modern(0x0D, 0x04, &s16_payload(64))).unwrap();

    // The filter is off unless the caller asks for it, so the samples reach
    // the published copy untouched.
    let plain = f.file("plain.wav");
    let r = f.run(json!({"source": source, "action": "import", "output": &plain}));
    assert_eq!(r["low_pass_filter"], false);
    let (_, _, plain_samples) = wav(&plain);

    // The reference filter averages each sample with the one two positions
    // later; the last two samples pass through unchanged.
    let filtered = f.file("filtered.wav");
    let r = f.run(json!({
        "source": source, "action": "import", "output": &filtered, "low_pass_filter": true
    }));
    assert_eq!(r["low_pass_filter"], true);
    let (_, _, filtered_samples) = wav(&filtered);
    assert_eq!(filtered_samples.len(), plain_samples.len());
    let last = filtered_samples.len() - 2;
    for i in 0..last {
        let want = ((i32::from(plain_samples[i]) + i32::from(plain_samples[i + 2])) / 2) as i16;
        assert_eq!(filtered_samples[i], want, "sample {i}");
    }
    assert_eq!(filtered_samples[last], plain_samples[last]);
    assert_eq!(filtered_samples[last + 1], plain_samples[last + 1]);

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn import_publishes_wav_flac_and_m4a_copies_and_leaves_the_source_alone() {
    let f = Files::new();
    let payload = s16_payload(256);
    let source = f.file("song.sol");
    fs::write(&source, modern(0x0D, 0x04, &payload)).unwrap();
    let source_before = fs::read(&source).unwrap();

    // A .wav copy carries the decoded samples exactly and tags the title.
    let wav_out = f.file("song.wav");
    let r = f.run(json!({
        "source": source, "action": "import", "output": wav_out, "workers": 2
    }));
    assert_eq!(r["operation"], OP);
    assert_eq!(r["action"], "import");
    assert_eq!(r["format"], "wav");
    assert_eq!(r["frames"], 256);
    assert_eq!(r["samples"], 256);
    assert_eq!(r["bytes"], fs::metadata(&wav_out).unwrap().len());
    let (sample_rate, channels, samples) = wav(&wav_out);
    assert_eq!(sample_rate, u32::from(RATE));
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), 256);
    for (i, expected) in samples.iter().enumerate() {
        let want = i16::from_le_bytes([payload[i * 2], payload[i * 2 + 1]]);
        assert_eq!(*expected, want, "sample {i} must survive the import");
    }
    assert!(
        fs::read(&wav_out).unwrap().windows(4).any(|w| w == b"song"),
        "the published WAV should carry the source stem as its title"
    );
    assert_eq!(
        fs::read(&source).unwrap(),
        source_before,
        "the source is untouched"
    );

    // A .flac copy and a .m4a copy publish beside it; .m4a requires the user
    // to choose a positive bitrate (per request or via saved defaults) instead
    // of inventing an uncited fallback.
    let flac_out = f.file("song.flac");
    let r = f.run(json!({
        "source": source, "action": "import", "output": flac_out
    }));
    assert_eq!(r["format"], "flac");
    let flac = fs::read(&flac_out).unwrap();
    assert_eq!(
        &flac[0..4],
        b"fLaC",
        "the FLAC copy must carry the fLaC magic"
    );

    let m4a_missing_br = f.file("song_missing_br.m4a");
    let err = f.refusal(json!({
        "source": source, "action": "import", "output": &m4a_missing_br
    }));
    assert!(err.contains("bitrate_kbps"), "{err}");
    assert!(!m4a_missing_br.exists());

    let m4a_out = f.file("song.m4a");
    let r = f.run(json!({
        "source": source, "action": "import", "output": m4a_out, "bitrate_kbps": 192
    }));
    assert_eq!(r["format"], "m4a");
    assert_eq!(r["bitrate_kbps"], 192);
    let m4a = fs::read(&m4a_out).unwrap();
    assert_eq!(&m4a[4..8], b"ftyp", "the M4A copy must carry an ftyp box");

    // A saved user bitrate preference applies when the request omits one.
    let set_out = f.cli(&["--settings-set", r#"sol_audio_import={"bitrate_kbps":128}"#]);
    assert!(set_out.status.success(), "{}", message(&set_out));
    let m4a_saved = f.file("song_saved_default.m4a");
    let r = f.run(json!({
        "source": source, "action": "import", "output": m4a_saved
    }));
    assert_eq!(r["format"], "m4a");
    assert_eq!(r["bitrate_kbps"], 128);
    assert_eq!(&fs::read(&m4a_saved).unwrap()[4..8], b"ftyp");

    assert_eq!(fs::read(&source).unwrap(), source_before);
    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn import_never_replaces_an_existing_output_unless_overwrite_is_set() {
    let f = Files::new();
    let source = f.file("voice.sol");
    fs::write(&source, modern(0x0D, 0x04, &s16_payload(64))).unwrap();
    let out = f.file("voice.wav");

    f.run(json!({"source": source, "action": "import", "output": &out}));
    let first = fs::read(&out).unwrap();

    // A second import without overwrite is a scoped refusal and keeps the file.
    let error = f.refusal(json!({
        "source": source, "action": "import", "output": &out
    }));
    assert!(error.contains("already exists"), "{error}");
    assert_eq!(fs::read(&out).unwrap(), first);

    // Overwrite replaces it.
    let r = f.run(json!({
        "source": source, "action": "import", "output": &out, "overwrite": true
    }));
    assert_eq!(r["format"], "wav");
    assert!(fs::metadata(&out).unwrap().len() > 44);

    // The source is its own output: refused even with overwrite, never
    // clobbered. (The source carries a .wav name so the extension check
    // passes and the differ check is what fires; without overwrite the
    // "already exists" refusal fires first anyway.)
    let same = f.file("same.wav");
    fs::write(&same, modern(0x0D, 0x00, &vec![160u8; 32])).unwrap();
    let error = f.refusal(json!({
        "source": &same, "action": "import", "output": &same, "overwrite": true
    }));
    assert!(error.contains("must differ from the source"), "{error}");
    assert!(fs::metadata(&same).unwrap().len() > 11);

    // An unsupported extension is refused before anything is written.
    let error = f.refusal(json!({
        "source": source, "action": "import", "output": f.file("voice.mp3")
    }));
    assert!(error.contains("Choose .wav, .flac or .m4a"), "{error}");
    assert!(!f.file("voice.mp3").exists());

    // Every refusal left no hidden staging directory behind.
    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn truncated_and_malformed_files_report_scoped_errors_without_writing() {
    let f = Files::new();

    // A modern header that declares more payload than the file carries.
    let mut truncated = modern(0x0D, 0x04, &s16_payload(100));
    truncated.truncate(truncated.len() - 40);
    let truncated_path = f.file("truncated.sol");
    fs::write(&truncated_path, &truncated).unwrap();
    let error = f.refusal(json!({
        "source": truncated_path, "action": "import", "output": f.file("truncated.wav")
    }));
    assert!(error.contains("Truncated SOL file"), "{error}");
    assert!(!f.file("truncated.wav").exists());

    // A classic header declaring a payload that overruns the file.
    let mut bad_classic = classic(0x8D, 0x00, &vec![128u8; 64]);
    let overrun = 90u32.to_le_bytes();
    bad_classic[9..13].copy_from_slice(&overrun);
    let bad_classic_path = f.file("overrun.sol");
    fs::write(&bad_classic_path, &bad_classic).unwrap();
    let error = f.refusal(json!({
        "source": bad_classic_path, "action": "analyze"
    }));
    assert!(error.contains("Truncated SOL file"), "{error}");

    // A classic file cut short mid-payload: its declared size no longer
    // fits the file, so no layout explains it and the import refuses
    // instead of reading a shorter payload under the other layout.
    let mut cut = classic(0x8D, 0x00, &vec![128u8; 100]);
    cut.truncate(cut.len() - 40);
    let cut_path = f.file("classic_cut.sol");
    fs::write(&cut_path, &cut).unwrap();
    let error = f.refusal(json!({
        "source": cut_path, "action": "import", "output": f.file("classic_cut.wav")
    }));
    assert!(error.contains("Truncated SOL file"), "{error}");
    assert!(!f.file("classic_cut.wav").exists());

    // A file too short to carry even the modern header.
    let short_path = f.file("short.sol");
    fs::write(&short_path, &modern(0x0D, 0x04, &s16_payload(4))[..9]).unwrap();
    let error = f.refusal(json!({"source": short_path, "action": "analyze"}));
    assert!(error.contains("too short"), "{error}");

    // A binary that merely happens to sit in the folder is not SOL.
    let foreign = f.file("notes.bin");
    fs::write(&foreign, [0u8; 512]).unwrap();
    let error = f.refusal(json!({"source": foreign, "action": "analyze"}));
    assert!(error.contains("Not a SOL audio file"), "{error}");

    // A header declaring a zero sample rate.
    let mut zero_rate = modern(0x0D, 0x04, &s16_payload(8));
    zero_rate[6..8].copy_from_slice(&0u16.to_le_bytes());
    let zero_path = f.file("zero_rate.sol");
    fs::write(&zero_path, &zero_rate).unwrap();
    let error = f.refusal(json!({"source": zero_path, "action": "analyze"}));
    assert!(error.contains("zero sample rate"), "{error}");

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn analyze_refuses_write_fields_and_import_requires_an_output() {
    let f = Files::new();
    let source = f.file("drum.sol");
    fs::write(&source, modern(0x0D, 0x00, &vec![160u8; 32])).unwrap();

    let error = f.refusal(json!({
        "source": source, "action": "analyze", "output": f.file("drum.wav")
    }));
    assert!(error.contains("Analysis does not write output"), "{error}");

    let error = f.refusal(json!({
        "source": source, "action": "analyze", "bitrate_kbps": 320
    }));
    assert!(error.contains("Analysis does not write output"), "{error}");

    let error = f.refusal(json!({
        "source": source, "action": "analyze", "overwrite": true
    }));
    assert!(error.contains("Analysis does not write output"), "{error}");

    // The registry defaults ride along on every request; a bare analyze with
    // only workers set still succeeds.
    let r = f.run(json!({"source": source, "action": "analyze", "workers": 1}));
    assert_eq!(r["action"], "analyze");
    assert_eq!(r["workers"], 1);

    // An import without an output names the missing field.
    let error = f.refusal(json!({"source": source, "action": "import"}));
    assert!(error.contains("Provide a output file"), "{error}");

    // An unknown action and an unknown field are both scoped refusals.
    let error = f.refusal(json!({"source": source, "action": "render"}));
    assert!(!error.is_empty());
    let error = f.refusal(json!({"source": source, "format": "wav"}));
    assert!(error.contains("Unknown sol_audio_import field"), "{error}");

    // An unknown byte order is refused with the supported values.
    let error = f.refusal(json!({
        "source": source, "action": "analyze", "pcm_endianness": "middle"
    }));
    assert!(error.contains("pcm_endianness"), "{error}");

    // The short aliases reach the same reading.
    let r = f.run(json!({
        "source": source, "action": "analyze", "pcm_endianness": "be"
    }));
    assert_eq!(r["pcm_endianness"], "big_endian");

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn explicit_workers_are_honored_and_parallel_decodes_match_sequential() {
    let f = Files::new();
    let source = f.file("choir.sol");
    let payload = s16_payload(8192);
    fs::write(&source, modern(0x0D, 0x04, &payload)).unwrap();

    let one = f.file("choir_one.wav");
    let r = f.run(json!({
        "source": source, "action": "import", "output": &one, "workers": 1
    }));
    assert_eq!(r["workers"], 1);
    assert_eq!(r["workers_used"], 1);
    assert_eq!(r["frames"], 8192);
    let one_bytes = fs::read(&one).unwrap();

    let four = f.file("choir_four.wav");
    let r = f.run(json!({
        "source": source, "action": "import", "output": &four, "workers": 4
    }));
    assert_eq!(r["workers"], 4);
    assert!(
        r["workers_used"].as_u64().unwrap_or(0) >= 2,
        "parallel PCM import should execute across multiple workers: {r}"
    );
    let four_bytes = fs::read(&four).unwrap();

    assert_eq!(
        one_bytes, four_bytes,
        "the worker count must not change the decode"
    );
    let (_, channels, samples) = wav(&one);
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), 8192);

    // A DPCM payload exercises the same worker plumbing through the serial
    // recurrence path.
    let dpcm = f.file("dpcm.sol");
    fs::write(&dpcm, modern(0x0D, 0x01, &vec![0x37u8; 4096])).unwrap();
    let dpcm_out = f.file("dpcm.wav");
    let r = f.run(json!({
        "source": dpcm, "action": "import", "output": &dpcm_out, "workers": 3
    }));
    assert_eq!(r["workers"], 3);
    assert_eq!(r["workers_used"], 1);
    assert_eq!(r["frames"], 8192);
    let (_, _, dpcm_samples) = wav(&dpcm_out);
    assert_eq!(dpcm_samples.len(), 8192);
    // 8-bit DPCM states clip to 0..255 and convert exactly into the signed
    // 16-bit domain, so every sample is a multiple of 256 inside that range.
    assert!(
        dpcm_samples
            .iter()
            .all(|s| s % 256 == 0 && (-32_768..=32_512).contains(s)),
        "8-bit DPCM samples stay inside their clipping domain"
    );

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn pcm_endianness_selects_the_16_bit_byte_order_end_to_end() {
    let f = Files::new();
    let payload: Vec<u8> = (0..64i16)
        .map(|i| {
            let sample = i.wrapping_mul(1301).wrapping_add(7);
            sample.to_le_bytes().to_vec()
        })
        .flatten()
        .collect();
    let source = f.file("order.sol");
    fs::write(&source, modern(0x0D, 0x04, &payload)).unwrap();

    let little = f.file("order_le.wav");
    f.run(json!({
        "source": source, "action": "import", "output": &little, "pcm_endianness": "le"
    }));
    let (_, _, little_samples) = wav(&little);
    let expected: Vec<i16> = (0..64i16)
        .map(|i| i.wrapping_mul(1301).wrapping_add(7))
        .collect();
    assert_eq!(
        little_samples, expected,
        "the little-endian alias must decode as-is"
    );

    let big = f.file("order_be.wav");
    let r = f.run(json!({
        "source": source, "action": "import", "output": &big, "pcm_endianness": "big_endian"
    }));
    assert_eq!(r["encoding"], "pcm_s16_be");
    let (_, _, big_samples) = wav(&big);
    let swapped: Vec<i16> = expected.iter().map(|s| s.swap_bytes()).collect();
    assert_eq!(
        big_samples, swapped,
        "the big-endian reading must swap each pair"
    );

    // The default reading is the documented little-endian one.
    let default = f.file("order_default.wav");
    let r = f.run(json!({"source": source, "action": "import", "output": &default}));
    assert_eq!(r["encoding"], "pcm_s16_le");
    let (_, _, default_samples) = wav(&default);
    assert_eq!(default_samples, expected);

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn served_rpc_analyzes_imports_and_refuses_malformed_files_over_mcp() {
    let f = Files::new();
    let source = f.file("theme.sol");
    let payload = s16_payload(128);
    fs::write(&source, modern(0x0D, 0x04, &payload)).unwrap();
    let source_before = fs::read(&source).unwrap();

    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);

    // The operation is published with its schema.
    let listed = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let names: Vec<&str> = listed["tools"]
        .as_array()
        .expect("the tools list")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();
    assert!(
        names.contains(&OP),
        "the operation must be published: {names:?}"
    );

    // Analyze over the RPC reports the header geometry.
    let analysis = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": source, "action": "analyze"}),
    );
    assert_eq!(analysis["action"], "analyze");
    assert_eq!(analysis["header_version"], "modern");
    assert_eq!(analysis["encoding"], "pcm_s16_le");
    assert_eq!(analysis["channels"], 1);
    assert_eq!(analysis["sample_rate"], RATE);
    assert_eq!(analysis["frames"], 128);

    // Import over the RPC publishes the copy and leaves the source alone.
    let out = f.file("theme.wav");
    let result = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": source, "action": "import", "output": out, "workers": 2}),
    );
    assert_eq!(result["action"], "import");
    assert_eq!(result["format"], "wav");
    assert_eq!(result["frames"], 128);
    assert!(out.exists());
    let (sample_rate, channels, samples) = wav(&out);
    assert_eq!(sample_rate, u32::from(RATE));
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), 128);
    assert_eq!(fs::read(&source).unwrap(), source_before);

    // A malformed file is refused as a tool error, and the server stays up.
    let broken = f.file("broken.sol");
    let mut raw = modern(0x0D, 0x04, &s16_payload(64));
    raw.truncate(raw.len() - 20);
    fs::write(&broken, &raw).unwrap();
    let reply = movie_rpc::rpc_reply(
        port,
        &key,
        "tools/call",
        json!({"name": OP, "arguments": {"source": broken, "action": "import",
            "output": f.file("broken.wav")}}),
    );
    assert_eq!(reply["result"]["isError"], json!(true), "{reply}");
    assert!(
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .contains("Truncated"),
        "{reply}"
    );
    let after = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": source, "action": "analyze"}),
    );
    assert_eq!(after["frames"], 128, "the server must stay available");

    assert!(f.staged_leftovers().is_empty());
}

#[test]
fn connected_convert_and_silence_splitting_decode_sol_pcm_with_correct_flags() {
    let f = Files::new();

    // Mono 16-bit PCM (0x04) through `--convert`.
    let mono_payload = s16_payload(4096);
    let mono_sol = f.file("connected_mono16.sol");
    fs::write(&mono_sol, modern(0x0D, 0x04, &mono_payload)).unwrap();
    let mono_wav = f.file("connected_mono16.wav");
    let conv = f.cli(&[
        "--convert",
        mono_sol.to_str().unwrap(),
        mono_wav.to_str().unwrap(),
    ]);
    assert!(conv.status.success(), "{}", message(&conv));
    let (rate, channels, samples) = wav(&mono_wav);
    assert_eq!(rate, u32::from(RATE));
    assert_eq!(channels, 1);
    assert_eq!(samples.len(), 4096);
    for (i, &got) in samples.iter().enumerate() {
        let want = i16::from_le_bytes([mono_payload[i * 2], mono_payload[i * 2 + 1]]);
        assert_eq!(got, want, "mono16 sample {i}");
    }

    // Stereo 8-bit PCM (0x10) through `--convert` must preserve two channels.
    let stereo_payload: Vec<u8> = (0..1024usize)
        .flat_map(|i| [((i % 200) as u8).wrapping_add(28), 0x80u8])
        .collect();
    let stereo_sol = f.file("connected_stereo8.sol");
    fs::write(&stereo_sol, classic(0x0D, 0x10, &stereo_payload)).unwrap();
    let stereo_wav = f.file("connected_stereo8.wav");
    let conv = f.cli(&[
        "--convert",
        stereo_sol.to_str().unwrap(),
        stereo_wav.to_str().unwrap(),
    ]);
    assert!(conv.status.success(), "{}", message(&conv));
    let (rate, channels, samples) = wav(&stereo_wav);
    assert_eq!(rate, u32::from(RATE));
    assert_eq!(channels, 2);
    assert_eq!(samples.len(), stereo_payload.len());
    assert_eq!(samples[1], 0); // 0x80 -> 0 in signed 16-bit PCM

    // Connected `silence_splitting` path honors explicit workers on PCM SOL.
    let split_out = f.cli(&[
        "--silence_splitting",
        &json!({
            "source": mono_sol,
            "action": "analyze",
            "workers": 2
        })
        .to_string(),
    ]);
    assert!(split_out.status.success(), "{}", message(&split_out));
    let split_json: Value = serde_json::from_slice(&split_out.stdout)
        .unwrap_or_else(|_| panic!("{}", message(&split_out)));
    assert_eq!(split_json["workers"], 2);
    assert_eq!(split_json["sample_rate"], RATE);
}
