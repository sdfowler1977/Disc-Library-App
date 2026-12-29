//! End-to-end tests for the audio CD rip.
//!
//! The test material is a real Red Book audio CD image: the product's own
//! mastering path authors the BIN, the CUE sheet and the CD-TEXT pack area,
//! and the rip reads that image back. The assertions are on the bytes on
//! disk, not on the shape of the answers, so the tests cover the whole path
//! from the optical sectors to the library folder.

use disc_library::cd_rip;
use disc_library::disc_mastering;
use serde_json::{json, Value};
use sha2::Digest;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// The sample rate of a CD-DA.
const RATE: u32 = 44_100;
/// The number of stereo samples one CD-DA sector holds.
const SECTOR_SAMPLES: usize = 588;
/// The number of bytes one CD-DA sector holds.
const SECTOR_BYTES: usize = 2352;

/// A fresh folder inside `bloat/tmp/`, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join("cd-rip-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn join(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }

    /// The data folder the product reads its settings from.
    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// One second of a sine wave, as interleaved stereo 16-bit samples.
///
/// The amplitude stays low enough that the mastering quantisation and the
/// rip's own read back are exact, so the tests can compare the samples of a
/// ripped track with the samples that went into the image.
fn sine(frequency: f64, seconds: f64) -> Vec<i16> {
    let count = (seconds * RATE as f64).round() as usize;
    let mut samples = Vec::with_capacity(count * 2);
    for index in 0..count {
        let time = index as f64 / RATE as f64;
        let value = (std::f64::consts::TAU * frequency * time).sin() * 0.25;
        let sample = (value * 32767.0).round() as i16;
        samples.push(sample);
        samples.push(sample);
    }
    samples
}

/// Write a canonical 44-byte-header stereo 16-bit WAV file.
fn write_wav(path: &Path, samples: &[i16]) {
    let data = samples.len() as u32 * 2;
    let mut bytes = Vec::with_capacity(44 + data as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data).to_le_bytes());
    bytes.extend_from_slice(b"WAVE");
    bytes.extend_from_slice(b"fmt ");
    bytes.extend_from_slice(&16u32.to_le_bytes());
    bytes.extend_from_slice(&1u16.to_le_bytes());
    bytes.extend_from_slice(&2u16.to_le_bytes());
    bytes.extend_from_slice(&RATE.to_le_bytes());
    bytes.extend_from_slice(&(RATE * 4).to_le_bytes());
    bytes.extend_from_slice(&4u16.to_le_bytes());
    bytes.extend_from_slice(&16u16.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data.to_le_bytes());
    for sample in samples {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, bytes).expect("the source wave is written");
}

/// A real audio CD image, authored by the product's own mastering path.
struct Disc {
    cue: PathBuf,
    /// The samples of the first track, as they went into the image.
    first: Vec<i16>,
    /// The samples of the second track, as they went into the image.
    second: Vec<i16>,
}

/// Author a two-track audio CD image with a CD-TEXT pack area.
fn author_disc(scratch: &Scratch) -> Disc {
    let first = sine(440.0, 1.0);
    let second = sine(660.0, 1.0);
    let audio = scratch.join("audio");
    fs::create_dir_all(&audio).expect("the audio folder is created");
    let one = audio.join("one.wav");
    let two = audio.join("two.wav");
    write_wav(&one, &first);
    write_wav(&two, &second);

    let image = scratch.join("image");
    fs::create_dir_all(&image).expect("the image folder is created");
    let cue = image.join("night_sessions.cue");
    let response = disc_mastering::operation(&json!({
        "action": "author_cdda",
        "output": cue.to_string_lossy(),
        "album_title": "Night Sessions",
        "album_performer": "The Lantern",
        "genre": "Ambient",
        "date": "2026",
        "write_cdtext_binary": true,
        "tracks": [
            {
                "source": one.to_string_lossy(),
                "title": "Opening",
                "performer": "The Lantern",
                "pregap_frames": 150,
            },
            {
                "source": two.to_string_lossy(),
                "title": "Closing",
                "performer": "The Lantern",
                "pregap_frames": 150,
            },
        ],
    }))
    .expect("the disc image is authored");
    let bin = PathBuf::from(
        response["bin_path"]
            .as_str()
            .expect("the image names its bin"),
    );
    let cdt = PathBuf::from(
        response["cdt_path"]
            .as_str()
            .expect("the image names its cd-text"),
    );
    assert!(bin.is_file(), "the image carries its bin");
    assert!(cdt.is_file(), "the image carries its cd-text");
    Disc { cue, first, second }
}

/// The samples of a WAV file, read straight from its data chunk.
fn wav_samples(path: &Path) -> Vec<i16> {
    let bytes = fs::read(path).expect("the track file is read");
    assert_eq!(&bytes[..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    let mut cursor = 12usize;
    while cursor + 8 <= bytes.len() {
        let id = &bytes[cursor..cursor + 4];
        let size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let body = cursor + 8;
        if id == b"data" {
            let mut samples = Vec::with_capacity(size / 2);
            for chunk in bytes[body..body + size].chunks_exact(2) {
                samples.push(i16::from_le_bytes([chunk[0], chunk[1]]));
            }
            return samples;
        }
        cursor = body + size + (size % 2);
    }
    panic!("the track file carries no data chunk");
}

/// The RIFF INFO tags of a WAV file.
fn wav_info(path: &Path) -> Vec<(String, String)> {
    let bytes = fs::read(path).expect("the track file is read");
    let mut tags = Vec::new();
    let mut cursor = 12usize;
    while cursor + 8 <= bytes.len() {
        let id = String::from_utf8_lossy(&bytes[cursor..cursor + 4]).into_owned();
        let size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let body = cursor + 8;
        if id == "LIST" && &bytes[body..body + 4] == b"INFO" {
            let mut inner = body + 4;
            while inner + 8 <= body + size {
                let tag = String::from_utf8_lossy(&bytes[inner..inner + 4]).into_owned();
                let length = u32::from_le_bytes([
                    bytes[inner + 4],
                    bytes[inner + 5],
                    bytes[inner + 6],
                    bytes[inner + 7],
                ]) as usize;
                let text = String::from_utf8_lossy(&bytes[inner + 8..inner + 8 + length])
                    .trim_end_matches('\0')
                    .to_owned();
                tags.push((tag, text));
                inner += 8 + length + (length % 2);
            }
            return tags;
        }
        cursor = body + size + (size % 2);
    }
    tags
}

/// The library folder a rip writes into.
fn library_dir(scratch: &Scratch) -> PathBuf {
    scratch.join("library")
}

/// The album folder inside the library.
fn album_dir(scratch: &Scratch) -> PathBuf {
    library_dir(scratch)
        .join("Music")
        .join("The Lantern")
        .join("Night Sessions")
}

#[test]
fn the_table_of_contents_of_a_real_disc_reads_back() {
    let scratch = Scratch::new("toc");
    let disc = author_disc(&scratch);

    let response = cd_rip::operation(&json!({
        "action": "inspect",
        "source": disc.cue.to_string_lossy(),
    }))
    .expect("the disc is inspected");

    assert_eq!(response["action"], "inspect");
    assert!(
        response["source_kind"]
            .as_str()
            .expect("the source is named")
            .starts_with("disc image"),
        "the source is a disc image: {}",
        response["source_kind"]
    );
    assert_eq!(response["album"], "Night Sessions");
    assert_eq!(response["artist"], "The Lantern");
    assert_eq!(response["genre"], "Ambient");

    let tracks = response["tracks"]
        .as_array()
        .expect("the disc carries tracks");
    assert_eq!(tracks.len(), 2);
    assert_eq!(tracks[0]["number"], 1);
    assert_eq!(tracks[0]["title"], "Opening");
    assert_eq!(tracks[0]["performer"], "The Lantern");
    assert_eq!(tracks[1]["number"], 2);
    assert_eq!(tracks[1]["title"], "Closing");

    // One second of audio is seventy-five sectors, and the second track
    // carries a two-second pregap of its own.
    assert_eq!(tracks[0]["frames"], 75);
    assert_eq!(tracks[1]["frames"], 75);
    assert_eq!(tracks[1]["pregap_frames"], 150);
    assert_eq!(tracks[0]["duration_ms"], 1000);
    assert_eq!(tracks[1]["duration_ms"], 1000);
}

#[test]
fn the_cd_text_of_a_real_disc_reads_back() {
    let scratch = Scratch::new("cdtext");
    let disc = author_disc(&scratch);

    let response = cd_rip::operation(&json!({
        "action": "cdtext",
        "source": disc.cue.to_string_lossy(),
    }))
    .expect("the cd-text is read");

    let text = &response["cd_text"];
    assert_eq!(text["present"], true);
    assert_eq!(text["album_title"], "Night Sessions");
    // The CD-TEXT of this disc carries no genre pack of its own, so the
    // genre of the disc comes from the sheet that names it.
    assert!(text["genre"].is_null(), "the CD-TEXT carries no genre");
    assert_eq!(response["genre"], "Ambient");
    assert_eq!(text["first_track"], 1);
    assert_eq!(text["last_track"], 2);
    assert!(
        text["pack_count"].as_u64().expect("the packs are counted") > 0,
        "the disc carries packs"
    );

    let tracks = response["tracks"]
        .as_array()
        .expect("the cd-text names tracks");
    assert_eq!(tracks[0]["title"], "Opening");
    assert_eq!(tracks[0]["performer"], "The Lantern");
    assert_eq!(tracks[1]["title"], "Closing");
}

#[test]
fn a_rip_writes_the_tracks_into_the_library_with_their_tags() {
    let scratch = Scratch::new("rip");
    let disc = author_disc(&scratch);

    let response = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
    }))
    .expect("the disc is ripped");

    assert_eq!(response["written"], 2);
    assert_eq!(response["album"], "Night Sessions");
    assert_eq!(response["artist"], "The Lantern");
    assert_eq!(response["output_format"], "wav");

    let album = album_dir(&scratch);
    let opening = album.join("01 - Opening.wav");
    let closing = album.join("02 - Closing.wav");
    assert!(opening.is_file(), "the first track is in the library");
    assert!(closing.is_file(), "the second track is in the library");

    // The ripped audio is the audio of the disc, sample for sample.
    assert_eq!(wav_samples(&opening), disc.first);
    assert_eq!(wav_samples(&closing), disc.second);

    // The tags come from the CD-TEXT, not from the file name.
    let tags = wav_info(&opening);
    assert!(tags.contains(&("INAM".to_owned(), "Opening".to_owned())));
    assert!(tags.contains(&("IART".to_owned(), "The Lantern".to_owned())));
    assert!(tags.contains(&("IPRD".to_owned(), "Night Sessions".to_owned())));
    assert!(tags.contains(&("IGNR".to_owned(), "Ambient".to_owned())));
    assert!(tags.contains(&("ICRD".to_owned(), "2026".to_owned())));
    assert!(tags.contains(&("ITRK".to_owned(), "1".to_owned())));

    // The track sheet records what the rip did.
    let sheet = response["track_sheet"]
        .as_str()
        .expect("the rip writes a track sheet");
    let sheet_bytes = fs::read(sheet).expect("the track sheet is read");
    let sheet_text = String::from_utf8_lossy(&sheet_bytes);
    assert!(
        sheet_text.contains("Opening"),
        "the track sheet names the tracks"
    );
    assert!(sheet_text.contains("Closing"));
    assert!(sheet_text.contains("Night Sessions"));
}

#[test]
fn only_the_selected_tracks_are_ripped() {
    let scratch = Scratch::new("select");
    let disc = author_disc(&scratch);

    let response = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "tracks": [2],
    }))
    .expect("the disc is ripped");

    assert_eq!(response["written"], 1);
    let tracks = response["tracks"]
        .as_array()
        .expect("the rip names its tracks");
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0]["number"], 2);
    assert_eq!(tracks[0]["title"], "Closing");

    let album = album_dir(&scratch);
    assert!(album.join("02 - Closing.wav").is_file());
    assert!(!album.join("01 - Opening.wav").exists());
}

#[test]
fn the_pregap_is_ripped_only_when_it_is_asked_for() {
    let scratch = Scratch::new("pregap");
    let disc = author_disc(&scratch);

    // Without the pregap the second track starts at its own first sample.
    let plain = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "tracks": [2],
    }))
    .expect("the disc is ripped");
    let plain_samples = wav_samples(&PathBuf::from(
        plain["tracks"][0]["output"]
            .as_str()
            .expect("the rip names its file"),
    ));
    assert_eq!(plain_samples, disc.second);

    // With the pregap the track carries the two seconds of silence that
    // precede it on the disc. The rip goes into its own folder, so the two
    // rips of the same track do not stand in each other's way.
    let with_pregap = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).join("pregap").to_string_lossy(),
        "output_format": "wav",
        "tracks": [2],
        "include_pregap": true,
    }))
    .expect("the disc is ripped with its pregap");
    let pregap_samples = wav_samples(&PathBuf::from(
        with_pregap["tracks"][0]["output"]
            .as_str()
            .expect("the rip names its file"),
    ));
    let silence = 150 * SECTOR_SAMPLES * 2;
    assert_eq!(pregap_samples.len(), disc.second.len() + silence);
    assert!(
        pregap_samples[..silence].iter().all(|sample| *sample == 0),
        "the pregap is silence"
    );
    assert_eq!(&pregap_samples[silence..], &disc.second[..]);
}

#[test]
fn a_rip_refuses_to_replace_a_file_without_the_overwrite_flag() {
    let scratch = Scratch::new("overwrite");
    let disc = author_disc(&scratch);
    let request = json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
    });

    cd_rip::operation(&request).expect("the first rip writes the track");
    let refusal = cd_rip::operation(&request).expect_err("the second rip is refused");
    assert!(
        refusal.contains("refusing to overwrite"),
        "the refusal names the file: {refusal}"
    );

    let mut again = request.clone();
    again["overwrite"] = json!(true);
    cd_rip::operation(&again).expect("the rip replaces the track when it is asked to");
}

#[test]
fn the_operation_refuses_what_it_cannot_do() {
    let scratch = Scratch::new("refuse");
    let disc = author_disc(&scratch);

    let unknown_field = cd_rip::operation(&json!({
        "action": "inspect",
        "source": disc.cue.to_string_lossy(),
        "colour": "blue",
    }))
    .expect_err("an unknown field is refused");
    assert!(
        unknown_field.contains("colour"),
        "the refusal names the field"
    );

    let unknown_format = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "8-track",
    }))
    .expect_err("an unknown container is refused");
    assert!(
        unknown_format.contains("unsupported output format"),
        "the refusal names the container: {unknown_format}"
    );

    let missing_source = cd_rip::operation(&json!({
        "action": "inspect",
        "source": scratch.join("nowhere.cue").to_string_lossy(),
    }))
    .expect_err("a missing disc is refused");
    assert!(
        missing_source.contains("nowhere.cue"),
        "the refusal names the disc: {missing_source}"
    );

    let unknown_track = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "tracks": [9],
    }))
    .expect_err("a track the disc does not carry is refused");
    assert!(
        unknown_track.contains("9"),
        "the refusal names the track: {unknown_track}"
    );

    let missing_output = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
    }))
    .expect_err("a rip with no library folder is refused");
    assert!(
        missing_output.contains("output_dir"),
        "the refusal names the folder: {missing_output}"
    );
}

#[test]
fn the_operation_reports_what_it_can_do() {
    let response = cd_rip::operation(&json!({"action": "status"})).expect("the status is read");
    assert_eq!(response["action"], "status");
    assert_eq!(response["sample_rate"], RATE);
    assert_eq!(response["channels"], 2);
    assert_eq!(response["frame_bytes"], SECTOR_BYTES);
    let formats = response["output_formats"]
        .as_array()
        .expect("the containers are listed");
    assert!(formats.iter().any(|value| value == "wav"));
    assert!(formats.iter().any(|value| value == "flac"));
    assert_eq!(response["output_format"], "flac");
    assert_eq!(response["library_layout"], "Music/<artist>/<album>/<track>");
}

#[test]
fn the_saved_defaults_are_validated() {
    fn defaults(body: Value) -> serde_json::Map<String, Value> {
        body.as_object().expect("the body is an object").clone()
    }
    cd_rip::validate_defaults(&defaults(json!({"output_format": "flac"})))
        .expect("a known container is accepted");
    cd_rip::validate_defaults(&defaults(json!({"output_format": "8-track"})))
        .expect_err("an unknown container is refused");
    cd_rip::validate_defaults(&defaults(json!({"write_tags": true})))
        .expect("a known field is accepted");
    cd_rip::validate_defaults(&defaults(json!({"colour": "blue"})))
        .expect_err("an unknown field is refused");
    cd_rip::validate_default_field("bitrate_kbps", json!(192))
        .expect("a bitrate in range is accepted");
    cd_rip::validate_default_field("bitrate_kbps", json!(8))
        .expect_err("a bitrate out of range is refused");
}

#[test]
fn the_settings_registry_carries_the_rip_preferences() {
    use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};
    let mut registry = SettingsRegistry::new();
    for key in [
        "cd_rip.output_format",
        "cd_rip.name_template",
        "cd_rip.write_tags",
        "cd_rip.write_track_sheet",
        "cd_rip.include_pregap",
        "cd_rip.overwrite",
        "cd_rip.bitrate_kbps",
        "cd_rip.extraction_mode",
        "cd_rip.verify_reads",
        "cd_rip.max_rereads",
        "cd_rip.jitter_correction",
        "cd_rip.overlap_frames",
        "cd_rip.read_offset_samples",
        "cd_rip.abort_on_unrecoverable",
        "cd_rip.block_frames",
        "cd_rip.transfer_frames",
    ] {
        assert!(
            registry.descriptors().iter().any(|d| d.key == key),
            "the registry carries {key}"
        );
    }

    assert_eq!(registry.get_int("cd_rip.transfer_frames").unwrap(), 26);
    registry
        .set(
            "cd_rip.transfer_frames",
            SettingValue::Int(75),
            Origin::UserOverride,
        )
        .expect("any positive transfer_frames is accepted without artificial cap");
    assert_eq!(registry.get_int("cd_rip.transfer_frames").unwrap(), 75);
    assert!(
        registry
            .set(
                "cd_rip.transfer_frames",
                SettingValue::Int(0),
                Origin::UserOverride,
            )
            .is_err(),
        "zero transfer_frames is refused"
    );

    registry
        .set(
            "cd_rip.output_format",
            SettingValue::Text("mp3".into()),
            Origin::UserOverride,
        )
        .expect("a known container is accepted");
    let refused = registry.set(
        "cd_rip.output_format",
        SettingValue::Text("8-track".into()),
        Origin::UserOverride,
    );
    assert!(refused.is_err(), "an unknown container is refused");
}

// ---------------------------------------------------------------------------
// Command line and served RPC helpers.
// ---------------------------------------------------------------------------

/// The product binary under test.
fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// A command that reads the product's settings from `data`.
fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(binary());
    command.args(args).env("DISC_LIBRARY_DATA", data);
    command
}

/// Everything the command wrote, in one string.
fn combined(output: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// The settings file the served product reads; line index 9 is the MCP door
/// and must be true before `--serve` will listen.
fn seed_settings(data: &Path) {
    let settings =
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n";
    fs::write(data.join("settings"), settings).expect("the settings file is written");
}

#[test]
fn the_command_line_rips_a_disc() {
    let scratch = Scratch::new("cli");
    let disc = author_disc(&scratch);
    let body = json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
    })
    .to_string();

    let output = command(scratch.data().as_path(), &["--cd-rip", &body])
        .output()
        .expect("the product binary runs");
    assert!(
        output.status.success(),
        "the command line succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains("\"written\":2"),
        "the command line reports the rip: {text}"
    );
    assert!(album_dir(&scratch).join("01 - Opening.wav").is_file());
    assert!(album_dir(&scratch).join("02 - Closing.wav").is_file());
}

#[test]
fn the_command_line_refuses_what_the_operation_refuses() {
    let scratch = Scratch::new("cli-refuse");
    let disc = author_disc(&scratch);
    let body = json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "8-track",
    })
    .to_string();

    let output = command(scratch.data().as_path(), &["--cd-rip", &body])
        .output()
        .expect("the product binary runs");
    assert!(!output.status.success(), "the command line refuses");
    let text = combined(&output);
    assert!(
        text.contains("8-track")
            && (text.contains("output_format") || text.contains("unsupported output format")),
        "the refusal names the container: {text}"
    );
}

/// The served MCP surface.
struct Server {
    port: u16,
    key: String,
    child: Child,
}

impl Server {
    fn start(data: &Path) -> Self {
        let port = free_port();
        seed_settings(data);
        let mut child = command(data, &["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let mut stdout =
            BufReader::new(child.stdout.take().expect("the server prints its address"));
        let mut line = String::new();
        stdout
            .read_line(&mut line)
            .expect("the address line arrives");
        let address = line.trim().to_string();
        if !address.starts_with("http://127.0.0.1:") {
            let mut err = String::new();
            if let Some(mut stderr) = child.stderr.take() {
                let _ = stderr.read_to_string(&mut err);
            }
            panic!("the server did not serve on loopback: {address:?} {err}");
        }
        let key = fs::read_to_string(data.join("server.key"))
            .expect("the bearer key exists once the server starts");
        Server {
            port,
            key: key.trim().to_string(),
            child,
        }
    }

    fn post(&self, body: &Value) -> (u16, Value) {
        let payload = body.to_string();
        let mut stream =
            TcpStream::connect(("127.0.0.1", self.port)).expect("the server is reachable");
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .expect("the read timeout is set");
        let head = format!(
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            self.port,
            self.key,
            payload.len()
        );
        stream
            .write_all(head.as_bytes())
            .expect("the request head is sent");
        stream
            .write_all(payload.as_bytes())
            .expect("the request body is sent");
        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).expect("the response arrives");
        let split = raw
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .expect("the response is a complete HTTP message");
        let status = String::from_utf8_lossy(&raw[..split])
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .and_then(|code| code.parse().ok())
            .unwrap_or(0);
        let body = &raw[split + 4..];
        let value = if body.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(body).unwrap_or_else(|e| {
                panic!(
                    "the response parses: {e}: {}",
                    String::from_utf8_lossy(body)
                )
            })
        };
        (status, value)
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let (status, value) = self.post(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params,
        }));
        assert_eq!(status, 200, "the {method} request is answered");
        value
            .get("result")
            .unwrap_or_else(|| panic!("the {method} request returns a result: {value}"))
            .clone()
    }

    fn tools_list(&self) -> Value {
        self.rpc("tools/list", json!({}))
    }

    fn call(&self, name: &str, arguments: Value) -> Value {
        self.rpc("tools/call", json!({"name": name, "arguments": arguments}))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_mcp_surface_rips_a_disc() {
    let scratch = Scratch::new("mcp");
    let disc = author_disc(&scratch);
    let server = Server::start(scratch.data().as_path());

    let listed = server.tools_list();
    let tools = listed["tools"].as_array().expect("the tools are listed");
    let tool = tools
        .iter()
        .find(|tool| tool["name"] == "cd_rip")
        .expect("the rip is served as a tool");
    let properties = &tool["inputSchema"]["properties"];
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    assert!(properties.get("source").is_some(), "the tool takes a disc");
    assert!(
        properties.get("output_dir").is_some(),
        "the tool takes a library"
    );
    assert!(
        properties.get("tracks").is_some(),
        "the tool takes a track list"
    );
    assert!(
        properties.get("action").is_some(),
        "the tool takes an action"
    );
    for field in [
        "extraction_mode",
        "verify_reads",
        "max_rereads",
        "jitter_correction",
        "overlap_frames",
        "read_offset_samples",
        "abort_on_unrecoverable",
        "block_frames",
        "transfer_frames",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the MCP cd_rip schema exposes {field}"
        );
    }

    let called = server.call(
        "cd_rip",
        json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": library_dir(&scratch).to_string_lossy(),
            "output_format": "wav",
            "extraction_mode": "secure",
            "verify_reads": 2,
            "max_rereads": 4,
            "jitter_correction": true,
            "overlap_frames": 2,
            "transfer_frames": 64,
        }),
    );
    let text = called["content"][0]["text"]
        .as_str()
        .expect("the tool answers");
    assert!(
        text.contains("\"written\":2") && text.contains("\"transfer_frames\":64"),
        "the tool reports the rip with configured transfer_frames: {text}"
    );
    assert!(album_dir(&scratch).join("01 - Opening.wav").is_file());
    assert!(album_dir(&scratch).join("02 - Closing.wav").is_file());
}

// ---------------------------------------------------------------------------
// Repair regressions covering all 9 findings end-to-end.
// ---------------------------------------------------------------------------

/// Write an uncompressed 44.1 kHz 16-bit stereo AIFF file.
fn write_aiff(path: &Path, samples: &[i16]) {
    let sample_frames = (samples.len() / 2) as u32;
    let ssnd_data_len = samples.len() as u32 * 2;
    let ssnd_chunk_size = 8 + ssnd_data_len;
    let comm_chunk_size = 18u32;
    let form_size = 4 + (8 + comm_chunk_size) + (8 + ssnd_chunk_size);
    let mut bytes = Vec::with_capacity(form_size as usize + 8);
    bytes.extend_from_slice(b"FORM");
    bytes.extend_from_slice(&form_size.to_be_bytes());
    bytes.extend_from_slice(b"AIFF");
    // COMM chunk
    bytes.extend_from_slice(b"COMM");
    bytes.extend_from_slice(&comm_chunk_size.to_be_bytes());
    bytes.extend_from_slice(&2u16.to_be_bytes()); // channels
    bytes.extend_from_slice(&sample_frames.to_be_bytes());
    bytes.extend_from_slice(&16u16.to_be_bytes()); // sample size
                                                   // 44100.0 as 80-bit IEEE 754 extended float: 0x400E 0xAC44 0x0000 0x0000 0x0000
    bytes.extend_from_slice(&[0x40, 0x0e, 0xac, 0x44, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
    // SSND chunk
    bytes.extend_from_slice(b"SSND");
    bytes.extend_from_slice(&ssnd_chunk_size.to_be_bytes());
    bytes.extend_from_slice(&0u32.to_be_bytes()); // offset
    bytes.extend_from_slice(&0u32.to_be_bytes()); // blockSize
    for sample in samples {
        bytes.extend_from_slice(&sample.to_be_bytes());
    }
    fs::write(path, bytes).expect("the AIFF file is written");
}

#[test]
fn track_metadata_and_templates_cannot_escape_output_dir() {
    let scratch = Scratch::new("escape");
    let image = scratch.join("image");
    fs::create_dir_all(&image).unwrap();

    let samples = sine(440.0, 0.2);
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for s in &samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    let bin = image.join("evil.bin");
    fs::write(&bin, &pcm).unwrap();
    let cue = image.join("evil.cue");
    fs::write(
        &cue,
        "\
TITLE \"../../escaped_album\"
PERFORMER \"../../../escaped_artist\"
FILE \"evil.bin\" BINARY
  TRACK 01 AUDIO
    TITLE \"../../../../pwned\\track\"
    PERFORMER \"../evil\"
    INDEX 01 00:00:00
",
    )
    .unwrap();

    let out_root = scratch.join("safe_library");
    let resp = cd_rip::operation(&json!({
        "action": "rip",
        "source": cue.to_string_lossy(),
        "output_dir": out_root.to_string_lossy(),
        "output_format": "wav",
    }))
    .expect("malicious disc metadata is sanitized safely");

    assert_eq!(resp["status"], "completed");
    assert_eq!(resp["written"], 1);
    let written_path = PathBuf::from(resp["tracks"][0]["output"].as_str().unwrap());
    assert!(written_path.is_file());
    let canon_root = fs::canonicalize(&out_root).unwrap();
    let canon_written = fs::canonicalize(&written_path).unwrap();
    assert!(
        canon_written.starts_with(&canon_root),
        "ripped track {} must stay inside {}",
        canon_written.display(),
        canon_root.display()
    );
    assert!(!scratch.join("pwned").exists());
    assert!(!scratch.join("escaped_album").exists());

    // Traversal in name_template is refused outright.
    let err = cd_rip::operation(&json!({
        "action": "rip",
        "source": cue.to_string_lossy(),
        "output_dir": out_root.to_string_lossy(),
        "output_format": "wav",
        "name_template": "../{index} - {title}",
    }))
    .expect_err("traversal template must be refused");
    assert!(err.contains("name template"), "clear refusal: {err}");
}

#[test]
fn multi_file_cue_file_kinds_and_synthetic_pregap_work_end_to_end() {
    let scratch = Scratch::new("multifile");
    let image = scratch.join("image");
    fs::create_dir_all(&image).unwrap();

    // 1 second each = 75 frames = 44100 stereo samples.
    let t1_samples = sine(440.0, 1.0);
    let t2_samples = sine(554.37, 1.0);
    // Stored INDEX 00 pregap for Track 3 appended to end of track02.bin (0.2s = 15 frames)
    let t3_pregap_samples = sine(220.0, 0.2);
    let t3_samples = sine(659.25, 1.0);

    // File 1: WAVE
    write_wav(&image.join("track01.wav"), &t1_samples);
    // File 2: MOTOROLA (big-endian raw 2352-byte frames): Track 2 + Track 3 INDEX 00 stored pregap
    let mut motorola = Vec::with_capacity((t2_samples.len() + t3_pregap_samples.len()) * 2);
    for s in t2_samples.iter().chain(t3_pregap_samples.iter()) {
        motorola.extend_from_slice(&s.to_be_bytes());
    }
    fs::write(image.join("track02.bin"), &motorola).unwrap();
    // File 3: AIFF (big-endian PCM inside FORM/AIFF)
    write_aiff(&image.join("track03.aiff"), &t3_samples);

    let cue = image.join("multi.cue");
    fs::write(
        &cue,
        "\
TITLE \"Multi File Suite\"
PERFORMER \"Quartet\"
FILE \"track01.wav\" WAVE
  TRACK 01 AUDIO
    TITLE \"Wave One\"
    PREGAP 00:01:00
    INDEX 01 00:00:00
FILE \"track02.bin\" MOTOROLA
  TRACK 02 AUDIO
    TITLE \"Motorola Two\"
    PREGAP 00:01:00
    INDEX 01 00:00:00
  TRACK 03 AUDIO
    TITLE \"Aiff Three\"
    INDEX 00 00:01:00
FILE \"track03.aiff\" AIFF
    INDEX 01 00:00:00
",
    )
    .unwrap();

    // Inspect verifies synthetic PREGAP did not truncate Track 1 and INDEX 00 is preserved.
    let inspected = cd_rip::operation(&json!({
        "action": "inspect",
        "source": cue.to_string_lossy(),
    }))
    .expect("multi-file CUE inspects cleanly");
    let trks = inspected["tracks"].as_array().unwrap();
    assert_eq!(trks.len(), 3);
    assert_eq!(trks[0]["frames"], 75);
    assert_eq!(trks[0]["synthetic_pregap_frames"], 75);
    assert_eq!(trks[1]["frames"], 75);
    assert_eq!(trks[1]["synthetic_pregap_frames"], 75);
    assert_eq!(trks[2]["frames"], 75);
    assert_eq!(trks[2]["stored_pregap_frames"], 15);

    // Rip WITHOUT pregap: every track matches exact original PCM sample-for-sample.
    let plain = cd_rip::operation(&json!({
        "action": "rip",
        "source": cue.to_string_lossy(),
        "output_dir": scratch.join("plain").to_string_lossy(),
        "output_format": "wav",
    }))
    .expect("multi-file rip without pregap succeeds");
    assert_eq!(plain["written"], 3);
    assert_eq!(
        wav_samples(Path::new(plain["tracks"][0]["output"].as_str().unwrap())),
        t1_samples
    );
    assert_eq!(
        wav_samples(Path::new(plain["tracks"][1]["output"].as_str().unwrap())),
        t2_samples
    );
    assert_eq!(
        wav_samples(Path::new(plain["tracks"][2]["output"].as_str().unwrap())),
        t3_samples
    );

    // Rip WITH pregap: Track 1 & 2 get 1s synthetic silence; Track 3 gets stored INDEX 00 audio.
    let with_gap = cd_rip::operation(&json!({
        "action": "rip",
        "source": cue.to_string_lossy(),
        "output_dir": scratch.join("with_gap").to_string_lossy(),
        "output_format": "wav",
        "include_pregap": true,
    }))
    .expect("multi-file rip with pregap succeeds");
    let silence_1s = 75 * SECTOR_SAMPLES * 2;
    let t1_gap = wav_samples(Path::new(with_gap["tracks"][0]["output"].as_str().unwrap()));
    assert_eq!(t1_gap.len(), silence_1s + t1_samples.len());
    assert!(t1_gap[..silence_1s].iter().all(|&s| s == 0));
    assert_eq!(&t1_gap[silence_1s..], &t1_samples[..]);

    let t2_gap = wav_samples(Path::new(with_gap["tracks"][1]["output"].as_str().unwrap()));
    assert_eq!(t2_gap.len(), silence_1s + t2_samples.len());
    assert!(t2_gap[..silence_1s].iter().all(|&s| s == 0));
    assert_eq!(&t2_gap[silence_1s..], &t2_samples[..]);

    let t3_gap = wav_samples(Path::new(with_gap["tracks"][2]["output"].as_str().unwrap()));
    let mut expected_t3 = t3_pregap_samples.clone();
    expected_t3.extend_from_slice(&t3_samples);
    assert_eq!(t3_gap, expected_t3);

    // Unsupported declared file kind (MP3) is refused instead of treated as raw PCM.
    let bad_cue = image.join("bad.cue");
    fs::write(
        &bad_cue,
        "FILE \"track01.wav\" MP3\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n",
    )
    .unwrap();
    let bad_err = cd_rip::operation(&json!({
        "action": "inspect",
        "source": bad_cue.to_string_lossy(),
    }))
    .expect_err("MP3 file kind is refused");
    assert!(
        bad_err.contains("MP3"),
        "refusal names unsupported kind: {bad_err}"
    );
}

/// Synthetic CD-DA media for testing partial read failures, rereads, jitter, and receipts.
struct TestDriveMedia {
    toc: cd_rip::toc::Toc,
    pcm: Vec<u8>,
    fail_from_frame: Option<u64>,
    passes_by_frame: std::collections::BTreeMap<u64, usize>,
    corrupt_once: std::collections::BTreeMap<u64, Vec<usize>>,
    io_fail_once: std::collections::BTreeSet<u64>,
    jitter_by_frame: std::collections::BTreeMap<u64, i32>,
}

impl TestDriveMedia {
    fn two_tracks(t1: &[i16], t2: &[i16]) -> Self {
        let mut pcm = Vec::with_capacity((t1.len() + t2.len()) * 2);
        for s in t1.iter().chain(t2.iter()) {
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let t1_frames = (t1.len() * 2 / SECTOR_BYTES) as u64;
        let total_frames = (pcm.len() / SECTOR_BYTES) as u64;
        let toc = cd_rip::toc::Toc::from_starts(
            &[(1, 0, None, 1), (2, t1_frames, None, 1)],
            total_frames,
        );
        Self {
            toc,
            pcm,
            fail_from_frame: None,
            passes_by_frame: std::collections::BTreeMap::new(),
            corrupt_once: std::collections::BTreeMap::new(),
            io_fail_once: std::collections::BTreeSet::new(),
            jitter_by_frame: std::collections::BTreeMap::new(),
        }
    }
}

impl cd_rip::media::CddaMedia for TestDriveMedia {
    fn toc(&mut self) -> Result<cd_rip::toc::Toc, String> {
        Ok(self.toc.clone())
    }

    fn cd_text(&mut self) -> Result<Option<cd_rip::cdtext::CdText>, String> {
        Ok(None)
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let pass = {
            let e = self.passes_by_frame.entry(frame).or_insert(0);
            let p = *e;
            *e += 1;
            p
        };
        if let Some(cut) = self.fail_from_frame {
            if frame + u64::from(frames) > cut {
                return Err(format!("unreadable scratch at frame {cut}"));
            }
        }
        if pass == 0 && self.io_fail_once.contains(&frame) {
            return Err(format!("transient drive read fault at frame {frame}"));
        }
        let total_samples = self.pcm.len() / 4;
        let want_samples = frames as usize * SECTOR_SAMPLES;
        let base_sample = frame as isize * SECTOR_SAMPLES as isize;
        let shift = self.jitter_by_frame.get(&frame).copied().unwrap_or(0) as isize;
        let mut out = vec![0u8; want_samples * 4];
        for i in 0..want_samples {
            let src = base_sample + (i as isize) - shift;
            if src >= 0 && (src as usize) < total_samples {
                let s = src as usize * 4;
                let d = i * 4;
                out[d..d + 4].copy_from_slice(&self.pcm[s..s + 4]);
            }
        }
        if pass == 0 {
            if let Some(idxs) = self.corrupt_once.get(&frame) {
                for &idx in idxs {
                    if idx < out.len() {
                        out[idx] ^= 0xff;
                    }
                }
            }
        }
        Ok(out)
    }

    fn describe(&self) -> String {
        "synthetic test drive".to_owned()
    }

    fn total_frames(&self) -> Option<u64> {
        Some(self.toc.lead_out_frame)
    }
}

#[test]
fn failed_reads_stage_cleanly_publish_completed_tracks_and_remove_incomplete_wavs() {
    let scratch = Scratch::new("staged-fail");
    let t1 = sine(440.0, 0.4); // 30 frames
    let t2 = sine(660.0, 0.4); // 30 frames (frames 30..60)
    let mut media = TestDriveMedia::two_tracks(&t1, &t2);
    // Fail midway through Track 2 (after block 0 of Track 2 has already written WAV bytes!).
    media.fail_from_frame = Some(45);

    let req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "block_frames": 10,
        "album": "Staged Album",
        "artist": "Staged Artist",
    }))
    .unwrap();

    let resp = cd_rip::rip_with_media(&req, &mut media).expect("returns truthful per-track report");
    assert_eq!(resp["status"], "partial");
    assert_eq!(resp["written"], 1);
    assert_eq!(resp["failed"], 1);

    let tracks = resp["tracks"].as_array().unwrap();
    assert_eq!(tracks.len(), 2);
    assert_eq!(tracks[0]["status"], "completed");
    assert_eq!(tracks[1]["status"], "failed");
    assert!(tracks[1]["output"].is_null());
    assert!(tracks[1]["error"]
        .as_str()
        .unwrap()
        .contains("unreadable scratch"));

    // Track 1 is published and exact; Track 2 has NO partial WAV and NO leftover staging file!
    let album = library_dir(&scratch)
        .join("Music")
        .join("Staged Artist")
        .join("Staged Album");
    let t1_path = PathBuf::from(tracks[0]["output"].as_str().unwrap());
    assert_eq!(wav_samples(&t1_path), t1);
    assert!(
        !album.join("02 - Track 02.wav").exists(),
        "no partial WAV left behind"
    );
    for entry in fs::read_dir(&album).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        assert!(
            !name.contains(".staging-"),
            "no leftover staging file: {name}"
        );
    }
}

#[test]
fn descriptive_sha256_read_failure_does_not_turn_completed_output_into_failure() {
    let scratch = Scratch::new("sha-desc");
    let t1 = sine(440.0, 0.2);
    let t2 = sine(660.0, 0.2);
    let mut media = TestDriveMedia::two_tracks(&t1, &t2);
    let req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "album": "Receipt Album",
        "artist": "Receipt Artist",
    }))
    .unwrap();

    let resp = cd_rip::rip_with_media_and_hasher(&req, &mut media, |_| {
        Err("simulated post-write readback error".to_owned())
    })
    .expect("completed track stays completed even if descriptive SHA-256 read fails");

    assert_eq!(resp["status"], "completed");
    assert_eq!(resp["written"], 1);
    assert_eq!(resp["failed"], 0);
    let track = &resp["tracks"][0];
    assert_eq!(track["status"], "completed");
    assert!(track["sha256"].is_null());
    assert!(track["sha256_error"]
        .as_str()
        .unwrap()
        .contains("simulated post-write readback error"));
    let out_path = PathBuf::from(track["output"].as_str().unwrap());
    assert_eq!(wav_samples(&out_path), t1);
}

#[test]
fn secure_extraction_rereads_and_jitter_correction_recover_bit_exact_audio() {
    let scratch = Scratch::new("secure-e2e");
    let t1 = sine(440.0, 0.4); // 30 frames (0..30)
    let t2 = sine(587.33, 0.4); // 30 frames (30..60)
    let mut media = TestDriveMedia::two_tracks(&t1, &t2);
    // Track 1: corrupt pass 0 at frame 0, inject transient I/O error at block 1 (frame 8 with 2-frame overlap).
    media.corrupt_once.insert(0, vec![120, 121, 900]);
    media.io_fail_once.insert(8);
    // Track 2: inject +19 sample jitter at block 1 (frame 38) and -27 sample jitter at block 2 (frame 48).
    media.jitter_by_frame.insert(38, 19);
    media.jitter_by_frame.insert(48, -27);

    let req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": library_dir(&scratch).to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "secure",
        "verify_reads": 2,
        "max_rereads": 6,
        "jitter_correction": true,
        "overlap_frames": 2,
        "abort_on_unrecoverable": true,
        "block_frames": 10,
        "album": "Secure Album",
        "artist": "Secure Artist",
    }))
    .unwrap();

    let resp = cd_rip::rip_with_media(&req, &mut media).expect("secure rip succeeds");
    assert_eq!(resp["status"], "completed");
    assert_eq!(resp["written"], 2);
    assert_eq!(resp["failed"], 0);

    let tr1 = &resp["tracks"][0];
    let tr2 = &resp["tracks"][1];
    assert_eq!(wav_samples(Path::new(tr1["output"].as_str().unwrap())), t1);
    assert_eq!(wav_samples(Path::new(tr2["output"].as_str().unwrap())), t2);
    assert_eq!(tr1["secure"]["verified"], true);
    assert!(tr1["secure"]["rereads"].as_u64().unwrap() >= 2);
    assert_eq!(tr1["secure"]["recovered_blocks"], 2);
    assert_eq!(tr2["secure"]["verified"], true);
    assert!(tr2["secure"]["jitter_corrections"].as_u64().unwrap() >= 2);
    assert_eq!(tr2["secure"]["max_jitter_samples"], 27);
}

#[test]
fn drive_toc_skips_data_tracks_and_windows_cdda_is_implemented() {
    // Mixed-mode & CD-Extra filtering keeps audio tracks only and clips audio before data tracks.
    let toc = cd_rip::toc::Toc::from_drive_entries(
        &[(1, 150, true), (2, 1000, true), (3, 2000, false)],
        5000,
    )
    .expect("audio tracks kept");
    assert_eq!(toc.tracks.len(), 2);
    assert_eq!(toc.tracks[1].end_frame, 1999);

    // MMC CD-TEXT CDB uses opcode 0x43 format 0x05 (never 0xbe).
    let cdb = disc_os_ffi::cdda::build_read_cd_text_cdb(1024);
    assert_eq!(cdb[0], 0x43);
    assert_eq!(cdb[2], 0x05);
    assert_eq!(u16::from_be_bytes([cdb[7], cdb[8]]), 1024);

    // On Windows, opening a non-existent device path exercises native Win32 CreateFileW
    // and returns an OS error rather than ErrorKind::Unsupported.
    #[cfg(windows)]
    {
        let err = disc_os_ffi::cdda::CddaDrive::open(Path::new(r"\\.\CdRom254"))
            .err()
            .expect("non-existent device fails");
        assert_ne!(
            err.kind(),
            std::io::ErrorKind::Unsupported,
            "Windows CD-DA drive access must be natively implemented, not Unsupported: {err}"
        );
    }

    // Status exposes all configurable secure extraction parameters.
    let st = cd_rip::operation(&json!({"action": "status"})).unwrap();
    assert_eq!(st["extraction_mode"], "secure");
    assert_eq!(st["verify_reads"], 2);
    assert_eq!(st["max_rereads"], 8);
    assert_eq!(st["jitter_correction"], true);
    assert_eq!(st["overlap_frames"], 2);
    assert_eq!(st["read_offset_samples"], 0);
    assert_eq!(st["abort_on_unrecoverable"], false);
    assert_eq!(st["block_frames"], 75);
    assert_eq!(st["transfer_frames"], 26);
}

#[test]
fn incremental_track_rips_preserve_existing_track_sheet_entries_and_honor_overwrite() {
    let scratch = Scratch::new("track-sheet-merge");
    let disc = author_disc(&scratch);
    let lib = library_dir(&scratch);
    let album = album_dir(&scratch);
    let sheet_path = album.join("track-sheet.json");

    // 1. Rip Track 1 with overwrite=false: creates track-sheet.json with Track 1.
    let first = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "overwrite": false,
    }))
    .expect("track 1 rip succeeds");
    assert_eq!(first["status"], "completed");
    assert_eq!(first["written"], 1);
    assert_eq!(first["track_sheet"], sheet_path.display().to_string());
    assert_eq!(first["track_sheet_status"], "written");
    assert!(first["track_sheet_error"].is_null());

    let sheet_after_one: Value = serde_json::from_slice(&fs::read(&sheet_path).unwrap()).unwrap();
    assert_eq!(sheet_after_one["tracks"].as_array().unwrap().len(), 1);
    assert_eq!(sheet_after_one["tracks"][0]["number"], 1);
    let original_t1_sha = sheet_after_one["tracks"][0]["sha256"]
        .as_str()
        .expect("track 1 sha256 recorded")
        .to_owned();

    // 2. Rip Track 2 from the same album with overwrite=false:
    //    must preserve Track 1's entry and add Track 2.
    let second = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [2],
        "overwrite": false,
    }))
    .expect("track 2 rip succeeds");
    assert_eq!(second["status"], "completed");
    assert_eq!(second["written"], 1);
    assert_eq!(second["track_sheet"], sheet_path.display().to_string());
    assert_eq!(second["track_sheet_status"], "updated");
    assert!(second["track_sheet_error"].is_null());
    assert_eq!(wav_samples(&album.join("02 - Closing.wav")), disc.second);

    let sheet_after_two: Value = serde_json::from_slice(&fs::read(&sheet_path).unwrap()).unwrap();
    let merged_tracks = sheet_after_two["tracks"].as_array().unwrap();
    assert_eq!(
        merged_tracks.len(),
        2,
        "earlier track 1 entry must be preserved when track 2 is added: {sheet_after_two}"
    );
    assert_eq!(merged_tracks[0]["number"], 1);
    assert_eq!(merged_tracks[0]["title"], "Opening");
    assert_eq!(merged_tracks[0]["sha256"], original_t1_sha);
    assert_eq!(merged_tracks[1]["number"], 2);
    assert_eq!(merged_tracks[1]["title"], "Closing");

    // 3. Remove Track 1 WAV while keeping track-sheet.json intact, then re-rip Track 1
    //    with overwrite=false: Track 1 audio completes, while the conflicting track-sheet
    //    entry is NOT overwritten and the sidecar refusal is reported without hiding Track 1.
    let sheet_bytes_before_conflict = fs::read(&sheet_path).unwrap();
    fs::remove_file(album.join("01 - Opening.wav")).unwrap();
    let conflict = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "overwrite": false,
    }))
    .expect("completed track must not be hidden by track-sheet overwrite refusal");
    assert_eq!(conflict["status"], "completed");
    assert_eq!(conflict["written"], 1);
    assert_eq!(conflict["failed"], 0);
    assert_eq!(conflict["tracks"][0]["status"], "completed");
    assert_eq!(wav_samples(&album.join("01 - Opening.wav")), disc.first);
    assert!(conflict["track_sheet"].is_null());
    assert_eq!(conflict["track_sheet_status"], "refused");
    assert!(conflict["track_sheet_error"]
        .as_str()
        .unwrap_or("")
        .contains("refusing to overwrite"));
    assert_eq!(
        fs::read(&sheet_path).unwrap(),
        sheet_bytes_before_conflict,
        "conflicting track-sheet.json must remain untouched when overwrite=false"
    );

    // 4. Re-rip Track 1 with overwrite=true: replaces Track 1 entry while still preserving Track 2.
    let replaced = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "overwrite": true,
    }))
    .expect("overwrite=true updates track 1 entry cleanly");
    assert_eq!(replaced["track_sheet"], sheet_path.display().to_string());
    assert_eq!(replaced["track_sheet_status"], "updated");
    assert!(replaced["track_sheet_error"].is_null());
    let sheet_after_replace: Value =
        serde_json::from_slice(&fs::read(&sheet_path).unwrap()).unwrap();
    let replaced_tracks = sheet_after_replace["tracks"].as_array().unwrap();
    assert_eq!(replaced_tracks.len(), 2);
    assert_eq!(replaced_tracks[0]["number"], 1);
    assert_eq!(replaced_tracks[1]["number"], 2);

    // 5. Custom/non-sheet track-sheet.json is never clobbered when overwrite=false,
    //    and its refusal never hides completed tracks; overwrite=true replaces it.
    let custom_lib = scratch.join("custom_sheet_lib");
    let custom_album = custom_lib
        .join("Music")
        .join("The Lantern")
        .join("Night Sessions");
    fs::create_dir_all(&custom_album).unwrap();
    let custom_sheet = custom_album.join("track-sheet.json");
    let sentinel = br#"{"custom":"keep-me"}"#;
    fs::write(&custom_sheet, sentinel).unwrap();

    let preserved = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": custom_lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "overwrite": false,
    }))
    .expect("completed track is returned even when custom track-sheet cannot be overwritten");
    assert_eq!(preserved["status"], "completed");
    assert_eq!(preserved["written"], 1);
    assert_eq!(preserved["tracks"][0]["status"], "completed");
    assert_eq!(
        wav_samples(&custom_album.join("01 - Opening.wav")),
        disc.first
    );
    assert!(preserved["track_sheet"].is_null());
    assert_eq!(preserved["track_sheet_status"], "refused");
    assert!(preserved["track_sheet_error"].as_str().is_some());
    assert_eq!(fs::read(&custom_sheet).unwrap(), sentinel);

    let overwritten = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": custom_lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [2],
        "overwrite": true,
    }))
    .expect("overwrite=true replaces non-sheet track-sheet.json");
    assert_eq!(
        overwritten["track_sheet"],
        custom_sheet.display().to_string()
    );
    assert_eq!(overwritten["track_sheet_status"], "written");
    assert!(overwritten["track_sheet_error"].is_null());
    let fresh_sheet: Value = serde_json::from_slice(&fs::read(&custom_sheet).unwrap()).unwrap();
    assert_eq!(fresh_sheet["tracks"].as_array().unwrap().len(), 1);
    assert_eq!(fresh_sheet["tracks"][0]["number"], 2);

    // 6. On Unix, a symlink track-sheet.json is refused without hiding completed tracks.
    #[cfg(unix)]
    {
        let sym_lib = scratch.join("symlink_sheet_lib");
        let sym_album = sym_lib
            .join("Music")
            .join("The Lantern")
            .join("Night Sessions");
        fs::create_dir_all(&sym_album).unwrap();
        let outside = scratch.join("outside-target.json");
        fs::write(&outside, b"untouched").unwrap();
        std::os::unix::fs::symlink(&outside, sym_album.join("track-sheet.json")).unwrap();

        let sym_resp = cd_rip::operation(&json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": sym_lib.to_string_lossy(),
            "output_format": "wav",
            "tracks": [1],
            "overwrite": true,
        }))
        .expect("symlink sidecar refusal must not hide completed track");
        assert_eq!(sym_resp["status"], "completed");
        assert_eq!(sym_resp["written"], 1);
        assert_eq!(sym_resp["tracks"][0]["status"], "completed");
        assert_eq!(wav_samples(&sym_album.join("01 - Opening.wav")), disc.first);
        assert!(sym_resp["track_sheet"].is_null());
        assert_eq!(sym_resp["track_sheet_status"], "refused");
        assert!(sym_resp["track_sheet_error"]
            .as_str()
            .unwrap_or("")
            .contains("symlink"));
        assert_eq!(fs::read(&outside).unwrap(), b"untouched");
    }
}

#[test]
fn burst_extraction_reports_truthfully_unverified_while_secure_verifies() {
    let scratch = Scratch::new("burst-truth");
    let disc = author_disc(&scratch);

    // Burst mode: single-pass reads, never verified.
    let burst = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": scratch.join("burst_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "block_frames": 25,
    }))
    .expect("burst rip succeeds");
    assert_eq!(burst["status"], "completed");
    assert_eq!(burst["written"], 2);
    for (idx, expected) in [(&disc.first), (&disc.second)].into_iter().enumerate() {
        let track = &burst["tracks"][idx];
        assert_eq!(
            wav_samples(Path::new(track["output"].as_str().unwrap())),
            *expected
        );
        let sec = &track["secure"];
        assert_eq!(sec["mode"], "burst");
        assert_eq!(
            sec["verified"], false,
            "burst extraction must report verified=false: {sec}"
        );
        let blocks = sec["blocks_read"].as_u64().unwrap();
        assert!(blocks > 0);
        assert_eq!(
            sec["unverified_blocks"].as_u64().unwrap(),
            blocks,
            "all burst blocks are unverified: {sec}"
        );
        assert_eq!(sec["total_read_passes"].as_u64().unwrap(), blocks);
        assert_eq!(sec["rereads"].as_u64().unwrap(), 0);
    }

    // Secure mode with verify_reads=1 also performs no multi-pass verification.
    let single_pass = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": scratch.join("single_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "secure",
        "verify_reads": 1,
        "block_frames": 25,
    }))
    .expect("single-pass secure rip succeeds");
    let sec_one = &single_pass["tracks"][0]["secure"];
    assert_eq!(
        sec_one["verified"], false,
        "verify_reads=1 does not verify: {sec_one}"
    );
    assert_eq!(
        sec_one["unverified_blocks"].as_u64().unwrap(),
        sec_one["blocks_read"].as_u64().unwrap()
    );

    // Secure mode with verify_reads=2 verifies every block with at least 2 matching passes.
    let secure = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": scratch.join("secure_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "secure",
        "verify_reads": 2,
        "block_frames": 25,
    }))
    .expect("secure rip succeeds");
    let sec_two = &secure["tracks"][0]["secure"];
    assert_eq!(sec_two["mode"], "secure");
    assert_eq!(sec_two["verified"], true);
    assert_eq!(sec_two["unverified_blocks"], 0);
    let blocks = sec_two["blocks_read"].as_u64().unwrap();
    assert!(sec_two["total_read_passes"].as_u64().unwrap() >= blocks * 2);
}

/// Optical drive test double that routes every frame read through
/// `disc_os_ffi::cdda::execute_chunked_transfer`, faithfully modeling
/// user-configured transfer sizes, adapter descriptor limits, and real
/// Windows driver transfer-size rejections (`ERROR_INVALID_PARAMETER = 87`).
struct ChunkedDriveMedia {
    pcm: Vec<u8>,
    toc: cd_rip::toc::Toc,
    transfer_frames: u32,
    effective_transfer_frames: u32,
    adapter_limit_frames: Option<u32>,
    driver_max_frames: Option<u32>,
    learned_driver_limit: Option<u32>,
    transfers_issued: u64,
    constraint_reductions: u64,
    observed_chunks: Vec<u32>,
}

impl ChunkedDriveMedia {
    fn two_tracks(
        t1: &[i16],
        t2: &[i16],
        adapter_limit_frames: Option<u32>,
        driver_max_frames: Option<u32>,
    ) -> Self {
        let f1 = (t1.len() * 2) as u64 / 2352;
        let f2 = (t2.len() * 2) as u64 / 2352;
        let mut pcm = Vec::with_capacity(((f1 + f2) * 2352) as usize);
        for &s in t1.iter().chain(t2.iter()) {
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        let toc = cd_rip::toc::Toc::from_drive_entries(&[(1, 0, true), (2, f1, true)], f1 + f2)
            .expect("valid test TOC");
        let default_tf = disc_os_ffi::cdda::DEFAULT_TRANSFER_FRAMES;
        let effective = adapter_limit_frames
            .filter(|&l| l >= 1 && l < default_tf)
            .unwrap_or(default_tf);
        Self {
            pcm,
            toc,
            transfer_frames: default_tf,
            effective_transfer_frames: effective,
            adapter_limit_frames,
            driver_max_frames,
            learned_driver_limit: None,
            transfers_issued: 0,
            constraint_reductions: 0,
            observed_chunks: Vec::new(),
        }
    }
}

impl cd_rip::media::CddaMedia for ChunkedDriveMedia {
    fn toc(&mut self) -> Result<cd_rip::toc::Toc, String> {
        Ok(self.toc.clone())
    }

    fn cd_text(&mut self) -> Result<Option<cd_rip::cdtext::CdText>, String> {
        Ok(None)
    }

    fn read_frames(&mut self, frame: u64, frames: u32) -> Result<Vec<u8>, String> {
        let mut buf = vec![0u8; frames as usize * disc_os_ffi::cdda::CDDA_FRAME_BYTES];
        let driver_max = self.driver_max_frames;
        let pcm = &self.pcm;
        let observed = &mut self.observed_chunks;
        let (_, stats) = disc_os_ffi::cdda::execute_chunked_transfer(
            frame as u32,
            frames,
            self.transfer_frames,
            self.adapter_limit_frames,
            self.learned_driver_limit,
            &mut buf,
            |cursor, chunk, dest| {
                observed.push(chunk);
                if let Some(limit) = driver_max {
                    if chunk > limit {
                        return Err(disc_os_ffi::cdda::TransferFailure::TransferTooLarge(
                            std::io::Error::from_raw_os_error(87),
                        ));
                    }
                }
                let start = cursor as usize * disc_os_ffi::cdda::CDDA_FRAME_BYTES;
                let end = start + dest.len();
                if end > pcm.len() {
                    return Err(disc_os_ffi::cdda::TransferFailure::Other(
                        std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "past end of disc"),
                    ));
                }
                dest.copy_from_slice(&pcm[start..end]);
                Ok(dest.len())
            },
        )
        .map_err(|e| format!("simulated drive read error: {e}"))?;
        self.effective_transfer_frames = stats.effective_transfer_frames;
        if stats.effective_transfer_frames < stats.requested_transfer_frames {
            self.learned_driver_limit = Some(stats.effective_transfer_frames);
        }
        self.transfers_issued += stats.transfers_issued;
        self.constraint_reductions += stats.constraint_reductions;
        Ok(buf)
    }

    fn describe(&self) -> String {
        "simulated chunked optical drive".to_owned()
    }

    fn total_frames(&self) -> Option<u64> {
        Some(self.toc.lead_out_frame)
    }

    fn set_transfer_frames(&mut self, transfer_frames: u32) -> Result<(), String> {
        if transfer_frames == 0 {
            return Err("cd_rip: transfer_frames must be at least 1".to_owned());
        }
        if self.transfer_frames != transfer_frames {
            self.transfer_frames = transfer_frames;
            self.learned_driver_limit = None;
            self.effective_transfer_frames = self
                .adapter_limit_frames
                .filter(|&l| l >= 1 && l < transfer_frames)
                .unwrap_or(transfer_frames);
        }
        Ok(())
    }

    fn transfer_stats(&self) -> Option<disc_os_ffi::cdda::TransferStats> {
        Some(disc_os_ffi::cdda::TransferStats {
            requested_transfer_frames: self.transfer_frames,
            effective_transfer_frames: self.effective_transfer_frames,
            adapter_limit_frames: self.adapter_limit_frames,
            transfers_issued: self.transfers_issued,
            constraint_reductions: self.constraint_reductions,
        })
    }
}

#[test]
fn transfer_frames_is_runtime_configurable_and_handles_real_driver_constraints() {
    let scratch = Scratch::new("transfer-frames");
    // Two 0.8s tracks = 60 frames each.
    let t1 = sine(440.0, 0.8);
    let t2 = sine(554.37, 0.8);

    // 1. Default transfer_frames (26) retains Windows-compatible chunking.
    let mut default_drive = ChunkedDriveMedia::two_tracks(&t1, &t2, None, None);
    let default_req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": scratch.join("default_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "jitter_correction": false,
        "block_frames": 60,
        "tracks": [1],
        "album": "Default Transfer",
        "artist": "Transfer Artist",
    }))
    .unwrap();
    let default_resp = cd_rip::rip_with_media(&default_req, &mut default_drive).unwrap();
    assert_eq!(default_drive.observed_chunks, vec![26, 26, 8]);
    assert_eq!(default_resp["secure_extraction"]["transfer_frames"], 26);
    assert_eq!(
        default_resp["secure_extraction"]["effective_transfer_frames"],
        26
    );
    assert_eq!(
        default_resp["secure_extraction"]["constraint_reductions"],
        0
    );
    assert_eq!(
        wav_samples(Path::new(
            default_resp["tracks"][0]["output"].as_str().unwrap()
        )),
        t1
    );

    // 2. User-configured transfer_frames=60 is honored directly with NO hardcoded cap at 26.
    let mut large_drive = ChunkedDriveMedia::two_tracks(&t1, &t2, None, None);
    let large_req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": scratch.join("large_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "jitter_correction": false,
        "block_frames": 60,
        "transfer_frames": 60,
        "album": "Large Transfer",
        "artist": "Transfer Artist",
    }))
    .unwrap();
    let large_resp = cd_rip::rip_with_media(&large_req, &mut large_drive).unwrap();
    assert_eq!(
        large_drive.observed_chunks,
        vec![60, 60],
        "60-frame transfer_frames must not be silently subdivided at 26"
    );
    assert_eq!(large_resp["secure_extraction"]["transfer_frames"], 60);
    assert_eq!(
        large_resp["secure_extraction"]["effective_transfer_frames"],
        60
    );
    assert_eq!(large_resp["secure_extraction"]["transfers_issued"], 2);
    assert_eq!(large_resp["secure_extraction"]["constraint_reductions"], 0);
    assert_eq!(
        wav_samples(Path::new(
            large_resp["tracks"][0]["output"].as_str().unwrap()
        )),
        t1
    );
    assert_eq!(
        wav_samples(Path::new(
            large_resp["tracks"][1]["output"].as_str().unwrap()
        )),
        t2
    );

    // 3. Real Windows driver constraint (rejects > 20 frames with ERROR_INVALID_PARAMETER=87):
    //    steps down dynamically from 60 -> 30 -> 15 on Track 1, learns 15 for Track 2 without
    //    repeating failed oversized calls, extracts bit-exact audio, and reports the reduction.
    let mut constrained_drive = ChunkedDriveMedia::two_tracks(&t1, &t2, None, Some(20));
    let constrained_req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": scratch.join("constrained_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "jitter_correction": false,
        "block_frames": 60,
        "transfer_frames": 60,
        "album": "Constrained Transfer",
        "artist": "Transfer Artist",
    }))
    .unwrap();
    let constrained_resp =
        cd_rip::rip_with_media(&constrained_req, &mut constrained_drive).unwrap();
    assert_eq!(
        constrained_drive.observed_chunks,
        vec![60, 30, 15, 15, 15, 15, 15, 15, 15, 15]
    );
    assert_eq!(constrained_resp["secure_extraction"]["transfer_frames"], 60);
    assert_eq!(
        constrained_resp["secure_extraction"]["effective_transfer_frames"],
        15
    );
    assert_eq!(
        constrained_resp["secure_extraction"]["constraint_reductions"],
        2
    );
    assert_eq!(constrained_resp["secure_extraction"]["transfers_issued"], 8);
    assert_eq!(
        constrained_resp["tracks"][0]["secure"]["effective_transfer_frames"],
        15
    );
    assert_eq!(
        constrained_resp["tracks"][0]["secure"]["constraint_reductions"],
        2
    );
    assert_eq!(
        constrained_resp["tracks"][1]["secure"]["constraint_reductions"], 0,
        "track 2 reuses the driver limit learned on track 1"
    );
    assert_eq!(
        wav_samples(Path::new(
            constrained_resp["tracks"][0]["output"].as_str().unwrap()
        )),
        t1
    );
    assert_eq!(
        wav_samples(Path::new(
            constrained_resp["tracks"][1]["output"].as_str().unwrap()
        )),
        t2
    );

    // 4. Adapter descriptor ceiling (27 frames = 64 KiB) is honored and reported explicitly.
    let mut adapter_drive = ChunkedDriveMedia::two_tracks(&t1, &t2, Some(27), None);
    let adapter_req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": scratch.join("adapter_lib").to_string_lossy(),
        "output_format": "wav",
        "extraction_mode": "burst",
        "jitter_correction": false,
        "block_frames": 60,
        "transfer_frames": 60,
        "tracks": [1],
        "album": "Adapter Transfer",
        "artist": "Transfer Artist",
    }))
    .unwrap();
    let adapter_resp = cd_rip::rip_with_media(&adapter_req, &mut adapter_drive).unwrap();
    assert_eq!(adapter_drive.observed_chunks, vec![27, 27, 6]);
    assert_eq!(adapter_resp["secure_extraction"]["transfer_frames"], 60);
    assert_eq!(
        adapter_resp["secure_extraction"]["effective_transfer_frames"],
        27
    );
    assert_eq!(
        adapter_resp["secure_extraction"]["adapter_limit_frames"],
        27
    );
    assert_eq!(
        adapter_resp["secure_extraction"]["constraint_reductions"],
        1
    );
    assert_eq!(
        wav_samples(Path::new(
            adapter_resp["tracks"][0]["output"].as_str().unwrap()
        )),
        t1
    );

    // 5. CLI + saved settings persistence for cd_rip.transfer_frames and refusal of 0.
    let set_out = command(
        scratch.data().as_path(),
        &["--settings-set", "cd_rip.transfer_frames=48"],
    )
    .output()
    .expect("settings-set runs");
    assert!(
        set_out.status.success(),
        "settings-set cd_rip.transfer_frames=48 succeeds: {}",
        combined(&set_out)
    );
    let status_out = command(scratch.data().as_path(), &["--cd-rip", "status"])
        .output()
        .expect("cd-rip status runs");
    assert!(
        status_out.status.success(),
        "cd-rip status succeeds: {}",
        combined(&status_out)
    );
    let status_json: Value =
        serde_json::from_slice(&status_out.stdout).expect("status JSON parses");
    assert_eq!(status_json["transfer_frames"], 48);

    // Explicit CLI transfer_frames overrides the saved default without artificial cap.
    let override_out = command(
        scratch.data().as_path(),
        &["--cd-rip", r#"{"action":"status","transfer_frames":120}"#],
    )
    .output()
    .expect("cd-rip status override runs");
    assert!(
        override_out.status.success(),
        "cd-rip status override succeeds: {}",
        combined(&override_out)
    );
    let override_json: Value =
        serde_json::from_slice(&override_out.stdout).expect("override status JSON parses");
    assert_eq!(override_json["transfer_frames"], 120);

    let zero_out = command(
        scratch.data().as_path(),
        &["--cd-rip", r#"{"action":"status","transfer_frames":0}"#],
    )
    .output()
    .expect("zero transfer_frames CLI check runs");
    assert!(!zero_out.status.success(), "CLI refuses transfer_frames=0");

    // 6. Operations DZV3 widget preserves both cd_rip (with transfer_frames) and stream_health.
    let widget_raw = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("design/widgets/widget.disc-library.operations.dzv3"),
    )
    .expect("operations widget readable");
    let widget: Value = serde_json::from_str(&widget_raw).expect("operations widget parses");
    let controls = widget["controls"].as_object().expect("controls object");
    assert!(
        controls.contains_key("stream_health"),
        "merged widget preserves master stream_health"
    );
    assert!(
        controls.contains_key("premiere_ingest"),
        "merged widget preserves master premiere_ingest"
    );
    let cd_fields = controls["cd_rip"]["fields"]
        .as_array()
        .expect("cd_rip fields array");
    assert!(
        cd_fields
            .iter()
            .any(|f| f.as_str() == Some("transfer_frames:uint")),
        "GUI operations widget exposes transfer_frames:uint"
    );
    // Verify content_digest matches canonicalized JSON without content_digest.
    let declared_digest = widget["content_digest"]
        .as_str()
        .expect("content_digest present");
    let mut body = widget.clone();
    body.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&body).unwrap();
    let computed_digest = format!("sha256:{:x}", sha2::Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared_digest, computed_digest,
        "widget.disc-library.operations.dzv3 content_digest must match document"
    );
}

// ---------------------------------------------------------------------------
// Audit repair regressions: R16 memory accounting, exclusive no-follow staging,
// directory refusal, CUE chronology, CD-TEXT album performer & UTF-8 decoding.
// ---------------------------------------------------------------------------

struct BudgetGuard(disc_library::memory_budget::BudgetConfig);

impl BudgetGuard {
    fn apply(config: disc_library::memory_budget::BudgetConfig) -> Self {
        let previous = disc_library::memory_budget::shared_config();
        disc_library::memory_budget::apply_shared_config(config);
        Self(previous)
    }
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        disc_library::memory_budget::apply_shared_config(self.0);
    }
}

#[test]
fn memory_accounting_enforces_r16_budget_with_scoped_errors_and_leaves_yolo_uncapped() {
    use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
    use std::sync::atomic::AtomicBool;

    let scratch = Scratch::new("memory-budget");
    let disc = author_disc(&scratch);

    // 1. Tight Standard ceiling (64 KiB): 1-second FLAC track needs ~352 KiB of
    //    f32 PCM samples and a 75-frame read block needs ~176 KiB, so Standard
    //    mode refuses with a scoped cd_rip budget error and leaves zero files
    //    or leaked reservations behind.
    let before_resident = memory_budget::shared_status().resident_system;
    {
        let _guard = BudgetGuard::apply(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(64 * 1024),
            reserve: None,
        });

        let constrained = cd_rip::operation(&json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": scratch.join("tight_lib").to_string_lossy(),
            "output_format": "flac",
            "tracks": [1],
            "block_frames": 75,
        }))
        .expect("per-track memory budget refusal returns truthful failed report");
        assert_eq!(constrained["status"], "failed");
        assert_eq!(constrained["written"], 0);
        assert_eq!(constrained["failed"], 1);
        let err = constrained["tracks"][0]["error"]
            .as_str()
            .expect("failed track carries scoped error");
        assert!(
            err.contains("cd_rip:") && err.contains("memory budget"),
            "error must be scoped to cd_rip and name memory budget: {err}"
        );
        assert!(
            !scratch
                .join("tight_lib")
                .join("Music")
                .join("The Lantern")
                .join("Night Sessions")
                .join("01 - Opening.flac")
                .exists(),
            "failed track must not leave output behind"
        );

        // Unrelated operations remain unaffected after scoped refusal.
        let status = cd_rip::operation(&json!({"action": "status"}))
            .expect("status remains available after scoped memory refusal");
        assert_eq!(status["action"], "status");
    }
    assert!(
        memory_budget::shared_status().resident_system <= before_resident,
        "cd_rip leases must be completely released on error"
    );

    // 2. YOLO mode lifts software memory budget ceilings while keeping fallible
    //    allocations: the exact same FLAC rip succeeds with uncapped settings.
    {
        let _guard = BudgetGuard::apply(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(64 * 1024),
            reserve: None,
        });
        let yolo_resp = cd_rip::operation(&json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": scratch.join("yolo_lib").to_string_lossy(),
            "output_format": "flac",
            "tracks": [1],
            "block_frames": 75,
            "transfer_frames": 75,
        }))
        .expect("YOLO mode lifts software memory caps cleanly");
        assert_eq!(yolo_resp["status"], "completed");
        assert_eq!(yolo_resp["written"], 1);
        assert_eq!(yolo_resp["failed"], 0);
        let out_path = PathBuf::from(yolo_resp["tracks"][0]["output"].as_str().unwrap());
        assert!(out_path.is_file());
        assert!(fs::metadata(&out_path).unwrap().len() > 0);
    }

    // 3. Cooperative cancellation stops cleanly without leaving staging files
    //    or leaked memory reservations.
    let t1 = sine(440.0, 0.4);
    let t2 = sine(660.0, 0.4);
    let mut media = TestDriveMedia::two_tracks(&t1, &t2);
    let cancel = AtomicBool::new(true);
    let cancel_req: cd_rip::RipRequest = serde_json::from_value(json!({
        "action": "rip",
        "output_dir": scratch.join("cancel_lib").to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
        "album": "Cancelled Album",
        "artist": "Cancelled Artist",
    }))
    .unwrap();
    let cancel_resp = cd_rip::rip_with_media_cancellable(&cancel_req, &mut media, &cancel)
        .expect("cancelled rip reports per-track cancellation");
    assert_eq!(cancel_resp["status"], "failed");
    assert_eq!(cancel_resp["written"], 0);
    assert!(cancel_resp["tracks"][0]["error"]
        .as_str()
        .unwrap_or("")
        .contains("cancelled"));
}

#[test]
fn rip_refuses_to_overwrite_existing_directories_for_tracks_and_track_sheet() {
    let scratch = Scratch::new("refuse-dir");
    let disc = author_disc(&scratch);

    // 1. Pre-existing directory at the track output path must be refused for
    //    both overwrite=false and overwrite=true, leaving its contents intact.
    let lib = scratch.join("dir_track_lib");
    let album = lib.join("Music").join("The Lantern").join("Night Sessions");
    let blocking_track_dir = album.join("01 - Opening.wav");
    fs::create_dir_all(&blocking_track_dir).unwrap();
    let sentinel = blocking_track_dir.join("keep.txt");
    fs::write(&sentinel, b"precious-user-data").unwrap();

    for overwrite in [false, true] {
        let err = cd_rip::operation(&json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": lib.to_string_lossy(),
            "output_format": "wav",
            "tracks": [1],
            "overwrite": overwrite,
        }))
        .expect_err("directory at track output path must be refused");
        assert!(
            err.contains("directory"),
            "refusal (overwrite={overwrite}) must explain directory protection: {err}"
        );
        assert!(blocking_track_dir.is_dir(), "directory must remain intact");
        assert_eq!(fs::read(&sentinel).unwrap(), b"precious-user-data");
    }

    // 2. Pre-existing directory at track-sheet.json must be refused without
    //    hiding completed tracks, even when overwrite=true.
    let sheet_lib = scratch.join("dir_sheet_lib");
    let sheet_album = sheet_lib
        .join("Music")
        .join("The Lantern")
        .join("Night Sessions");
    let blocking_sheet_dir = sheet_album.join("track-sheet.json");
    fs::create_dir_all(&blocking_sheet_dir).unwrap();
    let sheet_sentinel = blocking_sheet_dir.join("keep.txt");
    fs::write(&sheet_sentinel, b"do-not-clobber").unwrap();

    for overwrite in [false, true] {
        let resp = cd_rip::operation(&json!({
            "action": "rip",
            "source": disc.cue.to_string_lossy(),
            "output_dir": sheet_lib.to_string_lossy(),
            "output_format": "wav",
            "tracks": [1],
            "overwrite": overwrite,
        }))
        .expect("completed track must remain visible when track-sheet path is a directory");
        assert_eq!(resp["status"], "completed");
        assert_eq!(resp["written"], 1);
        assert!(resp["track_sheet"].is_null());
        assert_eq!(resp["track_sheet_status"], "refused");
        assert!(
            resp["track_sheet_error"]
                .as_str()
                .unwrap_or("")
                .contains("directory"),
            "sidecar refusal must mention directory: {resp}"
        );
        assert!(blocking_sheet_dir.is_dir());
        assert_eq!(fs::read(&sheet_sentinel).unwrap(), b"do-not-clobber");
    }
}

#[test]
fn exclusive_nofollow_staging_files_skip_preplanted_entries_and_symlinks() {
    let scratch = Scratch::new("staging-nofollow");
    let disc = author_disc(&scratch);
    let lib = scratch.join("staging_lib");
    let album = lib.join("Music").join("The Lantern").join("Night Sessions");
    fs::create_dir_all(&album).unwrap();

    // Plant files at several staging-like names (and a symlink on Unix) to
    // verify exclusive no-follow creation never overwrites or follows them.
    let sentinel = scratch.join("outside-sentinel.txt");
    fs::write(&sentinel, b"untouched-sentinel").unwrap();
    let planted_file = album.join(format!(
        ".01 - Opening.wav.staging-{}-0.tmp",
        std::process::id()
    ));
    fs::write(&planted_file, b"preexisting-staging-file").unwrap();

    #[cfg(unix)]
    {
        let planted_link = album.join(format!(
            ".01 - Opening.wav.staging-{}-1.tmp",
            std::process::id()
        ));
        std::os::unix::fs::symlink(&sentinel, &planted_link).unwrap();
    }

    let resp = cd_rip::operation(&json!({
        "action": "rip",
        "source": disc.cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
        "tracks": [1],
    }))
    .expect("exclusive staging skips pre-existing staging paths and succeeds");
    assert_eq!(resp["status"], "completed");
    assert_eq!(resp["written"], 1);
    assert_eq!(wav_samples(&album.join("01 - Opening.wav")), disc.first);
    assert_eq!(
        fs::read(&planted_file).unwrap(),
        b"preexisting-staging-file"
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"untouched-sentinel");
}

#[test]
fn inconsistent_cue_index_chronology_is_rejected_end_to_end() {
    let scratch = Scratch::new("cue-chronology");
    let image = scratch.join("image");
    fs::create_dir_all(&image).unwrap();

    let samples = sine(440.0, 1.0); // 75 frames
    let mut pcm = Vec::with_capacity(samples.len() * 2);
    for &s in &samples {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(image.join("disc.bin"), &pcm).unwrap();

    let cases = [
        (
            "t2_index00_before_t1_index01.cue",
            "FILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:20\n  TRACK 02 AUDIO\n    INDEX 00 00:00:10\n    INDEX 01 00:00:40\n",
        ),
        (
            "t2_index00_equals_t1_index01.cue",
            "FILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:20\n  TRACK 02 AUDIO\n    INDEX 00 00:00:20\n    INDEX 01 00:00:40\n",
        ),
        (
            "index00_after_index01.cue",
            "FILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:10\n    INDEX 00 00:00:20\n",
        ),
        (
            "subindex_before_index01.cue",
            "FILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:20\n    INDEX 02 00:00:15\n",
        ),
        (
            "missing_index01.cue",
            "FILE \"disc.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 00 00:00:00\n  TRACK 02 AUDIO\n    INDEX 01 00:00:20\n",
        ),
    ];

    for (name, content) in cases {
        let cue = image.join(name);
        fs::write(&cue, content).unwrap();
        let err = cd_rip::operation(&json!({
            "action": "inspect",
            "source": cue.to_string_lossy(),
        }))
        .expect_err(&format!("{name} must be rejected"));
        assert!(
            err.contains("chronology") || err.contains("INDEX"),
            "{name} returned clear chronology refusal: {err}"
        );
    }
}

fn make_raw_cdtext_packs(raw_type: u8, items: &[&[u8]], seq: &mut u8) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 12];
    let mut pos = 0usize;
    let mut current_track = 0u8;
    let mut char_pos = 0u8;

    for (idx, item) in items.iter().enumerate() {
        let track_id = idx as u8;
        let mut item_byte_idx = 0usize;
        for &b in item.iter().chain(std::iter::once(&0u8)) {
            if pos == 0 {
                current_track = track_id;
                char_pos = item_byte_idx.min(15) as u8;
            }
            buf[pos] = b;
            pos += 1;
            item_byte_idx += 1;
            if pos == 12 {
                let mut body = [0u8; 16];
                body[0] = raw_type;
                body[1] = current_track;
                body[2] = *seq;
                body[3] = char_pos & 0x0f;
                body[4..16].copy_from_slice(&buf);
                let crc = disc_mastering::cdda::cdtext_crc16(&body);
                out.extend_from_slice(&body);
                out.extend_from_slice(&crc.to_be_bytes());
                *seq = seq.wrapping_add(1);
                buf = [0u8; 12];
                pos = 0;
            }
        }
    }
    if pos > 0 {
        let mut body = [0u8; 16];
        body[0] = raw_type;
        body[1] = current_track;
        body[2] = *seq;
        body[3] = char_pos & 0x0f;
        body[4..16].copy_from_slice(&buf);
        let crc = disc_mastering::cdda::cdtext_crc16(&body);
        out.extend_from_slice(&body);
        out.extend_from_slice(&crc.to_be_bytes());
        *seq = seq.wrapping_add(1);
    }
    out
}

#[test]
fn cd_text_preserves_album_performer_and_decodes_utf8_end_to_end() {
    let scratch = Scratch::new("cdtext-utf8");
    let image = scratch.join("image");
    fs::create_dir_all(&image).unwrap();

    let t1 = sine(440.0, 0.2); // 15 frames
    let t2 = sine(660.0, 0.2); // 15 frames
    let mut pcm = Vec::with_capacity((t1.len() + t2.len()) * 2);
    for &s in t1.iter().chain(t2.iter()) {
        pcm.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(image.join("utf8.bin"), &pcm).unwrap();

    // Build MMC CD-TEXT (0x81 titles, 0x82 performers) containing UTF-8 strings
    // that span 12-byte pack boundaries AND a distinct album performer (track 0).
    let mut seq = 0u8;
    let mut cdt = Vec::new();
    cdt.extend_from_slice(&make_raw_cdtext_packs(
        0x81,
        &[
            "Café Nocturne — 東京".as_bytes(),
            "Prélude".as_bytes(),
            "Nocturne #2".as_bytes(),
        ],
        &mut seq,
    ));
    cdt.extend_from_slice(&make_raw_cdtext_packs(
        0x82,
        &[
            "Björk & Ensemble".as_bytes(),
            "Solist Élodie".as_bytes(),
            "Dvořák Quartet".as_bytes(),
        ],
        &mut seq,
    ));
    fs::write(image.join("utf8.cdt"), &cdt).unwrap();

    // Intentionally omit TITLE/PERFORMER in the CUE sheet so all metadata comes
    // solely from the binary CD-TEXT pack area.
    let cue = image.join("utf8.cue");
    fs::write(
        &cue,
        "\
FILE \"utf8.bin\" BINARY
CDTEXTFILE \"utf8.cdt\"
  TRACK 01 AUDIO
    INDEX 01 00:00:00
  TRACK 02 AUDIO
    INDEX 01 00:00:15
",
    )
    .unwrap();

    let inspected = cd_rip::operation(&json!({
        "action": "inspect",
        "source": cue.to_string_lossy(),
    }))
    .expect("UTF-8 CD-TEXT disc inspects cleanly");
    assert_eq!(inspected["album"], "Café Nocturne — 東京");
    assert_eq!(inspected["artist"], "Björk & Ensemble");
    assert_eq!(inspected["cd_text"]["album_title"], "Café Nocturne — 東京");
    assert_eq!(inspected["cd_text"]["album_performer"], "Björk & Ensemble");
    assert_eq!(inspected["tracks"][0]["title"], "Prélude");
    assert_eq!(inspected["tracks"][0]["performer"], "Solist Élodie");
    assert_eq!(inspected["tracks"][1]["title"], "Nocturne #2");
    assert_eq!(inspected["tracks"][1]["performer"], "Dvořák Quartet");

    let cdtext_resp = cd_rip::operation(&json!({
        "action": "cdtext",
        "source": cue.to_string_lossy(),
    }))
    .expect("cdtext action succeeds");
    assert_eq!(cdtext_resp["artist"], "Björk & Ensemble");
    assert_eq!(
        cdtext_resp["cd_text"]["album_performer"],
        "Björk & Ensemble"
    );

    let lib = scratch.join("utf8_lib");
    let ripped = cd_rip::operation(&json!({
        "action": "rip",
        "source": cue.to_string_lossy(),
        "output_dir": lib.to_string_lossy(),
        "output_format": "wav",
    }))
    .expect("UTF-8 CD-TEXT rip succeeds");
    assert_eq!(ripped["status"], "completed");
    assert_eq!(ripped["written"], 2);
    assert_eq!(ripped["album"], "Café Nocturne — 東京");
    assert_eq!(ripped["artist"], "Björk & Ensemble");
    assert_eq!(
        ripped["tracks"][0]["tags"]["album_artist"],
        "Björk & Ensemble"
    );
    assert_eq!(ripped["tracks"][0]["tags"]["artist"], "Solist Élodie");
    assert_eq!(ripped["tracks"][1]["tags"]["artist"], "Dvořák Quartet");
    let out1 = PathBuf::from(ripped["tracks"][0]["output"].as_str().unwrap());
    assert_eq!(wav_samples(&out1), t1);
    let tags1 = wav_info(&out1);
    assert!(tags1.contains(&("INAM".to_owned(), "Prélude".to_owned())));
    assert!(tags1.contains(&("IART".to_owned(), "Solist Élodie".to_owned())));
    assert!(tags1.contains(&("IPRD".to_owned(), "Café Nocturne — 東京".to_owned())));
}
