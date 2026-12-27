//! End-to-end coverage of the music video rip operation.
//!
//! The recording these tests work on is a real one: the product's own
//! encoders write a capture of a music-video channel - three videos, each
//! shot in its own luma and each with its own song, with a silence between
//! them - and the operation is then asked to find the videos, to cut them
//! out, and to write what is known about each one into the file it made.
//! Nothing here reaches for a tool outside the product: the pictures, the
//! sound, the cover art and the words are all made in this file.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use serde_json::json;

use disc_library::audio_track_splitter::mp4_audio::{patch_mp4_tags, read_mp4_tags};
use disc_library::audio_track_splitter::tags::TrackTags;
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::music_video_rip;

/// The width of the capture, in pixels.
const WIDTH: u32 = 64;
/// The height of the capture, in pixels.
const HEIGHT: u32 = 48;
/// The rate the pictures of the capture are shown at.
const FPS: u32 = 10;
/// The rate the sound of the capture is held at.
///
/// The product's own AAC encoder writes forty-eight thousand samples a
/// second, so the capture is held at that rate.
const RATE: u32 = 48_000;
/// The number of channels the sound of the capture is held in.
const CHANNELS: u16 = 1;

/// The moment each of the three videos of the capture begins.
const VIDEO_STARTS: [u64; 3] = [0, 5_200, 10_400];
/// The moment the song of each video ends and the silence begins.
const SONG_ENDS: [u64; 3] = [4_000, 9_200, 14_400];
/// The luma each of the three videos is shot in.
const LUMAS: [u8; 3] = [60, 190, 110];
/// The length of the capture.
const CAPTURE_MS: u64 = 14_400;

/// The shortest clip the detection keeps while the tests run.
///
/// The capture is short so that the tests do not spend minutes in the
/// encoders, and the floor follows it down.
const MIN_CLIP_MS: u64 = 3_000;

/// The words of the capture, with the times they are sung at.
const WORDS: &str = "[ar:The Channel]\n\
[00:01.00]The first line of the first song\n\
[00:03.00]The second line of the first song\n\
[00:07.00]A line of the second song\n\
[00:12.00]A line of the third song\n";

/// The times the words above are sung at, in milliseconds.
const WORD_TIMES: [i64; 4] = [1_000, 3_000, 7_000, 12_000];

/// The words the capture carries, one after the other.
const WORD_LINES: [&str; 4] = [
    "The first line of the first song",
    "The second line of the first song",
    "A line of the second song",
    "A line of the third song",
];

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("music-video-rip-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// The fixture: a capture of a music-video channel, written by the product.
// ---------------------------------------------------------------------------

/// The video of the capture that is on the screen at a moment.
fn video_at(time_ms: u64) -> usize {
    if time_ms < VIDEO_STARTS[1] {
        0
    } else if time_ms < VIDEO_STARTS[2] {
        1
    } else {
        2
    }
}

/// The sound of the capture: a tone for each video, a silence between them.
fn sound() -> Vec<i16> {
    let total = (CAPTURE_MS * u64::from(RATE) / 1000) as usize;
    let mut samples = Vec::with_capacity(total * usize::from(CHANNELS));
    for index in 0..total {
        let time_ms = index as u64 * 1000 / u64::from(RATE);
        let frequency = if time_ms < SONG_ENDS[0] {
            Some(440.0)
        } else if time_ms < VIDEO_STARTS[1] {
            None
        } else if time_ms < SONG_ENDS[1] {
            Some(660.0)
        } else if time_ms < VIDEO_STARTS[2] {
            None
        } else {
            Some(880.0)
        };
        let value = match frequency {
            Some(frequency) => {
                let phase =
                    2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(RATE);
                (16_000.0 * phase.sin()) as i16
            }
            None => 0,
        };
        for _ in 0..CHANNELS {
            samples.push(value);
        }
    }
    // The encoder works on whole frames, so the tail is padded out.
    let frame = 1024 * usize::from(CHANNELS);
    while samples.len() % frame != 0 {
        samples.push(0);
    }
    samples
}

/// The configuration of the AAC stream of the capture: the rate and the
/// number of channels, as the standard writes them.
fn aac_config() -> [u8; 2] {
    let object_type = 2u16;
    let value = (object_type << 11)
        | (AacEncoder::freq_index(RATE) << 7)
        | ((CHANNELS as u16) << 3);
    [(value >> 8) as u8, value as u8]
}

/// Write the capture of the music-video channel.
fn write_capture(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).expect("the writer opens");
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        RATE,
        CHANNELS,
        aac_config(),
    ));

    let frames = CAPTURE_MS * u64::from(FPS) / 1000;
    for index in 0..frames {
        let time_ms = index * 1000 / u64::from(FPS);
        let luma = LUMAS[video_at(time_ms)];
        let y = vec![luma; WIDTH as usize * HEIGHT as usize];
        let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let keyframe = VIDEO_STARTS.contains(&time_ms);
        let (sample, _) =
            encoder.encode_yuv420p(&topology, &y, &u, &v, time_ms * 1000, keyframe);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("the picture is written");
    }

    for frame in AacEncoder::new(RATE, CHANNELS, 64_000).encode_pcm(&sound(), 0) {
        writer.set_audio_frame_samples(track, frame.samples_per_channel);
        writer
            .write_audio_sample(track, &frame.data)
            .expect("the sound is written");
    }
    writer.finish().expect("the capture is finished");
}

/// The capture every test works on.
///
/// The encoders are slow, so the capture is written once and every test
/// takes its own copy of it.
fn base_capture() -> &'static Path {
    static BASE: OnceLock<PathBuf> = OnceLock::new();
    BASE.get_or_init(|| {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join("music-video-rip-scratch");
        fs::create_dir_all(&folder).expect("the scratch folder is created");
        let path = folder.join(format!("base-{}.mp4", std::process::id()));
        write_capture(&path);
        path
    })
}

/// A copy of the capture for one test to work on.
fn capture_for(scratch: &Scratch) -> PathBuf {
    let path = scratch.path().join("capture.mp4");
    fs::copy(base_capture(), &path).expect("the capture is copied");
    path
}

/// The words and the cover art that go with a capture.
fn company_for(capture: &Path) {
    fs::write(capture.with_extension("lrc"), WORDS).expect("the words are written");
    fs::write(
        capture.with_file_name("cover.png"),
        picture(16, 16),
    )
    .expect("the cover art is written");
}

/// Write the tags inside the capture, so the recording names itself.
fn name_capture(path: &Path, tags: &TrackTags) {
    let bytes = fs::read(path).expect("the capture is read");
    let patched = patch_mp4_tags(&bytes, tags).expect("the tags are written");
    fs::write(path, patched).expect("the capture is written back");
}

/// A real PNG of one colour, written so the cover art on disk is a real
/// picture file and not a stand-in for one.
fn picture(width: u32, height: u32) -> Vec<u8> {
    let mut raw = Vec::new();
    for _ in 0..height {
        raw.push(0u8);
        for _ in 0..width {
            raw.extend_from_slice(&[0x20, 0x60, 0xC0]);
        }
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::new();
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &header);
    chunk(&mut out, b"IDAT", &stored_zlib(&raw));
    chunk(&mut out, b"IEND", &[]);
    out
}

/// Write one chunk of a PNG file.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
    let mut crc = Crc::new();
    crc.update(kind);
    crc.update(payload);
    out.extend_from_slice(&crc.finish().to_be_bytes());
}

/// Wrap the bytes in a zlib stream that stores them as they are.
fn stored_zlib(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01];
    let mut chunks = raw.chunks(65_535).peekable();
    while let Some(chunk) = chunks.next() {
        out.push(if chunks.peek().is_none() { 1 } else { 0 });
        out.extend_from_slice(&(chunk.len() as u16).to_le_bytes());
        out.extend_from_slice(&(!(chunk.len() as u16)).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

/// The checksum a zlib stream ends with.
fn adler32(raw: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for byte in raw {
        a = (a + u32::from(*byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    (b << 16) | a
}

/// The checksum a PNG chunk ends with.
struct Crc(u32);

impl Crc {
    fn new() -> Self {
        Crc(0xFFFF_FFFF)
    }

    fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            let mut value = self.0 ^ u32::from(*byte);
            for _ in 0..8 {
                value = if value & 1 == 1 {
                    (value >> 1) ^ 0xEDB8_8320
                } else {
                    value >> 1
                };
            }
            self.0 = value;
        }
    }

    fn finish(self) -> u32 {
        self.0 ^ 0xFFFF_FFFF
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_capture_is_measured_as_three_music_videos() {
    let scratch = Scratch::new("detect");
    let capture = capture_for(&scratch);

    let report = music_video_rip::operation(&json!({
        "action": "detect",
        "input": capture.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("the capture is measured");

    let segments = report["segments"]
        .as_array()
        .expect("the report lists the videos it found");
    assert_eq!(
        segments.len(),
        3,
        "the capture holds three music videos: {report}"
    );

    // The first video ends where the silence begins and the second picture
    // starts, give or take the window in which two measures count as one.
    let first_end = segments[0]["end_ms"].as_u64().expect("the first end");
    assert!(
        (3_800..=5_400).contains(&first_end),
        "the first video ends at {first_end} ms"
    );
    let second_end = segments[1]["end_ms"].as_u64().expect("the second end");
    assert!(
        (9_000..=10_600).contains(&second_end),
        "the second video ends at {second_end} ms"
    );
    let last_end = segments[2]["end_ms"].as_u64().expect("the last end");
    assert!(
        (13_000..=15_000).contains(&last_end),
        "the last video ends at {last_end} ms"
    );

    for segment in segments.iter().take(segments.len().saturating_sub(1)) {
        assert_eq!(
            segment["audio"]["available"].as_bool(),
            Some(true),
            "the sound of the capture is read: {segment}"
        );
        assert_eq!(
            segment["audio"]["silence"].as_bool(),
            Some(true),
            "the silence between two videos is heard: {segment}"
        );
        assert_eq!(
            segment["video"]["available"].as_bool(),
            Some(true),
            "the pictures of the capture are read: {segment}"
        );
        assert_eq!(
            segment["video"]["shot_change"].as_bool(),
            Some(true),
            "the picture changes where the video changes: {segment}"
        );
        assert!(
            segment["confidence"].as_f64().expect("a confidence") > 0.4,
            "the boundary is certain enough: {segment}"
        );
    }
}

#[test]
fn the_clips_are_cut_out_and_carry_what_is_known() {
    let scratch = Scratch::new("rip");
    let capture = capture_for(&scratch);
    let output = scratch.path().join("clips");
    company_for(&capture);
    name_capture(
        &capture,
        &TrackTags {
            title: Some("The Song".to_owned()),
            artist: Some("The Artist".to_owned()),
            album: Some("The Album".to_owned()),
            ..TrackTags::default()
        },
    );

    let report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "cover_path": capture.with_file_name("cover.png").to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("the capture is ripped");

    let clips = report["clips"].as_array().expect("the report lists the clips");
    assert_eq!(clips.len(), 3, "three clips are cut out: {report}");

    for (index, clip) in clips.iter().enumerate() {
        let path = PathBuf::from(clip["path"].as_str().expect("a path"));
        assert!(path.is_file(), "the clip is written: {}", path.display());
        assert!(
            path.starts_with(&output),
            "the clip is written into the folder that was asked for: {}",
            path.display()
        );
        assert_eq!(
            path.file_name().and_then(|name| name.to_str()),
            Some(format!("{:02} - The Song.mp4", index + 1).as_str()),
            "the clip is named by the template"
        );

        // The clip carries a picture and a sound, and it can be read back.
        let tracks = mp4::read_tracks(&path).expect("the clip is read back");
        assert!(
            tracks.iter().any(|track| track.is_video()),
            "the clip carries a picture: {tracks:?}"
        );
        assert!(
            tracks.iter().any(|track| track.is_audio()),
            "the clip carries a sound: {tracks:?}"
        );

        // The clip carries what was known about the video.
        let bytes = fs::read(&path).expect("the clip is read");
        disc_library::media_pipeline::metadata::verify_clean_metadata(&bytes)
            .expect("the clip carries nothing that says which tool made it");
        let tags = read_mp4_tags(&bytes).expect("the clip carries tags");
        assert_eq!(tags.title.as_deref(), Some("The Song"));
        assert_eq!(tags.artist.as_deref(), Some("The Artist"));
        assert_eq!(tags.album.as_deref(), Some("The Album"));
        let cover = tags.cover.expect("the clip carries the cover art");
        assert_eq!(cover.mime, "image/png");
        assert_eq!(cover.data, picture(16, 16));

        // The words of the whole recording are carried, with the times
        // moved back by the moment the clip begins.
        let words = tags.lyrics.expect("the clip carries the words");
        let start = clip["start_ms"].as_u64().expect("the start of the clip");
        let expected = expected_words(start as i64);
        assert!(
            words.contains(&expected),
            "the words carry the times of the clip: {words}\nexpected: {expected}\nstart: {start}"
        );

        // The words are also written beside the clip.
        let sidecar = path.with_extension("lrc");
        assert!(sidecar.is_file(), "the words are written beside the clip");
        let written = fs::read_to_string(&sidecar).expect("the words are read");
        assert!(
            written.contains(&expected),
            "the words beside the clip carry the times of the clip: {written}"
        );
    }
}

/// The words of the recording as they are carried by a clip that begins at
/// a moment: every time is moved back by that moment.
fn expected_words(start_ms: i64) -> String {
    let mut expected = String::new();
    for (index, time) in WORD_TIMES.iter().enumerate() {
        let moved = (*time - start_ms).max(0);
        if !expected.is_empty() {
            expected.push('\n');
        }
        expected.push_str(&format!(
            "[{:02}:{:02}.{:02}]",
            moved / 60_000,
            (moved % 60_000) / 1000,
            (moved % 1000) / 10
        ));
        expected.push_str(WORD_LINES[index]);
    }
    expected
}

#[test]
fn the_clips_can_be_written_as_matroska() {
    let scratch = Scratch::new("mkv");
    let capture = capture_for(&scratch);
    let output = scratch.path().join("clips");
    company_for(&capture);
    name_capture(
        &capture,
        &TrackTags {
            title: Some("The Song".to_owned()),
            artist: Some("The Artist".to_owned()),
            ..TrackTags::default()
        },
    );

    let report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "container": "mkv",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("the capture is ripped");

    let clips = report["clips"].as_array().expect("the report lists the clips");
    assert_eq!(clips.len(), 3, "three clips are cut out: {report}");

    for clip in clips {
        let path = PathBuf::from(clip["path"].as_str().expect("a path"));
        assert_eq!(
            path.extension().and_then(|name| name.to_str()),
            Some("mkv"),
            "the clip is written as Matroska: {}",
            path.display()
        );
        assert!(path.is_file(), "the clip is written: {}", path.display());
        let bytes = fs::read(&path).expect("the clip is read");
        assert!(
            bytes.windows(b"The Song".len()).any(|window| window == b"The Song"),
            "the clip carries the name of the work: {}",
            path.display()
        );
        assert!(
            bytes
                .windows(b"The Artist".len())
                .any(|window| window == b"The Artist"),
            "the clip carries the artist: {}",
            path.display()
        );
        assert!(
            path.with_extension("lrc").is_file(),
            "the words are written beside the clip: {}",
            path.display()
        );
    }
}

#[test]
fn the_words_are_read_from_the_sidecar_beside_the_recording() {
    let scratch = Scratch::new("lyrics");
    let capture = capture_for(&scratch);
    company_for(&capture);

    let report = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": capture.to_string_lossy(),
    }))
    .expect("the words are read");

    assert_eq!(report["found"].as_bool(), Some(true));
    assert_eq!(report["timed"].as_bool(), Some(true));
    assert_eq!(report["line_count"].as_u64(), Some(4));
    assert_eq!(report["source"].as_str(), Some("sidecar"));
    assert_eq!(
        report["metadata"]["ar"].as_str(),
        Some("The Channel"),
        "the words carry the metadata they hold"
    );
    let lines = report["lines"].as_array().expect("the lines are listed");
    assert_eq!(lines[0]["time_ms"].as_u64(), Some(1_000));
    assert_eq!(
        lines[0]["text"].as_str(),
        Some("The first line of the first song")
    );
}

#[test]
fn the_recording_is_named_by_its_tags_and_by_the_library_catalog() {
    let scratch = Scratch::new("identify");
    let capture = capture_for(&scratch);
    name_capture(
        &capture,
        &TrackTags {
            title: Some("The Song".to_owned()),
            ..TrackTags::default()
        },
    );

    let catalog = scratch.path().join("catalog");
    fs::create_dir_all(&catalog).expect("the catalog folder is created");
    fs::write(
        catalog.join("catalog.json"),
        json!({
            "entries": [{
                "path": capture.to_string_lossy(),
                "title": {"kind": "movie", "name": "The Artist - The Other Song"},
            }]
        })
        .to_string(),
    )
    .expect("the catalog is written");

    let report = music_video_rip::operation(&json!({
        "action": "identify",
        "input": capture.to_string_lossy(),
        "catalog_dir": catalog.to_string_lossy(),
    }))
    .expect("the recording is named");

    assert_eq!(report["artist"].as_str(), Some("The Artist"));
    assert_eq!(report["artist_source"].as_str(), Some("catalog"));
    assert_eq!(report["title"].as_str(), Some("The Song"));
    assert_eq!(report["title_source"].as_str(), Some("embedded_tags"));
}

#[test]
fn a_clip_is_never_written_over_a_file_that_is_already_there() {
    let scratch = Scratch::new("overwrite");
    let capture = capture_for(&scratch);
    let output = scratch.path().join("clips");

    let request = json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    });
    let first = music_video_rip::operation(&request).expect("the capture is ripped");
    let path = PathBuf::from(first["clips"][0]["path"].as_str().expect("a path"));
    let before = fs::read(&path).expect("the clip is read");

    let failure = music_video_rip::operation(&request)
        .expect_err("the second run refuses to write over the first clip");
    assert!(
        failure.contains("already there"),
        "the refusal says the file is already there: {failure}"
    );
    assert_eq!(
        fs::read(&path).expect("the clip is read"),
        before,
        "the clip that was already there is left as it was"
    );
}

#[test]
fn a_clip_is_never_written_through_a_link() {
    let scratch = Scratch::new("symlink");
    let capture = capture_for(&scratch);
    let output = scratch.path().join("clips");
    fs::create_dir_all(&output).expect("the clip folder is created");
    let elsewhere = scratch.path().join("elsewhere.mp4");
    fs::write(&elsewhere, b"the file behind the link").expect("the file is written");
    std::os::unix::fs::symlink(&elsewhere, output.join("01 - capture.mp4"))
        .expect("the link is made");

    let failure = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("the rip refuses to write through a link");
    assert!(
        failure.contains("because it is a link"),
        "the refusal names the link: {failure}"
    );
    assert_eq!(
        fs::read(&elsewhere).expect("the file is read"),
        b"the file behind the link",
        "the file behind the link is left as it was"
    );
}
