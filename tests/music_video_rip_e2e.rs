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
use std::sync::{OnceLock, RwLock};

/// Coordinates process-wide `memory_budget` mutation tests with parallel E2E
/// tests: ordinary tests hold a shared read lock while budget-policy tests
/// hold an exclusive write lock.
static BUDGET_LOCK: RwLock<()> = RwLock::new(());

use serde_json::json;

use disc_library::audio_track_splitter::mkv_audio;
use disc_library::audio_track_splitter::mp4_audio::{patch_mp4_tags, read_mp4_tags};
use disc_library::audio_track_splitter::stream::{detect_format, decode_input};
use disc_library::audio_track_splitter::tags::TrackTags;
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{
    BaselineH264Decoder, H264EncoderConfig, RealH264Encoder,
};
use disc_library::media_pipeline::mkv::{
    self, MkvAttachment, MkvTrackKind, MkvTrackSpec, MkvWriter,
};
use disc_library::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use disc_library::media_pipeline::profile::Colour;
use disc_library::media_pipeline::types::{MediaTags, MemoryPolicy};
use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};
use disc_library::music_video_rip;
use disc_library::music_video_rip::lyrics as mvr_lyrics;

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

/// The tones of the three videos in Hz.
const FREQS: [f64; 3] = [440.0, 660.0, 880.0];

/// Estimate the dominant tone frequency of a mono or interleaved PCM buffer
/// via zero-crossing / Goertzel energy over the expected candidate frequencies.
fn dominant_frequency_hz(samples: &[f32], channels: usize, sample_rate: u32, candidates: &[f64]) -> f64 {
    let ch = channels.max(1);
    let mono: Vec<f64> = samples
        .chunks(ch)
        .map(|frame| frame.iter().map(|&v| f64::from(v)).sum::<f64>() / ch as f64)
        .collect();
    // Skip first 1024 samples of AAC priming delay and trim trailing silence.
    let start = 1024usize.min(mono.len() / 4);
    let slice = &mono[start..];
    let mut best_freq = candidates[0];
    let mut best_power = -1.0f64;
    for &freq in candidates {
        let omega = 2.0 * std::f64::consts::PI * freq / f64::from(sample_rate.max(1));
        let coeff = 2.0 * omega.cos();
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        for &x in slice {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        if power > best_power {
            best_power = power;
            best_freq = freq;
        }
    }
    best_freq
}

/// Mean luma across decoded video frames of an MP4 clip.
fn mean_mp4_luma(path: &Path) -> f64 {
    let video = analysis::decode_video(path).expect("the MP4 video decodes");
    assert!(!video.frames.is_empty(), "the MP4 clip holds decoded frames");
    let mut sum = 0u64;
    let mut count = 0u64;
    for frame in &video.frames {
        for &px in &frame.y {
            sum += u64::from(px);
            count += 1;
        }
    }
    sum as f64 / count.max(1) as f64
}

/// Decode all H.264 frames from an MKV clip and return `(frame_count, mean_luma)`.
fn decode_mkv_video_stats(path: &Path) -> (usize, f64) {
    let media = mkv::read_mkv_media(path).expect("the MKV clip parses");
    let video = media
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("the MKV clip carries a video track");
    assert_eq!(video.codec_id, "V_MPEG4/ISO/AVC");
    let mut avcc = video.codec_private.clone();
    let nal_len_size = if avcc.len() >= 5 && avcc[0] == 1 {
        let nls = usize::from((avcc[4] & 0x03) + 1);
        avcc[4] |= 0x03;
        nls
    } else {
        4
    };
    let mut decoder = BaselineH264Decoder::from_avcc(&avcc).expect("MKV H.264 decoder initializes");
    let mut frame_count = 0usize;
    let mut sum = 0u64;
    let mut pixels = 0u64;
    for blk in media.blocks.iter().filter(|b| b.track_number == video.track_number) {
        let norm = mkv::normalize_video_nal_lengths(&blk.data, nal_len_size);
        let decoded = decoder
            .decode_avcc_sample(&norm)
            .expect("MKV H.264 frame decodes cleanly");
        frame_count += 1;
        for &px in &decoded.y {
            sum += u64::from(px);
            pixels += 1;
        }
    }
    (frame_count, sum as f64 / pixels.max(1) as f64)
}

#[cfg(unix)]
fn make_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::unix::fs::symlink(target, link)
}

#[cfg(windows)]
fn make_symlink(target: &Path, link: &Path) -> std::io::Result<()> {
    std::os::windows::fs::symlink_file(target, link)
}

/// Write a real Matroska (`.mkv`) capture of the 3 music videos directly via
/// the product's own H.264/AAC encoders and `MkvWriter`.
fn write_mkv_capture(path: &Path, tags: &[(String, String)], attachments: &[MkvAttachment]) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));
    let aac_enc = AacEncoder::new(RATE, CHANNELS, 64_000);
    let specs = vec![
        MkvTrackSpec {
            track_number: 1,
            codec_id: "V_MPEG4/ISO/AVC".into(),
            codec_private: encoder.avcc_record(),
            language: *b"und",
            name: "Video".into(),
            default_track: true,
            kind: MkvTrackKind::Video {
                width: WIDTH,
                height: HEIGHT,
                default_duration_ns: 1_000_000_000 / u64::from(FPS),
                colour: Colour {
                    space: Some("bt709".into()),
                    ..Colour::default()
                },
                bits_per_channel: 8,
            },
        },
        MkvTrackSpec {
            track_number: 2,
            codec_id: "A_AAC".into(),
            codec_private: aac_enc.audio_specific_config().to_vec(),
            language: *b"eng",
            name: "Sound".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: CHANNELS,
            },
        },
    ];
    let mut writer =
        MkvWriter::create_with_tags_and_attachments(path, "The MKV Channel", &specs, tags, attachments)
            .expect("MKV capture writer opens");
    let mut events: Vec<(u64, u64, bool, Vec<u8>)> = Vec::new();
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
        events.push((time_ms, 1, sample.keyframe, sample.avcc_sample));
    }
    let mut audio_samples_acc = 0u64;
    for frame in aac_enc.encode_pcm(&sound(), 0) {
        let pts_ms = audio_samples_acc * 1000 / u64::from(RATE);
        audio_samples_acc += u64::from(frame.samples_per_channel);
        events.push((pts_ms, 2, true, frame.data));
    }
    events.sort_by_key(|(pts, track, _, _)| (*pts, *track));
    for (pts_ms, track_num, keyframe, data) in events {
        writer
            .write_block(track_num, pts_ms, keyframe, &data)
            .expect("MKV block written");
    }
    writer.finish(Some(CAPTURE_MS)).expect("MKV capture finished");
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_capture_is_measured_as_three_music_videos() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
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
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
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
        assert_eq!(clip["cover"].as_bool(), Some(true));

        // Decode actual video and audio from each clip to verify it holds its
        // own music video rather than bleeding from neighboring clips.
        let luma = mean_mp4_luma(&path);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "clip {} decoded luma {:.1} should match expected {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let fmt = detect_format(&bytes).expect("clip format detected");
        let pcm = decode_input(fmt, &bytes, &path).expect("clip audio decodes");
        let freq = dominant_frequency_hz(&pcm.samples, pcm.channels, pcm.sample_rate, &FREQS);
        assert_eq!(
            freq, FREQS[index],
            "clip {} dominant frequency should match video {} tone",
            index + 1,
            index + 1
        );

        // Only the words belonging to this clip are carried, with times moved
        // back by the moment this clip begins, and zero lines from other clips.
        let words = tags.lyrics.expect("the clip carries the words");
        let start = clip["start_ms"].as_u64().expect("the start of the clip") as i64;
        let end = clip["end_ms"].as_u64().expect("the end of the clip") as i64;
        let expected = expected_clip_words(start, end);
        let parsed_tag = mvr_lyrics::parse(&words);
        assert_eq!(
            parsed_tag.lines, expected,
            "clip {} embedded lyrics must contain only its own shifted lines: {words}",
            index + 1
        );

        // Ensure lyrics from other clips are never retained.
        for (line_idx, &line_text) in WORD_LINES.iter().enumerate() {
            let line_time = WORD_TIMES[line_idx];
            let belongs = line_time >= start && line_time < end;
            assert_eq!(
                words.contains(line_text),
                belongs,
                "clip {} ({}..{} ms) unexpected presence of {line_text:?} in {words}",
                index + 1,
                start,
                end
            );
        }

        // The words are also written beside the clip with identical timing.
        let sidecar = path.with_extension("lrc");
        assert!(sidecar.is_file(), "the words are written beside the clip");
        let written = fs::read_to_string(&sidecar).expect("the words are read");
        assert_eq!(
            mvr_lyrics::parse(&written).lines,
            expected,
            "clip {} sidecar lyrics must match its own shifted lines: {written}",
            index + 1
        );
        assert_eq!(clip["lyrics"]["found"].as_bool(), Some(true));
        assert_eq!(clip["lyrics"]["timed"].as_bool(), Some(true));
        assert_eq!(clip["lyrics"]["line_count"].as_u64(), Some(expected.len() as u64));
    }
}

/// The timed lyric lines belonging to one clip spanning `[start_ms, end_ms)`
/// when clips are separated by silence: only lines inside `[start_ms, end_ms)`
/// are kept, shifted back by `start_ms`.
fn expected_clip_words(start_ms: i64, end_ms: i64) -> Vec<mvr_lyrics::TimedLine> {
    WORD_TIMES
        .iter()
        .enumerate()
        .filter(|&(_, &time)| time >= start_ms && time < end_ms)
        .map(|(index, &time)| mvr_lyrics::TimedLine {
            time_ms: time - start_ms,
            text: WORD_LINES[index].to_owned(),
        })
        .collect()
}

#[test]
fn the_clips_can_be_written_as_matroska() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("mkv");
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

    // 1. Rip MP4 -> MKV with cover art requested: parse MKV structurally,
    // verify tracks, decoded video & audio, embedded tags, cover attachment,
    // and per-clip lyric timing.
    let report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "cover_path": capture.with_file_name("cover.png").to_string_lossy(),
        "container": "mkv",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("the capture is ripped to Matroska");

    let clips = report["clips"].as_array().expect("the report lists the clips");
    assert_eq!(clips.len(), 3, "three MKV clips are cut out: {report}");

    for (index, clip) in clips.iter().enumerate() {
        let path = PathBuf::from(clip["path"].as_str().expect("a path"));
        assert_eq!(
            path.extension().and_then(|name| name.to_str()),
            Some("mkv"),
            "the clip is written as Matroska: {}",
            path.display()
        );
        assert!(path.is_file(), "the clip is written: {}", path.display());
        assert_eq!(
            clip["cover"].as_bool(),
            Some(true),
            "MKV clip reports cover=true because the PNG attachment was written"
        );

        let media = mkv::read_mkv_media(&path).expect("MKV clip parses structurally");
        let v_track = media
            .tracks
            .iter()
            .find(|t| t.track_type == 1)
            .expect("MKV clip has a video track");
        assert_eq!(v_track.codec_id, "V_MPEG4/ISO/AVC");
        assert_eq!((v_track.width, v_track.height), (WIDTH, HEIGHT));
        let a_track = media
            .tracks
            .iter()
            .find(|t| t.track_type == 2)
            .expect("MKV clip has an audio track");
        assert_eq!(a_track.codec_id, "A_AAC");
        assert_eq!((a_track.sample_rate, a_track.channels), (RATE, CHANNELS));

        // Decode video and audio directly out of the Matroska clip.
        let (frame_count, luma) = decode_mkv_video_stats(&path);
        assert!(frame_count >= 25, "MKV clip {} has decoded frames: {frame_count}", index + 1);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "MKV clip {} decoded luma {:.1} should match {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let mkv_bytes = fs::read(&path).expect("MKV clip read");
        let audio = mkv_audio::read_mkv_audio(&mkv_bytes).expect("MKV audio decodes");
        assert_eq!(audio.codec, "A_AAC");
        let freq = dominant_frequency_hz(
            &audio.track.samples,
            audio.track.channels,
            audio.track.sample_rate,
            &FREQS,
        );
        assert_eq!(freq, FREQS[index], "MKV clip {} tone matches", index + 1);

        // Verify parsed Matroska Tags (TITLE, ARTIST, ALBUM, LYRICS).
        let tag_val = |key: &str| {
            media
                .tags
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case(key))
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(tag_val("TITLE"), Some("The Song"));
        assert_eq!(tag_val("ARTIST"), Some("The Artist"));
        assert_eq!(tag_val("ALBUM"), Some("The Album"));
        let start = clip["start_ms"].as_u64().expect("clip start") as i64;
        let end = clip["end_ms"].as_u64().expect("clip end") as i64;
        let expected = expected_clip_words(start, end);
        let embedded_lyrics = tag_val("LYRICS").expect("MKV clip carries LYRICS tag");
        assert_eq!(
            mvr_lyrics::parse(embedded_lyrics).lines,
            expected,
            "MKV clip {} embedded lyrics must contain only its own shifted lines",
            index + 1
        );

        // Verify parsed Matroska Attachments carry the exact cover PNG.
        assert_eq!(
            media.attachments.len(),
            1,
            "MKV clip carries one cover art attachment"
        );
        assert_eq!(media.attachments[0].file_name, "cover.png");
        assert_eq!(media.attachments[0].mime_type, "image/png");
        assert_eq!(media.attachments[0].data, picture(16, 16));

        // Verify sidecar .lrc matches clip-scoped shifted timing.
        let sidecar = path.with_extension("lrc");
        assert!(sidecar.is_file(), "sidecar .lrc written beside MKV clip");
        let written = fs::read_to_string(&sidecar).expect("sidecar .lrc read");
        assert_eq!(mvr_lyrics::parse(&written).lines, expected);
    }

    // 2. Rip MP4 -> MKV with write_cover=false: no attachment written and
    // report truthfully says cover=false.
    let output_no_cover = scratch.path().join("clips_no_cover");
    let no_cover = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output_no_cover.to_string_lossy(),
        "cover_path": capture.with_file_name("cover.png").to_string_lossy(),
        "write_cover": false,
        "container": "mkv",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("MKV rip without cover succeeds");
    for clip in no_cover["clips"].as_array().unwrap() {
        assert_eq!(clip["cover"].as_bool(), Some(false));
        let path = PathBuf::from(clip["path"].as_str().unwrap());
        let media = mkv::read_mkv_media(&path).expect("MKV clip parses");
        assert!(media.attachments.is_empty(), "no cover attachment when write_cover=false");
    }
}

#[test]
fn an_mkv_source_is_detected_identified_and_ripped_end_to_end() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("mkv_source");
    let source = scratch.path().join("channel.mkv");
    let tags = vec![
        ("TITLE".to_owned(), "MKV Broadcast".to_owned()),
        ("ARTIST".to_owned(), "The MKV Band".to_owned()),
        ("ALBUM".to_owned(), "Live Session".to_owned()),
        ("LYRICS".to_owned(), WORDS.to_owned()),
    ];
    let cover_bytes = picture(16, 16);
    let attachments = vec![MkvAttachment {
        file_name: "cover.png".to_owned(),
        mime_type: "image/png".to_owned(),
        description: Some("Cover".to_owned()),
        data: cover_bytes.clone(),
    }];
    write_mkv_capture(&source, &tags, &attachments);

    // 1. Detect directly on the MKV source.
    let det = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("MKV source detection succeeds");
    let segments = det["segments"].as_array().expect("segments list");
    assert_eq!(segments.len(), 3, "MKV source detects 3 videos: {det}");
    for seg in segments.iter().take(2) {
        assert_eq!(seg["audio"]["available"].as_bool(), Some(true));
        assert_eq!(seg["audio"]["silence"].as_bool(), Some(true));
        assert_eq!(seg["video"]["available"].as_bool(), Some(true));
        assert_eq!(seg["video"]["shot_change"].as_bool(), Some(true));
    }

    // 2. Identify and read embedded lyrics directly from MKV metadata.
    let ident = music_video_rip::operation(&json!({
        "action": "identify",
        "input": source.to_string_lossy(),
    }))
    .expect("MKV identify succeeds");
    assert_eq!(ident["title"].as_str(), Some("MKV Broadcast"));
    assert_eq!(ident["artist"].as_str(), Some("The MKV Band"));
    assert_eq!(ident["album"].as_str(), Some("Live Session"));
    assert_eq!(ident["title_source"].as_str(), Some("embedded_tags"));

    let lyr = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": source.to_string_lossy(),
        "lyrics_source": "embedded",
    }))
    .expect("MKV embedded lyrics succeeds");
    assert_eq!(lyr["found"].as_bool(), Some(true));
    assert_eq!(lyr["line_count"].as_u64(), Some(4));

    // 3. Rip MKV -> MKV (container: "source"), carrying embedded cover art and
    // per-clip lyrics.
    let out_mkv = scratch.path().join("out_mkv");
    let rip_mkv = music_video_rip::operation(&json!({
        "action": "rip",
        "input": source.to_string_lossy(),
        "output_dir": out_mkv.to_string_lossy(),
        "container": "source",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("MKV -> MKV rip succeeds");
    assert_eq!(rip_mkv["container"].as_str(), Some("mkv"));
    let clips = rip_mkv["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 3);
    for (index, clip) in clips.iter().enumerate() {
        let path = PathBuf::from(clip["path"].as_str().unwrap());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("mkv"));
        assert_eq!(clip["cover"].as_bool(), Some(true));

        let (frames, luma) = decode_mkv_video_stats(&path);
        assert!(frames >= 25, "MKV->MKV clip {} has decoded frames", index + 1);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "MKV->MKV clip {} luma {:.1} matches {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let raw = fs::read(&path).unwrap();
        let audio = mkv_audio::read_mkv_audio(&raw).expect("MKV->MKV audio decodes");
        let freq = dominant_frequency_hz(
            &audio.track.samples,
            audio.track.channels,
            audio.track.sample_rate,
            &FREQS,
        );
        assert_eq!(freq, FREQS[index], "MKV->MKV clip {} tone matches", index + 1);

        let media = mkv::read_mkv_media(&path).unwrap();
        assert_eq!(media.attachments.len(), 1);
        assert_eq!(media.attachments[0].data, cover_bytes);

        let start = clip["start_ms"].as_u64().unwrap() as i64;
        let end = clip["end_ms"].as_u64().unwrap() as i64;
        let expected = expected_clip_words(start, end);
        let lrc = fs::read_to_string(path.with_extension("lrc")).unwrap();
        assert_eq!(mvr_lyrics::parse(&lrc).lines, expected);
    }

    // 4. Rip MKV -> MP4 (container: "mp4") and verify MP4 tracks, decoded media,
    // cover art, and per-clip lyrics.
    let out_mp4 = scratch.path().join("out_mp4");
    let rip_mp4 = music_video_rip::operation(&json!({
        "action": "rip",
        "input": source.to_string_lossy(),
        "output_dir": out_mp4.to_string_lossy(),
        "container": "mp4",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("MKV -> MP4 rip succeeds");
    assert_eq!(rip_mp4["container"].as_str(), Some("mp4"));
    let mp4_clips = rip_mp4["clips"].as_array().unwrap();
    assert_eq!(mp4_clips.len(), 3);
    for (index, clip) in mp4_clips.iter().enumerate() {
        let path = PathBuf::from(clip["path"].as_str().unwrap());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("mp4"));
        assert_eq!(clip["cover"].as_bool(), Some(true));
        let luma = mean_mp4_luma(&path);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "MKV->MP4 clip {} luma {:.1} matches {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let bytes = fs::read(&path).unwrap();
        let tags = read_mp4_tags(&bytes).expect("MKV->MP4 tags present");
        assert_eq!(tags.cover.unwrap().data, cover_bytes);
    }
}

#[test]
fn varied_media_fades_overlapping_audio_and_continuing_lyrics() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("varied");

    // Case A: Fade-out to black & silence followed by fade-in to next video.
    let fade_path = scratch.path().join("fades.mp4");
    {
        let total_ms = 12_000u64;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
            WIDTH as usize,
            HEIGHT as usize,
            FPS,
            600,
        ));
        let mut writer =
            Mp4Writer::create(&fade_path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
        writer.set_video_config(encoder.avcc_record());
        let track = writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", RATE, CHANNELS, aac_config()));
        let frames = total_ms * u64::from(FPS) / 1000;
        for index in 0..frames {
            let t = index * 1000 / u64::from(FPS);
            // Clip 1: 0..4000 bright 160, 4000..5000 linear fade to 0, 5000..5800 black,
            // 5800..6800 linear fade-in to 210, 6800..12000 steady 210.
            let luma = if t < 4_000 {
                160u8
            } else if t < 5_000 {
                let frac = (5_000 - t) as f64 / 1_000.0;
                (160.0 * frac).round() as u8
            } else if t < 5_800 {
                0u8
            } else if t < 6_800 {
                let frac = (t - 5_800) as f64 / 1_000.0;
                (210.0 * frac).round() as u8
            } else {
                210u8
            };
            let y = vec![luma; WIDTH as usize * HEIGHT as usize];
            let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let keyframe = t == 0 || t == 5_800;
            let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, keyframe);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe).unwrap();
        }
        let total_samples = (total_ms * u64::from(RATE) / 1000) as usize;
        let mut pcm = Vec::with_capacity(total_samples + 1024);
        for i in 0..total_samples {
            let t = i as u64 * 1000 / u64::from(RATE);
            let (freq, gain) = if t < 4_000 {
                (440.0, 1.0)
            } else if t < 5_000 {
                (440.0, (5_000 - t) as f64 / 1_000.0)
            } else if t < 5_800 {
                (440.0, 0.0)
            } else if t < 6_800 {
                (880.0, (t - 5_800) as f64 / 1_000.0)
            } else {
                (880.0, 1.0)
            };
            let phase = 2.0 * std::f64::consts::PI * freq * i as f64 / f64::from(RATE);
            pcm.push((16_000.0 * gain * phase.sin()) as i16);
        }
        while pcm.len() % 1024 != 0 {
            pcm.push(0);
        }
        for frame in AacEncoder::new(RATE, CHANNELS, 64_000).encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(track, frame.samples_per_channel);
            writer.write_audio_sample(track, &frame.data).unwrap();
        }
        writer.finish().unwrap();
    }
    fs::write(
        fade_path.with_extension("lrc"),
        "[00:01.00]First fade song\n[00:08.00]Second fade song\n",
    )
    .unwrap();
    let fade_out = scratch.path().join("fade_clips");
    let fade_rip = music_video_rip::operation(&json!({
        "action": "rip",
        "input": fade_path.to_string_lossy(),
        "output_dir": fade_out.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("fade capture rips cleanly");
    let fade_clips = fade_rip["clips"].as_array().unwrap();
    assert_eq!(fade_clips.len(), 2, "fade capture splits into 2 clips: {fade_rip}");
    let fade_lrc_1 = fs::read_to_string(
        PathBuf::from(fade_clips[0]["path"].as_str().unwrap()).with_extension("lrc"),
    )
    .unwrap();
    let fade_lrc_2 = fs::read_to_string(
        PathBuf::from(fade_clips[1]["path"].as_str().unwrap()).with_extension("lrc"),
    )
    .unwrap();
    assert!(fade_lrc_1.contains("First fade song") && !fade_lrc_1.contains("Second fade song"));
    assert!(fade_lrc_2.contains("Second fade song") && !fade_lrc_2.contains("First fade song"));

    // Case B: Overlapping audio (crossfade with ZERO silence) + a lyric that
    // actually continues across the clip start.
    let overlap_path = scratch.path().join("overlap.mp4");
    {
        let total_ms = 10_400u64;
        let cut_ms = 5_200u64;
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
            WIDTH as usize,
            HEIGHT as usize,
            FPS,
            600,
        ));
        let mut writer =
            Mp4Writer::create(&overlap_path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
                .unwrap();
        writer.set_video_config(encoder.avcc_record());
        let track = writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", RATE, CHANNELS, aac_config()));
        let frames = total_ms * u64::from(FPS) / 1000;
        for index in 0..frames {
            let t = index * 1000 / u64::from(FPS);
            let luma = if t < cut_ms { 60u8 } else { 200u8 };
            let y = vec![luma; WIDTH as usize * HEIGHT as usize];
            let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let keyframe = t == 0 || t == cut_ms;
            let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, keyframe);
            writer.write_video_sample(&sample.avcc_sample, sample.keyframe).unwrap();
        }
        let total_samples = (total_ms * u64::from(RATE) / 1000) as usize;
        let mut pcm = Vec::with_capacity(total_samples + 1024);
        for i in 0..total_samples {
            let t = i as u64 * 1000 / u64::from(RATE);
            let p1 = 2.0 * std::f64::consts::PI * 330.0 * i as f64 / f64::from(RATE);
            let p2 = 2.0 * std::f64::consts::PI * 1320.0 * i as f64 / f64::from(RATE);
            // Continuous crossfade over 4800..5600 ms — audio never drops to silence.
            let sample = if t < 4_800 {
                16_000.0 * p1.sin()
            } else if t < 5_600 {
                let alpha = (t - 4_800) as f64 / 800.0;
                16_000.0 * ((1.0 - alpha) * p1.sin() + alpha * p2.sin())
            } else {
                16_000.0 * p2.sin()
            };
            pcm.push(sample as i16);
        }
        while pcm.len() % 1024 != 0 {
            pcm.push(0);
        }
        for frame in AacEncoder::new(RATE, CHANNELS, 64_000).encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(track, frame.samples_per_channel);
            writer.write_audio_sample(track, &frame.data).unwrap();
        }
        writer.finish().unwrap();
    }
    fs::write(
        overlap_path.with_extension("lrc"),
        "[00:01.00]Earlier superseded line\n\
         [00:04.50]Continuing across cut\n\
         [00:07.50]Second song line\n",
    )
    .unwrap();
    let overlap_out = scratch.path().join("overlap_clips");
    let overlap_rip = music_video_rip::operation(&json!({
        "action": "rip",
        "input": overlap_path.to_string_lossy(),
        "output_dir": overlap_out.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("overlapping audio capture rips cleanly");
    let ov_clips = overlap_rip["clips"].as_array().unwrap();
    assert_eq!(ov_clips.len(), 2, "overlapping capture splits into 2 clips: {overlap_rip}");
    let ov1 = mvr_lyrics::parse(
        &fs::read_to_string(PathBuf::from(ov_clips[0]["path"].as_str().unwrap()).with_extension("lrc"))
            .unwrap(),
    );
    assert!(ov1.lines.iter().any(|l| l.text == "Earlier superseded line"));
    assert!(ov1.lines.iter().any(|l| l.text == "Continuing across cut"));
    assert!(!ov1.lines.iter().any(|l| l.text == "Second song line"));

    let ov2 = mvr_lyrics::parse(
        &fs::read_to_string(PathBuf::from(ov_clips[1]["path"].as_str().unwrap()).with_extension("lrc"))
            .unwrap(),
    );
    assert!(
        !ov2.lines.iter().any(|l| l.text == "Earlier superseded line"),
        "superseded earlier clip line must not leak into clip 2: {:?}",
        ov2.lines
    );
    assert_eq!(
        ov2.lines.first().map(|l| (l.time_ms, l.text.as_str())),
        Some((0, "Continuing across cut")),
        "the lyric continuing across clip 2 start must be retained at 00:00.00: {:?}",
        ov2.lines
    );
    assert!(
        ov2.lines.iter().any(|l| l.text == "Second song line" && l.time_ms > 0),
        "clip 2 keeps its own shifted line: {:?}",
        ov2.lines
    );

    // Case C: Instrumental clip with no lyrics reports found=false, timed=false,
    // and writes no sidecar .lrc for that clip.
    let instr_capture = capture_for(&scratch);
    fs::write(
        instr_capture.with_extension("lrc"),
        "[00:01.00]Only first song\n[00:12.00]Only third song\n",
    )
    .unwrap();
    let instr_out = scratch.path().join("instr_clips");
    let instr_rip = music_video_rip::operation(&json!({
        "action": "rip",
        "input": instr_capture.to_string_lossy(),
        "output_dir": instr_out.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("instrumental clip rip succeeds");
    let instr_clips = instr_rip["clips"].as_array().unwrap();
    assert_eq!(instr_clips.len(), 3);
    assert_eq!(instr_clips[0]["lyrics"]["found"].as_bool(), Some(true));
    assert_eq!(instr_clips[1]["lyrics"]["found"].as_bool(), Some(false));
    assert_eq!(instr_clips[1]["lyrics"]["timed"].as_bool(), Some(false));
    assert!(instr_clips[1]["lyrics"]["sidecar"].is_null());
    assert!(
        !PathBuf::from(instr_clips[1]["path"].as_str().unwrap())
            .with_extension("lrc")
            .exists(),
        "instrumental clip must not write an empty or foreign .lrc sidecar"
    );
    assert_eq!(instr_clips[2]["lyrics"]["found"].as_bool(), Some(true));
}

#[test]
fn resource_policy_accounts_memory_and_keeps_yolo_uncapped() {
    let _guard = BUDGET_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let saved = memory_budget::shared_config();
    struct Restore(BudgetConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            memory_budget::apply_shared_config(self.0);
        }
    }
    let _restore = Restore(saved);

    let scratch = Scratch::new("budget");
    let capture = capture_for(&scratch);

    // 1. Tight Standard ceiling must truthfully refuse when streaming buffers
    // exceed the configured cap.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(4_096),
        ..saved
    });
    let refused = music_video_rip::operation(&json!({
        "action": "detect",
        "input": capture.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("tight Standard ceiling must refuse over-budget working buffers");
    assert!(
        refused.contains("memory budget ceiling"),
        "error should explain memory budget ceiling: {refused}"
    );

    // 2. YOLO mode must lift software caps even if a small byte ceiling was set.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(4_096),
        ..saved
    });
    let output = scratch.path().join("yolo_clips");
    let report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("YOLO mode lifts software caps and completes the rip");
    assert_eq!(report["clips"].as_array().unwrap().len(), 3);
    assert_eq!(report["resource_budget"]["mode"].as_str(), Some("yolo"));
    assert_eq!(
        report["resource_budget"]["software_caps_lifted"].as_bool(),
        Some(true)
    );
    assert!(report["resource_budget"]["ceiling_bytes"].is_null());

    // 3. All on-demand memory leases must be unloaded after completion.
    let status = memory_budget::shared_status();
    assert!(
        !status
            .modules
            .iter()
            .any(|m| m.name.starts_with("music_video_rip.")),
        "all music_video_rip memory leases must unload on drop: {:?}",
        status.modules
    );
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
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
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
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("symlink");
    let capture = capture_for(&scratch);
    let output = scratch.path().join("clips");
    fs::create_dir_all(&output).expect("the clip folder is created");
    let elsewhere = scratch.path().join("elsewhere.mp4");
    fs::write(&elsewhere, b"the file behind the link").expect("the file is written");
    if make_symlink(&elsewhere, &output.join("01 - capture.mp4")).is_err() {
        // Unprivileged Windows environments without Developer Mode cannot create
        // file symlinks; skip only when OS policy refuses symlink creation.
        return;
    }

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
