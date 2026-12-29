//! End-to-end coverage of the music video rip operation.
//!
//! The encoders produce playable recordings with known edit times, audio,
//! images and lyrics. The motion case can also ingest raw camera footage.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};
use std::time::Duration;

/// Coordinates process-wide `memory_budget` mutation tests with parallel E2E
/// tests: ordinary tests hold a shared read lock while budget-policy tests
/// hold an exclusive write lock.
static BUDGET_LOCK: RwLock<()> = RwLock::new(());

use serde_json::{json, Value};

use disc_library::audio_track_splitter::audio_codecs::{ogg, opus, PcmTrack};
use disc_library::audio_track_splitter::mkv_audio;
use disc_library::audio_track_splitter::mp4_audio::read_mp4_tags;
use disc_library::audio_track_splitter::stream::{decode_input, detect_format};
use disc_library::audio_track_splitter::tags::TrackTags;
use disc_library::media_pipeline::aac::AacEncoder;
use disc_library::media_pipeline::analysis;
use disc_library::media_pipeline::compute::ComputeTopology;
use disc_library::media_pipeline::h264::{BaselineH264Decoder, H264EncoderConfig, RealH264Encoder};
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

#[test]
fn large_and_late_comments_reach_identification_and_timed_lyrics() {
    use disc_library::audio_track_splitter::{
        audio_codecs::{aiff, flac, mpeg_audio},
        tags,
    };
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("tag-blocks");
    let pcm = PcmTrack::new(
        RATE,
        1,
        (0..4800).map(|i| (i as f32 * 0.05).sin() * 0.4).collect(),
    );
    let cues = (1..=12)
        .map(|s| format!("[00:{s:02}.1234]"))
        .collect::<String>();
    let lyrics = format!("\u{feff}[offset:+100]\n{cues}Repeated cue");
    let padding = "p".repeat(1024 * 1024 + 1);
    let fields = vec![
        ("COMMENT".into(), padding.clone()),
        ("ARTIST".into(), "Studio".into()),
        ("LYRICS".into(), lyrics.clone()),
    ];
    let record = TrackTags {
        artist: Some("Studio".into()),
        lyrics: Some(lyrics),
        comment: Some(padding),
        ..TrackTags::default()
    };
    // Place the ID3 chunk *after* more than a MiB of actual sound data.
    let long = PcmTrack::new(RATE, 1, pcm.samples.repeat(80));
    let tail = tags::build_id3v2(&TrackTags {
        comment: None,
        ..record.clone()
    })
    .unwrap();
    let mut aiff = aiff::encode_aiff(&long, false).unwrap();
    assert!(aiff.len() > 1024 * 1024);
    aiff.extend_from_slice(b"ID3 ");
    aiff.extend_from_slice(&(tail.len() as u32).to_be_bytes());
    aiff.extend_from_slice(&tail);
    if tail.len() % 2 != 0 {
        aiff.push(0);
    }
    let len = (aiff.len() - 8) as u32;
    aiff[4..8].copy_from_slice(&len.to_be_bytes());
    for (name, data) in [
        ("sound.aiff", aiff),
        (
            "sound.mp3",
            tags::prepend_id3v2(mpeg_audio::encode_mp3(&pcm, 128).unwrap(), &record),
        ),
        (
            "sound.flac",
            flac::encode_flac_with_comments(&pcm, &fields).unwrap(),
        ),
        (
            "sound.ogg",
            ogg::encode_ogg_vorbis_with_comments(&[pcm], 96, &fields).unwrap(),
        ),
    ] {
        let path = scratch.path().join(name);
        assert!(data.len() > 1024 * 1024, "{name}");
        fs::write(&path, data).unwrap();
        let id = music_video_rip::operation(&json!({"action":"identify","input":path})).unwrap();
        assert_eq!(id["artist"], "Studio", "{name}: {id}");
        let result = music_video_rip::operation(&json!({
            "action":"lyrics","input":path,"lyrics_source":"embedded"
        }))
        .unwrap();
        assert_eq!(result["line_count"], 12, "{name}: {result}");
        assert_eq!(result["lines"][0]["time_ms"], 1023);
        assert_eq!(
            result["lines"][11],
            json!({"time_ms":12023,"text":"Repeated cue"})
        );
    }
}

/// Supply three planar 176x144 4:2:0 sequences via a platform path list to
/// repeat the edit with camera footage. The ordinary suite uses a moving
/// textured frame in each shot, with the same timed edits and flash.
#[test]
fn moving_picture_boundaries_with_a_single_frame_flash() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    if let Some(paths) = std::env::var_os("DISC_MUSIC_TEST_Y4M") {
        let inputs = std::env::split_paths(&paths).collect::<Vec<_>>();
        assert_eq!(inputs.len(), 3, "Provide one input per shot");
        // Exercise every directed transition and place the flash on both
        // moving and stationary subjects. The labels come from the edits.
        for order in [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ] {
            eprintln!("shot order {order:?}");
            check_picture_boundaries(Some(order.map(|i| inputs[i].as_path())));
        }
    } else {
        check_picture_boundaries(None);
    }
}

fn check_picture_boundaries(sources: Option<[&Path; 3]>) {
    let scratch = Scratch::new("motion");
    let source = scratch.path().join("edits.mp4");
    let mut writer =
        Mp4Writer::create(&source, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut raw = vec![0; 176 * 144 * 3 / 2];
    let neutral = vec![128; (WIDTH * HEIGHT / 4) as usize];
    for shot in 0..3 {
        let mut frames = sources.as_ref().map(|inputs| {
            let mut reader = BufReader::new(fs::File::open(&inputs[shot]).unwrap());
            let mut header = String::new();
            reader.read_line(&mut header).unwrap();
            assert!(header.starts_with("YUV4MPEG2 W176 H144 "), "{header}");
            reader
        });
        for i in 0..40 {
            let mut plane = if let Some(reader) = &mut frames {
                let mut marker = String::new();
                reader.read_line(&mut marker).unwrap();
                assert!(marker.starts_with("FRAME"));
                reader.read_exact(&mut raw).unwrap();
                analysis::gray_plane(&raw[..176 * 144], 176, 144, WIDTH as usize, HEIGHT as usize)
            } else {
                (0..WIDTH * HEIGHT)
                    .map(|p| {
                        let stripe = (p / WIDTH + (p % WIDTH + i) / 4) % 16;
                        LUMAS[shot].saturating_add(stripe as u8)
                    })
                    .collect()
            };
            if shot == 0 && i == 20 {
                plane.fill(250);
            }
            let pts = (shot as u64 * 40 + u64::from(i)) * 100_000;
            let (sample, _) = encoder
                .try_encode_yuv420p(&topology, &plane, &neutral, &neutral, pts, i == 0)
                .unwrap();
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
        }
    }
    writer.finish().unwrap();
    let report = music_video_rip::operation(&json!({
        "action": "detect", "input": source, "min_clip_ms": 500,
        "boundary_window_ms": 300
    }))
    .unwrap();
    let segments = report["segments"].as_array().unwrap();
    let actual = segments
        .iter()
        .skip(1)
        .map(|s| s["start_ms"].as_u64().unwrap())
        .collect::<Vec<_>>();
    let labels = [4000_u64, 8000];
    let hits = labels
        .iter()
        .filter(|&&expected| actual.iter().any(|&t| t.abs_diff(expected) <= 100))
        .count();
    eprintln!(
        "camera inputs={}   cuts={actual:?}   matched={hits}   extra={}   missed={}",
        sources.is_some(),
        actual.len() - hits,
        labels.len() - hits
    );
    assert_eq!(hits, labels.len(), "{report}");
    assert_eq!(actual.len(), hits, "{report}");
    for pair in segments.windows(2) {
        assert_eq!(pair[0]["end_ms"], pair[1]["start_ms"], "{report}");
    }
    assert_eq!(segments[0]["start_ms"], 0, "{report}");
    assert_eq!(segments.last().unwrap()["end_ms"], 12_000);
}

#[test]
fn reencoding_drops_keyframe_preroll_and_preserves_the_audio_clock() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("between-sync-samples");
    let output = scratch.path().join("selection.mp4");
    let outcome = music_video_rip::reencode::cut_mp4_reencoded(
        base_capture(),
        &output,
        700,
        1800,
        600,
        192,
        &MediaTags::default(),
        &TrackTags::default(),
    )
    .unwrap();
    assert_eq!(outcome.video_samples, 11);
    let tracks = mp4::read_tracks(&output).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(video.sizes.len(), 11);
    let audio = tracks.iter().find(|t| t.is_audio()).unwrap();
    let duration_ms = audio
        .sample_durations
        .iter()
        .map(|&d| u64::from(d))
        .sum::<u64>()
        * 1000
        / u64::from(audio.timescale);
    assert!(
        duration_ms.abs_diff(1100) <= 45,
        "audio spans {duration_ms} ms"
    );
    assert!((mean_mp4_luma(&output) - f64::from(LUMAS[0])).abs() < 12.0);
}

#[test]
fn disabled_tags_skip_artwork_and_preserve_independent_sidecars() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("tags-off");
    let capture = capture_for(&scratch);
    company_for(&capture);
    let report = music_video_rip::operation(&json!({
        "action": "rip", "input": capture, "container": "mkv", "min_clip_ms": MIN_CLIP_MS,
        "output_dir": scratch.path().join("clips"), "write_tags": false, "write_cover": true,
        "cover_path": capture.with_file_name("cover.png")
    }))
    .unwrap();
    let clips = report["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 3);
    for clip in clips {
        let path = Path::new(clip["path"].as_str().unwrap());
        let meta = mkv::read_mkv_metadata(path).unwrap();
        assert_eq!(clip["cover"], false);
        assert!(meta.attachments.is_empty() && meta.tags.is_empty() && meta.title.is_none());
        let words = mvr_lyrics::parse(&fs::read_to_string(path.with_extension("lrc")).unwrap());
        assert_eq!(
            words.lines,
            expected_clip_words(
                clip["start_ms"].as_i64().unwrap(),
                clip["end_ms"].as_i64().unwrap()
            )
        );
    }
}

/// A fresh folder inside the project work tree, removed when the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = std::env::temp_dir()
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
                let phase = 2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(RATE);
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
    let value =
        (object_type << 11) | (AacEncoder::freq_index(RATE) << 7) | ((CHANNELS as u16) << 3);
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
    let mut writer = Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[])
        .expect("the writer opens");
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
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_ms * 1000, keyframe);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .expect("the picture is written");
    }

    for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&sound(), 0) {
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
        let folder = std::env::temp_dir().join("music-video-rip-scratch");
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
    fs::write(capture.with_file_name("cover.png"), picture(16, 16))
        .expect("the cover art is written");
}

/// Write the tags inside the capture, so the recording names itself.
fn name_capture(path: &Path, tags: &TrackTags) {
    music_video_rip::cut::apply_mp4_tags(path, tags).expect("the tags are written");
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
fn dominant_frequency_hz(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    candidates: &[f64],
) -> f64 {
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
    assert!(
        !video.frames.is_empty(),
        "the MP4 clip holds decoded frames"
    );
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
    for blk in media
        .blocks
        .iter()
        .filter(|b| b.track_number == video.track_number)
    {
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
    let aac_enc = AacEncoder::new(RATE, CHANNELS, 192);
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
    let mut writer = MkvWriter::create_with_tags_and_attachments(
        path,
        "The MKV Channel",
        &specs,
        tags,
        attachments,
    )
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
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_ms * 1000, keyframe);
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
    writer
        .finish(Some(CAPTURE_MS))
        .expect("MKV capture finished");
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

    let clips = report["clips"]
        .as_array()
        .expect("the report lists the clips");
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
            freq,
            FREQS[index],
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
            parsed_tag.lines,
            expected,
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
        assert_eq!(
            clip["lyrics"]["line_count"].as_u64(),
            Some(expected.len() as u64)
        );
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

    let clips = report["clips"]
        .as_array()
        .expect("the report lists the clips");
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
        assert!(
            frame_count >= 25,
            "MKV clip {} has decoded frames: {frame_count}",
            index + 1
        );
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
        assert!(
            media.attachments.is_empty(),
            "no cover attachment when write_cover=false"
        );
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
        assert!(
            frames >= 25,
            "MKV->MKV clip {} has decoded frames",
            index + 1
        );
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
        assert_eq!(
            freq,
            FREQS[index],
            "MKV->MKV clip {} tone matches",
            index + 1
        );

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
        let track = writer.add_audio(AudioTrackSpec::aac(
            "Sound",
            *b"eng",
            RATE,
            CHANNELS,
            aac_config(),
        ));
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
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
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
        for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&pcm, 0) {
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
    assert_eq!(
        fade_clips.len(),
        2,
        "fade capture splits into 2 clips: {fade_rip}"
    );
    let fade_lrc_1 = fs::read_to_string(
        PathBuf::from(fade_clips[0]["path"].as_str().unwrap()).with_extension("lrc"),
    )
    .unwrap();
    let fade_lrc_2 = fs::read_to_string(
        PathBuf::from(fade_clips[1]["path"].as_str().unwrap()).with_extension("lrc"),
    )
    .unwrap();
    assert!(fade_lrc_1.contains("First fade song") && !fade_lrc_1.contains("Second fade song"));
    assert!(
        fade_lrc_2.contains("Second fade song") && !fade_lrc_2.contains("First fade song"),
        "{fade_lrc_2:?} in {fade_rip}"
    );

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
        let mut writer = Mp4Writer::create(
            &overlap_path,
            WIDTH,
            HEIGHT,
            FPS,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(encoder.avcc_record());
        let track = writer.add_audio(AudioTrackSpec::aac(
            "Sound",
            *b"eng",
            RATE,
            CHANNELS,
            aac_config(),
        ));
        let frames = total_ms * u64::from(FPS) / 1000;
        for index in 0..frames {
            let t = index * 1000 / u64::from(FPS);
            let luma = if t < cut_ms { 60u8 } else { 200u8 };
            let y = vec![luma; WIDTH as usize * HEIGHT as usize];
            let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
            let keyframe = t == 0 || t == cut_ms;
            let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, keyframe);
            writer
                .write_video_sample(&sample.avcc_sample, sample.keyframe)
                .unwrap();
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
        for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&pcm, 0) {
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
    assert_eq!(
        ov_clips.len(),
        2,
        "overlapping capture splits into 2 clips: {overlap_rip}"
    );
    let ov1 = mvr_lyrics::parse(
        &fs::read_to_string(
            PathBuf::from(ov_clips[0]["path"].as_str().unwrap()).with_extension("lrc"),
        )
        .unwrap(),
    );
    assert!(ov1
        .lines
        .iter()
        .any(|l| l.text == "Earlier superseded line"));
    assert!(ov1.lines.iter().any(|l| l.text == "Continuing across cut"));
    assert!(!ov1.lines.iter().any(|l| l.text == "Second song line"));

    let ov2 = mvr_lyrics::parse(
        &fs::read_to_string(
            PathBuf::from(ov_clips[1]["path"].as_str().unwrap()).with_extension("lrc"),
        )
        .unwrap(),
    );
    assert!(
        !ov2.lines
            .iter()
            .any(|l| l.text == "Earlier superseded line"),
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
        ov2.lines
            .iter()
            .any(|l| l.text == "Second song line" && l.time_ms > 0),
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

#[test]
fn a_lyric_sidecar_is_never_written_over_or_through_a_link() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("sidecar_protect");
    let capture = capture_for(&scratch);
    company_for(&capture);

    // 1. Existing .lrc sidecar with overwrite=false must be refused BEFORE any
    // media clip is written, leaving the existing .lrc intact.
    let output = scratch.path().join("clips");
    fs::create_dir_all(&output).expect("output dir created");
    let existing_lrc = output.join("01 - capture.lrc");
    fs::write(&existing_lrc, "[00:00.00]Sentinel sidecar\n").expect("sentinel lrc written");

    let refused = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("existing .lrc sidecar must block rip when overwrite=false");
    assert!(
        refused.contains("already there"),
        "sidecar refusal should report existing file: {refused}"
    );
    assert_eq!(
        fs::read_to_string(&existing_lrc).unwrap(),
        "[00:00.00]Sentinel sidecar\n",
        "existing .lrc sidecar must remain untouched"
    );
    assert!(
        !output.join("01 - capture.mp4").exists(),
        "pre-validation must abort before writing any media clip"
    );

    // 2. Explicit overwrite=true replaces the regular .lrc sidecar cleanly.
    let allowed = music_video_rip::operation(&json!({
        "action": "rip",
        "input": capture.to_string_lossy(),
        "output_dir": output.to_string_lossy(),
        "overwrite": true,
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("overwrite=true allows replacing regular sidecar");
    assert_eq!(allowed["clips"].as_array().unwrap().len(), 3);
    let updated_lrc = fs::read_to_string(&existing_lrc).unwrap();
    assert!(
        updated_lrc.contains("The first line of the first song"),
        "overwritten sidecar carries ripped clip lyrics: {updated_lrc}"
    );

    // 3. `lyrics` action with explicit `output` enforces overwrite protection.
    let direct_lrc = scratch.path().join("exported.lrc");
    fs::write(&direct_lrc, "[00:00.00]Do not clobber\n").unwrap();
    let lyrics_refused = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": capture.to_string_lossy(),
        "output": direct_lrc.to_string_lossy(),
    }))
    .expect_err("lyrics action must not overwrite existing output without overwrite=true");
    assert!(lyrics_refused.contains("already there"), "{lyrics_refused}");
    assert_eq!(
        fs::read_to_string(&direct_lrc).unwrap(),
        "[00:00.00]Do not clobber\n"
    );
    music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": capture.to_string_lossy(),
        "output": direct_lrc.to_string_lossy(),
        "overwrite": true,
    }))
    .expect("lyrics action with overwrite=true replaces regular output");
    assert!(fs::read_to_string(&direct_lrc)
        .unwrap()
        .contains("The first line of the first song"));

    // 4. Symlink .lrc sidecar must be refused even when overwrite=true, with
    // zero media clips written and symlink target untouched.
    let link_out = scratch.path().join("clips_link");
    fs::create_dir_all(&link_out).unwrap();
    let elsewhere = scratch.path().join("elsewhere.lrc");
    fs::write(&elsewhere, "[00:00.00]Behind the link\n").unwrap();
    if make_symlink(&elsewhere, &link_out.join("01 - capture.lrc")).is_ok() {
        for overwrite_flag in [false, true] {
            let link_err = music_video_rip::operation(&json!({
                "action": "rip",
                "input": capture.to_string_lossy(),
                "output_dir": link_out.to_string_lossy(),
                "overwrite": overwrite_flag,
                "min_clip_ms": MIN_CLIP_MS,
            }))
            .expect_err("symlink .lrc sidecar must always be refused");
            assert!(
                link_err.contains("because it is a link"),
                "refusal must name symlink (overwrite={overwrite_flag}): {link_err}"
            );
            assert_eq!(
                fs::read_to_string(&elsewhere).unwrap(),
                "[00:00.00]Behind the link\n",
                "symlink target must never be modified"
            );
            assert!(
                !link_out.join("01 - capture.mp4").exists(),
                "no media clip may be written when sidecar symlink check fails"
            );
        }
    }
}

/// Write a real Matroska capture whose audio track is encoded in Opus (`A_OPUS`)
/// and optionally carries a subtitle track (`S_TEXT/UTF8` or any custom codec).
fn write_opus_mkv_capture(
    path: &Path,
    scratch: &Scratch,
    subtitle_codec: Option<&str>,
    extra_audio_codec: Option<&str>,
) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));

    // Encode real Opus audio via the product's own Opus encoder, then extract
    // OpusHead and raw 20ms Opus packets by streaming the Ogg container.
    let pcm_f32: Vec<f32> = sound()
        .into_iter()
        .map(|s| f32::from(s) / 32768.0)
        .collect();
    let pcm_track = PcmTrack::new(RATE, usize::from(CHANNELS), pcm_f32);
    let ogg_opus = opus::encode_ogg_opus(&[pcm_track], 64, &[]).expect("Opus encodes capture");
    let ogg_tmp = scratch.path().join("capture_audio.opus");
    fs::write(&ogg_tmp, &ogg_opus).expect("temp Ogg Opus written");
    let mut ogg_packets: Vec<Vec<u8>> = Vec::new();
    ogg::stream_ogg_first_audio_packets(&ogg_tmp, |pkt| {
        ogg_packets.push(pkt.to_vec());
        Ok(())
    })
    .expect("Ogg Opus packets streamed");
    assert!(
        ogg_packets.len() > 4,
        "Opus stream carries headers and audio packets"
    );
    let opus_head = ogg_packets[0].clone();
    let opus_audio_packets = &ogg_packets[2..];

    let mut specs = vec![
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
            codec_id: "A_OPUS".into(),
            codec_private: opus_head,
            language: *b"eng",
            name: "Opus Sound".into(),
            default_track: true,
            kind: MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: CHANNELS,
            },
        },
    ];
    let mut next_track = 3u64;
    let extra_audio_num = extra_audio_codec.map(|codec| {
        let num = next_track;
        next_track += 1;
        specs.push(MkvTrackSpec {
            track_number: num,
            codec_id: codec.to_owned(),
            codec_private: Vec::new(),
            language: *b"spa",
            name: "Extra Audio".into(),
            default_track: false,
            kind: MkvTrackKind::Audio {
                sample_rate: RATE,
                channels: 2,
            },
        });
        num
    });
    let subtitle_num = subtitle_codec.map(|codec| {
        let num = next_track;
        specs.push(MkvTrackSpec {
            track_number: num,
            codec_id: codec.to_owned(),
            codec_private: Vec::new(),
            language: *b"eng",
            name: "English Subtitles".into(),
            default_track: true,
            kind: MkvTrackKind::Subtitle,
        });
        num
    });

    let mut writer =
        MkvWriter::create_with_tags_and_attachments(path, "Opus MKV Channel", &specs, &[], &[])
            .expect("Opus MKV writer opens");
    let mut events: Vec<(u64, u64, bool, Vec<u8>)> = Vec::new();
    let frames = CAPTURE_MS * u64::from(FPS) / 1000;
    for index in 0..frames {
        let time_ms = index * 1000 / u64::from(FPS);
        let luma = LUMAS[video_at(time_ms)];
        let y = vec![luma; WIDTH as usize * HEIGHT as usize];
        let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let keyframe = VIDEO_STARTS.contains(&time_ms);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, time_ms * 1000, keyframe);
        events.push((time_ms, 1, sample.keyframe, sample.avcc_sample));
    }
    for (idx, pkt) in opus_audio_packets.iter().enumerate() {
        let pts_ms = (idx as u64) * 20;
        if pts_ms < CAPTURE_MS {
            events.push((pts_ms, 2, true, pkt.clone()));
        }
    }
    if let Some(num) = extra_audio_num {
        events.push((0, num, true, vec![0x7F, 0xFE, 0x80, 0x01, 0x00, 0x00]));
    }
    if let Some(num) = subtitle_num {
        if subtitle_codec == Some("S_TEXT/UTF8") {
            events.push((1_000, num, true, b"Clip one subtitle".to_vec()));
            events.push((6_500, num, true, b"Clip two subtitle".to_vec()));
            events.push((11_500, num, true, b"Clip three subtitle".to_vec()));
        } else {
            events.push((1_000, num, true, vec![0x16, 0x00, 0x01, 0x00]));
        }
    }
    events.sort_by_key(|(pts, track, _, _)| (*pts, *track));
    for (pts_ms, track_num, keyframe, data) in events {
        writer
            .write_block(track_num, pts_ms, keyframe, &data)
            .expect("MKV block written");
    }
    writer.finish(Some(CAPTURE_MS)).expect("Opus MKV finished");
}

#[test]
fn streaming_mkv_opus_audio_detection_and_budget_enforcement() {
    let _guard = BUDGET_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let saved = memory_budget::shared_config();
    struct Restore(BudgetConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            memory_budget::apply_shared_config(self.0);
        }
    }
    let _restore = Restore(saved);

    let scratch = Scratch::new("streaming_opus");
    let source = scratch.path().join("opus_channel.mkv");
    write_opus_mkv_capture(&source, &scratch, None, None);

    // 1. Streaming Opus MKV detection finds all 3 music videos using the
    // streaming Opus decoder and O(window + FFT) analyzer.
    let det = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("streaming Opus MKV detection succeeds");
    let segments = det["segments"].as_array().expect("segments list");
    assert_eq!(segments.len(), 3, "Opus MKV detects 3 videos: {det}");
    for seg in segments.iter().take(2) {
        assert_eq!(seg["audio"]["available"].as_bool(), Some(true));
        assert_eq!(seg["audio"]["silence"].as_bool(), Some(true));
        assert_eq!(seg["video"]["available"].as_bool(), Some(true));
    }

    // 2. Tight Standard ceiling refuses BEFORE allocating analyzer/stream
    // buffers on the Opus MKV path.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(4_096),
        ..saved
    });
    let refused = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("tight Standard ceiling refuses over-budget Opus stream detection");
    assert!(refused.contains("memory budget ceiling"), "{refused}");

    // 3. YOLO lifts software caps and releases all leases after completion.
    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(4_096),
        ..saved
    });
    let yolo_det = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("YOLO completes streaming Opus detection");
    assert_eq!(yolo_det["segments"].as_array().unwrap().len(), 3);
    let status = memory_budget::shared_status();
    assert!(
        !status
            .modules
            .iter()
            .any(|m| m.name.starts_with("music_video_rip.")),
        "all music_video_rip leases unload after streaming detection"
    );
}

#[test]
fn mkv_to_mp4_preserves_converted_audio_and_subtitles_and_refuses_loss() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("mkv_to_mp4_tracks");

    // 1. MKV with Opus audio + UTF-8 text subtitles ripped to MP4 preserves
    // every track by converting Opus -> AAC-LC and S_TEXT/UTF8 -> tx3g.
    let source = scratch.path().join("opus_sub.mkv");
    write_opus_mkv_capture(&source, &scratch, Some("S_TEXT/UTF8"), None);
    let out_mp4 = scratch.path().join("out_mp4");
    let report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": source.to_string_lossy(),
        "output_dir": out_mp4.to_string_lossy(),
        "container": "mp4",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("MKV with Opus + UTF-8 subtitles converts cleanly into MP4");
    let clips = report["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 3, "3 clips ripped: {report}");

    let expected_subs = [
        "Clip one subtitle",
        "Clip two subtitle",
        "Clip three subtitle",
    ];
    for (index, clip) in clips.iter().enumerate() {
        assert_eq!(
            clip["audio_tracks"].as_u64(),
            Some(1),
            "audio preserved: {clip}"
        );
        assert_eq!(
            clip["subtitle_tracks"].as_u64(),
            Some(1),
            "subtitle preserved: {clip}"
        );
        let notes: Vec<&str> = clip["notes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            notes
                .iter()
                .any(|n| n.contains("A_OPUS") && n.contains("AAC-LC")),
            "conversion note should report Opus -> AAC-LC: {notes:?}"
        );
        assert!(
            notes
                .iter()
                .any(|n| n.contains("S_TEXT/UTF8") && n.contains("tx3g")),
            "conversion note should report subtitle conversion: {notes:?}"
        );

        let path = PathBuf::from(clip["path"].as_str().unwrap());
        let tracks = mp4::read_tracks(&path).expect("output MP4 parses");
        assert!(tracks.iter().any(|t| t.is_video()));
        assert_eq!(tracks.iter().filter(|t| t.is_audio()).count(), 1);
        let sub_track = tracks
            .iter()
            .find(|t| t.is_subtitle())
            .expect("output MP4 carries converted subtitle track");
        assert_eq!(sub_track.codec, "tx3g");
        let mut f = fs::File::open(&path).unwrap();
        let mut texts = Vec::new();
        for sidx in 0..sub_track.sizes.len() {
            let raw = mp4::read_sample(&mut f, sub_track, sidx).unwrap();
            if raw.len() >= 2 {
                let len = usize::from(u16::from_be_bytes([raw[0], raw[1]]));
                if len > 0 && 2 + len <= raw.len() {
                    texts.push(String::from_utf8_lossy(&raw[2..2 + len]).into_owned());
                }
            }
        }
        assert!(
            texts.iter().any(|t| t == expected_subs[index]),
            "clip {} MP4 subtitle track should carry {:?}, got {:?}",
            index + 1,
            expected_subs[index],
            texts
        );

        // Verify decoded video luma and converted AAC audio frequency.
        let luma = mean_mp4_luma(&path);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "clip {} luma {:.1} matches {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let bytes = fs::read(&path).unwrap();
        let fmt = detect_format(&bytes).unwrap();
        let pcm = decode_input(fmt, &bytes, &path).expect("converted MP4 audio decodes");
        let freq = dominant_frequency_hz(&pcm.samples, pcm.channels, pcm.sample_rate, &FREQS);
        assert_eq!(
            freq,
            FREQS[index],
            "clip {} converted AAC audio preserves tone {} Hz",
            index + 1,
            FREQS[index]
        );
    }

    // Re-encoding must keep non-AAC tracks and subtitles too. Feed the
    // converted file back through the public CLI and both output muxers.
    for (container, input, label) in [
        ("mp4", source.as_path(), "converted"),
        ("mkv", source.as_path(), "preserved"),
        (
            "mkv",
            Path::new(clips[0]["path"].as_str().unwrap()),
            "roundtrip",
        ),
    ] {
        let request = json!({
            "action":"rip", "input":input, "output_dir":scratch.path().join(label),
            "cut_mode":"reencode", "container":container, "min_clip_ms":MIN_CLIP_MS,
            "video_bitrate_kbps": 600
        });
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .arg("--music-video-rip")
            .arg(request.to_string())
            .env("DISC_LIBRARY_DATA", scratch.path().join("cli-data"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{label}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let result: Value = serde_json::from_slice(&output.stdout).unwrap();
        let outputs = result["clips"].as_array().unwrap();
        assert_eq!(
            outputs.len(),
            if label == "roundtrip" { 1 } else { 3 },
            "{result}"
        );
        for (i, clip) in outputs.iter().enumerate() {
            assert_eq!(clip["audio_tracks"], 1, "{clip}");
            assert_eq!(clip["subtitle_tracks"], 1, "{clip}");
            let path = Path::new(clip["path"].as_str().unwrap());
            if container == "mp4" {
                let tracks = mp4::read_tracks(path).unwrap();
                let sub = tracks.iter().find(|t| t.is_subtitle()).unwrap();
                let mut file = fs::File::open(path).unwrap();
                assert!((0..sub.sizes.len()).any(|n| {
                    let bytes = mp4::read_sample(&mut file, sub, n).unwrap();
                    bytes.get(2..) == Some(expected_subs[i].as_bytes())
                }));
            } else {
                let media = mkv::read_mkv_media(path).unwrap();
                let sub = media.tracks.iter().find(|t| t.track_type == 17).unwrap();
                let cue = media
                    .blocks
                    .iter()
                    .find(|b| b.track_number == sub.track_number)
                    .unwrap();
                assert_eq!(cue.data, expected_subs[i].as_bytes());
                if label == "roundtrip" {
                    assert!(cue.duration_ms.is_some());
                }
            }
            let bytes = fs::read(path).unwrap();
            let audio = decode_input(detect_format(&bytes).unwrap(), &bytes, path).unwrap();
            assert_eq!(
                dominant_frequency_hz(&audio.samples, audio.channels, audio.sample_rate, &FREQS),
                FREQS[i]
            );
        }
    }

    // 2. MKV with unsupported audio codec (A_DTS) -> MP4 must return a truthful
    // scoped error instead of silently dropping the track, writing zero files.
    let dts_source = scratch.path().join("with_dts.mkv");
    write_opus_mkv_capture(&dts_source, &scratch, None, Some("A_DTS"));
    let dts_out = scratch.path().join("dts_mp4");
    let dts_err = music_video_rip::operation(&json!({
        "action": "rip",
        "input": dts_source.to_string_lossy(),
        "output_dir": dts_out.to_string_lossy(),
        "container": "mp4",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("MKV with A_DTS into MP4 must not silently drop the audio track");
    assert!(
        dts_err.contains("A_DTS") && dts_err.contains("mkv"),
        "error must name A_DTS and suggest container mkv: {dts_err}"
    );
    assert!(
        fs::read_dir(&dts_out).map(|d| d.count()).unwrap_or(0) == 0,
        "no partial MP4 files may be written on unsupported track refusal"
    );

    // 3. MKV with unsupported bitmap subtitle codec (S_HDMV/PGS) -> MP4 must
    // return a truthful scoped error instead of silently dropping subtitles,
    // while container="mkv" preserves every track cleanly.
    let pgs_source = scratch.path().join("with_pgs.mkv");
    write_opus_mkv_capture(&pgs_source, &scratch, Some("S_HDMV/PGS"), None);
    let pgs_mp4_out = scratch.path().join("pgs_mp4");
    let pgs_err = music_video_rip::operation(&json!({
        "action": "rip",
        "input": pgs_source.to_string_lossy(),
        "output_dir": pgs_mp4_out.to_string_lossy(),
        "container": "mp4",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect_err("MKV with S_HDMV/PGS into MP4 must not silently drop subtitles");
    assert!(
        pgs_err.contains("S_HDMV/PGS") && pgs_err.contains("mkv"),
        "error must name S_HDMV/PGS and suggest container mkv: {pgs_err}"
    );
    assert!(
        fs::read_dir(&pgs_mp4_out).map(|d| d.count()).unwrap_or(0) == 0,
        "no partial MP4 files may be written on unsupported subtitle refusal"
    );

    let pgs_mkv_out = scratch.path().join("pgs_mkv");
    let pgs_mkv_report = music_video_rip::operation(&json!({
        "action": "rip",
        "input": pgs_source.to_string_lossy(),
        "output_dir": pgs_mkv_out.to_string_lossy(),
        "container": "mkv",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("container=mkv preserves S_HDMV/PGS subtitles cleanly");
    for clip in pgs_mkv_report["clips"].as_array().unwrap() {
        assert_eq!(clip["subtitle_tracks"].as_u64(), Some(1));
    }
}

/// Real served MCP server child process backed by the shipped `disc-library`
/// binary (`--serve 0`).
struct ServedMcp {
    child: Child,
    stdout_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
    stderr_drain: Option<std::thread::JoinHandle<Vec<u8>>>,
    port: u16,
    key: String,
}

impl Drop for ServedMcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        if let Some(drain) = self.stdout_drain.take() {
            let _ = drain.join();
        }
        if let Some(drain) = self.stderr_drain.take() {
            let _ = drain.join();
        }
    }
}

impl ServedMcp {
    fn drain_pipe<R: Read + Send + 'static>(mut reader: R) -> std::thread::JoinHandle<Vec<u8>> {
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = reader.read_to_end(&mut buf);
            buf
        })
    }

    fn start(data: &Path) -> Self {
        fs::create_dir_all(data).expect("MCP data dir created");
        if !data.join("settings").exists() {
            fs::write(
                data.join("settings"),
                "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
            )
            .expect("default settings written");
        }
        let mut child = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(["--serve", "0"])
            .env("DISC_LIBRARY_DATA", data)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("disc-library --serve 0 launches");
        let stderr_drain = child.stderr.take().map(Self::drain_pipe);
        let mut stdout_reader = BufReader::new(child.stdout.take().expect("stdout piped"));
        let mut line = String::new();
        stdout_reader
            .read_line(&mut line)
            .expect("server prints loopback MCP URL");
        let port = line
            .trim()
            .strip_prefix("http://127.0.0.1:")
            .and_then(|rest| rest.strip_suffix("/mcp"))
            .and_then(|raw| raw.parse::<u16>().ok())
            .filter(|&p| p != 0);
        let Some(port) = port else {
            let _ = child.kill();
            let _ = child.wait();
            let err = stderr_drain
                .and_then(|h| h.join().ok())
                .map(|b| String::from_utf8_lossy(&b).into_owned())
                .unwrap_or_default();
            panic!("--serve 0 failed to advertise loopback URL: line={line:?} stderr={err:?}");
        };
        let stdout_drain = Some(Self::drain_pipe(stdout_reader));
        let key = fs::read_to_string(data.join("server.key"))
            .expect("server.key written")
            .trim()
            .to_owned();
        Self {
            child,
            stdout_drain,
            stderr_drain,
            port,
            key,
        }
    }

    fn request(&self, message: Value) -> Value {
        let body = message.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).expect("connect to MCP");
        stream
            .set_read_timeout(Some(Duration::from_secs(300)))
            .expect("set read timeout");
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key,
            body.len(),
            body
        )
        .expect("write HTTP MCP request");
        let mut raw = Vec::new();
        stream
            .read_to_end(&mut raw)
            .expect("read HTTP MCP response");
        assert!(
            raw.starts_with(b"HTTP/1.1 200"),
            "expected HTTP 200 from served MCP: {}",
            String::from_utf8_lossy(&raw)
        );
        let at = raw
            .windows(4)
            .position(|s| s == b"\r\n\r\n")
            .expect("HTTP header delimiter")
            + 4;
        serde_json::from_slice(&raw[at..]).expect("valid JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        self.request(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": { "name": name, "arguments": arguments }
        }))["result"]
            .clone()
    }
}

#[test]
fn music_video_rip_executes_end_to_end_through_served_mcp_server() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("mcp_e2e");
    let data = scratch.path().join("data");
    let capture = capture_for(&scratch);
    company_for(&capture);
    name_capture(
        &capture,
        &TrackTags {
            title: Some("Served Song".to_owned()),
            artist: Some("Served Artist".to_owned()),
            album: Some("Served Album".to_owned()),
            ..TrackTags::default()
        },
    );
    let output = scratch.path().join("mcp_clips");

    let server = ServedMcp::start(&data);

    // 1. Verify the real served MCP tool catalog advertises `music_video_rip`
    // with the string-or-object `input` schema.
    let list = server.request(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
    let tools = list["result"]["tools"]
        .as_array()
        .expect("tools/list returns tools array");
    let rip_tool = tools
        .iter()
        .find(|t| t["name"] == "music_video_rip")
        .expect("music_video_rip is advertised by the real MCP server");
    assert_eq!(
        rip_tool["inputSchema"]["properties"]["input"]["type"],
        json!(["string", "object"])
    );

    // 2. Execute a real flat direct rip request through HTTP -> MCP ->
    // Desktop::dispatch -> engine_cli::operation -> music_video_rip::operation.
    let rip_call = server.call_tool(
        "music_video_rip",
        json!({
            "action": "rip",
            "input": capture.to_string_lossy(),
            "output_dir": output.to_string_lossy(),
            "cover_path": capture.with_file_name("cover.png").to_string_lossy(),
            "min_clip_ms": MIN_CLIP_MS,
        }),
    );
    assert_eq!(
        rip_call["isError"],
        json!(false),
        "flat MCP rip must succeed: {rip_call}"
    );
    let report = &rip_call["structuredContent"];
    assert_eq!(report["action"].as_str(), Some("rip"));
    let clips = report["clips"]
        .as_array()
        .expect("MCP rip returns clips array");
    assert_eq!(clips.len(), 3, "MCP rip produces 3 real clips: {report}");

    for (index, clip) in clips.iter().enumerate() {
        let path = PathBuf::from(clip["path"].as_str().expect("clip path"));
        assert!(
            path.is_file(),
            "ripped clip exists on disk: {}",
            path.display()
        );
        let luma = mean_mp4_luma(&path);
        assert!(
            (luma - f64::from(LUMAS[index])).abs() < 12.0,
            "MCP-ripped clip {} luma {:.1} matches {}",
            index + 1,
            luma,
            LUMAS[index]
        );
        let raw = fs::read(&path).unwrap();
        let tags = read_mp4_tags(&raw).expect("MCP-ripped clip carries tags");
        assert_eq!(tags.title.as_deref(), Some("Served Song"));
        assert_eq!(tags.artist.as_deref(), Some("Served Artist"));
        assert_eq!(tags.cover.expect("cover written").data, picture(16, 16));
        assert!(
            path.with_extension("lrc").is_file(),
            "MCP-ripped clip carries timed .lrc sidecar"
        );
    }

    // 3. Wrapped JSON object and JSON string envelopes also execute the real
    // engine through the served MCP endpoint.
    let wrapped_status =
        server.call_tool("music_video_rip", json!({"input": {"action": "status"}}));
    assert_eq!(wrapped_status["isError"], json!(false), "{wrapped_status}");
    assert_eq!(
        wrapped_status["structuredContent"]["action"].as_str(),
        Some("status")
    );

    let wrapped_detect_payload = json!({
        "action": "detect",
        "input": capture.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    })
    .to_string();
    let wrapped_detect =
        server.call_tool("music_video_rip", json!({"input": wrapped_detect_payload}));
    assert_eq!(wrapped_detect["isError"], json!(false), "{wrapped_detect}");
    assert_eq!(
        wrapped_detect["structuredContent"]["segments"]
            .as_array()
            .map(Vec::len),
        Some(3)
    );

    // 4. Scoped-failure isolation: repeating the rip into the populated output
    // dir without overwrite=true returns a truthful scoped error without
    // modifying existing files or degrading subsequent MCP calls.
    let first_clip_path = PathBuf::from(clips[0]["path"].as_str().unwrap());
    let before = fs::read(&first_clip_path).unwrap();
    let refused = server.call_tool(
        "music_video_rip",
        json!({
            "action": "rip",
            "input": capture.to_string_lossy(),
            "output_dir": output.to_string_lossy(),
            "min_clip_ms": MIN_CLIP_MS,
        }),
    );
    assert_eq!(
        refused["isError"],
        json!(true),
        "duplicate rip without overwrite must return scoped MCP error: {refused}"
    );
    let err_text = refused["content"][0]["text"].as_str().unwrap_or_default();
    assert!(
        err_text.contains("already there"),
        "scoped MCP error must explain existing target: {err_text}"
    );
    assert_eq!(
        fs::read(&first_clip_path).unwrap(),
        before,
        "existing clip must be untouched after scoped refusal"
    );

    let healthy_after = server.call_tool("music_video_rip", json!({"action": "status"}));
    assert_eq!(
        healthy_after["isError"],
        json!(false),
        "served MCP server must remain healthy after scoped failure: {healthy_after}"
    );
    assert_eq!(
        healthy_after["structuredContent"]["action"].as_str(),
        Some("status")
    );
    let other = server.call_tool("audio_track_splitter", json!({"action":"status"}));
    assert_eq!(other["isError"], false, "{other}");
    assert_eq!(other["structuredContent"]["action"], "status");
}

fn write_mono_wav_16(path: &Path, sample_rate: u32, samples: &[f32]) {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32 + data_bytes;
    let mut out = Vec::with_capacity((44 + data_bytes) as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &sample in samples {
        let clamped = (sample.clamp(-1.0, 1.0) * 32_767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    fs::write(path, out).expect("write real PCM WAV");
}

#[test]
fn detect_measures_accurate_tempo_and_honors_uncapped_caller_range_on_real_wav() {
    let _guard = BUDGET_LOCK.read().unwrap();
    let scratch = Scratch::new("tempo-real-wav");

    // 1. Real 120 BPM WAV (500 ms spectral alternation between 440 Hz and 1760 Hz).
    let wav_120 = scratch.path().join("pulse_120bpm.wav");
    let rate_120 = 8_000u32;
    let beat_samples = (rate_120 as usize) / 2; // 500 ms
    let samples_120: Vec<f32> = (0..(rate_120 as usize) * 8)
        .map(|i| {
            let freq = if (i / beat_samples) % 2 == 0 {
                440.0f32
            } else {
                1_760.0f32
            };
            (2.0 * std::f32::consts::PI * freq * i as f32 / rate_120 as f32).sin() * 0.6
        })
        .collect();
    write_mono_wav_16(&wav_120, rate_120, &samples_120);

    let report_120 = music_video_rip::operation(&json!({
        "action": "detect",
        "input": wav_120.to_string_lossy(),
        "min_clip_ms": 1_000,
        "fft_size": 256,
        "frame_hop_ms": 25,
        "tempo_min_bpm": 60.0,
        "tempo_max_bpm": 180.0,
    }))
    .expect("detect succeeds on real 120 BPM WAV");
    let measured_120 = report_120["segments"][0]["audio"]["tempo_bpm"]
        .as_f64()
        .expect("120 BPM WAV reports tempo_bpm");
    assert!(
        (measured_120 - 120.0).abs() < 3.0,
        "expected ~120 BPM on real WAV (not 109 BPM lower-bin bias), got {measured_120}"
    );

    // 2. Real 5000 BPM pulse WAV (12 ms alternation at 48 kHz) with caller-configured
    // range [1.0, 6000.0] spanning > 4096 integer BPMs (must NOT truncate at 4096).
    let wav_5000 = scratch.path().join("pulse_5000bpm.wav");
    let rate_fast = 48_000u32;
    let period_samples = (rate_fast as usize * 12) / 1_000; // 576 samples = 12 ms
    let samples_fast: Vec<f32> = (0..(rate_fast as usize) * 2)
        .map(|i| {
            let freq = if (i / period_samples) % 2 == 0 {
                1_500.0f32
            } else {
                9_000.0f32
            };
            (2.0 * std::f32::consts::PI * freq * i as f32 / rate_fast as f32).sin() * 0.6
        })
        .collect();
    write_mono_wav_16(&wav_5000, rate_fast, &samples_fast);

    let report_fast = music_video_rip::operation(&json!({
        "action": "detect",
        "input": wav_5000.to_string_lossy(),
        "min_clip_ms": 500,
        "fft_size": 256,
        "frame_hop_ms": 2,
        "tempo_min_bpm": 1.0,
        "tempo_max_bpm": 6_000.0,
    }))
    .expect("detect succeeds on real 5000 BPM WAV with wide range");
    let measured_fast = report_fast["segments"][0]["audio"]["tempo_bpm"]
        .as_f64()
        .expect("5000 BPM WAV reports tempo_bpm without 4096 truncation");
    assert!(
        (measured_fast - 5_000.0).abs() < 150.0,
        "expected ~5000 BPM across uncapped [1, 6000] range, got {measured_fast}"
    );
}

fn write_continuous_audio_two_video_capture(path: &Path) {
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
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        RATE,
        CHANNELS,
        aac_config(),
    ));
    let frames = total_ms * u64::from(FPS) / 1000;
    for index in 0..frames {
        let t = index * 1000 / u64::from(FPS);
        let luma = if t < cut_ms { 60u8 } else { 200u8 };
        let y = vec![luma; WIDTH as usize * HEIGHT as usize];
        let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let keyframe = t == 0 || t == cut_ms;
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, keyframe);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let total_samples = (total_ms * u64::from(RATE) / 1000) as usize;
    let mut pcm = Vec::with_capacity(total_samples + 1024);
    for i in 0..total_samples {
        let t = i as u64 * 1000 / u64::from(RATE);
        let p1 = 2.0 * std::f64::consts::PI * 330.0 * i as f64 / f64::from(RATE);
        let p2 = 2.0 * std::f64::consts::PI * 1320.0 * i as f64 / f64::from(RATE);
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
    for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(track, frame.samples_per_channel);
        writer.write_audio_sample(track, &frame.data).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn music_video_rip_lyrics_boundary_clear_overflow_and_sidecar_budget_on_real_media() {
    let _guard = BUDGET_LOCK.write().unwrap_or_else(|e| e.into_inner());
    let saved = memory_budget::shared_config();
    struct Restore(BudgetConfig);
    impl Drop for Restore {
        fn drop(&mut self) {
            memory_budget::apply_shared_config(self.0);
        }
    }
    let _restore = Restore(saved);

    let scratch = Scratch::new("lyrics_audit_regressions");

    // 1. Real 2-video continuous-audio MP4 capture (no silence gap at the cut):
    // an empty clear marker at clip 2's exact boundary must prevent carry-in of
    // clip 1's ended lyric into clip 2's sidecar and embedded tag.
    let clear_mp4 = scratch.path().join("boundary_clear.mp4");
    write_continuous_audio_two_video_capture(&clear_mp4);
    let det = music_video_rip::operation(&json!({
        "action": "detect",
        "input": clear_mp4.to_string_lossy(),
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("detect succeeds on real continuous-audio 2-video MP4");
    let segments = det["segments"].as_array().unwrap();
    assert_eq!(segments.len(), 2, "expected 2 clips: {det}");
    let clip2_start_ms = segments[1]["start_ms"].as_u64().unwrap() as i64;
    let clear_ts = mvr_lyrics::format_timestamp(clip2_start_ms);
    let clip2_line_ts = mvr_lyrics::format_timestamp(clip2_start_ms + 1_500);
    // Include an overflowing timestamp in the same real sidecar to prove
    // parse + rip reject unrepresentable timestamps without panicking.
    let lrc_text = format!(
        "[00:01.00]Ended clip one lyric\n\
         [{clear_ts}]\n\
         [153722867280912931:00]Unrepresentable overflow lyric\n\
         [{clip2_line_ts}]Clip two opening lyric\n"
    );
    fs::write(clear_mp4.with_extension("lrc"), &lrc_text).unwrap();

    // Verify `lyrics` action rejects the overflowing timestamp cleanly.
    let lyrics_rep = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": clear_mp4.to_string_lossy(),
        "lyrics_source": "sidecar",
    }))
    .expect("lyrics action handles overflowing timestamp cleanly");
    let parsed_lines = lyrics_rep["lines"].as_array().unwrap();
    assert!(
        parsed_lines
            .iter()
            .all(|l| l["text"].as_str() != Some("Unrepresentable overflow lyric")),
        "overflowing timestamp must not produce a timed line: {lyrics_rep}"
    );
    assert!(
        lyrics_rep["metadata"].get("153722867280912931").is_none(),
        "overflowing numeric timestamp must not pollute metadata: {lyrics_rep}"
    );

    // Rip the real MP4 and confirm clip 2 has NO carry-in of "Ended clip one lyric".
    let clear_out = scratch.path().join("clear_clips");
    let rip_rep = music_video_rip::operation(&json!({
        "action": "rip",
        "input": clear_mp4.to_string_lossy(),
        "output_dir": clear_out.to_string_lossy(),
        "cut_mode": "reencode",
        "min_clip_ms": MIN_CLIP_MS,
    }))
    .expect("reencode rip succeeds on real MP4 with boundary clear marker");
    let clips = rip_rep["clips"].as_array().unwrap();
    assert_eq!(clips.len(), 2);
    let clip2_path = PathBuf::from(clips[1]["path"].as_str().unwrap());
    let clip2_lrc = fs::read_to_string(clip2_path.with_extension("lrc")).unwrap();
    let clip2_parsed = mvr_lyrics::parse(&clip2_lrc);
    assert!(
        !clip2_parsed
            .lines
            .iter()
            .any(|l| l.text == "Ended clip one lyric"),
        "clear marker at clip 2 start must prevent carry-in into sidecar: {:?}",
        clip2_parsed.lines
    );
    assert_eq!(
        clip2_parsed.lines.len(),
        1,
        "clip 2 must contain only its own lyric line: {:?}",
        clip2_parsed.lines
    );
    assert_eq!(clip2_parsed.lines[0].text, "Clip two opening lyric");
    let clip2_tags = read_mp4_tags(&fs::read(&clip2_path).unwrap()).expect("clip 2 tags");
    let clip2_tag_lyrics = clip2_tags.lyrics.expect("clip 2 embedded lyrics");
    assert!(
        !clip2_tag_lyrics.contains("Ended clip one lyric"),
        "clear marker at clip 2 start must prevent carry-in into embedded tag: {clip2_tag_lyrics}"
    );

    // 2. Real sidecar memory-budget enforcement: a large `.lrc` sidecar beside
    // the real MP4 is refused under a tight Standard ceiling and succeeds
    // uncapped in YOLO mode, releasing all leases in both cases.
    let big_media = scratch.path().join("big_sidecar.mp4");
    fs::copy(&clear_mp4, &big_media).unwrap();
    let mut big_lrc = String::new();
    for i in 0..2_000usize {
        let secs = i as u64;
        big_lrc.push_str(&format!(
            "[{:02}:{:02}.00]Real streamed sidecar lyric line {:04}\n",
            secs / 60,
            secs % 60,
            i
        ));
    }
    fs::write(big_media.with_extension("lrc"), &big_lrc).unwrap();

    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Standard,
        ceiling: Ceiling::Bytes(16_384),
        ..saved
    });
    let refused = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": big_media.to_string_lossy(),
        "lyrics_source": "sidecar",
    }))
    .expect_err("tight Standard ceiling must refuse large sidecar before growing buffer");
    assert!(refused.contains("memory budget ceiling"), "{refused}");
    assert!(
        !memory_budget::shared_status()
            .modules
            .iter()
            .any(|m| m.name.starts_with("music_video_rip.")),
        "refused sidecar operation must release all leases"
    );

    memory_budget::apply_shared_config(BudgetConfig {
        mode: ResourceMode::Yolo,
        ceiling: Ceiling::Bytes(16_384),
        ..saved
    });
    let yolo_lyrics = music_video_rip::operation(&json!({
        "action": "lyrics",
        "input": big_media.to_string_lossy(),
        "lyrics_source": "sidecar",
    }))
    .expect("YOLO mode streams large sidecar uncapped");
    assert_eq!(yolo_lyrics["line_count"].as_u64(), Some(2_000));
    assert!(
        !memory_budget::shared_status()
            .modules
            .iter()
            .any(|m| m.name.starts_with("music_video_rip.")),
        "completed YOLO sidecar operation must release all leases"
    );
}

fn write_six_video_capture(path: &Path) {
    let starts: [u64; 6] = [0, 4_200, 8_400, 12_600, 16_800, 21_000];
    let song_ends: [u64; 6] = [3_200, 7_400, 11_600, 15_800, 20_000, 25_200];
    let lumas: [u8; 6] = [40, 200, 70, 220, 90, 180];
    let freqs: [f64; 6] = [300.0, 620.0, 940.0, 420.0, 780.0, 1_120.0];
    let total_ms = 25_200u64;

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));
    let mut writer =
        Mp4Writer::create(path, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        RATE,
        CHANNELS,
        aac_config(),
    ));
    let frames = total_ms * u64::from(FPS) / 1000;
    for index in 0..frames {
        let t = index * 1000 / u64::from(FPS);
        let clip_idx = starts.iter().rposition(|&s| t >= s).unwrap_or(0);
        let luma = if t >= song_ends[clip_idx] {
            12u8
        } else {
            lumas[clip_idx]
        };
        let y = vec![luma; WIDTH as usize * HEIGHT as usize];
        let u = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let v = vec![128u8; (WIDTH as usize / 2) * (HEIGHT as usize / 2)];
        let keyframe = starts.contains(&t);
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, keyframe);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let total_samples = (total_ms * u64::from(RATE) / 1000) as usize;
    let mut pcm = Vec::with_capacity(total_samples + 1024);
    for i in 0..total_samples {
        let t = i as u64 * 1000 / u64::from(RATE);
        let clip_idx = starts.iter().rposition(|&s| t >= s).unwrap_or(0);
        let sample = if t < song_ends[clip_idx] {
            let phase = 2.0 * std::f64::consts::PI * freqs[clip_idx] * i as f64 / f64::from(RATE);
            (18_000.0 * phase.sin()) as i16
        } else {
            0i16
        };
        pcm.push(sample);
    }
    while pcm.len() % 1024 != 0 {
        pcm.push(0);
    }
    for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(track, frame.samples_per_channel);
        writer.write_audio_sample(track, &frame.data).unwrap();
    }
    writer.finish().unwrap();
}

fn write_real_320x240_capture(path: &Path) {
    let w = 320u32;
    let h = 240u32;
    let fps = 10u32;
    let total_ms = 2_000u64;
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder =
        RealH264Encoder::with_config(H264EncoderConfig::new(w as usize, h as usize, fps, 800));
    let mut writer = Mp4Writer::create(path, w, h, fps, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        RATE,
        CHANNELS,
        aac_config(),
    ));
    let frames = total_ms * u64::from(fps) / 1000;
    for index in 0..frames {
        let t = index * 1000 / u64::from(fps);
        let mut y = vec![0u8; (w * h) as usize];
        for py in 0..h {
            for px in 0..w {
                let val = ((px / 8 + py / 8 + index as u32 * 5) % 160 + 40) as u8;
                y[(py * w + px) as usize] = val;
            }
        }
        let u = vec![120u8; ((w / 2) * (h / 2)) as usize];
        let v = vec![136u8; ((w / 2) * (h / 2)) as usize];
        let (sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, t * 1000, index == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let total_samples = (total_ms * u64::from(RATE) / 1000) as usize;
    let mut pcm = Vec::with_capacity(total_samples + 1024);
    for i in 0..total_samples {
        let phase = 2.0 * std::f64::consts::PI * 440.0 * i as f64 / f64::from(RATE);
        pcm.push((16_000.0 * phase.sin()) as i16);
    }
    while pcm.len() % 1024 != 0 {
        pcm.push(0);
    }
    for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(track, frame.samples_per_channel);
        writer.write_audio_sample(track, &frame.data).unwrap();
    }
    writer.finish().unwrap();
}

#[test]
fn runtime_worker_controls_and_yolo_honored_on_real_media() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("runtime_worker_controls");
    let data_dir = scratch.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let source = scratch.path().join("six_clips.mp4");
    write_six_video_capture(&source);

    let run_cli = |args: &[&str], envs: &[(&str, &str)]| -> Value {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.args(args)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .env_remove("DISC_PARALLEL_ENCODES")
            .env_remove("DISC_SEQUENTIAL");
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        let output = cmd.output().expect("disc-library CLI runs");
        assert!(
            output.status.success(),
            "CLI {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid JSON from {args:?}: {e}\nstdout: {}",
                String::from_utf8_lossy(&output.stdout)
            )
        })
    };

    let host_cores = memory_budget::host_cpu_cores();
    let expected_std = memory_budget::auto_parallel_encodes(ResourceMode::Standard, host_cores);

    // 1. Standard mode with compute.parallel_encodes=0 scales proportionally
    // with usable host CPU cores (no hardcoded cap of 2).
    run_cli(&["--settings-set", "memory_budget.mode=standard"], &[]);
    run_cli(&["--settings-set", "compute.parallel_encodes=0"], &[]);
    let status_std = run_cli(&["--memory-budget-status"], &[]);
    assert_eq!(
        status_std["runtime"]["parallel_encodes"],
        json!(expected_std),
        "{status_std}"
    );

    let req_std = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_std"),
        "min_clip_ms": 2_500,
    })
    .to_string();
    let rip_std = run_cli(&["--music-video-rip", &req_std], &[]);
    let clip_count = rip_std["clips"].as_array().unwrap().len();
    assert_eq!(clip_count, 6, "expected 6 detected clips: {rip_std}");
    assert_eq!(rip_std["resource_budget"]["mode"], "standard");
    assert_eq!(rip_std["resource_budget"]["worker_source"], "resource_mode");
    assert_eq!(
        rip_std["resource_budget"]["configured_workers"],
        json!(expected_std)
    );
    assert_eq!(
        rip_std["resource_budget"]["workers"],
        json!(expected_std.min(clip_count))
    );

    // 2. Registered compute.parallel_encodes=4 applies directly to memory_budget
    // and music_video_rip without being clamped to 2.
    run_cli(&["--settings-set", "compute.parallel_encodes=4"], &[]);
    let status_4 = run_cli(&["--memory-budget-status"], &[]);
    assert_eq!(
        status_4["runtime"]["parallel_encodes"],
        json!(4),
        "{status_4}"
    );
    let req_4 = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_setting_4"),
        "min_clip_ms": 2_500,
    })
    .to_string();
    let rip_4 = run_cli(&["--music-video-rip", &req_4], &[]);
    assert_eq!(
        rip_4["resource_budget"]["parallel_encodes"],
        json!(4),
        "{rip_4}"
    );
    assert_eq!(
        rip_4["resource_budget"]["configured_workers"],
        json!(4),
        "{rip_4}"
    );
    assert_eq!(
        rip_4["resource_budget"]["worker_source"], "setting",
        "{rip_4}"
    );
    assert_eq!(rip_4["resource_budget"]["workers"], json!(4), "{rip_4}");
    for clip in rip_4["clips"].as_array().unwrap() {
        let p = Path::new(clip["path"].as_str().unwrap());
        let tracks = mp4::read_tracks(p).expect("ripped clip is valid MP4");
        assert!(tracks.iter().any(|t| t.is_video()));
        assert!(tracks.iter().any(|t| t.is_audio()));
    }

    // 3. compute.parallel_encodes=1 applies to detect too (1 worker).
    run_cli(&["--settings-set", "compute.parallel_encodes=1"], &[]);
    let req_det1 = json!({
        "action": "detect",
        "input": source,
        "min_clip_ms": 2_500,
    })
    .to_string();
    let det_1 = run_cli(&["--music-video-rip", &req_det1], &[]);
    assert_eq!(
        det_1["resource_budget"]["configured_workers"],
        json!(1),
        "{det_1}"
    );
    assert_eq!(
        det_1["resource_budget"]["worker_source"], "setting",
        "{det_1}"
    );
    assert_eq!(det_1["resource_budget"]["workers"], json!(1), "{det_1}");

    // 4. CLI --parallel-encodes overrides saved compute.parallel_encodes=1.
    let req_cli5 = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_cli_5"),
        "min_clip_ms": 2_500,
    })
    .to_string();
    let rip_cli5 = run_cli(
        &["--parallel-encodes", "5", "--music-video-rip", &req_cli5],
        &[],
    );
    assert_eq!(
        rip_cli5["resource_budget"]["parallel_encodes"],
        json!(5),
        "{rip_cli5}"
    );
    assert_eq!(
        rip_cli5["resource_budget"]["configured_workers"],
        json!(5),
        "{rip_cli5}"
    );
    assert_eq!(
        rip_cli5["resource_budget"]["worker_source"], "cli",
        "{rip_cli5}"
    );
    assert_eq!(
        rip_cli5["resource_budget"]["workers"],
        json!(5),
        "{rip_cli5}"
    );

    // 5. Explicit per-request `workers` is honored directly without any fixed cap
    // (including counts larger than host CPU cores).
    let uncapped_req = host_cores.saturating_add(7) as u32;
    let req_explicit = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_explicit_uncapped"),
        "min_clip_ms": 2_500,
        "workers": uncapped_req,
    })
    .to_string();
    let rip_explicit = run_cli(&["--music-video-rip", &req_explicit], &[]);
    assert_eq!(
        rip_explicit["resource_budget"]["worker_source"], "request",
        "{rip_explicit}"
    );
    assert_eq!(
        rip_explicit["resource_budget"]["configured_workers"],
        json!(uncapped_req),
        "{rip_explicit}"
    );
    assert_eq!(
        rip_explicit["resource_budget"]["workers"],
        json!(clip_count),
        "{rip_explicit}"
    );

    // 6. Performance and YOLO modes with compute.parallel_encodes=0 scale to all
    // usable CPU cores, and YOLO lifts software caps.
    run_cli(&["--settings-set", "compute.parallel_encodes=0"], &[]);
    let req_perf = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_perf"),
        "min_clip_ms": 2_500,
    })
    .to_string();
    let rip_perf = run_cli(
        &[
            "--memory-budget-mode",
            "performance",
            "--music-video-rip",
            &req_perf,
        ],
        &[],
    );
    assert_eq!(
        rip_perf["resource_budget"]["mode"], "performance",
        "{rip_perf}"
    );
    assert_eq!(
        rip_perf["resource_budget"]["configured_workers"],
        json!(host_cores),
        "{rip_perf}"
    );
    assert_eq!(
        rip_perf["resource_budget"]["workers"],
        json!(host_cores.min(clip_count)),
        "{rip_perf}"
    );

    let req_yolo = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("out_yolo"),
        "min_clip_ms": 2_500,
    })
    .to_string();
    let rip_yolo = run_cli(&["--yolo", "--music-video-rip", &req_yolo], &[]);
    assert_eq!(rip_yolo["resource_budget"]["mode"], "yolo", "{rip_yolo}");
    assert_eq!(
        rip_yolo["resource_budget"]["software_caps_lifted"],
        json!(true)
    );
    assert!(rip_yolo["resource_budget"]["ceiling_bytes"].is_null());
    assert_eq!(
        rip_yolo["resource_budget"]["configured_workers"],
        json!(host_cores),
        "{rip_yolo}"
    );
    assert_eq!(
        rip_yolo["resource_budget"]["workers"],
        json!(host_cores.min(clip_count)),
        "{rip_yolo}"
    );
}

#[test]
fn reencode_uses_accelerator_scheduling_and_truthful_cpu_fallback_on_real_media() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("reencode_accelerator_scheduling");
    let data_dir = scratch.path().join("data");
    fs::create_dir_all(&data_dir).unwrap();
    let source = scratch.path().join("real_320x240.mp4");
    write_real_320x240_capture(&source);

    let run_cli = |args: &[&str], envs: &[(&str, &str)]| -> Value {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.args(args)
            .env("DISC_LIBRARY_DATA", &data_dir)
            .env_remove("DISC_LIBRARY_DISABLE_ACCELERATORS")
            .env_remove("DISC_SOFTWARE");
        for &(k, v) in envs {
            cmd.env(k, v);
        }
        let output = cmd.output().expect("disc-library CLI runs");
        assert!(
            output.status.success(),
            "CLI {args:?} failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid JSON from {args:?}: {e}\nstdout: {}",
                String::from_utf8_lossy(&output.stdout)
            )
        })
    };

    // 1. Default R20 policy: accelerators_policy_enabled MUST be true (not
    // hardcoded false), and execution_receipt must truthfully report either
    // real hardware GPU execution or deterministic CPU fallback.
    let req_default = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("reencode_default_mp4"),
        "cut_mode": "reencode",
        "container": "mp4",
        "min_clip_ms": 500,
        "video_bitrate_kbps": 800,
    })
    .to_string();
    let res_default = run_cli(&["--music-video-rip", &req_default], &[]);
    let receipt = &res_default["execution_receipt"];
    assert_eq!(
        receipt["operation"], "music_video_rip_reencode",
        "{res_default}"
    );
    assert_eq!(
        receipt["accelerators_policy_enabled"],
        json!(true),
        "{res_default}"
    );
    assert!(
        receipt["frames_encoded"].as_u64().unwrap_or(0) >= 15,
        "{receipt}"
    );
    assert!(
        receipt["bytes_processed"].as_u64().unwrap_or(0) > 0,
        "{receipt}"
    );
    let clip0_receipt = &res_default["clips"][0]["execution_receipt"];
    assert_eq!(
        clip0_receipt["accelerators_policy_enabled"],
        json!(true),
        "{clip0_receipt}"
    );

    if receipt["hardware_accelerated"].as_bool() == Some(true) {
        assert!(
            receipt["device_id"]
                .as_str()
                .unwrap_or("")
                .starts_with("gpu:"),
            "{receipt}"
        );
        assert!(
            receipt["engine"]
                .as_str()
                .unwrap_or("")
                .starts_with("hw-h264-"),
            "{receipt}"
        );
        assert_eq!(receipt["fallback_used"], json!(false), "{receipt}");
        assert_eq!(receipt["precision"], "8-bit NV12", "{receipt}");
    } else {
        assert_eq!(receipt["device_id"], "cpu:0", "{receipt}");
        assert_eq!(receipt["fallback_used"], json!(true), "{receipt}");
        assert!(
            receipt["fallback_reason"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "CPU fallback must report a truthful reason: {receipt}"
        );
        assert!(receipt["threads"].as_u64().unwrap_or(0) >= 1, "{receipt}");
        assert_eq!(receipt["precision"], "8-bit YUV420p", "{receipt}");
    }

    // Confirm the produced MP4 clip is structurally valid and has video + audio.
    let out_mp4 = Path::new(res_default["clips"][0]["path"].as_str().unwrap());
    let out_tracks = mp4::read_tracks(out_mp4).expect("re-encoded MP4 parses cleanly");
    let out_video = out_tracks
        .iter()
        .find(|t| t.is_video())
        .expect("video track");
    assert!(
        !out_video.avcc_record.is_empty(),
        "avcC record must be populated"
    );
    assert!(out_video.sizes.len() >= 15);
    assert!(out_tracks.iter().any(|t| t.is_audio()));

    // 2. Hardware unavailable under enabled R20 policy triggers deterministic
    // CPU fallback and produces a fully decodable clip with truthful receipt.
    let missing_dir = scratch.path().join("no_drivers_here");
    let req_fb = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("reencode_hw_unavailable"),
        "cut_mode": "reencode",
        "container": "mp4",
        "min_clip_ms": 500,
        "video_bitrate_kbps": 800,
    })
    .to_string();
    let res_fb = run_cli(
        &["--music-video-rip", &req_fb],
        &[
            ("LIBVA_DRIVERS_PATH", missing_dir.to_str().unwrap()),
            ("CUDA_VISIBLE_DEVICES", ""),
            ("VK_ICD_FILENAMES", missing_dir.to_str().unwrap()),
        ],
    );
    let fb_receipt = &res_fb["execution_receipt"];
    assert_eq!(
        fb_receipt["accelerators_policy_enabled"],
        json!(true),
        "{fb_receipt}"
    );
    #[cfg(target_os = "linux")]
    {
        assert_eq!(
            fb_receipt["hardware_accelerated"],
            json!(false),
            "{fb_receipt}"
        );
        assert_eq!(fb_receipt["device_id"], "cpu:0", "{fb_receipt}");
        assert_eq!(fb_receipt["fallback_used"], json!(true), "{fb_receipt}");
        assert!(
            fb_receipt["fallback_reason"]
                .as_str()
                .is_some_and(|s| !s.is_empty()),
            "{fb_receipt}"
        );
    }
    let fb_mp4 = Path::new(res_fb["clips"][0]["path"].as_str().unwrap());
    let fb_tracks = mp4::read_tracks(fb_mp4).expect("CPU fallback MP4 parses cleanly");
    let fb_video = fb_tracks.iter().find(|t| t.is_video()).unwrap();
    let mut fb_dec = BaselineH264Decoder::from_avcc(&fb_video.avcc_record).unwrap();
    let mut fb_file = fs::File::open(fb_mp4).unwrap();
    let mut fb_buf = Vec::new();
    for idx in 0..fb_video.sizes.len().min(5) {
        mp4::read_sample_into(&mut fb_file, fb_video, idx, &mut fb_buf).unwrap();
        let pic = fb_dec.decode_avcc_sample(&fb_buf).unwrap();
        assert_eq!(pic.width, 320);
        assert_eq!(pic.height, 240);
    }

    // 3. Explicit CLI --accelerator cpu disables accelerators cleanly and
    // reports accelerators_policy_enabled=false across MP4 and MKV re-encodes.
    let req_cpu_mkv = json!({
        "action": "rip",
        "input": source,
        "output_dir": scratch.path().join("reencode_cpu_mkv"),
        "cut_mode": "reencode",
        "container": "mkv",
        "min_clip_ms": 500,
        "video_bitrate_kbps": 800,
    })
    .to_string();
    let res_cpu_mkv = run_cli(
        &["--accelerator", "cpu", "--music-video-rip", &req_cpu_mkv],
        &[],
    );
    let cpu_receipt = &res_cpu_mkv["execution_receipt"];
    assert_eq!(
        cpu_receipt["accelerators_policy_enabled"],
        json!(false),
        "{cpu_receipt}"
    );
    assert_eq!(
        cpu_receipt["hardware_accelerated"],
        json!(false),
        "{cpu_receipt}"
    );
    assert_eq!(cpu_receipt["device_id"], "cpu:0", "{cpu_receipt}");
    assert_eq!(
        cpu_receipt["host_device_transfers"],
        json!(0),
        "{cpu_receipt}"
    );
    assert_eq!(cpu_receipt["fallback_used"], json!(false), "{cpu_receipt}");
    assert!(
        cpu_receipt["fallback_reason"]
            .as_str()
            .is_some_and(|s| s.contains("disabled")),
        "{cpu_receipt}"
    );
    let out_mkv = Path::new(res_cpu_mkv["clips"][0]["path"].as_str().unwrap());
    let mkv_meta = mkv::read_mkv_metadata(out_mkv).expect("re-encoded MKV parses cleanly");
    assert!(mkv_meta
        .tracks
        .iter()
        .any(|t| t.track_type == 1 && !t.codec_private.is_empty()));

    // 4. Re-encode MKV -> MP4 via default R20 accelerator scheduling path and
    // verify truthful execution receipt is propagated through PictureEncoder.
    let req_mkv_to_mp4 = json!({
        "action": "rip",
        "input": out_mkv,
        "output_dir": scratch.path().join("reencode_mkv_to_mp4"),
        "cut_mode": "reencode",
        "container": "mp4",
        "min_clip_ms": 500,
        "video_bitrate_kbps": 800,
    })
    .to_string();
    let res_mkv_to_mp4 = run_cli(&["--music-video-rip", &req_mkv_to_mp4], &[]);
    let m2m_receipt = &res_mkv_to_mp4["execution_receipt"];
    assert_eq!(
        m2m_receipt["accelerators_policy_enabled"],
        json!(true),
        "{m2m_receipt}"
    );
    assert!(
        m2m_receipt["frames_encoded"].as_u64().unwrap_or(0) >= 15,
        "{m2m_receipt}"
    );
    assert!(
        m2m_receipt["bytes_processed"].as_u64().unwrap_or(0) > 0,
        "{m2m_receipt}"
    );
}

#[test]
fn multi_gop_parallel_detect_matches_sequential_bit_exact_and_scales_workers() {
    let _guard = BUDGET_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("multi-gop-parallel-detect");
    let source = scratch.path().join("multi_gop_recording.mp4");

    // Encode a multi-song H.264 + AAC recording with 9 closed IDR GOPs (every 16 frames)
    // spanning 3 distinct textured moving scenes separated by silence gaps.
    let total_frames = (CAPTURE_MS * u64::from(FPS) / 1_000) as usize;
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        WIDTH as usize,
        HEIGHT as usize,
        FPS,
        600,
    ));
    let mut writer =
        Mp4Writer::create(&source, WIDTH, HEIGHT, FPS, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Sound",
        *b"eng",
        RATE,
        CHANNELS,
        aac_config(),
    ));
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let neutral = vec![128u8; (WIDTH * HEIGHT / 4) as usize];
    for f in 0..total_frames {
        let time_ms = f as u64 * 1_000 / u64::from(FPS);
        let shot = video_at(time_ms);
        let plane: Vec<u8> = (0..WIDTH * HEIGHT)
            .map(|p| {
                let stripe = ((p / WIDTH) + ((p % WIDTH) + f as u32) / 4) % 16;
                LUMAS[shot].saturating_add(stripe as u8)
            })
            .collect();
        let force_idr = f % 16 == 0 || time_ms == VIDEO_STARTS[1] || time_ms == VIDEO_STARTS[2];
        let (sample, _) = encoder
            .try_encode_yuv420p(
                &topology,
                &plane,
                &neutral,
                &neutral,
                time_ms * 1_000,
                force_idr,
            )
            .unwrap();
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    for frame in AacEncoder::new(RATE, CHANNELS, 192).encode_pcm(&sound(), 0) {
        writer.set_audio_frame_samples(track, frame.samples_per_channel);
        writer.write_audio_sample(track, &frame.data).unwrap();
    }
    writer.finish().unwrap();

    let tracks = mp4::read_tracks(&source).unwrap();
    let video = tracks.iter().find(|t| t.is_video()).unwrap();
    assert!(
        video.sync_samples.len() >= 6,
        "expected multi-GOP MP4 fixture, got {} sync samples",
        video.sync_samples.len()
    );

    let seq = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source,
        "min_clip_ms": MIN_CLIP_MS,
        "workers": 1,
    }))
    .unwrap();
    let par = music_video_rip::operation(&json!({
        "action": "detect",
        "input": source,
        "min_clip_ms": MIN_CLIP_MS,
        "workers": 4,
    }))
    .unwrap();

    assert_eq!(seq["resource_budget"]["workers"], json!(1), "{seq}");
    assert_eq!(par["resource_budget"]["workers"], json!(4), "{par}");
    assert_eq!(seq["duration_ms"], par["duration_ms"], "duration mismatch");
    assert_eq!(
        seq["segments"], par["segments"],
        "parallel closed-GOP detection must match sequential detection bit-for-bit"
    );
    assert_eq!(
        seq["rejected"], par["rejected"],
        "parallel closed-GOP rejected candidates must match sequential bit-for-bit"
    );
    assert_eq!(par["segments"].as_array().unwrap().len(), 3, "{par}");

    // Optional real-recording verification hook when a longer local MP4 is supplied
    // via DISC_MUSIC_TEST_REAL_MP4 (never required for ordinary offline CI runs).
    if let Some(real_path) = std::env::var_os("DISC_MUSIC_TEST_REAL_MP4") {
        let real_path = PathBuf::from(real_path);
        assert!(
            real_path.is_file(),
            "real test recording not found: {}",
            real_path.display()
        );
        let started = std::time::Instant::now();
        let report = music_video_rip::operation(&json!({
            "action": "detect",
            "input": real_path,
        }))
        .unwrap();
        let elapsed = started.elapsed();
        let duration_ms = report["duration_ms"].as_u64().unwrap_or(0);
        let segments = report["segments"].as_array().unwrap();
        assert!(duration_ms > 0, "{report}");
        assert!(!segments.is_empty(), "{report}");
        assert_eq!(segments[0]["start_ms"], json!(0), "{report}");
        assert_eq!(
            segments.last().unwrap()["end_ms"],
            json!(duration_ms),
            "{report}"
        );
        for pair in segments.windows(2) {
            assert_eq!(pair[0]["end_ms"], pair[1]["start_ms"], "{report}");
        }
        // Even unoptimized debug builds must run faster than real-time on long recordings.
        let max_allowed = Duration::from_millis(duration_ms.max(60_000));
        assert!(
            elapsed < max_allowed,
            "real recording detection took {elapsed:?} for {duration_ms} ms source (budget {max_allowed:?})"
        );
    }
}
