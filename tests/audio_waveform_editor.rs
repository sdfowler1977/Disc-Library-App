//! Proofs for the waveform editor: the formats the sound is held in, the
//! edits that cut it, the levels that are measured and brought to a target,
//! the history that takes an edit back, and the ringtone that is cut out of
//! a source and written into a container.
//!
//! The proofs here read the module directly, so the module is proved on its
//! own and not only through the program that will use it.

#[path = "../src/audio_waveform_editor.rs"]
mod audio_waveform_editor;

use audio_waveform_editor::*;
use std::path::PathBuf;
use std::time::Duration;

/// The rate most of the proofs run at.
const RATE: u32 = 48000;

/// A steady tone, one cycle of it per sample.
fn tone(frequency: f64, frames: usize, amplitude: f64, sample_rate: u32) -> Vec<f32> {
    (0..frames)
        .map(|index| {
            (amplitude
                * (2.0 * std::f64::consts::PI * frequency * index as f64 / sample_rate as f64).sin())
                as f32
        })
        .collect()
}

/// Sound that never repeats, made the same way every time.
fn noise(frames: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    (0..frames)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let value = (state >> 11) as f64 / (1u64 << 53) as f64;
            (value * 2.0 - 1.0) as f32
        })
        .collect()
}

/// A tone that starts at its loudest, so that no frame of it is silent.
fn tone_at_peak(frequency: f64, frames: usize, amplitude: f64, sample_rate: u32) -> Vec<f32> {
    (0..frames)
        .map(|index| {
            (amplitude
                * (std::f64::consts::FRAC_PI_2
                    + 2.0 * std::f64::consts::PI * frequency * index as f64 / sample_rate as f64)
                    .sin()) as f32
        })
        .collect()
}

/// The floor of a quiet room: sound that never rises above a whisper.
fn room_tone(frames: usize, seed: u64, level: f64) -> Vec<f32> {
    noise(frames, seed)
        .into_iter()
        .map(|value| value * level as f32)
        .collect()
}

/// Put the channels of a block of sound side by side.
fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    let frames = channels[0].len();
    let mut out = Vec::with_capacity(frames * channels.len());
    for frame in 0..frames {
        for channel in channels {
            out.push(channel[frame]);
        }
    }
    out
}

/// A block of stereo sound: a tone on the left and a quieter one on the right.
fn stereo_tone(frequency: f64, frames: usize, amplitude: f64) -> AudioBuffer {
    let left = tone(frequency, frames, amplitude, RATE);
    let right = tone(frequency, frames, amplitude * 0.5, RATE);
    AudioBuffer::from_f32(&interleave(&[left, right]), 2, RATE).expect("the stereo block")
}

/// The header of an MPEG audio frame.
///
/// The frames the proofs build carry no redundancy check, so the length of a
/// frame is the length the standard gives for the rate and the sample rate.
fn frame_header(
    version: u32,
    layer: u32,
    bitrate_index: u32,
    rate_index: u32,
    padding: bool,
    channel_mode: u32,
) -> [u8; 4] {
    let mut header = 0xFFE0_0000u32;
    header |= (version & 0x3) << 19;
    header |= (layer & 0x3) << 17;
    header |= (bitrate_index & 0xF) << 12;
    header |= (rate_index & 0x3) << 10;
    if padding {
        header |= 1 << 9;
    }
    header |= 1 << 16;
    header |= (channel_mode & 0x3) << 6;
    header.to_be_bytes()
}

/// One frame of an MPEG audio source, filled with a sound of its own.
fn mpeg_frame(
    version: u32,
    layer: u32,
    bitrate_index: u32,
    rate_index: u32,
    channel_mode: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut bytes = frame_header(version, layer, bitrate_index, rate_index, false, channel_mode).to_vec();
    let length = parse_mp3_frame(&bytes, 0).expect("the frame header").length;
    bytes.resize(length, 0);
    for (index, value) in payload.iter().enumerate() {
        if index < bytes.len() - 4 {
            bytes[4 + index] = *value;
        }
    }
    bytes
}

/// A source of MPEG audio frames.
///
/// Every frame carries a byte of its own number in its payload, so the frames
/// of a source can be told apart from one another.
fn mpeg_source(frames: usize) -> Vec<u8> {
    let mut source = Vec::new();
    for index in 0..frames {
        source.extend_from_slice(&mpeg_frame(0b11, 0b01, 9, 0, 0, &[(index % 251) as u8; 32]));
    }
    source
}

/// Find a box of a kind inside a file, at any depth.
fn find_box(bytes: &[u8], kind: &str) -> Option<(usize, usize)> {
    let mut position = 0usize;
    while position + 8 <= bytes.len() {
        if &bytes[position + 4..position + 8] == kind.as_bytes() {
            let size = u32::from_be_bytes([
                bytes[position],
                bytes[position + 1],
                bytes[position + 2],
                bytes[position + 3],
            ]) as usize;
            if size >= 8 && position + size <= bytes.len() {
                return Some((position + 8, position + size));
            }
        }
        position += 1;
    }
    None
}

/// Read the boxes of a file back, one after another.
fn read_boxes(bytes: &[u8], start: usize, end: usize) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    let mut position = start;
    while position + 8 <= end {
        let size = u32::from_be_bytes([
            bytes[position],
            bytes[position + 1],
            bytes[position + 2],
            bytes[position + 3],
        ]) as usize;
        let kind = String::from_utf8_lossy(&bytes[position + 4..position + 8]).to_string();
        if size < 8 || position + size > end {
            break;
        }
        out.push((kind, position + 8, position + size));
        position += size;
    }
    out
}

// ---------------------------------------------------------------------------
// The formats and the buffer
// ---------------------------------------------------------------------------

#[test]
fn a_floating_point_block_keeps_its_samples() {
    let samples = vec![0.5f32, -0.25, 1.0, -1.0, 0.0];
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    assert_eq!(buffer.format(), SampleFormat::Float32);
    assert_eq!(buffer.format().bits_per_sample(), 32);
    assert_eq!(buffer.format().name(), "float32");
    assert_eq!(buffer.format().bytes_per_sample(), 4);
    assert_eq!(buffer.frames(), 5);
    assert_eq!(buffer.to_f32(), samples);
    // The length of the sound is counted in whole nanoseconds, so it agrees
    // with the exact length to within a nanosecond.
    assert!(
        (buffer.duration().as_secs_f64() - 5.0 / RATE as f64).abs() < 1e-9,
        "the sound runs for {:?}",
        buffer.duration()
    );
}

#[test]
fn a_sixteen_bit_block_keeps_every_step() {
    let samples = vec![0i16, 16384, -16384, 32767, -32768];
    let buffer = AudioBuffer::from_i16(&samples, 1, RATE).expect("the block");
    assert_eq!(buffer.format(), SampleFormat::Int16);
    assert_eq!(buffer.to_i16(), samples);
    let floats = buffer.to_f32();
    assert!((floats[1] - 0.5).abs() < 1e-6, "{floats:?}");
    assert!((floats[2] + 0.5).abs() < 1e-6, "{floats:?}");
    assert!((floats[3] - 32767.0 / 32768.0).abs() < 1e-6, "{floats:?}");
    assert!((floats[4] + 1.0).abs() < 1e-6, "{floats:?}");
}

#[test]
fn a_twenty_four_bit_block_keeps_every_step() {
    let samples = vec![0i32, 4194304, -4194304, 8388607, -8388608];
    let buffer = AudioBuffer::from_i24(&samples, 1, RATE).expect("the block");
    assert_eq!(buffer.format(), SampleFormat::Int24);
    assert_eq!(buffer.to_i24(), samples);
    let floats = buffer.to_f32();
    assert!((floats[1] - 0.5).abs() < 1e-9, "{floats:?}");
    assert!((floats[4] + 1.0).abs() < 1e-9, "{floats:?}");
}

#[test]
fn a_sample_outside_the_twenty_four_bit_range_is_refused() {
    let samples = vec![8388608i32];
    let error = AudioBuffer::from_i24(&samples, 1, RATE).expect_err("the block");
    assert!(error.contains("twenty-four-bit"), "{error}");
}

#[test]
fn the_three_forms_describe_the_same_sound() {
    let floats = vec![0.5f32, -0.25];
    let words = vec![16384i16, -8192];
    let deep = vec![4194304i32, -2097152];
    let first = AudioBuffer::from_f32(&floats, 1, RATE).expect("the block");
    let second = AudioBuffer::from_i16(&words, 1, RATE).expect("the block");
    let third = AudioBuffer::from_i24(&deep, 1, RATE).expect("the block");
    for buffer in [&first, &second, &third] {
        assert!((buffer.normalized_sample(0, 0).expect("the sample") - 0.5).abs() < 1e-6);
        assert!((buffer.normalized_sample(1, 0).expect("the sample") + 0.25).abs() < 1e-6);
    }
}

#[test]
fn sound_that_does_not_form_whole_frames_is_refused() {
    let error = AudioBuffer::from_f32(&[0.1, 0.2, 0.3], 2, RATE).expect_err("the block");
    assert!(error.contains("whole frames"), "{error}");
}

#[test]
fn sound_with_no_channels_is_refused() {
    let error = AudioBuffer::from_f32(&[], 0, RATE).expect_err("the block");
    assert!(error.contains("channel"), "{error}");
}

#[test]
fn the_samples_of_a_block_come_out_as_little_endian_bytes() {
    let samples = vec![16384i16, -16384];
    let buffer = AudioBuffer::from_i16(&samples, 1, RATE).expect("the block");
    let bytes = buffer.to_pcm_bytes();
    assert_eq!(bytes.len(), 4);
    assert_eq!(&bytes[0..2], &[0x00, 0x40]);
    assert_eq!(&bytes[2..4], &[0x00, 0xC0]);
}

#[test]
fn a_region_holds_the_frames_between_its_ends() {
    let region = Region::new(10, 25).expect("the region");
    assert_eq!(region.start(), 10);
    assert_eq!(region.end(), 25);
    assert_eq!(region.len(), 15);
    assert!(!region.is_empty());
    assert!(region.contains(10));
    assert!(region.contains(24));
    assert!(!region.contains(25));
    let backwards = Region::new(25, 10).expect_err("the region");
    assert!(backwards.contains("ends at frame 10"), "{backwards}");
}

// ---------------------------------------------------------------------------
// The edits
// ---------------------------------------------------------------------------

#[test]
fn a_trim_keeps_exactly_the_frames_the_region_covers() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .trim(0, Region::new(100, 200).expect("the region"))
        .expect("the trim");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.frames(), 100);
    for (index, value) in samples[100..200].iter().enumerate() {
        assert!(
            (part.samples()[index] - *value as f64).abs() < 1e-12,
            "frame {index} moved"
        );
    }
}

#[test]
fn a_trim_of_a_region_that_runs_past_the_part_is_refused() {
    let samples = tone(440.0, 100, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let error = editor
        .trim(0, Region::new(0, 500).expect("the region"))
        .expect_err("the trim");
    assert!(error.contains("ends at frame 500"), "{error}");
}

#[test]
fn a_split_makes_two_parts_that_hold_the_whole_sound() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.split(0, 400).expect("the split");
    assert_eq!(editor.segment_count(), 2);
    assert_eq!(editor.segments().len(), 2);
    assert_eq!(editor.segments()[0].frames(), 400);
    assert_eq!(editor.segments()[1].frames(), 600);
    let first = editor.segment(0).expect("the first part");
    let second = editor.segment(1).expect("the second part");
    assert_eq!(first.frames(), 400);
    assert_eq!(second.frames(), 600);
    let mut joined = first.samples().to_vec();
    joined.extend_from_slice(second.samples());
    let expected: Vec<f64> = samples.iter().map(|&value| value as f64).collect();
    assert_eq!(joined, expected);
}

#[test]
fn a_split_at_the_edge_of_a_part_is_refused() {
    let samples = tone(440.0, 100, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let error = editor.split(0, 100).expect_err("the split");
    assert!(error.contains("cut at a frame inside it"), "{error}");
}

#[test]
fn a_join_puts_the_parts_back_together() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.split(0, 250).expect("the split");
    editor.split(1, 500).expect("the split");
    assert_eq!(editor.segment_count(), 3);
    editor.join(&[0, 1, 2]).expect("the join");
    assert_eq!(editor.segment_count(), 1);
    let program = editor.program().expect("the program");
    let expected: Vec<f64> = samples.iter().map(|&value| value as f64).collect();
    assert_eq!(program.samples(), expected.as_slice());
}

#[test]
fn a_join_of_a_part_with_itself_is_refused() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.split(0, 250).expect("the split");
    let error = editor.join(&[0, 0]).expect_err("the join");
    assert!(error.contains("joined to itself"), "{error}");
}

#[test]
fn the_source_is_never_written_over() {
    let samples = tone(440.0, 500, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .trim(0, Region::new(10, 20).expect("the region"))
        .expect("the trim");
    editor
        .apply_gain(0, Region::new(0, 10).expect("the region"), -6.0)
        .expect("the gain");
    let expected: Vec<f64> = samples.iter().map(|&value| value as f64).collect();
    assert_eq!(editor.source().samples(), expected.as_slice());
    assert_eq!(editor.source().frames(), 500);
}

#[test]
fn a_selection_hands_back_the_frames_it_covers() {
    let samples = tone(440.0, 500, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .select(0, Region::new(50, 150).expect("the region"))
        .expect("the selection");
    let selection = editor.selection().expect("the selection");
    assert_eq!(selection.segment(), 0);
    assert_eq!(selection.region().len(), 100);
    let taken = editor.extract_selection().expect("the selection");
    assert_eq!(taken.frames(), 100);
    for (index, value) in samples[50..150].iter().enumerate() {
        assert!((taken.samples()[index] - *value as f64).abs() < 1e-12);
    }
}

#[test]
fn the_whole_of_a_part_can_be_selected_and_the_selection_can_be_taken_away() {
    let samples = tone(440.0, 500, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.select_all(0).expect("the selection");
    let selection = editor.selection().expect("the selection");
    assert_eq!(selection.segment(), 0);
    assert_eq!(selection.region().start(), 0);
    assert_eq!(selection.region().end(), 500);
    editor.clear_selection();
    assert!(editor.selection().is_none());
}

#[test]
fn removing_a_selection_takes_the_frames_away() {
    let samples: Vec<f32> = (0..500).map(|index| index as f32).collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .select(0, Region::new(100, 200).expect("the region"))
        .expect("the selection");
    editor.remove_selection().expect("the removal");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.frames(), 400);
    assert_eq!(part.samples()[100], 200.0);
    assert_eq!(part.samples()[399], 499.0);
}

#[test]
fn pasting_puts_sound_where_the_selection_sits() {
    let samples: Vec<f32> = (0..500).map(|index| index as f32).collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let piece = AudioBuffer::from_f32(&[7.0f32, 8.0, 9.0], 1, RATE).expect("the piece");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .select(0, Region::new(100, 200).expect("the region"))
        .expect("the selection");
    editor.paste(&piece).expect("the paste");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.frames(), 403);
    assert_eq!(part.samples()[100], 7.0);
    assert_eq!(part.samples()[101], 8.0);
    assert_eq!(part.samples()[102], 9.0);
    assert_eq!(part.samples()[103], 200.0);
}

#[test]
fn pasting_with_nothing_selected_puts_the_sound_at_the_end() {
    let samples: Vec<f32> = (0..500).map(|index| index as f32).collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let piece = AudioBuffer::from_f32(&[7.0f32, 8.0], 1, RATE).expect("the piece");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.paste(&piece).expect("the paste");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.frames(), 502);
    assert_eq!(part.samples()[500], 7.0);
    assert_eq!(part.samples()[501], 8.0);
}

#[test]
fn sound_of_another_format_is_not_pasted_in() {
    let buffer = AudioBuffer::from_f32(&tone(440.0, 100, 0.8, RATE), 1, RATE).expect("the block");
    let piece = AudioBuffer::from_i16(&[100i16; 10], 1, RATE).expect("the piece");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let error = editor.insert_at(0, 10, &piece).expect_err("the paste");
    assert!(error.contains("share the format"), "{error}");
}

// ---------------------------------------------------------------------------
// The fades and the levels
// ---------------------------------------------------------------------------

#[test]
fn a_linear_fade_runs_from_silence_to_the_full_level() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], 0.0);
    assert_eq!(part.samples()[100], 1.0);
    assert!((part.samples()[50] - 0.5).abs() < 1e-12, "{}", part.samples()[50]);
}

#[test]
fn an_equal_power_fade_holds_the_power_even() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::EqualPower,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    let middle = part.samples()[50];
    assert!(
        (middle - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12,
        "the middle reads {middle}"
    );
    // The power is even: a fade in and a fade out that share a position
    // carry the power of the sound they came from between them.
    for step in 0..=100 {
        let position = step as f64 / 100.0;
        let into = FadeCurve::EqualPower.gain(position, FadeDirection::In);
        let outof = FadeCurve::EqualPower.gain(position, FadeDirection::Out);
        let carried = into * into + outof * outof;
        assert!(
            (carried - 1.0).abs() < 1e-12,
            "at {position} the two curves carry {carried}"
        );
    }
}

#[test]
fn a_straight_fade_runs_from_one_end_to_the_other() {
    for step in 0..=100 {
        let position = step as f64 / 100.0;
        let into = FadeCurve::Linear.gain(position, FadeDirection::In);
        let outof = FadeCurve::Linear.gain(position, FadeDirection::Out);
        assert!((into + outof - 1.0).abs() < 1e-12, "at {position}");
    }
}

#[test]
fn a_smooth_fade_starts_and_ends_softly() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::SCurve,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], 0.0);
    assert_eq!(part.samples()[100], 1.0);
    assert!((part.samples()[50] - 0.5).abs() < 1e-12);
    // The smooth curve rises more slowly at the start than a straight line.
    assert!(part.samples()[10] < 0.1, "{}", part.samples()[10]);
}

#[test]
fn an_exponential_fade_starts_softly() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::Exponential,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], 0.0);
    assert_eq!(part.samples()[100], 1.0);
    assert!(part.samples()[10] < 0.1, "{}", part.samples()[10]);
}

#[test]
fn a_fade_out_ends_in_silence() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_out(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], 1.0);
    assert_eq!(part.samples()[100], 0.0);
    assert!((part.samples()[50] - 0.5).abs() < 1e-12);
}

#[test]
fn a_fade_that_is_longer_than_the_region_is_held_to_it() {
    let buffer = AudioBuffer::from_f32(&vec![1.0f32; 101], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            10_000.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], 0.0);
    assert_eq!(part.samples()[100], 1.0);
}

#[test]
fn a_fade_of_no_length_is_refused() {
    let buffer = AudioBuffer::from_f32(&tone(440.0, 100, 0.8, RATE), 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let error = editor
        .fade_in(
            0,
            Region::new(0, 100).expect("the region"),
            0.0,
            FadeCurve::Linear,
        )
        .expect_err("the fade");
    assert!(error.contains("length above zero"), "{error}");
}

#[test]
fn a_fade_leaves_the_sound_outside_the_region_alone() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(100, 200).expect("the region"),
            50.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.samples()[0], samples[0] as f64);
    assert_eq!(part.samples()[99], samples[99] as f64);
    assert_eq!(part.samples()[200], samples[200] as f64);
    assert_eq!(part.samples()[999], samples[999] as f64);
}

#[test]
fn a_fade_reaches_both_channels_of_a_stereo_part() {
    let buffer = stereo_tone(440.0, 1000, 0.8);
    let source = buffer.clone();
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .fade_in(
            0,
            Region::new(0, 101).expect("the region"),
            100.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    let part = editor.segment(0).expect("the part");
    for channel in 0..2 {
        // The fade starts from silence on both channels.
        assert_eq!(part.sample(0, channel).expect("the sample"), 0.0);
        // The fade reaches the end of the region on both channels, so the
        // sound there is left as it was.
        assert_eq!(
            part.sample(100, channel).expect("the sample"),
            source.sample(100, channel).expect("the sample")
        );
        // And it holds the same shape on both: the right channel carries
        // half the level of the left, and it is faded by the same amount.
        let faded = part.sample(50, channel).expect("the sample");
        let whole = source.sample(50, channel).expect("the sample");
        assert!(
            (faded - whole * 0.5).abs() < 1e-12,
            "the channel reads {faded} where the sound reads {whole}"
        );
    }
}

#[test]
fn a_gain_of_six_decibels_doubles_the_level() {
    let samples = tone(440.0, 1000, 0.5, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .apply_gain(0, Region::new(0, 1000).expect("the region"), 6.0206)
        .expect("the gain");
    let part = editor.segment(0).expect("the part");
    let ratio = part.samples()[100] / samples[100] as f64;
    assert!((ratio - 2.0).abs() < 1e-4, "{ratio}");
}

#[test]
fn the_direct_current_offset_is_taken_out() {
    let mut samples = tone(440.0, 4800, 0.4, RATE);
    for value in samples.iter_mut() {
        *value += 0.25;
    }
    let clean: f64 = samples
        .iter()
        .map(|&value| {
            let value = value as f64 - 0.25;
            value * value
        })
        .sum::<f64>()
        / samples.len() as f64;
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .remove_dc_offset(0, Region::new(0, 4800).expect("the region"))
        .expect("the removal");
    let part = editor.segment(0).expect("the part");
    let mean: f64 = part.samples().iter().sum::<f64>() / part.samples().len() as f64;
    assert!(mean.abs() < 1e-9, "the offset left behind is {mean}");
    let report = measure(part).expect("the measurement");
    let expected = 20.0 * clean.sqrt().log10();
    assert!(
        (report.rms_dbfs - expected).abs() < 0.05,
        "the level reads {} and the clean sound reads {expected}",
        report.rms_dbfs
    );
}

#[test]
fn the_offset_of_one_channel_does_not_move_the_other() {
    let left = tone(440.0, 2400, 0.4, RATE);
    let mut right = tone(440.0, 2400, 0.4, RATE);
    for value in right.iter_mut() {
        *value += 0.3;
    }
    let buffer =
        AudioBuffer::from_f32(&interleave(&[left.clone(), right.clone()]), 2, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .remove_dc_offset(0, Region::new(0, 2400).expect("the region"))
        .expect("the removal");
    let part = editor.segment(0).expect("the part");
    let right_mean: f64 = part.samples()[1..].iter().step_by(2).sum::<f64>() / 2400.0;
    assert!(right_mean.abs() < 1e-9, "the right channel kept {right_mean}");
    let left_mean: f64 = part.samples()[0..].iter().step_by(2).sum::<f64>() / 2400.0;
    assert!(left_mean.abs() < 1e-9, "the left channel moved to {left_mean}");
}

// ---------------------------------------------------------------------------
// The levels
// ---------------------------------------------------------------------------

#[test]
fn a_steady_tone_measures_a_steady_loudness() {
    let loud = AudioBuffer::from_f32(&tone(1000.0, RATE as usize, 1.0, RATE), 1, RATE)
        .expect("the block");
    let quiet = AudioBuffer::from_f32(&tone(1000.0, RATE as usize, 0.5, RATE), 1, RATE)
        .expect("the block");
    let first = measure(&loud).expect("the measurement");
    let second = measure(&quiet).expect("the measurement");
    let difference = first.integrated_lufs.expect("the loudness")
        - second.integrated_lufs.expect("the loudness");
    assert!(
        (difference - 6.0206).abs() < 0.05,
        "halving the level moved it by {difference}"
    );
    let loudness = first.integrated_lufs.expect("the loudness");
    assert!(loudness > -10.0 && loudness < 0.0, "the loudness reads {loudness}");
}

#[test]
fn a_tone_at_the_reference_level_reads_the_reference_loudness() {
    // The recommendation's own test signal: a sine of nine hundred and
    // ninety-seven hertz whose peak is twenty-three decibels below full
    // scale reads twenty-three units of loudness, in both channels.
    let amplitude = 10f64.powf(-23.0 / 20.0);
    let samples = interleave(&[
        tone(997.0, RATE as usize, amplitude, RATE),
        tone(997.0, RATE as usize, amplitude, RATE),
    ]);
    let buffer = AudioBuffer::from_f32(&samples, 2, RATE).expect("the block");
    let measurement = measure(&buffer).expect("the measurement");
    let loudness = measurement.integrated_lufs.expect("the loudness");
    assert!(
        (loudness + 23.0).abs() < 0.1,
        "the tone reads {loudness} units"
    );
}

#[test]
fn a_tone_that_is_played_in_two_channels_reads_three_units_louder() {
    let one = AudioBuffer::from_f32(&tone(1000.0, RATE as usize, 0.5, RATE), 1, RATE)
        .expect("the block");
    let two = AudioBuffer::from_f32(
        &interleave(&[
            tone(1000.0, RATE as usize, 0.5, RATE),
            tone(1000.0, RATE as usize, 0.5, RATE),
        ]),
        2,
        RATE,
    )
    .expect("the block");
    let first = measure(&one).expect("the measurement");
    let second = measure(&two).expect("the measurement");
    let difference = second.integrated_lufs.expect("the loudness")
        - first.integrated_lufs.expect("the loudness");
    // The recommendation adds the power of every channel, so the same tone
    // in two channels reads three units louder than it does in one.
    assert!(
        (difference - 3.0103).abs() < 0.05,
        "the channels read {difference} apart"
    );
}

#[test]
fn a_peak_between_two_samples_is_found_where_the_samples_do_not_show_it() {
    // A signal that turns over at every sample carries a peak between the
    // samples that the largest sample never shows.
    let samples: Vec<f32> = (0..4096)
        .map(|index| if index % 2 == 0 { 0.9 } else { -0.9 })
        .collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let report = measure(&buffer).expect("the measurement");
    assert!(
        report.true_peak_dbfs > report.sample_peak_dbfs,
        "the true peak reads {} and the sample peak reads {}",
        report.true_peak_dbfs,
        report.sample_peak_dbfs
    );
    assert!(report.sample_peak_dbfs > -1.0, "{}", report.sample_peak_dbfs);
}

#[test]
fn sound_that_never_repeats_measures_the_same_as_the_tone_beside_it() {
    let mut samples = tone(1000.0, RATE as usize, 0.5, RATE);
    let hiss = noise(RATE as usize, 7);
    for (index, value) in hiss.iter().enumerate() {
        samples[index] += *value * 0.01;
    }
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let report = measure(&buffer).expect("the measurement");
    let clean = measure(
        &AudioBuffer::from_f32(&tone(1000.0, RATE as usize, 0.5, RATE), 1, RATE).expect("the block"),
    )
    .expect("the measurement");
    let difference =
        report.integrated_lufs.expect("the loudness") - clean.integrated_lufs.expect("the loudness");
    assert!(difference.abs() < 0.2, "the hiss moved the loudness by {difference}");
}

#[test]
fn the_peak_and_the_average_are_read_from_the_samples() {
    let samples = vec![0.5f32, -0.25, 0.75, -1.0];
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let report = measure(&buffer).expect("the measurement");
    assert!(
        (report.sample_peak_dbfs - 0.0).abs() < 1e-9,
        "{}",
        report.sample_peak_dbfs
    );
    let rms = (0.25f64 + 0.0625 + 0.5625 + 1.0).sqrt() / 2.0;
    assert!(
        (report.rms_dbfs - 20.0 * rms.log10()).abs() < 1e-9,
        "{}",
        report.rms_dbfs
    );
}

#[test]
fn a_region_with_no_sound_has_no_loudness() {
    let buffer = AudioBuffer::from_f32(&vec![0.0f32; 4800], 1, RATE).expect("the block");
    let report = measure(&buffer).expect("the measurement");
    assert_eq!(report.integrated_lufs, None);
    assert!(report.rms_dbfs <= -120.0);
}

#[test]
fn the_loudest_sample_is_brought_to_the_target() {
    let samples = tone(440.0, 4800, 0.1, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .normalize_peak(0, Region::new(0, 4800).expect("the region"), -6.0)
        .expect("the normalization");
    let part = editor.segment(0).expect("the part");
    let peak = part
        .peak(Region::new(0, 4800).expect("the region"))
        .expect("the peak");
    assert!(
        (20.0 * peak.log10() + 6.0).abs() < 0.01,
        "the peak reads {peak}"
    );
}

#[test]
fn the_loudness_is_brought_to_the_target() {
    let samples = tone(1000.0, RATE as usize, 0.4, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .normalize_loudness(
            0,
            Region::new(0, RATE as u64).expect("the region"),
            -23.0,
        )
        .expect("the normalization");
    let part = editor.segment(0).expect("the part");
    let report = measure(part).expect("the measurement");
    let loudness = report.integrated_lufs.expect("the loudness");
    assert!((loudness + 23.0).abs() < 0.05, "the loudness reads {loudness}");
}

#[test]
fn the_average_level_is_brought_to_the_target() {
    let samples = tone(440.0, 4800, 0.2, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .normalize_rms(0, Region::new(0, 4800).expect("the region"), -18.0)
        .expect("the normalization");
    let part = editor.segment(0).expect("the part");
    let report = measure(part).expect("the measurement");
    assert!(
        (report.rms_dbfs + 18.0).abs() < 0.01,
        "the level reads {}",
        report.rms_dbfs
    );
}

#[test]
fn the_peak_between_the_samples_is_brought_to_the_target() {
    let samples: Vec<f32> = (0..8192)
        .map(|index| if index % 2 == 0 { 0.5 } else { -0.5 })
        .collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .normalize_true_peak(0, Region::new(0, 8192).expect("the region"), -3.0)
        .expect("the normalization");
    let part = editor.segment(0).expect("the part");
    let report = measure(part).expect("the measurement");
    assert!(
        (report.true_peak_dbfs + 3.0).abs() < 0.05,
        "the true peak reads {}",
        report.true_peak_dbfs
    );
}

#[test]
fn a_region_with_no_sound_cannot_be_brought_up() {
    let buffer = AudioBuffer::from_f32(&vec![0.0f32; 4800], 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let error = editor
        .normalize_peak(0, Region::new(0, 4800).expect("the region"), -6.0)
        .expect_err("the normalization");
    assert!(error.contains("no sound"), "{error}");
}

// ---------------------------------------------------------------------------
// The silence
// ---------------------------------------------------------------------------

#[test]
fn the_silence_between_two_parts_is_removed() {
    let loud = tone_at_peak(440.0, 24000, 0.7, RATE);
    let quiet = room_tone(48000, 11, 0.0001);
    let mut samples = loud.clone();
    samples.extend_from_slice(&quiet);
    samples.extend_from_slice(&loud);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = SilenceSettings {
        threshold_dbfs: -60.0,
        minimum_silence_ms: 200.0,
        keep_margin_ms: 20.0,
    };
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.trim_silence(0, &settings).expect("the trim");
    let part = editor.segment(0).expect("the part");
    // The two parts of sound stay, and twenty milliseconds of silence is
    // kept at each end of the gap.
    assert_eq!(part.frames(), 24000 + 960 + 960 + 24000);
}

#[test]
fn a_short_silence_is_kept() {
    let loud = tone_at_peak(440.0, 24000, 0.7, RATE);
    let quiet = room_tone(4800, 13, 0.0001);
    let mut samples = loud.clone();
    samples.extend_from_slice(&quiet);
    samples.extend_from_slice(&loud);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = SilenceSettings {
        threshold_dbfs: -60.0,
        minimum_silence_ms: 200.0,
        keep_margin_ms: 20.0,
    };
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor.trim_silence(0, &settings).expect("the trim");
    let part = editor.segment(0).expect("the part");
    assert_eq!(part.frames(), 24000 + 4800 + 24000);
}

#[test]
fn the_parts_that_carry_sound_are_found() {
    let loud = tone_at_peak(440.0, 1200, 0.7, RATE);
    let quiet = room_tone(24000, 17, 0.0001);
    let mut samples = loud.clone();
    samples.extend_from_slice(&quiet);
    samples.extend_from_slice(&loud);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = SilenceSettings {
        threshold_dbfs: -60.0,
        minimum_silence_ms: 200.0,
        keep_margin_ms: 0.0,
    };
    let regions = sound_regions(&buffer, Region::new(0, 26400).expect("the region"), &settings)
        .expect("the regions");
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].start(), 0);
    assert_eq!(regions[0].end(), 1200);
    assert_eq!(regions[1].start(), 25200);
    assert_eq!(regions[1].end(), 26400);
}

#[test]
fn the_parts_a_silence_trim_keeps_are_found() {
    let loud = tone_at_peak(440.0, 1200, 0.7, RATE);
    let quiet = room_tone(24000, 19, 0.0001);
    let mut samples = loud.clone();
    samples.extend_from_slice(&quiet);
    samples.extend_from_slice(&loud);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = SilenceSettings {
        threshold_dbfs: -60.0,
        minimum_silence_ms: 200.0,
        keep_margin_ms: 0.0,
    };
    let regions = kept_regions(&buffer, Region::new(0, 26400).expect("the region"), &settings)
        .expect("the regions");
    // The gap is worth removing, so only the sound around it is kept.
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].start(), 0);
    assert_eq!(regions[0].end(), 1200);
    assert_eq!(regions[1].start(), 25200);
    assert_eq!(regions[1].end(), 26400);
}

#[test]
fn a_continuous_six_second_stereo_tone_reports_one_sound_region() {
    let frames = RATE as usize * 6;
    let left = tone(440.0, frames, 0.25, RATE);
    let right = tone(880.0, frames, 0.25, RATE);
    let buffer =
        AudioBuffer::from_f32(&interleave(&[left, right]), 2, RATE).expect("the stereo block");
    let full = Region::new(0, buffer.frames()).expect("the region");
    for threshold in [-40.0, -60.0] {
        let settings = SilenceSettings {
            threshold_dbfs: threshold,
            minimum_silence_ms: 120.0,
            keep_margin_ms: 25.0,
        };
        let sound = sound_regions(&buffer, full, &settings).expect("sound regions");
        assert_eq!(sound.len(), 1, "threshold {threshold}: {sound:?}");
        assert_eq!(sound[0], full);
        let kept = kept_regions(&buffer, full, &settings).expect("kept regions");
        assert_eq!(kept.len(), 1, "threshold {threshold}: {kept:?}");
        assert_eq!(kept[0], full);
    }
}

// ---------------------------------------------------------------------------
// The history
// ---------------------------------------------------------------------------

#[test]
fn an_edit_is_taken_back_and_put_back() {
    let samples: Vec<f32> = (0..1000).map(|index| index as f32).collect();
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .trim(0, Region::new(100, 900).expect("the region"))
        .expect("the trim");
    assert!(editor.can_undo());
    assert_eq!(editor.segment(0).expect("the part").frames(), 800);
    assert!(editor.undo());
    assert_eq!(editor.segment(0).expect("the part").frames(), 1000);
    for (index, value) in samples.iter().enumerate() {
        assert!((editor.segment(0).expect("the part").samples()[index] - *value as f64).abs() < 1e-12);
    }
    assert!(editor.redo());
    assert_eq!(editor.segment(0).expect("the part").frames(), 800);
}

#[test]
fn every_kind_of_edit_goes_onto_the_history() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    let start = editor.history_depth();
    editor
        .apply_gain(0, Region::new(0, 1000).expect("the region"), -3.0)
        .expect("the gain");
    editor
        .fade_in(
            0,
            Region::new(0, 100).expect("the region"),
            10.0,
            FadeCurve::Linear,
        )
        .expect("the fade");
    editor
        .remove_dc_offset(0, Region::new(0, 1000).expect("the region"))
        .expect("the removal");
    editor
        .normalize_peak(0, Region::new(0, 1000).expect("the region"), -3.0)
        .expect("the level");
    assert_eq!(editor.history_depth(), start + 4);
    for _ in 0..4 {
        assert!(editor.undo());
    }
    for (index, value) in samples.iter().enumerate() {
        assert!(
            (editor.segment(0).expect("the part").samples()[index] - *value as f64).abs() < 1e-12
        );
    }
    assert!(!editor.can_undo());
    assert!(!editor.undo());
}

#[test]
fn an_edit_that_is_taken_back_and_then_changed_closes_the_road_back() {
    let samples = tone(440.0, 1000, 0.8, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let mut editor = WaveformEditor::new(buffer).expect("the editor");
    editor
        .trim(0, Region::new(100, 900).expect("the region"))
        .expect("the trim");
    editor.undo();
    editor
        .trim(0, Region::new(0, 100).expect("the region"))
        .expect("the trim");
    assert!(!editor.can_redo());
    assert_eq!(editor.segment(0).expect("the part").frames(), 100);
}

// ---------------------------------------------------------------------------
// The ringtone
// ---------------------------------------------------------------------------

#[test]
fn the_loudest_window_of_a_soundtrack_is_chosen() {
    let frames = RATE as usize * 10;
    let mut samples = tone(440.0, frames, 0.02, RATE);
    let loud = tone(880.0, RATE as usize * 2, 0.9, RATE);
    for (index, value) in loud.iter().enumerate() {
        samples[RATE as usize * 5 + index] = *value;
    }
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = RingtoneSettings {
        target_duration: Duration::from_secs(1),
        start: None,
    };
    let window = choose_ringtone_window(&buffer, &settings).expect("the window");
    assert_eq!(window.start_frame, RATE as u64 * 5);
    assert_eq!(window.frames, RATE as u64);
    assert_eq!(window.duration, Duration::from_secs(1));
}

#[test]
fn a_window_the_caller_chooses_is_used_as_it_is() {
    let frames = RATE as usize * 10;
    let mut samples = tone(440.0, frames, 0.02, RATE);
    let loud = tone(880.0, RATE as usize * 2, 0.9, RATE);
    for (index, value) in loud.iter().enumerate() {
        samples[RATE as usize * 5 + index] = *value;
    }
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let settings = RingtoneSettings {
        target_duration: Duration::from_secs(1),
        start: Some(Duration::from_secs(2)),
    };
    let window = choose_ringtone_window(&buffer, &settings).expect("the window");
    assert_eq!(window.start_frame, RATE as u64 * 2);
}

#[test]
fn a_ringtone_is_thirty_seconds_long_by_default() {
    let settings = RingtoneSettings::default();
    assert_eq!(settings.target_duration, Duration::from_secs(30));
    assert_eq!(settings.start, None);
}

#[test]
fn a_frame_header_is_read() {
    let bytes = frame_header(0b11, 0b01, 9, 0, false, 0);
    let frame = parse_mp3_frame(&bytes, 0).expect("the frame");
    assert_eq!(frame.version, Mp3Version::Mpeg1);
    assert_eq!(frame.layer, 3);
    assert_eq!(frame.bitrate_bps, 128_000);
    assert_eq!(frame.sample_rate, 44100);
    assert_eq!(frame.channels, 2);
    assert_eq!(frame.samples, 1152);
    assert_eq!(frame.length, 417);
    assert!((frame.duration().as_secs_f64() - 1152.0 / 44100.0).abs() < 1e-9);
}

#[test]
fn a_frame_of_the_second_version_is_read() {
    let bytes = frame_header(0b10, 0b01, 9, 0, false, 3);
    let frame = parse_mp3_frame(&bytes, 0).expect("the frame");
    assert_eq!(frame.version, Mp3Version::Mpeg2);
    assert_eq!(frame.bitrate_bps, 80_000);
    assert_eq!(frame.sample_rate, 22050);
    assert_eq!(frame.channels, 1);
    assert_eq!(frame.samples, 576);
    // The frame carries seventy-two slots of a hundredth of a second each.
    assert_eq!(frame.length, 261);
    assert!((frame.duration().as_secs_f64() - 576.0 / 22050.0).abs() < 1e-9);
}

#[test]
fn a_reserved_header_is_refused() {
    let bytes = frame_header(0b01, 0b01, 9, 0, false, 0);
    let error = parse_mp3_frame(&bytes, 0).expect_err("the frame");
    assert!(error.contains("reserved"), "{error}");
}

#[test]
fn every_frame_of_a_source_is_found() {
    let source = mpeg_source(10);
    let frames = walk_mp3_frames(&source).expect("the frames");    assert_eq!(frames.len(), 10);
    assert_eq!(frames[0].offset, 0);
    assert_eq!(frames[1].offset, 417);
    assert_eq!(frames[9].offset, 417 * 9);
}

#[test]
fn a_cut_takes_whole_frames() {
    let source = mpeg_source(100);
    // One frame of the source runs for about twenty-six milliseconds, so a
    // cut of a tenth of a second takes the four frames that cover it.
    let cut = slice_mp3_frames(&source, Duration::ZERO, Duration::from_millis(100)).expect("the cut");
    assert_eq!(cut.frames, 4);
    assert_eq!(cut.bytes.len(), 417 * 4);
    assert_eq!(cut.bytes[0], 0xFF);
    assert_eq!(cut.bytes[417], 0xFF);
    assert!((cut.duration.as_secs_f64() - 4.0 * 1152.0 / 44100.0).abs() < 1e-9);
}

#[test]
fn a_ringtone_is_cut_to_the_length_that_was_asked_for() {
    let source = mpeg_source(400);
    let settings = RingtoneSettings {
        target_duration: Duration::from_secs(2),
        start: None,
    };
    let cut = cut_ringtone(&source, &settings).expect("the cut");
    assert_eq!(cut.start, Duration::ZERO);
    // Two seconds of the source at twenty-six milliseconds a frame.
    assert_eq!(cut.frames, 77);
    assert_eq!(cut.bytes.len(), 417 * 77);
}

#[test]
fn a_cut_that_starts_in_the_middle_of_the_source_starts_there() {
    let source = mpeg_source(400);
    let settings = RingtoneSettings {
        target_duration: Duration::from_secs(1),
        start: Some(Duration::from_secs(5)),
    };
    let cut = cut_ringtone(&source, &settings).expect("the cut");
    // The cut starts on the frame that covers the place the caller asked
    // for, so it begins no later than that place and runs past its end.
    assert!(cut.start <= Duration::from_secs(5), "{:?}", cut.start);
    assert!(
        cut.start + cut.duration >= Duration::from_secs(6),
        "{:?} for {:?}",
        cut.start,
        cut.duration
    );
    assert_eq!(cut.frames, 39);
}

#[test]
fn a_source_with_no_frames_is_refused() {
    let error = walk_mp3_frames(&[0u8; 64]).expect_err("the frames");
    assert!(error.contains("no frames"), "{error}");
}

// ---------------------------------------------------------------------------
// The container
// ---------------------------------------------------------------------------

#[test]
fn the_container_holds_the_sound_it_was_given() {
    let samples = tone(440.0, 2048, 0.7, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let track = Mp4AudioTrack::Pcm {
        buffer: buffer.clone(),
        block_frames: 1024,
    };
    let file = build_mp4(&track).expect("the file");
    assert!(file.windows(4).any(|window| window == b"ftyp"));
    assert!(file.windows(4).any(|window| window == b"moov"));
    assert!(file.windows(4).any(|window| window == b"mdat"));

    let (media_start, media_end) = find_box(&file, "mdat").expect("the sound box");
    assert_eq!(&file[media_start..media_end], buffer.to_pcm_bytes().as_slice());

    let (table_start, table_end) = find_box(&file, "stsz").expect("the table of sizes");
    let count = u32::from_be_bytes([
        file[table_start + 8],
        file[table_start + 9],
        file[table_start + 10],
        file[table_start + 11],
    ]) as usize;
    assert_eq!(count, 2);
    let first = u32::from_be_bytes([
        file[table_start + 12],
        file[table_start + 13],
        file[table_start + 14],
        file[table_start + 15],
    ]);
    assert_eq!(first as usize, 1024 * 4);
    assert!(table_end <= file.len());
}

#[test]
fn the_table_of_chunks_points_at_the_sound() {
    let samples = tone(440.0, 2048, 0.7, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let track = Mp4AudioTrack::Pcm {
        buffer,
        block_frames: 1024,
    };
    let file = build_mp4(&track).expect("the file");
    let (table_start, _) = find_box(&file, "stco").expect("the table of chunks");
    let offset = u32::from_be_bytes([
        file[table_start + 8],
        file[table_start + 9],
        file[table_start + 10],
        file[table_start + 11],
    ]) as usize;
    let (media_start, _) = find_box(&file, "mdat").expect("the sound box");
    assert_eq!(offset, media_start);
}

#[test]
fn the_container_of_an_aac_track_carries_its_configuration() {
    let config = AacConfig::low_complexity(44100, 2).expect("the configuration");
    assert_eq!(config.audio_specific_config.len(), 2);
    let track = Mp4AudioTrack::Aac {
        frames: vec![vec![0u8; 100], vec![0u8; 120], vec![0u8; 90]],
        config: config.clone(),
    };
    let file = build_mp4(&track).expect("the file");
    assert!(file.windows(4).any(|window| window == b"mp4a"));
    assert!(file.windows(4).any(|window| window == b"esds"));
    let (entry_start, entry_end) = find_box(&file, "mp4a").expect("the entry");
    let body = &file[entry_start..entry_end];
    assert!(
        body.windows(2)
            .any(|window| window == config.audio_specific_config.as_slice()),
        "the configuration is not in the entry"
    );
    let (media_start, media_end) = find_box(&file, "mdat").expect("the sound box");
    assert_eq!(media_end - media_start, 100 + 120 + 90);
}

#[test]
fn a_configuration_for_a_rate_the_standard_does_not_name_is_refused() {
    let error = AacConfig::low_complexity(12345, 2).expect_err("the configuration");
    assert!(error.contains("sample rate"), "{error}");
}

#[test]
fn a_container_is_written_to_a_file() {
    let samples = tone(440.0, 1024, 0.7, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let track = Mp4AudioTrack::Pcm {
        buffer,
        block_frames: 1024,
    };
    let mut path: PathBuf = std::env::current_dir().expect("the working directory");
    path.push("target");
    path.push("waveform-editor-proof");
    std::fs::create_dir_all(&path).expect("the folder");
    path.push("ringtone.m4r");
    write_mp4(&path, &track).expect("the file");
    let written = std::fs::read(&path).expect("the file");
    assert!(written.len() > 100);
    assert_eq!(written, build_mp4(&track).expect("the file"));
    std::fs::remove_file(&path).expect("the file is removed");
}

#[test]
fn every_box_of_the_container_is_the_size_it_says() {
    let samples = tone(440.0, 2048, 0.7, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");
    let track = Mp4AudioTrack::Pcm {
        buffer,
        block_frames: 1024,
    };
    let file = build_mp4(&track).expect("the file");
    for (kind, start, end) in read_boxes(&file, 0, file.len()) {
        assert!(end > start, "the box {kind} holds nothing");
        assert!(end <= file.len(), "the box {kind} runs past the file");
    }
}

#[test]
fn mp4_data_information_box_wraps_dref_and_self_contained_url() {
    let config = AacConfig::low_complexity(RATE, 2).expect("the configuration");
    let track = Mp4AudioTrack::Aac {
        frames: vec![vec![0x21, 0x10, 0x04, 0x60, 0x8C, 0x1C]],
        config,
    };
    let file = build_mp4(&track).expect("the file");
    let (dinf_start, dinf_end) = find_box(&file, "dinf").expect("dinf must exist");
    let dinf_children = read_boxes(&file, dinf_start, dinf_end);
    assert_eq!(dinf_children.len(), 1);
    assert_eq!(dinf_children[0].0, "dref");
    let dref_start = dinf_children[0].1;
    let dref_end = dinf_children[0].2;
    assert_eq!(u32::from_be_bytes(file[dref_start + 4..dref_start + 8].try_into().unwrap()), 1);
    let url_boxes = read_boxes(&file, dref_start + 8, dref_end);
    assert_eq!(url_boxes.len(), 1);
    assert_eq!(url_boxes[0].0, "url ");
    assert_eq!(
        u32::from_be_bytes(file[url_boxes[0].1..url_boxes[0].2].try_into().unwrap()),
        1
    );
}

#[test]
fn alac_flac_and_ogg_flac_containers_build_cleanly() {
    let samples = tone(440.0, 2500, 0.6, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).expect("the block");

    let alac = build_mp4(&Mp4AudioTrack::Alac {
        buffer: buffer.clone(),
        block_frames: 1024,
    })
    .expect("alac mp4");
    assert!(find_box(&alac, "alac").is_some());
    assert!(find_box(&alac, "dinf").is_some());
    assert!(find_box(&alac, "mdat").is_some());

    let flac = build_flac(&buffer).expect("standalone flac");
    assert_eq!(&flac[0..4], b"fLaC");
    assert_eq!(&flac[4..8], &[0x80, 0x00, 0x00, 34]);
    assert!(flac[26..42].iter().any(|&b| b != 0), "STREAMINFO MD5 populated");

    let ogg = build_ogg_flac(&buffer).expect("ogg flac");
    assert_eq!(&ogg[0..4], b"OggS");
    assert_eq!(ogg[5] & 0x02, 0x02, "first Ogg page must carry BOS");
    assert!(ogg.windows(5).any(|w| w == b"\x7FFLAC"));

    let tmp = std::env::temp_dir().join(format!("waveform-flac-ogg-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).expect("tmp folder");
    let flac_path = tmp.join("tone.flac");
    let ogg_path = tmp.join("tone.ogg");
    let mp3_path = tmp.join("tone.mp3");
    write_flac(&flac_path, &buffer).expect("write flac");
    write_ogg_flac(&ogg_path, &buffer).expect("write ogg flac");
    write_mp3(&mp3_path, &buffer, 192).expect("write mp3");
    assert_eq!(std::fs::read(&flac_path).expect("read flac"), flac);
    assert_eq!(std::fs::read(&ogg_path).expect("read ogg"), ogg);
    let mp3 = build_mp3(&buffer, 192).expect("build mp3");
    assert_eq!(std::fs::read(&mp3_path).expect("read mp3"), mp3);
    let parsed = walk_mp3_frames(&mp3).expect("parse encoded mp3");
    assert!(!parsed.is_empty());
    assert!(parsed.iter().all(|f| f.layer == 3 && f.sample_rate == RATE && f.channels == 1));
    assert!(!mp3.windows(4).any(|w| w == b"Lavc" || w == b"Lavf"));
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn mp3_encoder_supports_standard_rates_and_refuses_invalid_layouts() {
    for &(rate, channels, expected_ver) in &[
        (48_000u32, 2usize, Mp3Version::Mpeg1),
        (44_100, 1, Mp3Version::Mpeg1),
        (32_000, 2, Mp3Version::Mpeg1),
        (24_000, 1, Mp3Version::Mpeg2),
        (22_050, 2, Mp3Version::Mpeg2),
        (16_000, 1, Mp3Version::Mpeg2),
        (12_000, 2, Mp3Version::Mpeg25),
        (11_025, 1, Mp3Version::Mpeg25),
        (8_000, 1, Mp3Version::Mpeg25),
    ] {
        let frames = rate as usize / 2;
        let samples = if channels == 1 {
            tone(440.0, frames, 0.5, rate)
        } else {
            interleave(&[tone(440.0, frames, 0.5, rate), tone(880.0, frames, 0.4, rate)])
        };
        let buffer = AudioBuffer::from_f32(&samples, channels, rate).expect("buffer");
        let bytes = build_mp3(&buffer, 192).expect("encode mp3");
        let parsed = walk_mp3_frames(&bytes).expect("walk mp3 frames");
        assert!(!parsed.is_empty());
        assert!(parsed.iter().all(|f| {
            f.layer == 3
                && f.version == expected_ver
                && f.sample_rate == rate
                && f.channels == channels
        }));
    }

    let surround = AudioBuffer::from_f32(&vec![0.1f32; 6 * 1024], 6, 48_000).unwrap();
    assert!(build_mp3(&surround, 192).is_err());

    let hi_rate = AudioBuffer::from_f32(&tone(440.0, 2048, 0.5, 96_000), 1, 96_000).unwrap();
    assert!(build_mp3(&hi_rate, 192).is_err());
}

// ---------------------------------------------------------------------------
// Pure-Rust FLAC & Ogg FLAC decoder, ringtone range checks, and MP3 Xing/Info
// ---------------------------------------------------------------------------

struct BitPacker {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitPacker {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn push_bits(&mut self, value: u64, count: u32) {
        for shift in (0..count).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.cur = (self.cur << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn push_signed(&mut self, value: i64, count: u32) {
        let mask = if count == 64 {
            u64::MAX
        } else {
            (1u64 << count) - 1
        };
        self.push_bits((value as u64) & mask, count);
    }

    fn push_rice_residual(&mut self, residual: i64, k: u32) {
        let folded: u64 = if residual >= 0 {
            (residual as u64) << 1
        } else {
            (((-residual - 1) as u64) << 1) | 1
        };
        let q = folded >> k;
        let r = if k > 0 { folded & ((1u64 << k) - 1) } else { 0 };
        for _ in 0..q {
            self.push_bits(0, 1);
        }
        self.push_bits(1, 1);
        if k > 0 {
            self.push_bits(r, k);
        }
    }

    fn finish_zero_aligned(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

fn test_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn test_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Build a synthetic RFC 9639 stereo FLAC stream exercising Mid-Side, Left-Side,
/// and Side-Right stereo decorrelation, FIXED (order 2), LPC (order 3), Rice
/// and Rice2 residual coding, escape partitions, and wasted bits-per-sample.
fn build_synthetic_all_modes_flac(left: &[i16], right: &[i16], sample_rate: u32) -> Vec<u8> {
    assert_eq!(left.len(), right.len());
    let total = left.len();
    assert_eq!(total, 576); // 3 frames of 192 samples (bs_code = 1)

    let mut out = Vec::new();
    out.extend_from_slice(b"fLaC");
    // STREAMINFO (not last) + PADDING block (last)
    out.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
    let mut si = [0u8; 34];
    si[0..2].copy_from_slice(&192u16.to_be_bytes());
    si[2..4].copy_from_slice(&192u16.to_be_bytes());
    let packed: u32 = ((sample_rate & 0xF_FFFF) << 12) | (1 << 9) | (15 << 4);
    si[10..14].copy_from_slice(&packed.to_be_bytes());
    si[14..18].copy_from_slice(&(total as u32).to_be_bytes());
    // Zero MD5 (allowed by RFC 9639; MD5 verification is separately tested on build_flac).
    out.extend_from_slice(&si);
    // PADDING block (last, 8 zero bytes)
    out.extend_from_slice(&[0x81, 0x00, 0x00, 0x08]);
    out.extend_from_slice(&[0u8; 8]);

    // Frame 0 (0..192): Mid-Side (ch_code = 10), FIXED order 2 on Mid (Rice k=4),
    // FIXED order 1 on Side (17-bit, Rice2 k=5).
    {
        let mut frame = vec![0xFF, 0xF8, 0x1A, (10 << 4) | (0b100 << 1), 0x00];
        let c8 = test_crc8(&frame);
        frame.push(c8);

        let mut mid = [0i64; 192];
        let mut side = [0i64; 192];
        for i in 0..192 {
            let l = i64::from(left[i]);
            let r = i64::from(right[i]);
            mid[i] = (l + r) >> 1;
            side[i] = l - r;
        }

        let mut bp = BitPacker::new();
        // Subframe 0 (Mid, 16-bit): FIXED order 2, wasted=0
        bp.push_bits(0, 1);
        bp.push_bits(8 + 2, 6);
        bp.push_bits(0, 1);
        bp.push_signed(mid[0], 16);
        bp.push_signed(mid[1], 16);
        bp.push_bits(0, 2); // Rice (4-bit param)
        bp.push_bits(1, 4); // partition_order = 1 (2 partitions of 96)
        bp.push_bits(6, 4); // partition 0 rice_param = 6
        for i in 2..96 {
            let pred = 2 * mid[i - 1] - mid[i - 2];
            bp.push_rice_residual(mid[i] - pred, 6);
        }
        bp.push_bits(0x0F, 4); // partition 1: escape partition!
        bp.push_bits(16, 5); // 16-bit raw signed residuals
        for i in 96..192 {
            let pred = 2 * mid[i - 1] - mid[i - 2];
            bp.push_signed(mid[i] - pred, 16);
        }

        // Subframe 1 (Side, 17-bit!): FIXED order 1, wasted=0, Rice2 (5-bit param)
        bp.push_bits(0, 1);
        bp.push_bits(8 + 1, 6);
        bp.push_bits(0, 1);
        bp.push_signed(side[0], 17);
        bp.push_bits(1, 2); // Rice2 (5-bit param)
        bp.push_bits(0, 4); // partition_order = 0
        bp.push_bits(7, 5); // rice_param = 7
        for i in 1..192 {
            bp.push_rice_residual(side[i] - side[i - 1], 7);
        }

        frame.extend_from_slice(&bp.finish_zero_aligned());
        let c16 = test_crc16(&frame);
        frame.extend_from_slice(&c16.to_be_bytes());
        out.extend_from_slice(&frame);
    }

    // Frame 1 (192..384): Left-Side (ch_code = 8), LPC order 2 on Left, VERBATIM on Side (17-bit).
    {
        let mut frame = vec![0xFF, 0xF8, 0x1A, (8 << 4) | (0b100 << 1), 0x01];
        let c8 = test_crc8(&frame);
        frame.push(c8);

        let l_slice = &left[192..384];
        let r_slice = &right[192..384];
        let mut bp = BitPacker::new();
        // Subframe 0 (Left, 16-bit): LPC order 2 (type = 32 + 1 = 33), coeff_prec = 5 bits (code 4),
        // shift = 2, coeffs = [6, -2] => pred = (6*s[i-1] - 2*s[i-2]) >> 2.
        bp.push_bits(0, 1);
        bp.push_bits(33, 6);
        bp.push_bits(0, 1);
        bp.push_signed(i64::from(l_slice[0]), 16);
        bp.push_signed(i64::from(l_slice[1]), 16);
        bp.push_bits(4, 4); // prec = 5 bits
        bp.push_signed(2, 5); // qlp_shift = 2
        bp.push_signed(6, 5); // coeff[0]
        bp.push_signed(-2, 5); // coeff[1]
        bp.push_bits(0, 2); // Rice
        bp.push_bits(0, 4); // partition_order = 0
        bp.push_bits(8, 4); // rice_param = 8
        for i in 2..192 {
            let pred = (6 * i64::from(l_slice[i - 1]) - 2 * i64::from(l_slice[i - 2])) >> 2;
            bp.push_rice_residual(i64::from(l_slice[i]) - pred, 8);
        }

        // Subframe 1 (Side, 17-bit): VERBATIM
        bp.push_bits(0, 1);
        bp.push_bits(1, 6);
        bp.push_bits(0, 1);
        for i in 0..192 {
            let side = i64::from(l_slice[i]) - i64::from(r_slice[i]);
            bp.push_signed(side, 17);
        }

        frame.extend_from_slice(&bp.finish_zero_aligned());
        let c16 = test_crc16(&frame);
        frame.extend_from_slice(&c16.to_be_bytes());
        out.extend_from_slice(&frame);
    }

    // Frame 2 (384..576): Side-Right (ch_code = 9), wasted_bits = 2 on Right when even*4,
    // VERBATIM on Side (17-bit), VERBATIM with wasted_bits on Right.
    {
        let mut frame = vec![0xFF, 0xF8, 0x1A, (9 << 4) | (0b100 << 1), 0x02];
        let c8 = test_crc8(&frame);
        frame.push(c8);

        let l_slice = &left[384..576];
        let r_slice = &right[384..576];
        let mut bp = BitPacker::new();

        // Subframe 0 (Side, 17-bit): VERBATIM
        bp.push_bits(0, 1);
        bp.push_bits(1, 6);
        bp.push_bits(0, 1);
        for i in 0..192 {
            bp.push_signed(i64::from(l_slice[i]) - i64::from(r_slice[i]), 17);
        }

        // Subframe 1 (Right, 16-bit): all samples in 384..576 chosen as multiples of 4 => wasted_bits = 2!
        bp.push_bits(0, 1);
        bp.push_bits(1, 6);
        bp.push_bits(1, 1); // has_wasted = 1
        bp.push_bits(0, 1); // 1 zero bit + terminating 1 bit => wasted = 2
        bp.push_bits(1, 1);
        for i in 0..192 {
            assert_eq!(r_slice[i] & 0x03, 0);
            bp.push_signed(i64::from(r_slice[i] >> 2), 14);
        }

        frame.extend_from_slice(&bp.finish_zero_aligned());
        let c16 = test_crc16(&frame);
        frame.extend_from_slice(&c16.to_be_bytes());
        out.extend_from_slice(&frame);
    }

    out
}

#[test]
fn flac_and_ogg_flac_decoder_roundtrips_all_modes_and_verifies_integrity() {
    // 1. Lossless round-trip for 16-bit mono/stereo/6ch and 24-bit stereo across native FLAC & Ogg FLAC.
    let pcm16: Vec<i16> = (0..4096)
        .map(|i| (((i as f64 * 0.13).sin() * 28_000.0).round()) as i16)
        .collect();
    let buf16 = AudioBuffer::from_i16(&pcm16, 2, 44_100).unwrap();
    let flac16 = build_flac(&buf16).unwrap();
    let ogg16 = build_ogg_flac(&buf16).unwrap();
    assert!(looks_like_flac(&flac16));
    assert!(looks_like_flac(&ogg16));
    assert!(!looks_like_flac(b"RIFF____WAVE"));

    let dec_flac16 = decode_flac(&flac16).unwrap();
    let dec_ogg16 = decode_flac(&ogg16).unwrap();
    assert_eq!(dec_flac16.to_i16(), pcm16);
    assert_eq!(dec_ogg16.to_i16(), pcm16);

    let pcm24: Vec<i32> = (0..3000)
        .map(|i| (((i as f64 * 0.07).cos() * 7_500_000.0).round()) as i32)
        .collect();
    let buf24 = AudioBuffer::from_i24(&pcm24, 2, 48_000).unwrap();
    let flac24 = build_flac(&buf24).unwrap();
    let ogg24 = build_ogg_flac(&buf24).unwrap();
    assert_eq!(decode_flac(&flac24).unwrap().to_i24(), pcm24);
    assert_eq!(decode_flac(&ogg24).unwrap().to_i24(), pcm24);

    // 6-channel surround round-trip + disk read_flac.
    let pcm6: Vec<i16> = (0..(6 * 1500))
        .map(|i| ((i as i32 * 97) % 30_000 - 15_000) as i16)
        .collect();
    let buf6 = AudioBuffer::from_i16(&pcm6, 6, 48_000).unwrap();
    let tmp = std::env::temp_dir().join(format!("waveform-flac-dec-{}", std::process::id()));
    std::fs::create_dir_all(&tmp).unwrap();
    let flac6_path = tmp.join("surround.flac");
    let ogg6_path = tmp.join("surround.ogg");
    write_flac(&flac6_path, &buf6).unwrap();
    write_ogg_flac(&ogg6_path, &buf6).unwrap();
    assert_eq!(read_flac(&flac6_path).unwrap().to_i16(), pcm6);
    assert_eq!(read_flac(&ogg6_path).unwrap().to_i16(), pcm6);
    let _ = std::fs::remove_dir_all(&tmp);

    // 2. Leading ID3v2 tag before fLaC stream marker.
    let mut id3_prefixed = vec![b'I', b'D', b'3', 4, 0, 0, 0, 0, 0, 16];
    id3_prefixed.extend_from_slice(&[0u8; 16]);
    id3_prefixed.extend_from_slice(&flac16);
    assert!(looks_like_flac(&id3_prefixed));
    assert_eq!(decode_flac(&id3_prefixed).unwrap().to_i16(), pcm16);

    // 3. Synthetic all-modes stream: Mid-Side (odd sums!), Left-Side, Side-Right,
    // FIXED, LPC, Rice, Rice2, escape partition, wasted bits-per-sample, and PADDING metadata.
    let mut left = Vec::with_capacity(576);
    let mut right = Vec::with_capacity(576);
    for i in 0..576 {
        let l = (((i as f64 * 0.19).sin() * 20_000.0).round() as i16).wrapping_add((i & 1) as i16);
        let mut r = ((i as f64 * 0.11).cos() * 18_000.0).round() as i16;
        if i >= 384 {
            r &= !0x03; // multiple of 4 for wasted_bits = 2 in frame 2
        }
        left.push(l);
        right.push(r);
    }
    let synthetic = build_synthetic_all_modes_flac(&left, &right, 48_000);
    let decoded_syn = decode_flac(&synthetic).unwrap();
    assert_eq!(decoded_syn.sample_rate(), 48_000);
    assert_eq!(decoded_syn.channels(), 2);
    assert_eq!(decoded_syn.frames(), 576);
    let syn_i16 = decoded_syn.to_i16();
    for i in 0..576 {
        assert_eq!(syn_i16[i * 2], left[i], "left mismatch at sample {i}");
        assert_eq!(syn_i16[i * 2 + 1], right[i], "right mismatch at sample {i}");
    }

    // 4. Integrity failures: corrupt STREAMINFO MD5, corrupt frame CRC-16, corrupt Ogg CRC-32.
    let mut bad_md5 = flac16.clone();
    bad_md5[30] ^= 0xFF;
    assert!(decode_flac(&bad_md5).unwrap_err().contains("MD5"));

    let mut bad_crc16 = flac16.clone();
    let last_idx = bad_crc16.len() - 1;
    bad_crc16[last_idx] ^= 0x01;
    assert!(decode_flac(&bad_crc16).unwrap_err().contains("CRC-16"));

    let mut bad_ogg = ogg16.clone();
    bad_ogg[22] ^= 0xFF;
    assert!(decode_flac(&bad_ogg).unwrap_err().contains("CRC-32"));
}

#[test]
fn ringtone_refuses_explicit_out_of_range_window_on_pcm_and_mp3() {
    // 6-second PCM buffer at 48 kHz
    let samples = tone(440.0, RATE as usize * 6, 0.5, RATE);
    let buffer = AudioBuffer::from_f32(&samples, 1, RATE).unwrap();

    // Explicit start_seconds: 5, ringtone_seconds: 3 (5..8s on 6s source) must error, never clamp to 1s.
    let err = choose_ringtone_window(
        &buffer,
        &RingtoneSettings {
            target_duration: Duration::from_secs(3),
            start: Some(Duration::from_secs(5)),
        },
    )
    .unwrap_err();
    assert!(err.contains("exceeds"), "{err}");

    // Exact boundary 3..6s on 6s source succeeds cleanly with 3s window.
    let exact = choose_ringtone_window(
        &buffer,
        &RingtoneSettings {
            target_duration: Duration::from_secs(3),
            start: Some(Duration::from_secs(3)),
        },
    )
    .unwrap();
    assert_eq!(exact.start_frame, RATE as u64 * 3);
    assert_eq!(exact.frames, RATE as u64 * 3);

    // 6-second MP3 stream (~230 frames at 44.1 kHz, 1152 samples/frame = ~6.008 s)
    let mp3 = build_mp3(
        &AudioBuffer::from_f32(&tone(440.0, 44_100 * 6, 0.5, 44_100), 1, 44_100).unwrap(),
        128,
    )
    .unwrap();
    let mp3_err = cut_ringtone(
        &mp3,
        &RingtoneSettings {
            target_duration: Duration::from_secs(3),
            start: Some(Duration::from_secs(5)),
        },
    )
    .unwrap_err();
    assert!(mp3_err.contains("exceeds"), "{mp3_err}");
}

#[test]
fn mp3_slicing_strips_cbr_info_and_rewrites_vbr_xing_header_frames() {
    // Build a 10-frame CBR stream prefixed with an Info header frame claiming 999 frames.
    let make_mp3_frame = |bitrate_idx: u32, fill: u8| -> Vec<u8> {
        let bitrates = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
        let bps = bitrates[bitrate_idx as usize] * 1000;
        let len = (144 * bps / 44_100) as usize;
        let hdr: u32 = 0xFFE0_0000 | (0b11 << 19) | (0b01 << 17) | (1 << 16) | (bitrate_idx << 12);
        let mut f = vec![fill; len];
        f[0..4].copy_from_slice(&hdr.to_be_bytes());
        f
    };

    let mut info_hdr = make_mp3_frame(9, 0);
    info_hdr[36..40].copy_from_slice(b"Info");
    info_hdr[40..44].copy_from_slice(&0x0000_0003u32.to_be_bytes());
    info_hdr[44..48].copy_from_slice(&999u32.to_be_bytes());
    info_hdr[48..52].copy_from_slice(&999_999u32.to_be_bytes());
    let parsed_info = parse_mp3_frame(&info_hdr, 0).unwrap();
    assert!(is_mp3_xing_or_vbri_frame(&info_hdr, &parsed_info));

    let mut cbr_stream = info_hdr.clone();
    for i in 0..10 {
        cbr_stream.extend_from_slice(&make_mp3_frame(9, (i + 1) as u8));
    }
    // Slice first 4 audio frames (~100 ms): Info frame must be stripped completely.
    let cbr_cut = slice_mp3_frames(&cbr_stream, Duration::ZERO, Duration::from_millis(100)).unwrap();
    assert_eq!(cbr_cut.frames, 4);
    let cbr_out_frames = walk_mp3_frames(&cbr_cut.bytes).unwrap();
    assert_eq!(cbr_out_frames.len(), 4);
    assert!(!is_mp3_xing_or_vbri_frame(&cbr_cut.bytes, &cbr_out_frames[0]));

    // Build a VBR stream prefixed with a Xing header frame claiming 999 frames.
    let mut xing_hdr = make_mp3_frame(9, 0);
    xing_hdr[36..40].copy_from_slice(b"Xing");
    xing_hdr[40..44].copy_from_slice(&0x0000_0003u32.to_be_bytes());
    xing_hdr[44..48].copy_from_slice(&999u32.to_be_bytes());
    let mut vbr_stream = xing_hdr;
    for i in 0..10 {
        let br_idx = if i % 2 == 0 { 9 } else { 11 }; // 128 kbps and 192 kbps
        vbr_stream.extend_from_slice(&make_mp3_frame(br_idx, (i + 1) as u8));
    }
    let vbr_cut = slice_mp3_frames(&vbr_stream, Duration::ZERO, Duration::from_millis(100)).unwrap();
    assert_eq!(vbr_cut.frames, 4);
    let vbr_out_frames = walk_mp3_frames(&vbr_cut.bytes).unwrap();
    assert_eq!(vbr_out_frames.len(), 5); // 1 rewritten Xing header + 4 VBR audio frames
    assert!(is_mp3_xing_or_vbri_frame(&vbr_cut.bytes, &vbr_out_frames[0]));
    let rewritten_count = u32::from_be_bytes(vbr_cut.bytes[44..48].try_into().unwrap());
    let rewritten_bytes = u32::from_be_bytes(vbr_cut.bytes[48..52].try_into().unwrap());
    assert_eq!(rewritten_count, 4);
    assert_eq!(rewritten_bytes as usize, vbr_cut.bytes.len());
}
