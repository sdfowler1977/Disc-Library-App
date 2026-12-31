//! The picture and sound containers a processing extension run reads and
//! writes.
//!
//! A picture sequence is stored as an ASCII header line followed by raw RGBA8
//! frames, so a frame a user installed an extension over can be inspected,
//! re-run or fed to another run without a codec in the way. Sound is the RIFF
//! WAVE container the rest of the product already reads and writes.

use super::R;
use std::fs;
use std::path::Path;

/// The magic a picture sequence file starts with.
pub const FRAME_MAGIC: &[u8] = b"DISCRGBA";

/// A decoded picture sequence.
pub struct FrameSequence {
    pub width: u32,
    pub height: u32,
    pub frames: Vec<Vec<u8>>,
}

impl FrameSequence {
    /// The number of bytes one frame occupies.
    pub fn frame_bytes(&self) -> usize {
        usize::try_from(self.width)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(self.height).unwrap_or(0))
            .saturating_mul(4)
    }

    /// The number of frames the sequence carries.
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    /// Whether the sequence carries no frames.
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }
}

/// Refuse an existing or symlinked destination unless overwriting is allowed.
pub fn refuse_existing(path: &Path, key: &str, overwrite: bool) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "The {key} {} is a symlink and cannot be overwritten",
                    path.display()
                ));
            }
            if !overwrite {
                return Err(format!(
                    "The {key} {} already exists; set overwrite to replace it",
                    path.display()
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("Inspect the {key} {}: {error}", path.display())),
    }
}

/// Reads a picture sequence, taking its geometry from the file header or from
/// the caller when the file carries no header.
pub fn read_frames(path: &Path, width: u32, height: u32) -> R<FrameSequence> {
    let bytes = fs::read(path).map_err(|error| format!("Read {}: {error}", path.display()))?;
    let (width, height, body) = if bytes.starts_with(FRAME_MAGIC) {
        let end = bytes[FRAME_MAGIC.len()..]
            .iter()
            .position(|byte| *byte == b'\n')
            .map(|offset| FRAME_MAGIC.len() + offset)
            .ok_or_else(|| format!("{} carries an unterminated header", path.display()))?;
        let header = std::str::from_utf8(&bytes[FRAME_MAGIC.len()..end])
            .map_err(|_| format!("{} carries a non-UTF-8 header", path.display()))?;
        let mut fields = header.split_whitespace();
        let width = fields
            .next()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| format!("{} carries a malformed header", path.display()))?;
        let height = fields
            .next()
            .and_then(|value| value.parse().ok())
            .ok_or_else(|| format!("{} carries a malformed header", path.display()))?;
        (width, height, &bytes[end + 1..])
    } else {
        if width == 0 || height == 0 {
            return Err(format!(
                "{} carries no geometry header, so provide width and height",
                path.display()
            ));
        }
        (width, height, &bytes[..])
    };
    let frame_bytes = usize::try_from(width)
        .unwrap_or(0)
        .saturating_mul(usize::try_from(height).unwrap_or(0))
        .saturating_mul(4);
    if frame_bytes == 0 {
        return Err(format!("{} describes an empty picture", path.display()));
    }
    if !body.len().is_multiple_of(frame_bytes) {
        return Err(format!(
            "{} holds {} bytes, which is not a whole number of {}x{} RGBA8 frames",
            path.display(),
            body.len(),
            width,
            height
        ));
    }
    Ok(FrameSequence {
        width,
        height,
        frames: body
            .chunks(frame_bytes)
            .map(|frame| frame.to_vec())
            .collect(),
    })
}

/// Writes a picture sequence with a geometry header.
pub fn write_frames(path: &Path, sequence: &FrameSequence, overwrite: bool) -> R<()> {
    refuse_existing(path, "output", overwrite)?;
    let mut bytes = Vec::with_capacity(FRAME_MAGIC.len() + 32 + sequence.frame_bytes() * sequence.len());
    bytes.extend_from_slice(FRAME_MAGIC);
    bytes.extend_from_slice(
        format!(
            "{} {} {}\n",
            sequence.width,
            sequence.height,
            sequence.len()
        )
        .as_bytes(),
    );
    for frame in &sequence.frames {
        bytes.extend_from_slice(frame);
    }
    fs::write(path, bytes).map_err(|error| format!("Write {}: {error}", path.display()))
}

/// A decoded sound block.
pub struct AudioBlock {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl AudioBlock {
    /// The number of frames the block carries.
    pub fn len(&self) -> usize {
        self.samples.len() / usize::from(self.channels).max(1)
    }

    /// Whether the block carries no samples.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

/// Reads a WAVE file as float32 samples in the closed interval -1.0 to 1.0.
pub fn read_audio(path: &Path) -> R<AudioBlock> {
    let (sample_rate, channels, bits, pcm) = crate::file_convert::read_wav(path)
        .map_err(|error| format!("Read {}: {error}", path.display()))?;
    let scale = f64::from(1u32 << (bits.saturating_sub(1).min(31))).max(1.0);
    Ok(AudioBlock {
        sample_rate,
        channels,
        samples: pcm.iter().map(|sample| (*sample as f64 / scale) as f32).collect(),
    })
}

/// Writes a WAVE file from float32 samples.
pub fn write_audio(path: &Path, block: &AudioBlock, overwrite: bool) -> R<()> {
    refuse_existing(path, "audio output", overwrite)?;
    // The file is written at 24 bits, so a full-scale sample must land on the
    // largest value that depth carries rather than on the 32-bit range, which
    // would saturate every loud sample and hide what an extension did.
    let scale = f64::from(1i32 << 23);
    let pcm: Vec<i32> = block
        .samples
        .iter()
        .map(|sample| (f64::from(*sample) * scale).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32)
        .collect();
    crate::file_convert::write_wav(path, block.sample_rate, block.channels, 24, &pcm)
        .map_err(|error| format!("Write {}: {error}", path.display()))
}