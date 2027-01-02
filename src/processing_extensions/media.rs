//! Streaming picture and sound containers for processing extension runs.
//!
//! A picture sequence is stored as an ASCII header line followed by raw RGBA8
//! frames, so a frame can be inspected, streamed, or passed into another run
//! without codec overhead. Sound is the RIFF/RF64 WAVE container the rest of
//! the product reads and writes. Both paths stream through fixed-size,
//! memory-budgeted buffers backed by RAII [`HostMemoryLease`] reservations and
//! stage output to a sibling temporary file so failures never leave partial
//! files or leaked leases behind.

use super::R;
use crate::memory_budget::{self, HostMemoryLease};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// The magic a picture sequence file starts with.
pub const FRAME_MAGIC: &[u8] = b"DISCRGBA";

/// Upper bound on an ASCII picture header line so malformed input without a
/// newline cannot force unbounded header allocation.
const MAX_HEADER_BYTES: usize = 256;

/// Minimum buffered I/O capacity (4 KiB) used when shrinking under tight
/// memory headroom.
pub const MIN_IO_BUFFER_BYTES: usize = 4 << 10;

static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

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

/// Allocates a unique sibling temporary path beside `target` so atomic output
/// staging works even when `source` and `target` name the same file.
fn create_staging_file(target: &Path, key: &str) -> R<(PathBuf, File)> {
    let parent = match target.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let stem = target
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("output");
    let pid = std::process::id();
    for _ in 0..64 {
        let seq = STAGING_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".disc-ext-tmp-{pid}-{seq}-{stem}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "Create staging {key} {}: {error}",
                    candidate.display()
                ))
            }
        }
    }
    Err(format!(
        "Could not allocate a unique staging path for {}",
        target.display()
    ))
}

/// Replaces `target` with `staging`, handling Windows overwrite semantics.
fn commit_staging(staging: &Path, target: &Path, overwrite: bool, key: &str) -> R<()> {
    match fs::rename(staging, target) {
        Ok(()) => Ok(()),
        Err(error) => {
            #[cfg(windows)]
            if overwrite {
                let _ = fs::remove_file(target);
                if fs::rename(staging, target).is_ok() {
                    return Ok(());
                }
            }
            let _ = overwrite;
            Err(format!("Write {key} {}: {error}", target.display()))
        }
    }
}

/// Reserves a bounded buffered-I/O lease through the shared R16 memory ledger.
pub fn reserve_io_buffer(preferred_bytes: usize) -> R<(HostMemoryLease, usize)> {
    let preferred = preferred_bytes.max(MIN_IO_BUFFER_BYTES) as u64;
    let min_bytes = MIN_IO_BUFFER_BYTES as u64;
    let (lease, granted) =
        memory_budget::reserve_host_chunk(preferred, min_bytes, MIN_IO_BUFFER_BYTES as u64, 0)?;
    Ok((lease, usize::try_from(granted).unwrap_or(MIN_IO_BUFFER_BYTES)))
}

/// Streaming reader for a `DISCRGBA` or headerless raw RGBA8 picture sequence.
pub struct FrameReader {
    reader: BufReader<File>,
    pub width: u32,
    pub height: u32,
    pub frame_bytes: usize,
    pub total_frames: usize,
    data_offset: u64,
    next_frame: usize,
    _io_lease: HostMemoryLease,
}

impl FrameReader {
    /// Opens a picture sequence and parses only its header without reading
    /// frame pixels into memory.
    pub fn open(
        path: &Path,
        fallback_width: u32,
        fallback_height: u32,
        preferred_io_bytes: usize,
    ) -> R<Self> {
        let mut file =
            File::open(path).map_err(|error| format!("Read {}: {error}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|error| format!("Inspect {}: {error}", path.display()))?
            .len();

        let mut magic = [0u8; 8];
        let mut magic_read = 0usize;
        while magic_read < FRAME_MAGIC.len() {
            let n = file
                .read(&mut magic[magic_read..])
                .map_err(|error| format!("Read {}: {error}", path.display()))?;
            if n == 0 {
                break;
            }
            magic_read += n;
        }

        let (width, height, data_offset) =
            if magic_read == FRAME_MAGIC.len() && &magic == FRAME_MAGIC {
                let mut line = Vec::with_capacity(64);
                let mut byte = [0u8; 1];
                let mut terminated = false;
                while line.len() < MAX_HEADER_BYTES {
                    let n = file
                        .read(&mut byte)
                        .map_err(|error| format!("Read {}: {error}", path.display()))?;
                    if n == 0 {
                        break;
                    }
                    if byte[0] == b'\n' {
                        terminated = true;
                        break;
                    }
                    line.push(byte[0]);
                }
                if !terminated {
                    return Err(format!("{} carries an unterminated header", path.display()));
                }
                let header = std::str::from_utf8(&line)
                    .map_err(|_| format!("{} carries a non-UTF-8 header", path.display()))?;
                let mut fields = header.split_whitespace();
                let width: u32 = fields
                    .next()
                    .and_then(|value| value.parse().ok())
                    .ok_or_else(|| format!("{} carries a malformed header", path.display()))?;
                let height: u32 = fields
                    .next()
                    .and_then(|value| value.parse().ok())
                    .ok_or_else(|| format!("{} carries a malformed header", path.display()))?;
                let offset = file
                    .stream_position()
                    .map_err(|error| format!("Read {}: {error}", path.display()))?;
                (width, height, offset)
            } else {
                if fallback_width == 0 || fallback_height == 0 {
                    return Err(format!(
                        "{} carries no geometry header, so provide width and height",
                        path.display()
                    ));
                }
                file.seek(SeekFrom::Start(0))
                    .map_err(|error| format!("Read {}: {error}", path.display()))?;
                (fallback_width, fallback_height, 0u64)
            };

        let frame_bytes = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(height).ok()?))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| format!("{} describes an oversized picture", path.display()))?;
        if frame_bytes == 0 {
            return Err(format!("{} describes an empty picture", path.display()));
        }
        let body_bytes = file_len.saturating_sub(data_offset);
        let frame_bytes_u64 = frame_bytes as u64;
        if body_bytes % frame_bytes_u64 != 0 {
            return Err(format!(
                "{} holds {} bytes, which is not a whole number of {}x{} RGBA8 frames",
                path.display(),
                body_bytes,
                width,
                height
            ));
        }
        let total_frames = usize::try_from(body_bytes / frame_bytes_u64)
            .map_err(|_| format!("{} holds more frames than addressable memory", path.display()))?;
        let (io_lease, io_cap) = reserve_io_buffer(preferred_io_bytes)?;
        Ok(Self {
            reader: BufReader::with_capacity(io_cap, file),
            width,
            height,
            frame_bytes,
            total_frames,
            data_offset,
            next_frame: 0,
            _io_lease: io_lease,
        })
    }

    /// Returns the number of host bytes currently leased by this reader.
    pub fn leased_bytes(&self) -> u64 {
        self._io_lease.bytes()
    }

    /// Seeks the stream to frame `index`, used when falling back to reading
    /// source frames after a frame-source generator faults.
    pub fn seek_frame(&mut self, index: usize) -> R<()> {
        if index == self.next_frame {
            return Ok(());
        }
        let offset = self
            .data_offset
            .checked_add((index as u64).saturating_mul(self.frame_bytes as u64))
            .ok_or("Picture stream offset overflow")?;
        self.reader
            .seek(SeekFrom::Start(offset))
            .map_err(|error| format!("Seek picture stream: {error}"))?;
        self.next_frame = index;
        Ok(())
    }

    /// Reads up to `count` frames into `buffers`, reusing any already-allocated
    /// frame slots. Returns the number of frames read.
    pub fn read_batch(&mut self, count: usize, buffers: &mut Vec<Vec<u8>>) -> R<usize> {
        let available = self.total_frames.saturating_sub(self.next_frame);
        let to_read = count.min(available);
        while buffers.len() < to_read {
            let mut slot = Vec::new();
            slot.try_reserve_exact(self.frame_bytes)
                .map_err(|error| format!("Allocate picture frame buffer: {error}"))?;
            slot.resize(self.frame_bytes, 0);
            buffers.push(slot);
        }
        buffers.truncate(to_read);
        for slot in buffers.iter_mut() {
            if slot.len() != self.frame_bytes {
                slot.resize(self.frame_bytes, 0);
            }
            self.reader
                .read_exact(slot)
                .map_err(|error| format!("Read picture frame: {error}"))?;
            self.next_frame += 1;
        }
        Ok(to_read)
    }
}

/// Streaming writer for a `DISCRGBA` picture sequence backed by an R16 memory
/// lease and atomic sibling temp-file staging.
pub struct FrameWriter {
    writer: Option<BufWriter<File>>,
    staging: PathBuf,
    target: PathBuf,
    overwrite: bool,
    committed: bool,
    _io_lease: HostMemoryLease,
}

impl FrameWriter {
    /// Creates a staged picture sequence writer and writes its geometry header.
    pub fn create(
        path: &Path,
        width: u32,
        height: u32,
        total_frames: usize,
        overwrite: bool,
        preferred_io_bytes: usize,
    ) -> R<Self> {
        refuse_existing(path, "output", overwrite)?;
        let (io_lease, io_cap) = reserve_io_buffer(preferred_io_bytes)?;
        let (staging, file) = create_staging_file(path, "output")?;
        let mut writer = BufWriter::with_capacity(io_cap, file);
        let header = format!(
            "{} {} {} {}\n",
            std::str::from_utf8(FRAME_MAGIC).unwrap_or("DISCRGBA"),
            width,
            height,
            total_frames
        );
        if let Err(error) = writer.write_all(header.as_bytes()) {
            drop(writer);
            let _ = fs::remove_file(&staging);
            return Err(format!("Write {}: {error}", path.display()));
        }
        Ok(Self {
            writer: Some(writer),
            staging,
            target: path.to_path_buf(),
            overwrite,
            committed: false,
            _io_lease: io_lease,
        })
    }

    /// Returns the number of host bytes currently leased by this writer.
    pub fn leased_bytes(&self) -> u64 {
        self._io_lease.bytes()
    }

    /// Streams one RGBA8 frame to the output buffer.
    pub fn write_frame(&mut self, frame: &[u8]) -> R<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| "Picture writer is already closed".to_string())?;
        writer
            .write_all(frame)
            .map_err(|error| format!("Write {}: {error}", self.target.display()))
    }

    /// Flushes the stream and atomically moves the staged file into place.
    pub fn finish(mut self) -> R<()> {
        if let Some(mut writer) = self.writer.take() {
            writer
                .flush()
                .map_err(|error| format!("Write {}: {error}", self.target.display()))?;
        }
        commit_staging(&self.staging, &self.target, self.overwrite, "output")?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for FrameWriter {
    fn drop(&mut self) {
        self.writer = None;
        if !self.committed {
            let _ = fs::remove_file(&self.staging);
        }
    }
}

/// Streaming RIFF/RF64 WAVE reader decoding chunks directly to `f32` samples
/// in `[-1.0, 1.0]` without materializing the complete file in memory.
pub struct WaveReader {
    reader: BufReader<File>,
    pub sample_rate: u32,
    pub channels: u16,
    pub total_frames: usize,
    pub input_frame_bytes: usize,
    code: u16,
    bits: u16,
    remaining_frames: usize,
    _io_lease: HostMemoryLease,
}

impl WaveReader {
    /// Opens a WAVE file and inspects only its container layout without loading
    /// audio sample data into memory.
    pub fn open(path: &Path, preferred_io_bytes: usize) -> R<Self> {
        let mut file =
            File::open(path).map_err(|error| format!("Read {}: {error}", path.display()))?;
        let layout = crate::media_pipeline::containers::read_wav_layout(&mut file)
            .map_err(|error| format!("Read {}: {error}", path.display()))?;
        file.seek(SeekFrom::Start(layout.data_off as u64))
            .map_err(|error| format!("Read {}: {error}", path.display()))?;
        let (io_lease, io_cap) = reserve_io_buffer(preferred_io_bytes)?;
        Ok(Self {
            reader: BufReader::with_capacity(io_cap, file),
            sample_rate: layout.rate,
            channels: layout.channels,
            total_frames: layout.total_frames,
            input_frame_bytes: layout.frame_bytes,
            code: layout.code,
            bits: layout.bits,
            remaining_frames: layout.total_frames,
            _io_lease: io_lease,
        })
    }

    /// Returns the number of host bytes currently leased by this reader.
    pub fn leased_bytes(&self) -> u64 {
        self._io_lease.bytes()
    }

    /// Reads up to `max_frames` frames into `raw_scratch` and decodes them into
    /// `out_f32`, reusing both buffers across calls.
    pub fn read_frames_f32(
        &mut self,
        max_frames: usize,
        raw_scratch: &mut Vec<u8>,
        out_f32: &mut Vec<f32>,
    ) -> R<usize> {
        let to_read = max_frames.min(self.remaining_frames);
        if to_read == 0 {
            out_f32.clear();
            return Ok(0);
        }
        let byte_len = to_read
            .checked_mul(self.input_frame_bytes)
            .ok_or("Audio chunk byte size overflow")?;
        if raw_scratch.len() < byte_len {
            raw_scratch
                .try_reserve(byte_len - raw_scratch.len())
                .map_err(|error| format!("Allocate audio input buffer: {error}"))?;
        }
        raw_scratch.resize(byte_len, 0);
        self.reader
            .read_exact(raw_scratch)
            .map_err(|error| format!("Read audio samples: {error}"))?;

        let sample_count = to_read
            .checked_mul(usize::from(self.channels).max(1))
            .ok_or("Audio sample count overflow")?;
        out_f32.clear();
        if out_f32.capacity() < sample_count {
            out_f32
                .try_reserve(sample_count - out_f32.capacity())
                .map_err(|error| format!("Allocate float audio buffer: {error}"))?;
        }
        match (self.code, self.bits) {
            (1, 8) => {
                for &b in raw_scratch.iter() {
                    out_f32.push(((i32::from(b) - 128) as f64 / 128.0) as f32);
                }
            }
            (1, 16) => {
                for chunk in raw_scratch.chunks_exact(2) {
                    let s = i16::from_le_bytes([chunk[0], chunk[1]]);
                    out_f32.push((f64::from(s) / 32_768.0) as f32);
                }
            }
            (1, 24) => {
                for chunk in raw_scratch.chunks_exact(3) {
                    let s = i32::from_le_bytes([0, chunk[0], chunk[1], chunk[2]]) >> 8;
                    out_f32.push((f64::from(s) / 8_388_608.0) as f32);
                }
            }
            (1, 32) => {
                for chunk in raw_scratch.chunks_exact(4) {
                    let s = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out_f32.push((f64::from(s) / 2_147_483_648.0) as f32);
                }
            }
            (3, 32) => {
                for chunk in raw_scratch.chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    out_f32.push(if v.is_finite() { v } else { 0.0 });
                }
            }
            (3, 64) => {
                for chunk in raw_scratch.chunks_exact(8) {
                    let v = f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ]);
                    out_f32.push(if v.is_finite() { v as f32 } else { 0.0 });
                }
            }
            (code, bits) => {
                return Err(format!(
                    "Unsupported WAV audio encoding: format tag {code}, {bits}-bit"
                ));
            }
        }
        self.remaining_frames -= to_read;
        Ok(to_read)
    }
}

/// Streaming 24-bit PCM RIFF/RF64 WAVE writer backed by an R16 memory lease
/// and atomic sibling temp-file staging.
pub struct WaveWriter {
    writer: Option<BufWriter<File>>,
    staging: PathBuf,
    target: PathBuf,
    overwrite: bool,
    data_bytes: u64,
    committed: bool,
    _io_lease: HostMemoryLease,
}

impl WaveWriter {
    /// Creates a staged 24-bit PCM WAVE writer and emits its RIFF (or RF64
    /// when exceeding 4 GiB) header upfront.
    pub fn create(
        path: &Path,
        sample_rate: u32,
        channels: u16,
        total_frames: usize,
        overwrite: bool,
        preferred_io_bytes: usize,
    ) -> R<Self> {
        refuse_existing(path, "audio output", overwrite)?;
        let (io_lease, io_cap) = reserve_io_buffer(preferred_io_bytes)?;
        let (staging, file) = create_staging_file(path, "audio output")?;
        let mut writer = BufWriter::with_capacity(io_cap, file);

        let bps: u16 = 24;
        let bytes_per_sample: u64 = 3;
        let total_samples = (total_frames as u64)
            .checked_mul(u64::from(channels))
            .ok_or("Audio output sample count overflow")?;
        let data_bytes = total_samples
            .checked_mul(bytes_per_sample)
            .ok_or("Audio output byte size overflow")?;
        let data_pad = data_bytes & 1;
        let block_align = channels.saturating_mul(bytes_per_sample as u16);
        let byte_rate = sample_rate
            .saturating_mul(u32::from(channels))
            .saturating_mul(bytes_per_sample as u32);

        let write_header = |w: &mut BufWriter<File>| -> std::io::Result<()> {
            if let Some(riff_size) = u32::try_from(
                36u64
                    .saturating_add(data_bytes)
                    .saturating_add(data_pad),
            )
            .ok()
            .filter(|_| data_bytes <= u64::from(u32::MAX))
            {
                w.write_all(b"RIFF")?;
                w.write_all(&riff_size.to_le_bytes())?;
                w.write_all(b"WAVEfmt ")?;
                w.write_all(&16u32.to_le_bytes())?;
                w.write_all(&1u16.to_le_bytes())?; // PCM
                w.write_all(&channels.to_le_bytes())?;
                w.write_all(&sample_rate.to_le_bytes())?;
                w.write_all(&byte_rate.to_le_bytes())?;
                w.write_all(&block_align.to_le_bytes())?;
                w.write_all(&bps.to_le_bytes())?;
                w.write_all(b"data")?;
                w.write_all(&(data_bytes as u32).to_le_bytes())?;
            } else {
                // EBU Tech 3306 RF64 header for audio streams exceeding 4 GiB.
                let rf64_size = 72u64
                    .saturating_add(data_bytes)
                    .saturating_add(data_pad);
                w.write_all(b"RF64")?;
                w.write_all(&u32::MAX.to_le_bytes())?;
                w.write_all(b"WAVE")?;
                w.write_all(b"ds64")?;
                w.write_all(&28u32.to_le_bytes())?;
                w.write_all(&rf64_size.to_le_bytes())?;
                w.write_all(&data_bytes.to_le_bytes())?;
                w.write_all(&(total_frames as u64).to_le_bytes())?;
                w.write_all(&0u32.to_le_bytes())?;
                w.write_all(b"fmt ")?;
                w.write_all(&16u32.to_le_bytes())?;
                w.write_all(&1u16.to_le_bytes())?;
                w.write_all(&channels.to_le_bytes())?;
                w.write_all(&sample_rate.to_le_bytes())?;
                w.write_all(&byte_rate.to_le_bytes())?;
                w.write_all(&block_align.to_le_bytes())?;
                w.write_all(&bps.to_le_bytes())?;
                w.write_all(b"data")?;
                w.write_all(&u32::MAX.to_le_bytes())?;
            }
            Ok(())
        };

        if let Err(error) = write_header(&mut writer) {
            drop(writer);
            let _ = fs::remove_file(&staging);
            return Err(format!("Write {}: {error}", path.display()));
        }

        Ok(Self {
            writer: Some(writer),
            staging,
            target: path.to_path_buf(),
            overwrite,
            data_bytes,
            committed: false,
            _io_lease: io_lease,
        })
    }

    /// Returns the number of host bytes currently leased by this writer.
    pub fn leased_bytes(&self) -> u64 {
        self._io_lease.bytes()
    }

    /// Quantizes `samples` (interleaved float32 in `[-1.0, 1.0]`) to 24-bit
    /// signed little-endian PCM into `encode_scratch` and streams to disk.
    pub fn write_frames_f32(&mut self, samples: &[f32], encode_scratch: &mut Vec<u8>) -> R<()> {
        let writer = self
            .writer
            .as_mut()
            .ok_or_else(|| "Audio writer is already closed".to_string())?;
        let needed = samples
            .len()
            .checked_mul(3)
            .ok_or("Audio encode buffer overflow")?;
        encode_scratch.clear();
        if encode_scratch.capacity() < needed {
            encode_scratch
                .try_reserve(needed - encode_scratch.capacity())
                .map_err(|error| format!("Allocate audio output buffer: {error}"))?;
        }
        // Full-scale float32 maps onto the signed 24-bit range [-2^23, 2^23 - 1].
        const SCALE: f64 = 8_388_608.0;
        for &sample in samples {
            let quantized = (f64::from(sample) * SCALE)
                .round()
                .clamp(-8_388_608.0, 8_388_607.0) as i32;
            encode_scratch.extend_from_slice(&quantized.to_le_bytes()[..3]);
        }
        writer
            .write_all(encode_scratch)
            .map_err(|error| format!("Write {}: {error}", self.target.display()))
    }

    /// Writes any RIFF even-byte padding, flushes, and atomically moves the
    /// staged file into place.
    pub fn finish(mut self) -> R<()> {
        if let Some(mut writer) = self.writer.take() {
            if (self.data_bytes & 1) == 1 {
                writer
                    .write_all(&[0u8])
                    .map_err(|error| format!("Write {}: {error}", self.target.display()))?;
            }
            writer
                .flush()
                .map_err(|error| format!("Write {}: {error}", self.target.display()))?;
        }
        commit_staging(&self.staging, &self.target, self.overwrite, "audio output")?;
        self.committed = true;
        Ok(())
    }
}

impl Drop for WaveWriter {
    fn drop(&mut self) {
        self.writer = None;
        if !self.committed {
            let _ = fs::remove_file(&self.staging);
        }
    }
}
