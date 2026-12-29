//! Streaming Motion JPEG 2000 (ISO/IEC 15444-3) MP4, MOV, and MJ2 muxer and demuxer.
//!
//! - Faststart layout (`ftyp` -> `moov` -> `mdat`) streamed via a sibling temporary
//!   payload file so long or high-resolution videos never exhaust memory.
//! - Automatically switches from 32-bit `stco` to 64-bit `co64` chunk offsets when
//!   file offsets exceed 4 GiB (no artificial file-size ceiling).
//! - Clean playback-only metadata: zero `creation_time`/`modification_time`, empty
//!   compressor string, no `udta`/`meta`/`©too`/`©xyz`, no watermarks or geodata.
//! - Demuxer reads `mjp2`, `mj2s`, `j2k `, and `mp4v` (JPEG 2000 OTI 0x6E) tracks
//!   and decodes `jp2c`-wrapped, full-JP2, or raw J2K frame payloads.

use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::codestream::{
    count_codestream_com_markers_stream, decode_codestream, encode_codestream,
    encode_codestream_with_stats, probe_codestream, probe_codestream_stream, ChannelRole,
    CodestreamEncodeParams, CodestreamExecStats, CodestreamInfo, ColorSpace, J2kImage,
};
use super::jp2::{
    build_jp2h_payload, decode_jp2_or_j2k_with_options, parse_boxes, parse_jp2h, write_box,
    Jp2HeaderInfo,
};
use super::{reserve_decode_memory, try_alloc_zeroed};

/// Container flavor for Motion JPEG 2000 video output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mjp2Container {
    /// ISO Base Media MP4 (`isom` + `mjp2`).
    Mp4,
    /// QuickTime MOV (`qt  `).
    Mov,
    /// ISO/IEC 15444-3 Motion JPEG 2000 (`mjp2`).
    Mj2,
}

impl Mjp2Container {
    pub fn from_extension(path: &Path) -> Self {
        match path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref()
        {
            Some("mov") => Self::Mov,
            Some("mj2") | Some("mjp2") => Self::Mj2,
            _ => Self::Mp4,
        }
    }

    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "mp4" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "mj2" | "mjp2" => Ok(Self::Mj2),
            _ => Err(format!(
                "unknown Motion JPEG 2000 container '{s}' (expected mp4, mov, or mj2)"
            )),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Mp4 => "mp4",
            Self::Mov => "mov",
            Self::Mj2 => "mj2",
        }
    }
}

/// Probe report for a Motion JPEG 2000 MP4 / MOV / MJ2 file.
#[derive(Clone, Debug)]
pub struct Mjp2ProbeInfo {
    pub major_brand: String,
    pub sample_entry_fourcc: String,
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub timescale: u32,
    pub duration_ticks: u64,
    pub fps_num: u32,
    pub fps_den: u32,
    pub jp2_header: Option<Jp2HeaderInfo>,
    pub first_frame: CodestreamInfo,
    pub has_provenance: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FrameComponentSignature {
    bit_depth: u8,
    signed: bool,
    xrsiz: usize,
    yrsiz: usize,
    role: ChannelRole,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FrameSignature {
    width: u32,
    height: u32,
    color_space: ColorSpace,
    components: Vec<FrameComponentSignature>,
}

impl FrameSignature {
    fn from_image(image: &J2kImage) -> Self {
        Self {
            width: image.width as u32,
            height: image.height as u32,
            color_space: image.color_space.clone(),
            components: image
                .components
                .iter()
                .map(|c| FrameComponentSignature {
                    bit_depth: c.bit_depth,
                    signed: c.signed,
                    xrsiz: c.xrsiz,
                    yrsiz: c.yrsiz,
                    role: c.role,
                })
                .collect(),
        }
    }

    fn verify_matches_image(&self, image: &J2kImage, frame_idx: usize) -> Result<(), String> {
        if image.width as u32 != self.width || image.height as u32 != self.height {
            return Err(format!(
                "Motion JPEG 2000 frame {frame_idx} dimensions {}x{} do not match track dimensions {}x{}",
                image.width, image.height, self.width, self.height
            ));
        }
        if image.components.len() != self.components.len() {
            return Err(format!(
                "Motion JPEG 2000 frame {frame_idx} has {} component(s), but track expects {}",
                image.components.len(),
                self.components.len()
            ));
        }
        if image.color_space != self.color_space {
            return Err(format!(
                "Motion JPEG 2000 frame {frame_idx} color space '{}' does not match track color space '{}'",
                image.color_space.as_str(),
                self.color_space.as_str()
            ));
        }
        for (c, (got, exp)) in image
            .components
            .iter()
            .zip(self.components.iter())
            .enumerate()
        {
            if got.bit_depth != exp.bit_depth
                || got.signed != exp.signed
                || got.xrsiz != exp.xrsiz
                || got.yrsiz != exp.yrsiz
                || got.role != exp.role
            {
                return Err(format!(
                    "Motion JPEG 2000 frame {frame_idx} component {c} metadata (depth={} signed={} sub={}x{} role={:?}) does not match track metadata (depth={} signed={} sub={}x{} role={:?})",
                    got.bit_depth,
                    got.signed,
                    got.xrsiz,
                    got.yrsiz,
                    got.role,
                    exp.bit_depth,
                    exp.signed,
                    exp.xrsiz,
                    exp.yrsiz,
                    exp.role
                ));
            }
        }
        Ok(())
    }

    fn verify_matches_codestream(
        &self,
        cs: &CodestreamInfo,
        frame_idx: usize,
    ) -> Result<(), String> {
        if cs.width as u32 != self.width || cs.height as u32 != self.height {
            return Err(format!(
                "Motion JPEG 2000 frame {frame_idx} codestream dimensions {}x{} do not match track dimensions {}x{}",
                cs.width, cs.height, self.width, self.height
            ));
        }
        if cs.components.len() != self.components.len() {
            return Err(format!(
                "Motion JPEG 2000 frame {frame_idx} codestream has {} component(s), but track expects {}",
                cs.components.len(),
                self.components.len()
            ));
        }
        for (c, (got, exp)) in cs.components.iter().zip(self.components.iter()).enumerate() {
            if got.bit_depth != exp.bit_depth
                || got.signed != exp.signed
                || got.xrsiz != exp.xrsiz
                || got.yrsiz != exp.yrsiz
            {
                return Err(format!(
                    "Motion JPEG 2000 frame {frame_idx} codestream component {c} (depth={} signed={} sub={}x{}) does not match track (depth={} signed={} sub={}x{})",
                    got.bit_depth,
                    got.signed,
                    got.xrsiz,
                    got.yrsiz,
                    exp.bit_depth,
                    exp.signed,
                    exp.xrsiz,
                    exp.yrsiz
                ));
            }
        }
        Ok(())
    }
}

/// Verifies that `frame` shares identical Motion JPEG 2000 track metadata
/// (dimensions, component count, per-component bit depth, signedness,
/// subsampling, channel roles/alpha, and color space) with `reference`.
pub(crate) fn validate_frame_metadata_compatible(
    reference: &J2kImage,
    frame: &J2kImage,
    frame_idx: usize,
) -> Result<(), String> {
    FrameSignature::from_image(reference).verify_matches_image(frame, frame_idx)
}

/// Streaming Motion JPEG 2000 writer (faststart `ftyp -> moov -> mdat`).
pub struct Mjp2Writer {
    output_path: PathBuf,
    scratch_path: PathBuf,
    scratch: Option<BufWriter<File>>,
    io_buffer_bytes: usize,
    container: Mjp2Container,
    fps_num: u32,
    fps_den: u32,
    width: u32,
    height: u32,
    has_alpha: bool,
    frame_sig: Option<FrameSignature>,
    jp2h_payload: Vec<u8>,
    sample_sizes: Vec<u32>,
    sample_offsets_rel: Vec<u64>,
    payload_bytes: u64,
    finished: bool,
}

impl Mjp2Writer {
    /// Creates a new streaming Motion JPEG 2000 writer targeting `output_path`
    /// with the default 256 KiB I/O buffer.
    pub fn create(
        output_path: &Path,
        container: Mjp2Container,
        fps_num: u32,
        fps_den: u32,
    ) -> Result<Self, String> {
        Self::create_with_buffer_size(output_path, container, fps_num, fps_den, 256 * 1024)
    }

    /// Creates a new streaming Motion JPEG 2000 writer targeting `output_path`
    /// with an explicit I/O buffer size derived from the active resource mode.
    pub fn create_with_buffer_size(
        output_path: &Path,
        container: Mjp2Container,
        fps_num: u32,
        fps_den: u32,
        io_buffer_bytes: usize,
    ) -> Result<Self, String> {
        if fps_num == 0 || fps_den == 0 {
            return Err("frame rate numerator and denominator must be positive".into());
        }
        if let Some(parent) = output_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("cannot create output directory: {e}"))?;
            }
        }
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let scratch_name = format!(".mjp2-stream-{}-{stamp}.tmp", std::process::id());
        let scratch_path = output_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join(scratch_name);
        let file = OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&scratch_path)
            .map_err(|e| format!("cannot create Motion JPEG 2000 scratch file: {e}"))?;
        let buf_cap = io_buffer_bytes.max(64 * 1024);

        Ok(Self {
            output_path: output_path.to_path_buf(),
            scratch_path,
            scratch: Some(BufWriter::with_capacity(buf_cap, file)),
            io_buffer_bytes: buf_cap,
            container,
            fps_num,
            fps_den,
            width: 0,
            height: 0,
            has_alpha: false,
            frame_sig: None,
            jp2h_payload: Vec::new(),
            sample_sizes: Vec::new(),
            sample_offsets_rel: Vec::new(),
            payload_bytes: 0,
            finished: false,
        })
    }

    /// Appends one pre-encoded raw J2K codestream frame (with sample metadata
    /// derived from `template_image` on the first frame and verified strictly
    /// against both `template_image` and the codestream SIZ header on every frame).
    pub fn write_encoded_frame(
        &mut self,
        template_image: &J2kImage,
        codestream: &[u8],
    ) -> Result<(), String> {
        template_image.validate()?;
        let frame_idx = self.sample_sizes.len();
        let cs_info = probe_codestream(codestream)?;
        if let Some(ref sig) = self.frame_sig {
            sig.verify_matches_image(template_image, frame_idx)?;
            sig.verify_matches_codestream(&cs_info, frame_idx)?;
        } else {
            let sig = FrameSignature::from_image(template_image);
            sig.verify_matches_codestream(&cs_info, 0)?;
            self.width = sig.width;
            self.height = sig.height;
            self.has_alpha = template_image.has_alpha();
            self.jp2h_payload = build_jp2h_payload(template_image);
            self.frame_sig = Some(sig);
        }

        // Wrap raw codestream in ISO/IEC 15444-3 `jp2c` box inside mdat.
        let sample_len = 8u64 + codestream.len() as u64;
        if sample_len > u32::MAX as u64 {
            return Err("single Motion JPEG 2000 frame exceeds 4 GiB box limit".into());
        }
        self.sample_offsets_rel.push(self.payload_bytes);
        self.sample_sizes.push(sample_len as u32);
        let scratch = self
            .scratch
            .as_mut()
            .ok_or("Motion JPEG 2000 writer already finalized")?;
        scratch
            .write_all(&(sample_len as u32).to_be_bytes())
            .map_err(|e| format!("scratch write failed: {e}"))?;
        scratch
            .write_all(b"jp2c")
            .map_err(|e| format!("scratch write failed: {e}"))?;
        scratch
            .write_all(codestream)
            .map_err(|e| format!("scratch write failed: {e}"))?;
        self.payload_bytes += sample_len;
        Ok(())
    }

    /// Encodes and appends one `J2kImage` frame.
    pub fn write_frame(
        &mut self,
        image: &J2kImage,
        params: &CodestreamEncodeParams,
    ) -> Result<(), String> {
        let cs = encode_codestream(image, params)?;
        self.write_encoded_frame(image, &cs)
    }

    /// Finalizes the faststart MP4/MOV/MJ2 file (`ftyp` -> `moov` -> `mdat`)
    /// and removes the temporary scratch file.
    pub fn finish(mut self) -> Result<usize, String> {
        if self.sample_sizes.is_empty() {
            return Err("cannot finalize Motion JPEG 2000 video with zero frames".into());
        }
        let mut scratch_writer = self
            .scratch
            .take()
            .ok_or("Motion JPEG 2000 writer already finalized")?;
        scratch_writer
            .flush()
            .map_err(|e| format!("scratch flush failed: {e}"))?;
        let mut scratch_file = scratch_writer
            .into_inner()
            .map_err(|e| format!("scratch flush failed: {e}"))?;
        scratch_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("scratch seek failed: {e}"))?;

        let ftyp = build_ftyp_box(self.container);
        let mdat_header_len: u64 = if self.payload_bytes + 8 <= u32::MAX as u64 {
            8
        } else {
            16
        };

        // First compute moov with 32-bit stco; upgrade to co64 if any chunk offset >= 2^32.
        let moov_probe = self.build_moov_box(0, false);
        let mdat_data_offset_32 = (ftyp.len() + moov_probe.len()) as u64 + mdat_header_len;
        let max_offset_32 = mdat_data_offset_32 + self.payload_bytes;
        let use_co64 = max_offset_32 > u32::MAX as u64;
        let moov = if use_co64 {
            let moov_probe64 = self.build_moov_box(0, true);
            let mdat_data_offset_64 = (ftyp.len() + moov_probe64.len()) as u64 + mdat_header_len;
            self.build_moov_box(mdat_data_offset_64, true)
        } else {
            self.build_moov_box(mdat_data_offset_32, false)
        };

        let out_file = File::create(&self.output_path)
            .map_err(|e| format!("cannot create {}: {e}", self.output_path.display()))?;
        let mut writer = BufWriter::with_capacity(self.io_buffer_bytes, out_file);
        writer
            .write_all(&ftyp)
            .map_err(|e| format!("write ftyp failed: {e}"))?;
        writer
            .write_all(&moov)
            .map_err(|e| format!("write moov failed: {e}"))?;

        if mdat_header_len == 8 {
            let mdat_size = (self.payload_bytes + 8) as u32;
            writer
                .write_all(&mdat_size.to_be_bytes())
                .map_err(|e| format!("write mdat header failed: {e}"))?;
            writer
                .write_all(b"mdat")
                .map_err(|e| format!("write mdat header failed: {e}"))?;
        } else {
            writer
                .write_all(&1u32.to_be_bytes())
                .map_err(|e| format!("write mdat header failed: {e}"))?;
            writer
                .write_all(b"mdat")
                .map_err(|e| format!("write mdat header failed: {e}"))?;
            writer
                .write_all(&(self.payload_bytes + 16).to_be_bytes())
                .map_err(|e| format!("write mdat size64 failed: {e}"))?;
        }

        // Stream mdat payload from scratch file in chunks sized by active resource mode.
        let mut copy_buf = vec![0u8; self.io_buffer_bytes];
        loop {
            let n = scratch_file
                .read(&mut copy_buf)
                .map_err(|e| format!("read scratch failed: {e}"))?;
            if n == 0 {
                break;
            }
            writer
                .write_all(&copy_buf[..n])
                .map_err(|e| format!("write mdat payload failed: {e}"))?;
        }
        writer
            .flush()
            .map_err(|e| format!("final flush failed: {e}"))?;
        drop(scratch_file);
        let _ = fs::remove_file(&self.scratch_path);
        self.finished = true;
        Ok(self.sample_sizes.len())
    }

    fn build_moov_box(&self, mdat_data_offset: u64, use_co64: bool) -> Vec<u8> {
        let frame_count = self.sample_sizes.len() as u64;
        let duration = frame_count * self.fps_den as u64;
        let timescale = self.fps_num;

        let mut moov_body = Vec::new();
        // mvhd (version 0 if duration fits in u32, else version 1; timestamps ALWAYS 0)
        moov_body.extend_from_slice(&build_mvhd(timescale, duration));

        // trak
        let mut trak_body = Vec::new();
        trak_body.extend_from_slice(&build_tkhd(1, duration, self.width, self.height));

        // mdia
        let mut mdia_body = Vec::new();
        mdia_body.extend_from_slice(&build_mdhd(timescale, duration));
        mdia_body.extend_from_slice(&build_hdlr());

        // minf
        let mut minf_body = Vec::new();
        minf_body.extend_from_slice(&build_vmhd());
        minf_body.extend_from_slice(&build_dinf());

        // stbl
        let mut stbl_body = Vec::new();
        stbl_body.extend_from_slice(&build_stsd_mjp2(
            self.width,
            self.height,
            self.has_alpha,
            &self.jp2h_payload,
        ));
        stbl_body.extend_from_slice(&build_stts(self.sample_sizes.len() as u32, self.fps_den));
        stbl_body.extend_from_slice(&build_stsc_single());
        stbl_body.extend_from_slice(&build_stsz(&self.sample_sizes));
        if use_co64 {
            stbl_body.extend_from_slice(&build_co64(mdat_data_offset, &self.sample_offsets_rel));
        } else {
            stbl_body.extend_from_slice(&build_stco(mdat_data_offset, &self.sample_offsets_rel));
        }

        write_box(&mut minf_body, b"stbl", &stbl_body);
        write_box(&mut mdia_body, b"minf", &minf_body);
        write_box(&mut trak_body, b"mdia", &mdia_body);
        write_box(&mut moov_body, b"trak", &trak_body);

        let mut moov = Vec::new();
        write_box(&mut moov, b"moov", &moov_body);
        moov
    }
}

impl Drop for Mjp2Writer {
    fn drop(&mut self) {
        if !self.finished {
            let _ = fs::remove_file(&self.scratch_path);
        }
    }
}

// ---------------------------------------------------------------------------
// ISO BMFF / QuickTime box builders (zero timestamps, zero encoder strings)
// ---------------------------------------------------------------------------

fn build_ftyp_box(container: Mjp2Container) -> Vec<u8> {
    let mut payload = Vec::new();
    match container {
        Mjp2Container::Mov => {
            payload.extend_from_slice(b"qt  ");
            payload.extend_from_slice(&0u32.to_be_bytes());
            payload.extend_from_slice(b"qt  ");
        }
        Mjp2Container::Mj2 => {
            payload.extend_from_slice(b"mjp2");
            payload.extend_from_slice(&0u32.to_be_bytes());
            payload.extend_from_slice(b"mjp2");
            payload.extend_from_slice(b"isom");
        }
        Mjp2Container::Mp4 => {
            payload.extend_from_slice(b"isom");
            payload.extend_from_slice(&0x0000_0200u32.to_be_bytes());
            payload.extend_from_slice(b"isom");
            payload.extend_from_slice(b"iso2");
            payload.extend_from_slice(b"mjp2");
            payload.extend_from_slice(b"mp41");
        }
    }
    let mut out = Vec::new();
    write_box(&mut out, b"ftyp", &payload);
    out
}

fn build_mvhd(timescale: u32, duration: u64) -> Vec<u8> {
    let mut p = Vec::new();
    if duration <= u32::MAX as u64 {
        p.extend_from_slice(&[0, 0, 0, 0]); // version 0, flags 0
        p.extend_from_slice(&0u32.to_be_bytes()); // creation_time = 0
        p.extend_from_slice(&0u32.to_be_bytes()); // modification_time = 0
        p.extend_from_slice(&timescale.to_be_bytes());
        p.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        p.extend_from_slice(&[1, 0, 0, 0]); // version 1
        p.extend_from_slice(&0u64.to_be_bytes()); // creation_time = 0
        p.extend_from_slice(&0u64.to_be_bytes()); // modification_time = 0
        p.extend_from_slice(&timescale.to_be_bytes());
        p.extend_from_slice(&duration.to_be_bytes());
    }
    p.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // rate 1.0
    p.extend_from_slice(&0x0100u16.to_be_bytes()); // volume 1.0
    p.extend_from_slice(&[0u8; 10]); // reserved
                                     // Unity 3x3 matrix
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 24]); // pre_defined
    p.extend_from_slice(&2u32.to_be_bytes()); // next_track_id
    let mut out = Vec::new();
    write_box(&mut out, b"mvhd", &p);
    out
}

fn build_tkhd(track_id: u32, duration: u64, width: u32, height: u32) -> Vec<u8> {
    let mut p = Vec::new();
    if duration <= u32::MAX as u64 {
        p.extend_from_slice(&[0, 0, 0, 3]); // version 0, flags = track_enabled | track_in_movie
        p.extend_from_slice(&0u32.to_be_bytes()); // creation_time = 0
        p.extend_from_slice(&0u32.to_be_bytes()); // modification_time = 0
        p.extend_from_slice(&track_id.to_be_bytes());
        p.extend_from_slice(&0u32.to_be_bytes()); // reserved
        p.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        p.extend_from_slice(&[1, 0, 0, 3]); // version 1
        p.extend_from_slice(&0u64.to_be_bytes());
        p.extend_from_slice(&0u64.to_be_bytes());
        p.extend_from_slice(&track_id.to_be_bytes());
        p.extend_from_slice(&0u32.to_be_bytes());
        p.extend_from_slice(&duration.to_be_bytes());
    }
    p.extend_from_slice(&[0u8; 8]); // reserved
    p.extend_from_slice(&0u16.to_be_bytes()); // layer
    p.extend_from_slice(&0u16.to_be_bytes()); // alternate_group
    p.extend_from_slice(&0u16.to_be_bytes()); // volume (0 for video)
    p.extend_from_slice(&0u16.to_be_bytes()); // reserved
    for v in [0x0001_0000u32, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000] {
        p.extend_from_slice(&v.to_be_bytes());
    }
    p.extend_from_slice(&(width.min(u16::MAX as u32) << 16).to_be_bytes());
    p.extend_from_slice(&(height.min(u16::MAX as u32) << 16).to_be_bytes());
    let mut out = Vec::new();
    write_box(&mut out, b"tkhd", &p);
    out
}

fn build_mdhd(timescale: u32, duration: u64) -> Vec<u8> {
    let mut p = Vec::new();
    if duration <= u32::MAX as u64 {
        p.extend_from_slice(&[0, 0, 0, 0]);
        p.extend_from_slice(&0u32.to_be_bytes()); // creation_time = 0
        p.extend_from_slice(&0u32.to_be_bytes()); // modification_time = 0
        p.extend_from_slice(&timescale.to_be_bytes());
        p.extend_from_slice(&(duration as u32).to_be_bytes());
    } else {
        p.extend_from_slice(&[1, 0, 0, 0]);
        p.extend_from_slice(&0u64.to_be_bytes());
        p.extend_from_slice(&0u64.to_be_bytes());
        p.extend_from_slice(&timescale.to_be_bytes());
        p.extend_from_slice(&duration.to_be_bytes());
    }
    p.extend_from_slice(&0x55C4u16.to_be_bytes()); // language = 'und'
    p.extend_from_slice(&0u16.to_be_bytes()); // pre_defined
    let mut out = Vec::new();
    write_box(&mut out, b"mdhd", &p);
    out
}

fn build_hdlr() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]); // version/flags
    p.extend_from_slice(&0u32.to_be_bytes()); // pre_defined
    p.extend_from_slice(b"vide");
    p.extend_from_slice(&[0u8; 12]); // reserved
    p.push(0); // empty name (no encoder/vendor string)
    let mut out = Vec::new();
    write_box(&mut out, b"hdlr", &p);
    out
}

fn build_vmhd() -> Vec<u8> {
    let mut p = Vec::with_capacity(12);
    p.extend_from_slice(&[0, 0, 0, 1]); // version 0, flags = 1
    p.extend_from_slice(&[0u8; 8]);
    let mut out = Vec::new();
    write_box(&mut out, b"vmhd", &p);
    out
}

fn build_dinf() -> Vec<u8> {
    let mut url_box = Vec::new();
    write_box(&mut url_box, b"url ", &[0, 0, 0, 1]);
    let mut dref_p = Vec::new();
    dref_p.extend_from_slice(&[0, 0, 0, 0]);
    dref_p.extend_from_slice(&1u32.to_be_bytes());
    dref_p.extend_from_slice(&url_box);
    let mut dref_box = Vec::new();
    write_box(&mut dref_box, b"dref", &dref_p);
    let mut out = Vec::new();
    write_box(&mut out, b"dinf", &dref_box);
    out
}

fn build_stsd_mjp2(width: u32, height: u32, has_alpha: bool, jp2h_payload: &[u8]) -> Vec<u8> {
    let mut entry = Vec::new();
    entry.extend_from_slice(&[0u8; 6]); // reserved
    entry.extend_from_slice(&1u16.to_be_bytes()); // data_reference_index
    entry.extend_from_slice(&[0u8; 16]); // pre_defined + reserved
    entry.extend_from_slice(&(width.min(u16::MAX as u32) as u16).to_be_bytes());
    entry.extend_from_slice(&(height.min(u16::MAX as u32) as u16).to_be_bytes());
    entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi horiz
    entry.extend_from_slice(&0x0048_0000u32.to_be_bytes()); // 72 dpi vert
    entry.extend_from_slice(&0u32.to_be_bytes()); // reserved
    entry.extend_from_slice(&1u16.to_be_bytes()); // frame_count
    entry.extend_from_slice(&[0u8; 32]); // compressorname: empty (no encoder string)
    let depth: u16 = if has_alpha { 0x0020 } else { 0x0018 };
    entry.extend_from_slice(&depth.to_be_bytes());
    entry.extend_from_slice(&0xFFFFu16.to_be_bytes()); // pre_defined = -1
                                                       // Embedded ISO/IEC 15444-3 jp2h box
    write_box(&mut entry, b"jp2h", jp2h_payload);

    let mut mjp2_box = Vec::new();
    write_box(&mut mjp2_box, b"mjp2", &entry);

    let mut stsd_p = Vec::new();
    stsd_p.extend_from_slice(&[0, 0, 0, 0]); // version/flags
    stsd_p.extend_from_slice(&1u32.to_be_bytes()); // entry_count = 1
    stsd_p.extend_from_slice(&mjp2_box);

    let mut out = Vec::new();
    write_box(&mut out, b"stsd", &stsd_p);
    out
}

fn build_stts(sample_count: u32, sample_delta: u32) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&1u32.to_be_bytes());
    p.extend_from_slice(&sample_count.to_be_bytes());
    p.extend_from_slice(&sample_delta.to_be_bytes());
    let mut out = Vec::new();
    write_box(&mut out, b"stts", &p);
    out
}

fn build_stsc_single() -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&1u32.to_be_bytes()); // 1 entry: 1 sample per chunk
    p.extend_from_slice(&1u32.to_be_bytes()); // first_chunk = 1
    p.extend_from_slice(&1u32.to_be_bytes()); // samples_per_chunk = 1
    p.extend_from_slice(&1u32.to_be_bytes()); // sample_description_index = 1
    let mut out = Vec::new();
    write_box(&mut out, b"stsc", &p);
    out
}

fn build_stsz(sizes: &[u32]) -> Vec<u8> {
    let mut p = Vec::with_capacity(12 + sizes.len() * 4);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&0u32.to_be_bytes()); // variable sample size
    p.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
    for &sz in sizes {
        p.extend_from_slice(&sz.to_be_bytes());
    }
    let mut out = Vec::new();
    write_box(&mut out, b"stsz", &p);
    out
}

fn build_stco(base: u64, rel_offsets: &[u64]) -> Vec<u8> {
    let mut p = Vec::with_capacity(8 + rel_offsets.len() * 4);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&(rel_offsets.len() as u32).to_be_bytes());
    for &rel in rel_offsets {
        p.extend_from_slice(&((base + rel) as u32).to_be_bytes());
    }
    let mut out = Vec::new();
    write_box(&mut out, b"stco", &p);
    out
}

fn build_co64(base: u64, rel_offsets: &[u64]) -> Vec<u8> {
    let mut p = Vec::with_capacity(8 + rel_offsets.len() * 8);
    p.extend_from_slice(&[0, 0, 0, 0]);
    p.extend_from_slice(&(rel_offsets.len() as u32).to_be_bytes());
    for &rel in rel_offsets {
        p.extend_from_slice(&(base + rel).to_be_bytes());
    }
    let mut out = Vec::new();
    write_box(&mut out, b"co64", &p);
    out
}

// ---------------------------------------------------------------------------
// Streaming Motion JPEG 2000 MP4 / MOV / MJ2 Demuxer
// ---------------------------------------------------------------------------

/// Streaming random-access reader for Motion JPEG 2000 MP4 / MOV / MJ2 files.
pub struct Mjp2Reader {
    file: File,
    pub major_brand: String,
    pub sample_entry_fourcc: String,
    pub width: u32,
    pub height: u32,
    pub timescale: u32,
    pub duration_ticks: u64,
    pub fps_num: u32,
    pub fps_den: u32,
    pub jp2_header: Option<Jp2HeaderInfo>,
    pub has_provenance: bool,
    sample_offsets: Vec<u64>,
    sample_sizes: Vec<u32>,
    // Declared after sample tables so heap vectors drop before releasing the lease.
    #[allow(dead_code)]
    sample_table_lease: crate::memory_budget::BudgetLease,
    first_frame_sig: Option<CodestreamInfo>,
}

/// Checks whether a file starts with an ISO BMFF / QuickTime container header
/// (not a JP2 image file).
pub fn is_isobmff_video(head: &[u8]) -> bool {
    if head.len() < 12 {
        return false;
    }
    if super::jp2::is_jp2(head) {
        return false;
    }
    matches!(
        &head[4..8],
        b"ftyp" | b"moov" | b"mdat" | b"free" | b"skip" | b"wide"
    )
}

impl Mjp2Reader {
    /// Opens an MP4 / MOV / MJ2 file and parses its `moov` sample table without
    /// reading frame payloads into memory.
    pub fn open(path: &Path) -> Result<Self, String> {
        Self::open_with_options(path, false)
    }

    /// Opens an MP4 / MOV / MJ2 file while enforcing the active runtime memory
    /// policy (lifting software budget ceilings when `yolo` is true).
    pub fn open_with_options(path: &Path, yolo: bool) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();

        let mut pos = 0u64;
        let mut major_brand = String::new();
        let mut moov_bytes: Option<(Vec<u8>, crate::memory_budget::BudgetLease)> = None;
        let mut has_provenance = false;

        // Scan top-level boxes (only loading ftyp and moov into memory; mdat is skipped!).
        while pos + 8 <= file_len {
            file.seek(SeekFrom::Start(pos))
                .map_err(|e| format!("seek failed: {e}"))?;
            let mut hdr = [0u8; 16];
            let read_hdr = if pos + 16 <= file_len { 16 } else { 8 };
            file.read_exact(&mut hdr[..read_hdr])
                .map_err(|e| format!("box header read failed: {e}"))?;
            let sz32 = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
            let kind: [u8; 4] = [hdr[4], hdr[5], hdr[6], hdr[7]];
            let (hdr_len, box_len) = if sz32 == 0 {
                (8u64, file_len - pos)
            } else if sz32 == 1 {
                if read_hdr < 16 {
                    return Err("truncated 64-bit box header".into());
                }
                let sz64 = u64::from_be_bytes([
                    hdr[8], hdr[9], hdr[10], hdr[11], hdr[12], hdr[13], hdr[14], hdr[15],
                ]);
                if sz64 < 16 || sz64 > file_len - pos {
                    return Err("invalid 64-bit box size".into());
                }
                (16u64, sz64)
            } else {
                if sz32 < 8 || sz32 > file_len - pos {
                    return Err(format!(
                        "invalid box '{}' size {sz32} at offset {pos}",
                        String::from_utf8_lossy(&kind)
                    ));
                }
                (8u64, sz32)
            };

            let payload_len = usize::try_from(box_len - hdr_len)
                .map_err(|_| "MP4/MOV box payload exceeds address space")?;
            match &kind {
                b"ftyp" => {
                    let mut body = vec![0u8; payload_len.min(64)];
                    file.seek(SeekFrom::Start(pos + hdr_len))
                        .map_err(|e| format!("seek ftyp failed: {e}"))?;
                    file.read_exact(&mut body)
                        .map_err(|e| format!("read ftyp failed: {e}"))?;
                    if body.len() >= 4 {
                        major_brand = String::from_utf8_lossy(&body[..4]).trim().to_owned();
                    }
                }
                b"moov" => {
                    let (mut body, moov_lease) = try_alloc_zeroed::<u8>(
                        payload_len,
                        "jpeg2000.mjp2_moov",
                        "MP4/MOV moov box",
                        yolo,
                    )?;
                    file.seek(SeekFrom::Start(pos + hdr_len))
                        .map_err(|e| format!("seek moov failed: {e}"))?;
                    file.read_exact(&mut body)
                        .map_err(|e| format!("read moov failed: {e}"))?;
                    moov_bytes = Some((body, moov_lease));
                }
                b"udta" | b"meta" | b"uuid" => {
                    has_provenance = true;
                }
                _ => {}
            }
            pos += box_len;
        }

        let (moov, _moov_lease) = moov_bytes.ok_or("MP4/MOV container missing moov box")?;
        let moov_boxes = parse_boxes(&moov)?;

        // Check mvhd timestamps and udta/meta provenance.
        for (kind, body) in &moov_boxes {
            if kind == b"udta" || kind == b"meta" {
                has_provenance = true;
            }
            if kind == b"mvhd" && body.len() >= 12 {
                let ver = body[0];
                if ver == 0 {
                    let ct = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    let mt = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                    if ct != 0 || mt != 0 {
                        has_provenance = true;
                    }
                } else if ver == 1 && body.len() >= 20 {
                    let ct = u64::from_be_bytes(body[4..12].try_into().unwrap());
                    let mt = u64::from_be_bytes(body[12..20].try_into().unwrap());
                    if ct != 0 || mt != 0 {
                        has_provenance = true;
                    }
                }
            }
        }

        // Find the Motion JPEG 2000 video track.
        for (kind, trak_body) in moov_boxes {
            if &kind != b"trak" {
                continue;
            }
            if let Some(parsed) = parse_mjp2_track(trak_body, file_len, yolo)? {
                // Verify stsd VisualSampleEntry dimensions agree with jp2h ihdr when both are present.
                if let Some(ref hdr) = parsed.jp2_header {
                    let exp_w = hdr.width.min(u16::MAX as u32);
                    let exp_h = hdr.height.min(u16::MAX as u32);
                    if parsed.width > 0
                        && parsed.height > 0
                        && hdr.width > 0
                        && hdr.height > 0
                        && (parsed.width != exp_w || parsed.height != exp_h)
                    {
                        return Err(format!(
                            "Motion JPEG 2000 stsd dimensions {}x{} do not match jp2h ihdr dimensions {}x{}",
                            parsed.width, parsed.height, hdr.width, hdr.height
                        ));
                    }
                }
                let eff_width = parsed
                    .jp2_header
                    .as_ref()
                    .map(|h| h.width)
                    .filter(|&w| w > 0)
                    .unwrap_or(parsed.width);
                let eff_height = parsed
                    .jp2_header
                    .as_ref()
                    .map(|h| h.height)
                    .filter(|&h| h > 0)
                    .unwrap_or(parsed.height);
                return Ok(Self {
                    file,
                    major_brand,
                    sample_entry_fourcc: parsed.fourcc,
                    width: eff_width,
                    height: eff_height,
                    timescale: parsed.timescale,
                    duration_ticks: parsed.duration_ticks,
                    fps_num: parsed.fps_num,
                    fps_den: parsed.fps_den,
                    jp2_header: parsed.jp2_header,
                    has_provenance: has_provenance || parsed.has_provenance,
                    sample_offsets: parsed.sample_offsets,
                    sample_sizes: parsed.sample_sizes,
                    sample_table_lease: parsed.sample_table_lease,
                    first_frame_sig: None,
                });
            }
        }

        Err("no Motion JPEG 2000 video track found in container".into())
    }

    pub fn frame_count(&self) -> usize {
        self.sample_sizes.len()
    }

    /// Reads the raw container sample bytes for frame `index`.
    pub fn read_sample_bytes(&mut self, index: usize) -> Result<Vec<u8>, String> {
        self.read_sample_bytes_with_options(index, false)
    }

    /// Reads the raw container sample bytes for frame `index` while enforcing
    /// the active runtime memory policy.
    pub fn read_sample_bytes_with_options(
        &mut self,
        index: usize,
        yolo: bool,
    ) -> Result<Vec<u8>, String> {
        if index >= self.sample_sizes.len() {
            return Err(format!(
                "frame index {index} out of bounds ({})",
                self.sample_sizes.len()
            ));
        }
        let offset = self.sample_offsets[index];
        let size = self.sample_sizes[index] as usize;
        let (mut buf, _sample_lease) = try_alloc_zeroed::<u8>(
            size,
            "jpeg2000.mjp2_sample",
            "Motion JPEG 2000 frame sample",
            yolo,
        )?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek to frame {index} failed: {e}"))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read frame {index} failed: {e}"))?;
        Ok(buf)
    }

    fn validate_codestream_against_track(
        &mut self,
        index: usize,
        cs: &CodestreamInfo,
    ) -> Result<(), String> {
        if self.width > 0
            && self.height > 0
            && (cs.width as u32 != self.width || cs.height as u32 != self.height)
        {
            return Err(format!(
                "Motion JPEG 2000 frame {index} codestream dimensions {}x{} do not match track dimensions {}x{}",
                cs.width, cs.height, self.width, self.height
            ));
        }
        if let Some(ref hdr) = self.jp2_header {
            if hdr.width > 0
                && hdr.height > 0
                && (cs.width as u32 != hdr.width || cs.height as u32 != hdr.height)
            {
                return Err(format!(
                    "Motion JPEG 2000 frame {index} codestream dimensions {}x{} do not match jp2h ihdr {}x{}",
                    cs.width, cs.height, hdr.width, hdr.height
                ));
            }
            if hdr.palette.is_none() {
                if hdr.num_components as usize != cs.components.len() {
                    return Err(format!(
                        "Motion JPEG 2000 frame {index} codestream has {} component(s), but jp2h ihdr declares {}",
                        cs.components.len(),
                        hdr.num_components
                    ));
                }
                for (c, comp) in cs.components.iter().enumerate() {
                    let bpc_byte = if hdr.bpc == 0xFF {
                        hdr.bpcc.get(c).copied()
                    } else {
                        Some(hdr.bpc)
                    };
                    if let Some(b) = bpc_byte {
                        let exp_bd = (b & 0x7F) + 1;
                        let exp_signed = (b & 0x80) != 0;
                        if comp.bit_depth != exp_bd || comp.signed != exp_signed {
                            return Err(format!(
                                "Motion JPEG 2000 frame {index} component {c} (depth={} signed={}) contradicts jp2h (depth={exp_bd} signed={exp_signed})",
                                comp.bit_depth, comp.signed
                            ));
                        }
                    }
                }
            }
        }
        if let Some(ref first) = self.first_frame_sig {
            if cs.width != first.width
                || cs.height != first.height
                || cs.components.len() != first.components.len()
            {
                return Err(format!(
                    "Motion JPEG 2000 frame {index} geometry ({}x{}x{}) is inconsistent with frame 0 ({}x{}x{})",
                    cs.width,
                    cs.height,
                    cs.components.len(),
                    first.width,
                    first.height,
                    first.components.len()
                ));
            }
            for (c, (got, exp)) in cs
                .components
                .iter()
                .zip(first.components.iter())
                .enumerate()
            {
                if got.bit_depth != exp.bit_depth
                    || got.signed != exp.signed
                    || got.xrsiz != exp.xrsiz
                    || got.yrsiz != exp.yrsiz
                {
                    return Err(format!(
                        "Motion JPEG 2000 frame {index} component {c} (depth={} signed={} sub={}x{}) is inconsistent with frame 0 (depth={} signed={} sub={}x{})",
                        got.bit_depth,
                        got.signed,
                        got.xrsiz,
                        got.yrsiz,
                        exp.bit_depth,
                        exp.signed,
                        exp.xrsiz,
                        exp.yrsiz
                    ));
                }
            }
        } else if index == 0 {
            self.first_frame_sig = Some(cs.clone());
        }
        Ok(())
    }

    fn ensure_first_frame_sig(&mut self) -> Result<(), String> {
        if self.first_frame_sig.is_none() && !self.sample_sizes.is_empty() {
            let (cs_start, cs_end) = self.locate_frame_codestream(0)?;
            let first = probe_codestream_stream(&mut self.file, cs_start, cs_end)?;
            self.validate_codestream_against_track(0, &first)?;
        }
        Ok(())
    }

    /// Streams every frame's J2K SIZ main header and validates that all frames
    /// share consistent geometry, component count, bit depths, signedness, and
    /// subsampling matching the track `stsd`/`jp2h` metadata.
    pub fn validate_all_frame_headers(&mut self) -> Result<(), String> {
        if self.sample_sizes.is_empty() {
            return Err("Motion JPEG 2000 track contains zero frames".into());
        }
        for idx in 0..self.sample_sizes.len() {
            let (cs_start, cs_end) = self.locate_frame_codestream(idx)?;
            let cs = probe_codestream_stream(&mut self.file, cs_start, cs_end)?;
            self.validate_codestream_against_track(idx, &cs)?;
        }
        Ok(())
    }

    /// Decodes frame `index` into a full-precision `J2kImage`.
    pub fn decode_frame(&mut self, index: usize, workers: usize) -> Result<J2kImage, String> {
        self.decode_frame_with_options(index, workers, false)
            .map(|(img, _)| img)
    }

    /// Decodes frame `index` into a full-precision `J2kImage` and returns measured worker stats.
    pub fn decode_frame_with_stats(
        &mut self,
        index: usize,
        workers: usize,
    ) -> Result<(J2kImage, CodestreamExecStats), String> {
        self.decode_frame_with_options(index, workers, false)
    }

    /// Decodes frame `index` into a full-precision `J2kImage` while enforcing
    /// frame metadata consistency and the active runtime memory policy.
    pub fn decode_frame_with_options(
        &mut self,
        index: usize,
        workers: usize,
        yolo: bool,
    ) -> Result<(J2kImage, CodestreamExecStats), String> {
        self.ensure_first_frame_sig()?;
        let (cs_start, cs_end) = self.locate_frame_codestream(index)?;
        let cs_info = probe_codestream_stream(&mut self.file, cs_start, cs_end)?;
        self.validate_codestream_against_track(index, &cs_info)?;

        let sample = self.read_sample_bytes_with_options(index, yolo)?;
        let (mut img, stats) = decode_jp2_or_j2k_with_options(&sample, workers, yolo)?;
        // Apply track-level jp2h metadata (colr / cdef) if the sample itself had only a raw codestream or jp2c box.
        if let Some(ref hdr) = self.jp2_header {
            if img.color_space == ColorSpace::Unspecified
                || (hdr.color_space != ColorSpace::Unspecified && !super::jp2::is_jp2(&sample))
            {
                img.color_space = hdr.color_space.clone();
            }
            for cd in &hdr.channel_defs {
                if let Some(comp) = img.components.get_mut(cd.channel_index as usize) {
                    comp.role = match cd.channel_type {
                        0 => ChannelRole::Color(cd.association),
                        1 => ChannelRole::Alpha,
                        2 => ChannelRole::PremultipliedAlpha,
                        _ => ChannelRole::Unspecified,
                    };
                }
            }
        }
        Ok((img, stats))
    }

    /// Locates the byte range `[cs_start, cs_end)` of frame `index`'s J2K codestream
    /// inside the file without reading the frame's entropy-coded payload into RAM.
    fn locate_frame_codestream(&mut self, index: usize) -> Result<(u64, u64), String> {
        if index >= self.sample_sizes.len() {
            return Err(format!(
                "frame index {index} out of bounds ({})",
                self.sample_sizes.len()
            ));
        }
        let sample_start = self.sample_offsets[index];
        let sample_end = sample_start + self.sample_sizes[index] as u64;
        if sample_end - sample_start < 4 {
            return Err(format!("truncated frame {index} sample"));
        }
        self.file
            .seek(SeekFrom::Start(sample_start))
            .map_err(|e| format!("seek to frame {index} failed: {e}"))?;
        let mut head = [0u8; 16];
        let probe_len = ((sample_end - sample_start) as usize).min(16);
        self.file
            .read_exact(&mut head[..probe_len])
            .map_err(|e| format!("read frame {index} header failed: {e}"))?;
        if probe_len >= 2 && head[0] == 0xFF && head[1] == 0x4F {
            return Ok((sample_start, sample_end));
        }
        if probe_len >= 8 && &head[4..8] == b"jp2c" {
            let sz32 = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as u64;
            let hdr_len = if sz32 == 1 { 16u64 } else { 8u64 };
            return Ok((sample_start + hdr_len, sample_end));
        }
        // Full JP2-wrapped sample: walk boxes inside [sample_start, sample_end) via Seek.
        let mut pos = sample_start;
        while pos + 8 <= sample_end {
            self.file
                .seek(SeekFrom::Start(pos))
                .map_err(|e| format!("seek inside frame {index} failed: {e}"))?;
            let mut bh = [0u8; 16];
            let n = ((sample_end - pos) as usize).min(16);
            self.file
                .read_exact(&mut bh[..n])
                .map_err(|e| format!("read box inside frame {index} failed: {e}"))?;
            let sz32 = u32::from_be_bytes([bh[0], bh[1], bh[2], bh[3]]) as u64;
            let kind = [bh[4], bh[5], bh[6], bh[7]];
            let (hlen, blen) = if sz32 == 0 {
                (8u64, sample_end - pos)
            } else if sz32 == 1 && n >= 16 {
                let sz64 = u64::from_be_bytes(bh[8..16].try_into().unwrap());
                (16u64, sz64)
            } else {
                (8u64, sz32)
            };
            if blen < hlen || pos + blen > sample_end {
                break;
            }
            if &kind == b"jp2c" {
                return Ok((pos + hlen, pos + blen));
            }
            pos += blen;
        }
        Err(format!(
            "frame {index} does not contain a JPEG 2000 codestream"
        ))
    }

    /// Streams only the J2K main and tile-part headers of every frame via `Seek`
    /// and returns total `COM` (`0xFF64`) marker count (zero full-frame buffering).
    pub fn count_frame_com_markers(&mut self) -> Result<usize, String> {
        let mut total = 0usize;
        for idx in 0..self.sample_sizes.len() {
            let (cs_start, cs_end) = self.locate_frame_codestream(idx)?;
            total += count_codestream_com_markers_stream(&mut self.file, cs_start, cs_end)?;
        }
        Ok(total)
    }

    /// Probes the container and streams only the main header of frame 0,
    /// validating that frame 0 agrees with the container track metadata.
    pub fn probe(&mut self) -> Result<Mjp2ProbeInfo, String> {
        if self.sample_sizes.is_empty() {
            return Err("Motion JPEG 2000 track contains zero frames".into());
        }
        let (cs_start, cs_end) = self.locate_frame_codestream(0)?;
        let first_frame = probe_codestream_stream(&mut self.file, cs_start, cs_end)?;
        self.validate_codestream_against_track(0, &first_frame)?;
        Ok(Mjp2ProbeInfo {
            major_brand: self.major_brand.clone(),
            sample_entry_fourcc: self.sample_entry_fourcc.clone(),
            width: self.width,
            height: self.height,
            frame_count: self.sample_sizes.len(),
            timescale: self.timescale,
            duration_ticks: self.duration_ticks,
            fps_num: self.fps_num,
            fps_den: self.fps_den,
            jp2_header: self.jp2_header.clone(),
            first_frame,
            has_provenance: self.has_provenance,
        })
    }
}

struct ParsedMjp2Track {
    fourcc: String,
    width: u32,
    height: u32,
    timescale: u32,
    duration_ticks: u64,
    fps_num: u32,
    fps_den: u32,
    jp2_header: Option<Jp2HeaderInfo>,
    has_provenance: bool,
    sample_offsets: Vec<u64>,
    sample_sizes: Vec<u32>,
    sample_table_lease: crate::memory_budget::BudgetLease,
}

fn parse_mjp2_track(
    trak_body: &[u8],
    file_len: u64,
    yolo: bool,
) -> Result<Option<ParsedMjp2Track>, String> {
    let trak_boxes = parse_boxes(trak_body)?;
    let mut has_provenance = false;
    let mut mdia_body: Option<&[u8]> = None;

    for (k, body) in &trak_boxes {
        if k == b"udta" || k == b"meta" {
            has_provenance = true;
        }
        if k == b"tkhd" && body.len() >= 12 {
            let ver = body[0];
            if ver == 0 {
                let ct = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                let mt = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                if ct != 0 || mt != 0 {
                    has_provenance = true;
                }
            }
        }
        if k == b"mdia" {
            mdia_body = Some(body);
        }
    }
    let Some(mdia_body) = mdia_body else {
        return Ok(None);
    };
    let mdia_boxes = parse_boxes(mdia_body)?;

    let mut is_video = false;
    let mut timescale = 24u32;
    let mut duration_ticks = 0u64;
    let mut minf_body: Option<&[u8]> = None;

    for (k, body) in mdia_boxes {
        match &k {
            b"hdlr" => {
                if body.len() >= 12 && &body[8..12] == b"vide" {
                    is_video = true;
                }
            }
            b"mdhd" => {
                if body.len() >= 20 && body[0] == 0 {
                    let ct = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    let mt = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
                    if ct != 0 || mt != 0 {
                        has_provenance = true;
                    }
                    timescale = u32::from_be_bytes([body[12], body[13], body[14], body[15]]).max(1);
                    duration_ticks =
                        u32::from_be_bytes([body[16], body[17], body[18], body[19]]) as u64;
                } else if body.len() >= 32 && body[0] == 1 {
                    timescale = u32::from_be_bytes([body[20], body[21], body[22], body[23]]).max(1);
                    duration_ticks = u64::from_be_bytes(body[24..32].try_into().unwrap());
                }
            }
            b"minf" => minf_body = Some(body),
            _ => {}
        }
    }
    if !is_video {
        return Ok(None);
    }
    let Some(minf_body) = minf_body else {
        return Ok(None);
    };
    let stbl_body = parse_boxes(minf_body)?
        .into_iter()
        .find(|(k, _)| k == b"stbl")
        .map(|(_, b)| b);
    let Some(stbl_body) = stbl_body else {
        return Ok(None);
    };

    let mut fourcc = String::new();
    let mut width = 0u32;
    let mut height = 0u32;
    let mut jp2_header: Option<Jp2HeaderInfo> = None;
    let mut sample_delta = 1u32;
    let mut stsc_entries: Vec<(u32, u32)> = Vec::new(); // (first_chunk, samples_per_chunk)
    let mut sample_table_lease = crate::memory_budget::BudgetLease::empty();
    let mut sample_sizes: Vec<u32> = Vec::new();
    let mut chunk_offsets: Vec<u64> = Vec::new();

    for (k, body) in parse_boxes(stbl_body)? {
        match &k {
            b"stsd" => {
                if body.len() >= 16 {
                    let entries = parse_boxes(&body[8..])?;
                    if let Some((etype, ebody)) = entries.first() {
                        let is_j2k_entry = matches!(etype, b"mjp2" | b"mj2s" | b"j2k ")
                            || (etype == b"mp4v" && has_esds_j2k_oti(ebody));
                        if !is_j2k_entry {
                            return Ok(None);
                        }
                        fourcc = String::from_utf8_lossy(etype).into_owned();
                        if ebody.len() >= 78 {
                            width = u16::from_be_bytes([ebody[24], ebody[25]]) as u32;
                            height = u16::from_be_bytes([ebody[26], ebody[27]]) as u32;
                            // Check compressorname (bytes 42..74) for non-empty encoder string
                            if ebody[42] != 0 {
                                has_provenance = true;
                            }
                            if let Ok(sub) = parse_boxes(&ebody[78..]) {
                                for (sk, sb) in sub {
                                    if &sk == b"jp2h" {
                                        jp2_header = Some(parse_jp2h(sb)?);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            b"stts" => {
                if body.len() >= 16 {
                    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    if count > 0 {
                        sample_delta =
                            u32::from_be_bytes([body[12], body[13], body[14], body[15]]).max(1);
                    }
                }
            }
            b"stsc" => {
                if body.len() >= 8 {
                    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                    let needed = count
                        .checked_mul(12)
                        .and_then(|v| v.checked_add(8))
                        .ok_or("MP4/MOV stsc entry count overflow")?;
                    if needed > body.len() {
                        return Err(format!(
                            "truncated MP4/MOV stsc box: declared {count} entries ({needed} bytes), have {}",
                            body.len()
                        ));
                    }
                    stsc_entries
                        .try_reserve_exact(count)
                        .map_err(|e| format!("cannot allocate stsc table: {e}"))?;
                    for i in 0..count {
                        let off = 8 + i * 12;
                        let fc = u32::from_be_bytes([
                            body[off],
                            body[off + 1],
                            body[off + 2],
                            body[off + 3],
                        ]);
                        let spc = u32::from_be_bytes([
                            body[off + 4],
                            body[off + 5],
                            body[off + 6],
                            body[off + 7],
                        ]);
                        stsc_entries.push((fc, spc));
                    }
                }
            }
            b"stsz" => {
                if body.len() >= 12 {
                    let fixed = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
                    let count = u32::from_be_bytes([body[8], body[9], body[10], body[11]]) as usize;
                    if fixed > 0 {
                        let total_payload = (count as u64)
                            .checked_mul(fixed as u64)
                            .ok_or("MP4/MOV stsz fixed sample payload overflow")?;
                        if total_payload > file_len {
                            return Err(format!(
                                "invalid MP4/MOV stsz box: {count} fixed samples of {fixed} bytes exceed file size {file_len}"
                            ));
                        }
                        let table_bytes = (count as u64)
                            .checked_mul(
                                (std::mem::size_of::<u32>() + std::mem::size_of::<u64>()) as u64,
                            )
                            .ok_or("MP4/MOV sample table memory overflow")?;
                        sample_table_lease =
                            reserve_decode_memory("jpeg2000.mjp2_stsz", table_bytes, yolo)?;
                        sample_sizes = Vec::new();
                        sample_sizes
                            .try_reserve_exact(count)
                            .map_err(|e| format!("cannot allocate stsz sample table: {e}"))?;
                        sample_sizes.resize(count, fixed);
                    } else {
                        let needed = count
                            .checked_mul(4)
                            .and_then(|v| v.checked_add(12))
                            .ok_or("MP4/MOV stsz entry count overflow")?;
                        if needed > body.len() {
                            return Err(format!(
                                "truncated MP4/MOV stsz box: declared {count} samples ({needed} bytes), have {}",
                                body.len()
                            ));
                        }
                        let table_bytes = (count as u64)
                            .checked_mul(
                                (std::mem::size_of::<u32>() + std::mem::size_of::<u64>()) as u64,
                            )
                            .ok_or("MP4/MOV sample table memory overflow")?;
                        sample_table_lease =
                            reserve_decode_memory("jpeg2000.mjp2_stsz", table_bytes, yolo)?;
                        sample_sizes
                            .try_reserve_exact(count)
                            .map_err(|e| format!("cannot allocate stsz sample table: {e}"))?;
                        for i in 0..count {
                            let off = 12 + i * 4;
                            sample_sizes.push(u32::from_be_bytes([
                                body[off],
                                body[off + 1],
                                body[off + 2],
                                body[off + 3],
                            ]));
                        }
                    }
                }
            }
            b"stco" => {
                if body.len() >= 8 {
                    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                    let needed = count
                        .checked_mul(4)
                        .and_then(|v| v.checked_add(8))
                        .ok_or("MP4/MOV stco entry count overflow")?;
                    if needed > body.len() {
                        return Err(format!(
                            "truncated MP4/MOV stco box: declared {count} entries ({needed} bytes), have {}",
                            body.len()
                        ));
                    }
                    chunk_offsets
                        .try_reserve_exact(count)
                        .map_err(|e| format!("cannot allocate stco table: {e}"))?;
                    for i in 0..count {
                        let off = 8 + i * 4;
                        chunk_offsets.push(u32::from_be_bytes([
                            body[off],
                            body[off + 1],
                            body[off + 2],
                            body[off + 3],
                        ]) as u64);
                    }
                }
            }
            b"co64" => {
                if body.len() >= 8 {
                    let count = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize;
                    let needed = count
                        .checked_mul(8)
                        .and_then(|v| v.checked_add(8))
                        .ok_or("MP4/MOV co64 entry count overflow")?;
                    if needed > body.len() {
                        return Err(format!(
                            "truncated MP4/MOV co64 box: declared {count} entries ({needed} bytes), have {}",
                            body.len()
                        ));
                    }
                    chunk_offsets
                        .try_reserve_exact(count)
                        .map_err(|e| format!("cannot allocate co64 table: {e}"))?;
                    for i in 0..count {
                        let off = 8 + i * 8;
                        chunk_offsets
                            .push(u64::from_be_bytes(body[off..off + 8].try_into().unwrap()));
                    }
                }
            }
            _ => {}
        }
    }

    if fourcc.is_empty() || sample_sizes.is_empty() || chunk_offsets.is_empty() {
        return Ok(None);
    }

    // Expand (chunk_offsets, stsc, sample_sizes) into per-sample file offsets.
    let mut sample_offsets = Vec::new();
    sample_offsets
        .try_reserve_exact(sample_sizes.len())
        .map_err(|e| format!("cannot allocate sample offset table: {e}"))?;
    let mut sample_idx = 0usize;
    let num_chunks = chunk_offsets.len();
    for (ci, &chunk_off) in chunk_offsets.iter().enumerate() {
        let chunk_num = (ci + 1) as u32;
        let spc = stsc_entries
            .iter()
            .rev()
            .find(|(fc, _)| *fc <= chunk_num)
            .map(|(_, s)| *s as usize)
            .unwrap_or(1);
        let mut cursor = chunk_off;
        for _ in 0..spc {
            if sample_idx >= sample_sizes.len() {
                break;
            }
            let sz = sample_sizes[sample_idx] as u64;
            let end = cursor
                .checked_add(sz)
                .ok_or("MP4/MOV sample file offset overflow")?;
            if end > file_len {
                return Err(format!(
                    "MP4/MOV sample {sample_idx} range [{cursor}, {end}) exceeds file size {file_len}"
                ));
            }
            sample_offsets.push(cursor);
            cursor = end;
            sample_idx += 1;
        }
        if sample_idx >= sample_sizes.len() || ci + 1 >= num_chunks {
            if sample_idx >= sample_sizes.len() {
                break;
            }
        }
    }
    if sample_offsets.len() != sample_sizes.len() {
        return Err(format!(
            "MP4/MOV sample table mismatch: {} offsets for {} samples",
            sample_offsets.len(),
            sample_sizes.len()
        ));
    }

    // Reduce fps_num / fps_den by GCD.
    let g = gcd_u32(timescale, sample_delta);
    let fps_num = timescale / g;
    let fps_den = sample_delta / g;

    Ok(Some(ParsedMjp2Track {
        fourcc,
        width,
        height,
        timescale,
        duration_ticks,
        fps_num,
        fps_den,
        jp2_header,
        has_provenance,
        sample_offsets,
        sample_sizes,
        sample_table_lease,
    }))
}

fn has_esds_j2k_oti(ebody: &[u8]) -> bool {
    if ebody.len() <= 78 {
        return false;
    }
    if let Ok(sub) = parse_boxes(&ebody[78..]) {
        for (k, b) in sub {
            if &k == b"esds" {
                // Search for DecoderConfigDescriptor (tag 0x04) followed by OTI 0x6E (JPEG 2000)
                for win in b.windows(4) {
                    if win[0] == 0x04 && (win[2] == 0x6E || win[3] == 0x6E) {
                        return true;
                    }
                }
                for i in 0..b.len().saturating_sub(6) {
                    if b[i] == 0x04 {
                        // Skip variable-length size bytes (0x80.. prefix)
                        let mut p = i + 1;
                        while p < b.len() && (b[p] & 0x80) != 0 {
                            p += 1;
                        }
                        p += 1;
                        if p < b.len() && b[p] == 0x6E {
                            return true;
                        }
                    }
                }
            }
        }
    }
    false
}

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

/// Helper to encode a sequence of frames in memory-budget-aware parallel batches
/// and stream them deterministically into a Motion JPEG 2000 MP4/MOV/MJ2 file.
pub fn encode_frames_to_mjp2(
    frames: &[J2kImage],
    output_path: &Path,
    container: Mjp2Container,
    fps_num: u32,
    fps_den: u32,
    params: &CodestreamEncodeParams,
) -> Result<usize, String> {
    if frames.is_empty() {
        return Err("at least one frame is required to encode Motion JPEG 2000 video".into());
    }
    let first = &frames[0];
    first.validate()?;
    for (idx, frame) in frames.iter().enumerate().skip(1) {
        frame.validate()?;
        validate_frame_metadata_compatible(first, frame, idx)?;
    }
    let frame_working =
        super::estimate_frame_working_bytes(first.width, first.height, first.components.len());
    let plan = super::compute_video_batch_plan(frame_working, frames.len(), params);
    let mut writer = Mjp2Writer::create_with_buffer_size(
        output_path,
        container,
        fps_num,
        fps_den,
        plan.io_buffer_bytes,
    )?;

    for batch in frames.chunks(plan.batch_size) {
        let encoded_batch: Vec<Result<Vec<u8>, String>> = if batch.len() > 1 && plan.workers > 1 {
            let frame_threads = plan.workers.min(batch.len());
            let inner_workers = (plan.workers / frame_threads).max(1);
            let mut per_frame_params = params.clone();
            per_frame_params.workers = inner_workers;
            let next_idx = AtomicUsize::new(0);
            let mut results: Vec<Option<Result<Vec<u8>, String>>> =
                (0..batch.len()).map(|_| None).collect();
            let p_ref = &per_frame_params;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(frame_threads);
                for _ in 0..frame_threads {
                    let next_ref = &next_idx;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let i = next_ref.fetch_add(1, Ordering::Relaxed);
                            if i >= batch.len() {
                                break;
                            }
                            local.push((i, encode_codestream(&batch[i], p_ref)));
                        }
                        local
                    }));
                }
                for h in handles {
                    for (i, r) in h.join().expect("frame encode worker panicked") {
                        results[i] = Some(r);
                    }
                }
            });
            results.into_iter().map(|r| r.unwrap()).collect()
        } else {
            batch
                .iter()
                .map(|f| encode_codestream_with_stats(f, params).map(|(b, _)| b))
                .collect()
        };

        for (frame, cs_res) in batch.iter().zip(encoded_batch.into_iter()) {
            let cs = cs_res?;
            writer.write_encoded_frame(frame, &cs)?;
        }
    }

    writer.finish()
}

/// Decodes a raw codestream directly (re-exported convenience for video frames).
#[allow(dead_code)]
pub fn decode_raw_frame(data: &[u8], workers: usize) -> Result<J2kImage, String> {
    decode_codestream(data, workers)
}
