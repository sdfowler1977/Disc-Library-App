//! Modern video codecs (VP8, VP9, AV1) and broad container/legacy/VHS frame readers
//! for the preview viewport (`IVF`, `AVI`, `FLV`, `YUV4MPEG2`, `DISCTAPE1`, `DV`,
//! `Bink`, `Smacker`, `ASF`, plus Windows Media Foundation native OS fallback).
//!
//! 100% pure Rust (zero `unsafe`, zero external binaries, R1 compliant).

use crate::hevc_av1;
use crate::mezzanine_codecs;
use crate::media_pipeline::{
    av1::Av1Decoder,
    h264::BaselineH264Decoder,
    hevc,
    mpeg2::Mpeg2Reader,
    vp9::{self, Vp9Decoder},
};
use crate::preview_media_io::{
    check_preview_allocation, checked_byte_buffer, checked_u16_buffer, format_smpte_timecode,
    parse_smpte_timecode, yuv420p_to_rgba16_public, ColorMetadata, FrameData, FrameSelector,
    MediaMetadata,
};
use crate::preview_viewport::Cadence;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub use crate::media_pipeline::vp8::decode_vp8_keyframe;

// ===========================================================================
// Pure-Rust VP9 Frame Header & Lossless/Intra Keyframe Decoder
// ===========================================================================

struct MsbBits<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> MsbBits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn read_bit(&mut self) -> Result<u32, String> {
        let idx = self.bit_pos >> 3;
        let b = *self.data.get(idx).ok_or("Truncated video bitstream header")?;
        let bit = (b >> (7 - (self.bit_pos & 7))) & 1;
        self.bit_pos += 1;
        Ok(u32::from(bit))
    }

    fn read_bits(&mut self, count: usize) -> Result<u32, String> {
        let mut out = 0u32;
        for _ in 0..count {
            out = (out << 1) | self.read_bit()?;
        }
        Ok(out)
    }

    fn align_byte(&mut self) {
        let rem = self.bit_pos & 7;
        if rem != 0 {
            self.bit_pos += 8 - rem;
        }
    }

    fn byte_pos(&self) -> usize {
        self.bit_pos >> 3
    }
}

/// Parsed VP9 frame header metadata.
#[derive(Clone, Debug)]
pub struct Vp9FrameInfo {
    pub profile: u8,
    pub keyframe: bool,
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub color: ColorMetadata,
    pub base_q_idx: u8,
    pub compressed_header_offset: usize,
    pub compressed_header_size: usize,
}

/// Unpack a VP9 superframe (trailing marker `0xC0..=0xDF`) returning individual frame slices.
pub fn vp9_unpack_superframe(packet: &[u8]) -> Vec<&[u8]> {
    if packet.len() >= 2 {
        let marker = packet[packet.len() - 1];
        if (marker & 0xE0) == 0xC0 {
            let bytes_per_sz = usize::from((marker >> 3) & 0x03) + 1;
            let num_frames = usize::from(marker & 0x07) + 1;
            let idx_size = 2 + num_frames * bytes_per_sz;
            if idx_size <= packet.len() && packet[packet.len() - idx_size] == marker {
                let tbl = &packet[packet.len() - idx_size + 1..packet.len() - 1];
                let mut frames = Vec::with_capacity(num_frames);
                let mut off = 0usize;
                let mut ok = true;
                for i in 0..num_frames {
                    let mut sz = 0usize;
                    for b in 0..bytes_per_sz {
                        sz |= usize::from(tbl[i * bytes_per_sz + b]) << (b * 8);
                    }
                    if off + sz > packet.len() - idx_size {
                        ok = false;
                        break;
                    }
                    frames.push(&packet[off..off + sz]);
                    off += sz;
                }
                if ok && !frames.is_empty() {
                    return frames;
                }
            }
        }
    }
    vec![packet]
}

/// Parse VP9 uncompressed frame header (Profiles 0–3, 8/10/12-bit, BT.601/709/2020/sRGB).
pub fn parse_vp9_header(data: &[u8]) -> Result<Vp9FrameInfo, String> {
    if data.len() < 10 {
        return Err("Truncated VP9 frame".into());
    }
    let mut br = MsbBits::new(data);
    let frame_marker = br.read_bits(2)?;
    if frame_marker != 2 {
        return Err(format!("Invalid VP9 frame marker {frame_marker}"));
    }
    let profile_low = br.read_bit()?;
    let profile_high = br.read_bit()?;
    let profile = ((profile_high << 1) | profile_low) as u8;
    if profile == 3 {
        let _reserved = br.read_bit()?;
    }
    let show_existing = br.read_bit()?;
    if show_existing != 0 {
        return Err("VP9 show_existing_frame references an earlier frame".into());
    }
    let frame_type = br.read_bit()?; // 0 = keyframe
    let keyframe = frame_type == 0;
    let _show_frame = br.read_bit()?;
    let _error_resilient = br.read_bit()?;
    if !keyframe {
        return Err("VP9 inter frame requires reference frames".into());
    }
    let s0 = br.read_bits(8)?;
    let s1 = br.read_bits(8)?;
    let s2 = br.read_bits(8)?;
    if s0 != 0x49 || s1 != 0x83 || s2 != 0x42 {
        return Err("Invalid VP9 keyframe sync code".into());
    }
    let mut bit_depth = 8u8;
    if profile >= 2 {
        bit_depth = if br.read_bit()? != 0 { 12 } else { 10 };
    }
    let cs = br.read_bits(3)?;
    let mut color = ColorMetadata::default();
    let (space, matrix, primaries) = match cs {
        1 => ("bt601", "bt601", "bt601"),
        2 => ("bt709", "bt709", "bt709"),
        3 | 4 => ("bt601", "bt601", "bt601"),
        5 => ("bt2020", "bt2020nc", "bt2020"),
        7 => ("srgb", "rgb", "bt709"),
        _ => ("bt709", "bt709", "bt709"),
    };
    color.space = space.to_owned();
    color.primaries = primaries.to_owned();
    color.matrix = matrix.to_owned();
    color.hdr = cs == 5 || bit_depth >= 10;
    if cs != 7 {
        let full = br.read_bit()? != 0;
        color.range = if full { "full" } else { "limited" }.to_owned();
        if profile == 1 || profile == 3 {
            let _sub_x = br.read_bit()?;
            let _sub_y = br.read_bit()?;
            let _res = br.read_bit()?;
        }
    } else {
        color.range = "full".to_owned();
        if profile == 1 || profile == 3 {
            let _res = br.read_bit()?;
        }
    }
    let width = br.read_bits(16)? as usize + 1;
    let height = br.read_bits(16)? as usize + 1;
    if br.read_bit()? != 0 {
        // render size
        let _rw = br.read_bits(16)?;
        let _rh = br.read_bits(16)?;
    }
    // Loop filter params
    let _lf_level = br.read_bits(6)?;
    let _lf_sharp = br.read_bits(3)?;
    if br.read_bit()? != 0 && br.read_bit()? != 0 {
        for _ in 0..4 {
            if br.read_bit()? != 0 {
                let _ = br.read_bits(7)?;
            }
        }
        for _ in 0..2 {
            if br.read_bit()? != 0 {
                let _ = br.read_bits(7)?;
            }
        }
    }
    // Quantization params
    let base_q_idx = br.read_bits(8)? as u8;
    for _ in 0..3 {
        if br.read_bit()? != 0 {
            let _ = br.read_bits(5)?;
        }
    }
    // Segmentation
    if br.read_bit()? != 0 {
        return Err("Segmented VP9 frame requires OS decoder".into());
    }
    // Tile info (min/max tile cols/rows)
    let sb64_cols = width.div_ceil(64);
    let mut min_log2 = 0usize;
    while (64usize << min_log2) < sb64_cols {
        min_log2 += 1;
    }
    let mut max_log2 = 0usize;
    while (sb64_cols >> max_log2) >= 4 {
        max_log2 += 1;
    }
    let mut tile_cols_log2 = min_log2;
    while tile_cols_log2 < max_log2 && br.read_bit()? != 0 {
        tile_cols_log2 += 1;
    }
    if br.read_bit()? != 0 {
        let _ = br.read_bit()?;
    }
    let header_size = br.read_bits(16)? as usize;
    br.align_byte();
    Ok(Vp9FrameInfo {
        profile,
        keyframe,
        width,
        height,
        bit_depth,
        color,
        base_q_idx,
        compressed_header_offset: br.byte_pos(),
        compressed_header_size: header_size,
    })
}

/// Convert decoded 8/10/12-bit planar YUV (`u16` samples, 4:2:0/4:2:2/4:4:4) to full 16-bit RGBA.
fn planar_yuv16_to_rgba16(
    y: &[u16],
    u: &[u16],
    v: &[u16],
    width: usize,
    height: usize,
    sub_x: u8,
    sub_y: u8,
    bit_depth: u8,
    color: &ColorMetadata,
    resident: usize,
) -> Result<Vec<u16>, String> {
    let cw = if sub_x != 0 { width.div_ceil(2) } else { width };
    let ch = if sub_y != 0 { height.div_ceil(2) } else { height };
    let samples = width
        .checked_mul(height)
        .and_then(|p| p.checked_mul(4))
        .ok_or("Decoded video dimensions overflow")?;
    let mut out = checked_u16_buffer(samples, resident)?;
    let max_in = f64::from((1u32 << bit_depth) - 1);
    if color.matrix == "rgb" {
        for r in 0..height {
            for c in 0..width {
                let idx = r * width + c;
                let g = (f64::from(y[idx]) / max_in).clamp(0.0, 1.0);
                let b = (f64::from(u[idx]) / max_in).clamp(0.0, 1.0);
                let rv = (f64::from(v[idx]) / max_in).clamp(0.0, 1.0);
                let d = idx * 4;
                out[d] = (rv * 65_535.0).round() as u16;
                out[d + 1] = (g * 65_535.0).round() as u16;
                out[d + 2] = (b * 65_535.0).round() as u16;
                out[d + 3] = 65_535;
            }
        }
        return Ok(out);
    }
    let scale = f64::from(1u32 << (bit_depth.saturating_sub(8)));
    let full = color.range == "full";
    let y_black = if full { 0.0 } else { 16.0 * scale };
    let y_span = if full { max_in } else { 219.0 * scale };
    let c_mid = 128.0 * scale;
    let c_span = if full { max_in } else { 224.0 * scale };
    let (kr, kb) = match color.matrix.as_str() {
        "bt2020nc" | "bt2020" => (0.2627, 0.0593),
        "bt601" => (0.2990, 0.1140),
        _ => (0.2126, 0.0722),
    };
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;

    for r in 0..height {
        let ur = (r >> sub_y).min(ch.saturating_sub(1));
        for c in 0..width {
            let uc = (c >> sub_x).min(cw.saturating_sub(1));
            let yn = (f64::from(y[r * width + c]) - y_black) / y_span;
            let un = (f64::from(u[ur * cw + uc]) - c_mid) / c_span;
            let vn = (f64::from(v[ur * cw + uc]) - c_mid) / c_span;
            let rv = (yn + r_v * vn).clamp(0.0, 1.0);
            let gv = (yn + g_u * un + g_v * vn).clamp(0.0, 1.0);
            let bv = (yn + b_u * un).clamp(0.0, 1.0);
            let d = (r * width + c) * 4;
            out[d] = (rv * 65_535.0).round() as u16;
            out[d + 1] = (gv * 65_535.0).round() as u16;
            out[d + 2] = (bv * 65_535.0).round() as u16;
            out[d + 3] = 65_535;
        }
    }
    Ok(out)
}

fn vp9_frame_color(frame: &vp9::Vp9Frame) -> ColorMetadata {
    let mut color = ColorMetadata::default();
    let (space, matrix, primaries) = match frame.color_space {
        1 | 3 | 4 => ("bt601", "bt601", "bt601"),
        5 => ("bt2020", "bt2020nc", "bt2020"),
        7 => ("srgb", "rgb", "bt709"),
        _ => ("bt709", "bt709", "bt709"),
    };
    color.space = space.to_owned();
    color.primaries = primaries.to_owned();
    color.matrix = matrix.to_owned();
    color.range = if frame.full_range { "full" } else { "limited" }.to_owned();
    color.hdr = frame.color_space == 5 || frame.bit_depth >= 10;
    color
}

fn check_decoded_yuv16_budget(width: usize, height: usize, resident: usize) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    let pixels = width
        .checked_mul(height)
        .ok_or("Decoded video dimensions overflow")?;
    // Account for decoded 16-bit planar YUV (worst-case 4:4:4 = 3 * u16) + RGBA16 output (4 * u16).
    let yuv_bytes = pixels
        .checked_mul(3)
        .and_then(|v| v.checked_mul(2))
        .ok_or("Decoded video plane size overflow")?;
    let rgba_bytes = pixels
        .checked_mul(8)
        .ok_or("Decoded video RGBA16 size overflow")?;
    let total = yuv_bytes
        .checked_add(rgba_bytes)
        .ok_or("Decoded video footprint overflow")?;
    check_preview_allocation(total, resident)
}

/// Pure-Rust VP9 single-packet decoder (real VP9 bitstream entropy/partition/transform decode).
pub fn decode_vp9_packet_pure_rust(
    packet: &[u8],
    resident: usize,
) -> Result<(usize, usize, u8, ColorMetadata, Vec<u16>), String> {
    for sub in vp9_unpack_superframe(packet) {
        if let Ok(info) = parse_vp9_header(sub) {
            check_decoded_yuv16_budget(info.width, info.height, resident)?;
        }
    }
    let mut dec = Vp9Decoder::new();
    let frame = dec.decode_packet(packet)?;
    let color = vp9_frame_color(&frame);
    let rgba16 = planar_yuv16_to_rgba16(
        &frame.y,
        &frame.u,
        &frame.v,
        frame.width,
        frame.height,
        frame.subsampling_x,
        frame.subsampling_y,
        frame.bit_depth,
        &color,
        resident,
    )?;
    Ok((frame.width, frame.height, frame.bit_depth, color, rgba16))
}

/// Pure-Rust VP9 multi-frame GOP decoder (decodes keyframe + inter-coded P-frames in pure Rust
/// on all targets including Linux and Windows).
pub fn decode_vp9_sequence_pure_rust(
    packets: &[Vec<u8>],
    resident: usize,
) -> Result<(usize, usize, u8, ColorMetadata, Vec<u16>), String> {
    if packets.is_empty() {
        return Err("Empty VP9 packet sequence".into());
    }
    for pkt in packets {
        for sub in vp9_unpack_superframe(pkt) {
            if let Ok(info) = parse_vp9_header(sub) {
                check_decoded_yuv16_budget(info.width, info.height, resident)?;
            }
        }
    }
    let mut dec = Vp9Decoder::new();
    let mut last = None;
    for pkt in packets {
        last = Some(dec.decode_packet(pkt)?);
    }
    let frame = last.ok_or("VP9 decoder produced no frame")?;
    let color = vp9_frame_color(&frame);
    let rgba16 = planar_yuv16_to_rgba16(
        &frame.y,
        &frame.u,
        &frame.v,
        frame.width,
        frame.height,
        frame.subsampling_x,
        frame.subsampling_y,
        frame.bit_depth,
        &color,
        resident,
    )?;
    Ok((frame.width, frame.height, frame.bit_depth, color, rgba16))
}

// ===========================================================================
// Pure-Rust AV1 OBU Parser & Sequence/Frame Header Inspector
// ===========================================================================

fn read_leb128(data: &[u8]) -> Result<(u64, usize), String> {
    let mut val = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        val |= u64::from(b & 0x7F) << (i * 7);
        if (b & 0x80) == 0 {
            return Ok((val, i + 1));
        }
    }
    Err("Truncated AV1 LEB128".into())
}

/// Parsed AV1 sequence metadata extracted from `OBU_SEQUENCE_HEADER`.
#[derive(Clone, Debug)]
pub struct Av1SeqMeta {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub color: ColorMetadata,
}

/// Extract sequence header metadata and frame payload from an AV1 OBU stream.
pub fn parse_av1_obus(data: &[u8]) -> Result<(Option<Av1SeqMeta>, Vec<(u8, &[u8])>), String> {
    let mut pos = 0usize;
    let mut obus = Vec::new();
    let mut seq_meta = None;
    while pos < data.len() {
        let obu_start = pos;
        let hdr = data[pos];
        if (hdr & 0x80) != 0 {
            return Err("Invalid AV1 OBU forbidden bit".into());
        }
        let obu_type = (hdr >> 3) & 0x0F;
        let has_ext = (hdr & 0x04) != 0;
        let has_size = (hdr & 0x02) != 0;
        pos += 1;
        if has_ext {
            if pos >= data.len() {
                return Err("Truncated AV1 OBU extension header".into());
            }
            pos += 1;
        }
        let payload_len = if has_size {
            let (sz, used) = read_leb128(&data[pos..])?;
            pos += used;
            sz as usize
        } else {
            data.len() - pos
        };
        if pos + payload_len > data.len() {
            return Err("Truncated AV1 OBU payload".into());
        }
        let payload = &data[pos..pos + payload_len];
        pos += payload_len;
        if obu_type == 1 {
            // OBU_SEQUENCE_HEADER — reuse `hevc_av1::parse_sequence_header`!
            if let Ok(sh) = hevc_av1::parse_sequence_header(&data[obu_start..pos]) {
                let mut color = ColorMetadata::default();
                let (primaries, transfer, matrix, full_range) = match sh.colour {
                    Some(c) => {
                        let p = match c.primaries {
                            9 => "bt2020",
                            12 => "display_p3",
                            5 | 6 => "bt601",
                            _ => "bt709",
                        };
                        let t = match c.transfer_characteristics {
                            16 => "pq",
                            18 => "hlg",
                            8 => "linear",
                            13 => "srgb",
                            _ => "bt709",
                        };
                        let m = match c.matrix_coefficients {
                            9 | 10 => "bt2020nc",
                            5 | 6 => "bt601",
                            0 => "rgb",
                            _ => "bt709",
                        };
                        (p, t, m, c.full_range)
                    }
                    None => ("bt709", "bt709", "bt709", false),
                };
                color.primaries = primaries.to_owned();
                color.space = primaries.to_owned();
                color.transfer = transfer.to_owned();
                color.matrix = matrix.to_owned();
                color.range = if full_range { "full" } else { "limited" }.to_owned();
                color.hdr = matches!(transfer, "pq" | "hlg") || primaries == "bt2020" || sh.bit_depth >= 10;
                color.content_peak_nits = if color.hdr { 1000.0 } else { 100.0 };
                color.display_peak_nits = color.content_peak_nits;
                color.target_space = color.space.clone();
                color.target_transfer = color.transfer.clone();
                seq_meta = Some(Av1SeqMeta {
                    width: sh.width as usize,
                    height: sh.height as usize,
                    bit_depth: sh.bit_depth,
                    color,
                });
            }
        }
        obus.push((obu_type, payload));
    }
    Ok((seq_meta, obus))
}

fn av1_frame_color(frame: &crate::media_pipeline::av1::Av1Frame) -> ColorMetadata {
    let mut color = ColorMetadata::default();
    let primaries = match frame.color_primaries {
        9 => "bt2020",
        12 => "display_p3",
        5 | 6 => "bt601",
        _ => "bt709",
    };
    let transfer = match frame.transfer_characteristics {
        16 => "pq",
        18 => "hlg",
        8 => "linear",
        13 => "srgb",
        _ => "bt709",
    };
    let matrix = match frame.matrix_coefficients {
        9 | 10 => "bt2020nc",
        5 | 6 => "bt601",
        0 => "rgb",
        _ => "bt709",
    };
    color.primaries = primaries.to_owned();
    color.space = primaries.to_owned();
    color.transfer = transfer.to_owned();
    color.matrix = matrix.to_owned();
    color.range = if frame.full_range { "full" } else { "limited" }.to_owned();
    color.hdr = matches!(transfer, "pq" | "hlg") || primaries == "bt2020" || frame.bit_depth >= 10;
    color.content_peak_nits = if color.hdr { 1000.0 } else { 100.0 };
    color.display_peak_nits = color.content_peak_nits;
    color.target_space = color.space.clone();
    color.target_transfer = color.transfer.clone();
    color
}

/// Pure-Rust AV1 single-packet OBU decoder (real Daala multi-symbol arithmetic & transform decode).
pub fn decode_av1_packet_pure_rust(
    packet: &[u8],
    config_record: &[u8],
    resident: usize,
) -> Result<(usize, usize, u8, ColorMetadata, Vec<u16>), String> {
    if config_record.len() > 4 {
        if let Ok((Some(meta), _)) = parse_av1_obus(&config_record[4..]) {
            check_decoded_yuv16_budget(meta.width, meta.height, resident)?;
        }
    }
    if let Ok((Some(meta), _)) = parse_av1_obus(packet) {
        check_decoded_yuv16_budget(meta.width, meta.height, resident)?;
    }
    let mut dec = Av1Decoder::new();
    dec.load_config_record(config_record);
    let frame = dec.decode_packet(packet)?;
    let color = av1_frame_color(&frame);
    let rgba16 = planar_yuv16_to_rgba16(
        &frame.y,
        &frame.u,
        &frame.v,
        frame.width,
        frame.height,
        frame.subsampling_x,
        frame.subsampling_y,
        frame.bit_depth,
        &color,
        resident,
    )?;
    Ok((frame.width, frame.height, frame.bit_depth, color, rgba16))
}

/// Pure-Rust AV1 multi-frame GOP decoder (decodes keyframe + inter-coded P-frames in pure Rust
/// on all targets including Linux and Windows).
pub fn decode_av1_sequence_pure_rust(
    packets: &[Vec<u8>],
    config_record: &[u8],
    resident: usize,
) -> Result<(usize, usize, u8, ColorMetadata, Vec<u16>), String> {
    if packets.is_empty() {
        return Err("Empty AV1 packet sequence".into());
    }
    if config_record.len() > 4 {
        if let Ok((Some(meta), _)) = parse_av1_obus(&config_record[4..]) {
            check_decoded_yuv16_budget(meta.width, meta.height, resident)?;
        }
    }
    for pkt in packets {
        if let Ok((Some(meta), _)) = parse_av1_obus(pkt) {
            check_decoded_yuv16_budget(meta.width, meta.height, resident)?;
        }
    }
    let mut dec = Av1Decoder::new();
    dec.load_config_record(config_record);
    let mut last = None;
    for pkt in packets {
        last = Some(dec.decode_packet(pkt)?);
    }
    let frame = last.ok_or("AV1 decoder produced no frame")?;
    let color = av1_frame_color(&frame);
    let rgba16 = planar_yuv16_to_rgba16(
        &frame.y,
        &frame.u,
        &frame.v,
        frame.width,
        frame.height,
        frame.subsampling_x,
        frame.subsampling_y,
        frame.bit_depth,
        &color,
        resident,
    )?;
    Ok((frame.width, frame.height, frame.bit_depth, color, rgba16))
}

// ===========================================================================
// Native OS Media Foundation Hardware/Codec Decode Fallback (Windows)
// ===========================================================================

#[cfg(windows)]
pub fn decode_via_os_media_reader(
    path: &Path,
    selector: &FrameSelector,
    color_hint: Option<ColorMetadata>,
    container_label: &str,
    codec_label: &str,
    resident: usize,
) -> Result<FrameData, String> {
    let target_frame = if let Some(idx) = selector.frame {
        idx
    } else if let Some(ref tc) = selector.timecode {
        // Probe first to get true source fps before parsing SMPTE timecode.
        let info = disc_os_ffi::media_mf::probe(path)?;
        let fps = if info.fps.0 > 0 && info.fps.1 > 0 {
            info.fps
        } else {
            (24, 1)
        };
        parse_smpte_timecode(tc, fps)?
    } else {
        0
    };
    let (w, h, fps, duration_ms, time_ms, nv12) =
        disc_os_ffi::media_mf::decode_video_frame_nv12(path, target_frame, selector.time_ms)?;
    let (w_us, h_us) = (w as usize, h as usize);
    let y_len = w_us * h_us;
    let cw = w_us.div_ceil(2);
    let ch = h_us.div_ceil(2);
    if nv12.len() < y_len + cw * ch * 2 {
        return Err("OS decoder returned truncated NV12 frame".into());
    }
    let y_plane = &nv12[..y_len];
    let uv = &nv12[y_len..y_len + cw * ch * 2];
    let mut u_plane = vec![128u8; cw * ch];
    let mut v_plane = vec![128u8; cw * ch];
    for i in 0..(cw * ch) {
        u_plane[i] = uv[i * 2];
        v_plane[i] = uv[i * 2 + 1];
    }
    let color = color_hint.unwrap_or_else(|| ColorMetadata {
        space: "bt709".to_owned(),
        transfer: "bt709".to_owned(),
        primaries: "bt709".to_owned(),
        matrix: "bt709".to_owned(),
        range: "limited".to_owned(),
        ..Default::default()
    });
    let rgba16 = yuv420p_to_rgba16_public(y_plane, &u_plane, &v_plane, w_us, h_us, &color, resident)?;
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let frame_count = cadence.frame_at(duration_ms).max(target_frame + 1);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: container_label.to_owned(),
        codec: codec_label.to_owned(),
        bit_depth: 8,
        channels: 3,
        has_alpha: false,
        frame_index: target_frame,
        frame_count,
        duration_ms,
        fps,
        pixel_aspect: (1, 1),
        time_ms,
        timecode: format_smpte_timecode(target_frame, fps),
        interlaced: false,
    };
    FrameData::from_rgba16(w, h, rgba16, 8, false, color, media)
}

#[cfg(not(windows))]
pub fn decode_via_os_media_reader(
    path: &Path,
    _selector: &FrameSelector,
    _color_hint: Option<ColorMetadata>,
    _container_label: &str,
    codec_label: &str,
    _resident: usize,
) -> Result<FrameData, String> {
    Err(format!(
        "{}: {codec_label} inter-coded decode requires an OS media decoder on this target",
        path.display()
    ))
}

// ===========================================================================
// Container Readers: IVF (`DKIF`), YUV4MPEG2 (`.y4m`), VHS `DISCTAPE1`, AVI, FLV
// ===========================================================================

/// Stream a frame from an IVF (`DKIF`) container carrying VP8, VP9, or AV1 frames
/// using O(1)-memory frame-index scanning and R16-budgeted per-packet reads (never loads
/// the whole file into memory).
pub fn read_ivf_frame(
    path: &Path,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let io_err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_err)?;
    let file_len = file.metadata().map_err(io_err)?.len();
    let mut hdr = [0u8; 32];
    file.read_exact(&mut hdr)
        .map_err(|_| "Invalid IVF header".to_owned())?;
    if &hdr[0..4] != b"DKIF" {
        return Err("Invalid IVF header".into());
    }
    let fourcc: [u8; 4] = hdr[8..12].try_into().unwrap();
    let width = u16::from_le_bytes([hdr[12], hdr[13]]) as u32;
    let height = u16::from_le_bytes([hdr[14], hdr[15]]) as u32;
    let rate = u32::from_le_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]).max(1);
    let scale = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]).max(1);
    let fps = (rate, scale);

    // Index (payload_offset, size, pts) via seeking — zero full-file allocation.
    let mut index: Vec<(u64, usize, u64)> = Vec::new();
    let mut pos = 32u64;
    let mut fhdr = [0u8; 12];
    while pos + 12 <= file_len {
        file.seek(SeekFrom::Start(pos)).map_err(io_err)?;
        if file.read_exact(&mut fhdr).is_err() {
            break;
        }
        let fsize = u32::from_le_bytes([fhdr[0], fhdr[1], fhdr[2], fhdr[3]]) as usize;
        let pts = u64::from_le_bytes([
            fhdr[4], fhdr[5], fhdr[6], fhdr[7], fhdr[8], fhdr[9], fhdr[10], fhdr[11],
        ]);
        let payload_off = pos + 12;
        if payload_off + (fsize as u64) > file_len {
            break;
        }
        index.push((payload_off, fsize, pts));
        pos = payload_off + (fsize as u64);
    }
    if index.is_empty() {
        return Err("IVF container contains no frames".into());
    }
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let idx = resolve_idx(selector, fps, index.len())?;
    let color = ColorMetadata {
        space: "bt709".to_owned(),
        transfer: "bt709".to_owned(),
        primaries: "bt709".to_owned(),
        matrix: "bt709".to_owned(),
        range: "limited".to_owned(),
        ..Default::default()
    };

    let read_packet = |f: &mut std::fs::File, off: u64, sz: usize, cur_res: usize| -> Result<Vec<u8>, String> {
        let mut pkt = checked_byte_buffer(sz, cur_res)?;
        f.seek(SeekFrom::Start(off)).map_err(io_err)?;
        f.read_exact(&mut pkt).map_err(io_err)?;
        Ok(pkt)
    };

    let (w, h, bit_depth, color_out, rgba16, codec_label) = match &fourcc {
        b"VP80" => {
            let (off, sz, _) = index[idx];
            let packet = read_packet(&mut file, off, sz, resident)?;
            let (dw, dh, y, u, v) = decode_vp8_keyframe(&packet)?;
            let rgba16 = yuv420p_to_rgba16_public(
                &y,
                &u,
                &v,
                dw,
                dh,
                &color,
                resident.saturating_add(packet.len()),
            )?;
            (dw as u32, dh as u32, 8u8, color, rgba16, "vp8")
        }
        b"VP90" => {
            check_decoded_yuv16_budget(width as usize, height as usize, resident)?;
            // Stream GOP packets up to `idx` through pure-Rust stateful Vp9Decoder
            // so inter-coded P-frames decode cleanly on Linux & Windows with bounded memory.
            let mut dec = Vp9Decoder::new();
            let mut decoded_frame = None;
            let mut ok = true;
            for &(off, sz, _) in &index[..=idx] {
                let pkt = read_packet(&mut file, off, sz, resident)?;
                for sub in vp9_unpack_superframe(&pkt) {
                    if let Ok(info) = parse_vp9_header(sub) {
                        check_decoded_yuv16_budget(
                            info.width,
                            info.height,
                            resident.saturating_add(pkt.len()),
                        )?;
                    }
                }
                match dec.decode_packet(&pkt) {
                    Ok(f) => decoded_frame = Some(f),
                    Err(e) if e.contains("memory budget") => return Err(e),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let frame = decoded_frame.ok_or("VP9 IVF stream produced no frame")?;
                let c = vp9_frame_color(&frame);
                let r = planar_yuv16_to_rgba16(
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.width,
                    frame.height,
                    frame.subsampling_x,
                    frame.subsampling_y,
                    frame.bit_depth,
                    &c,
                    resident,
                )?;
                (frame.width as u32, frame.height as u32, frame.bit_depth, c, r, "vp9")
            } else {
                return decode_via_os_media_reader(path, selector, Some(color), "ivf", "vp9", resident);
            }
        }
        b"AV01" => {
            check_decoded_yuv16_budget(width as usize, height as usize, resident)?;
            let mut dec = Av1Decoder::new();
            let mut decoded_frame = None;
            let mut ok = true;
            for &(off, sz, _) in &index[..=idx] {
                let pkt = read_packet(&mut file, off, sz, resident)?;
                if let Ok((Some(meta), _)) = parse_av1_obus(&pkt) {
                    check_decoded_yuv16_budget(
                        meta.width,
                        meta.height,
                        resident.saturating_add(pkt.len()),
                    )?;
                }
                match dec.decode_packet(&pkt) {
                    Ok(f) => decoded_frame = Some(f),
                    Err(e) if e.contains("memory budget") => return Err(e),
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let frame = decoded_frame.ok_or("AV1 IVF stream produced no frame")?;
                let c = av1_frame_color(&frame);
                let r = planar_yuv16_to_rgba16(
                    &frame.y,
                    &frame.u,
                    &frame.v,
                    frame.width,
                    frame.height,
                    frame.subsampling_x,
                    frame.subsampling_y,
                    frame.bit_depth,
                    &c,
                    resident,
                )?;
                (frame.width as u32, frame.height as u32, frame.bit_depth, c, r, "av1")
            } else {
                return decode_via_os_media_reader(path, selector, Some(color), "ivf", "av1", resident);
            }
        }
        other => {
            return Err(format!(
                "Unsupported IVF codec {:?}",
                String::from_utf8_lossy(other)
            ));
        }
    };
    let _ = (width, height);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "ivf".to_owned(),
        codec: codec_label.to_owned(),
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: index.len() as u64,
        duration_ms: cadence.time_at(index.len() as u64),
        fps,
        pixel_aspect: (1, 1),
        time_ms: cadence.time_at(idx as u64),
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced: false,
    };
    FrameData::from_rgba16(w, h, rgba16, bit_depth, false, color_out, media)
}

/// Stream a single frame from a YUV4MPEG2 (`.y4m`) file (8/10/12/16-bit 4:2:0, 4:2:2, 4:4:4)
/// using seek-based frame indexing and R16-budgeted single-frame reads (never reads the full file).
pub fn read_y4m_frame(
    path: &Path,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let io_err = |e: std::io::Error| format!("{}: {e}", path.display());
    let file = std::fs::File::open(path).map_err(io_err)?;
    let file_len = file.metadata().map_err(io_err)?.len();
    let mut reader = BufReader::new(file);
    let mut hdr_line = Vec::new();
    let hdr_bytes = reader.read_until(b'\n', &mut hdr_line).map_err(io_err)?;
    if hdr_bytes == 0 || !hdr_line.ends_with(b"\n") {
        return Err("Invalid Y4M header (missing newline)".into());
    }
    let hdr = std::str::from_utf8(&hdr_line[..hdr_line.len() - 1])
        .map_err(|_| "Invalid UTF-8 in Y4M header")?;
    if !hdr.starts_with("YUV4MPEG2") {
        return Err("Invalid Y4M signature".into());
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut fps = (24u32, 1u32);
    let mut par = (1u32, 1u32);
    let mut interlaced = false;
    let mut chroma = "420".to_owned();
    for tok in hdr.split_whitespace().skip(1) {
        if let Some(w) = tok.strip_prefix('W') {
            width = w.parse().map_err(|_| "Invalid Y4M width")?;
        } else if let Some(h) = tok.strip_prefix('H') {
            height = h.parse().map_err(|_| "Invalid Y4M height")?;
        } else if let Some(f) = tok.strip_prefix('F') {
            if let Some((n, d)) = f.split_once(':') {
                fps = (n.parse().unwrap_or(24).max(1), d.parse().unwrap_or(1).max(1));
            }
        } else if let Some(a) = tok.strip_prefix('A') {
            if let Some((n, d)) = a.split_once(':') {
                let pn = n.parse().unwrap_or(1);
                let pd = d.parse().unwrap_or(1);
                if pn > 0 && pd > 0 {
                    par = (pn, pd);
                }
            }
        } else if let Some(i) = tok.strip_prefix('I') {
            interlaced = matches!(i, "t" | "b" | "m");
        } else if let Some(c) = tok.strip_prefix('C') {
            chroma = c.to_owned();
        }
    }
    if width == 0 || height == 0 {
        return Err("Y4M header missing width or height".into());
    }
    let bit_depth: u8 = if chroma.contains("p16") {
        16
    } else if chroma.contains("p12") {
        12
    } else if chroma.contains("p10") {
        10
    } else {
        8
    };
    let bps = if bit_depth > 8 { 2usize } else { 1usize };
    let (cw, ch) = if chroma.starts_with("444") {
        (width, height)
    } else if chroma.starts_with("422") {
        (width.div_ceil(2), height)
    } else if chroma.starts_with("mono") {
        (0, 0)
    } else {
        (width.div_ceil(2), height.div_ceil(2))
    };
    let y_bytes = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(bps))
        .ok_or("Y4M dimensions overflow")?;
    let c_bytes = cw
        .checked_mul(ch)
        .and_then(|v| v.checked_mul(bps))
        .ok_or("Y4M chroma dimensions overflow")?;
    let frame_bytes = y_bytes
        .checked_add(c_bytes.checked_mul(2).ok_or("Y4M frame size overflow")?)
        .ok_or("Y4M frame size overflow")?;

    // Scan frame payload offsets without reading pixel bytes into RAM.
    let mut frame_starts: Vec<u64> = Vec::new();
    let mut pos = hdr_bytes as u64;
    let mut line_buf = Vec::with_capacity(64);
    while pos < file_len {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf).map_err(io_err)?;
        if n == 0 || !line_buf.starts_with(b"FRAME") || !line_buf.ends_with(b"\n") {
            break;
        }
        let payload_start = pos + n as u64;
        if payload_start + frame_bytes as u64 > file_len {
            break;
        }
        frame_starts.push(payload_start);
        pos = payload_start + frame_bytes as u64;
        reader.seek(SeekFrom::Start(pos)).map_err(io_err)?;
    }
    if frame_starts.is_empty() {
        return Err("Y4M stream contains no complete frames".into());
    }
    let idx = resolve_idx(selector, fps, frame_starts.len())?;
    let mut frame_buf = checked_byte_buffer(frame_bytes, resident)?;
    let mut raw_file = reader.into_inner();
    raw_file
        .seek(SeekFrom::Start(frame_starts[idx]))
        .map_err(io_err)?;
    raw_file.read_exact(&mut frame_buf).map_err(io_err)?;

    let y_raw = &frame_buf[..y_bytes];
    let u_raw = &frame_buf[y_bytes..y_bytes + c_bytes];
    let v_raw = &frame_buf[y_bytes + c_bytes..frame_bytes];

    let color = ColorMetadata {
        space: "bt709".to_owned(),
        transfer: "bt709".to_owned(),
        primaries: "bt709".to_owned(),
        matrix: "bt709".to_owned(),
        range: "limited".to_owned(),
        hdr: bit_depth >= 10,
        ..Default::default()
    };

    let mut rgba16 = checked_u16_buffer(width * height * 4, resident.saturating_add(frame_bytes))?;
    let max_val = ((1u32 << bit_depth) - 1) as f64;
    let y_black = 16.0 * (f64::from(1u32 << (bit_depth - 8)));
    let y_span = 219.0 * (f64::from(1u32 << (bit_depth - 8)));
    let c_mid = 128.0 * (f64::from(1u32 << (bit_depth - 8)));
    let c_span = 224.0 * (f64::from(1u32 << (bit_depth - 8)));
    let _ = max_val;
    let rd = |buf: &[u8], i: usize| -> f64 {
        if bps == 1 {
            f64::from(buf[i])
        } else {
            f64::from(u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]))
        }
    };
    let (kr, kb) = (0.2126, 0.0722);
    let kg = 1.0 - kr - kb;
    let r_v = 2.0 * (1.0 - kr);
    let b_u = 2.0 * (1.0 - kb);
    let g_u = -2.0 * kb * (1.0 - kb) / kg;
    let g_v = -2.0 * kr * (1.0 - kr) / kg;
    for r in 0..height {
        for c in 0..width {
            let yn = (rd(y_raw, r * width + c) - y_black) / y_span;
            let (un, vn) = if cw > 0 && ch > 0 {
                let ux = (c * cw / width).min(cw - 1);
                let uy = (r * ch / height).min(ch - 1);
                (
                    (rd(u_raw, uy * cw + ux) - c_mid) / c_span,
                    (rd(v_raw, uy * cw + ux) - c_mid) / c_span,
                )
            } else {
                (0.0, 0.0)
            };
            let rv = (yn + r_v * vn).clamp(0.0, 1.0);
            let gv = (yn + g_u * un + g_v * vn).clamp(0.0, 1.0);
            let bv = (yn + b_u * un).clamp(0.0, 1.0);
            let d = (r * width + c) * 4;
            rgba16[d] = (rv * 65_535.0).round() as u16;
            rgba16[d + 1] = (gv * 65_535.0).round() as u16;
            rgba16[d + 2] = (bv * 65_535.0).round() as u16;
            rgba16[d + 3] = 65_535;
        }
    }

    let cadence = Cadence::from_parts(fps.0, fps.1);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "y4m".to_owned(),
        codec: format!("raw_yuv_{chroma}"),
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: frame_starts.len() as u64,
        duration_ms: cadence.time_at(frame_starts.len() as u64),
        fps,
        pixel_aspect: par,
        time_ms: cadence.time_at(idx as u64),
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16(
        width as u32,
        height as u32,
        rgba16,
        bit_depth,
        false,
        color,
        media,
    )
}

/// Read one VHS capture frame directly from a native `DISCTAPE1` file at O(1) seek cost.
pub fn read_disctape_frame(
    path: &Path,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hdr = [0u8; 49];
    f.read_exact(&mut hdr)
        .map_err(|e| format!("{}: truncated DISCTAPE1 header ({e})", path.display()))?;
    if &hdr[0..9] != b"DISCTAPE1" {
        return Err("Invalid DISCTAPE1 signature".into());
    }
    let version = u32::from_le_bytes([hdr[9], hdr[10], hdr[11], hdr[12]]);
    if version != 1 {
        return Err(format!("Unsupported DISCTAPE version {version}"));
    }
    let width = u32::from_le_bytes([hdr[13], hdr[14], hdr[15], hdr[16]]) as usize;
    let height = u32::from_le_bytes([hdr[17], hdr[18], hdr[19], hdr[20]]) as usize;
    let field_order = u32::from_le_bytes([hdr[21], hdr[22], hdr[23], hdr[24]]);
    let count = u64::from_le_bytes([
        hdr[25], hdr[26], hdr[27], hdr[28], hdr[29], hdr[30], hdr[31], hdr[32],
    ]) as usize;
    if width < 2 || height < 2 || count == 0 {
        return Err("Invalid DISCTAPE1 geometry or empty tape".into());
    }
    let fps = if height >= 576 { (25, 1) } else { (30_000, 1_001) };
    let idx = resolve_idx(selector, fps, count)?;
    let y_len = width.checked_mul(height).ok_or("Tape frame dimensions overflow")?;
    let c_len = (width / 2)
        .checked_mul(height / 2)
        .ok_or("Tape chroma dimensions overflow")?;
    let frame_bytes = y_len
        .checked_add(c_len.checked_mul(2).ok_or("Tape frame size overflow")?)
        .ok_or("Tape frame size overflow")?;
    let seek_pos = 49u64
        .checked_add((idx as u64).checked_mul(frame_bytes as u64).ok_or("Tape offset overflow")?)
        .ok_or("Tape offset overflow")?;
    f.seek(SeekFrom::Start(seek_pos))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = checked_byte_buffer(frame_bytes, resident)?;
    f.read_exact(&mut buf)
        .map_err(|e| format!("{}: truncated tape frame ({e})", path.display()))?;
    let color = ColorMetadata {
        space: "bt601".to_owned(),
        transfer: "bt601".to_owned(),
        primaries: "bt601".to_owned(),
        matrix: "bt601".to_owned(),
        range: "limited".to_owned(),
        ..Default::default()
    };
    let rgba16 = yuv420p_to_rgba16_public(
        &buf[..y_len],
        &buf[y_len..y_len + c_len],
        &buf[y_len + c_len..],
        width,
        height,
        &color,
        resident.saturating_add(frame_bytes),
    )?;
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "disctape".to_owned(),
        codec: "raw_yuv420_vhs".to_owned(),
        bit_depth: 8,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: count as u64,
        duration_ms: cadence.time_at(count as u64),
        fps,
        pixel_aspect: (1, 1),
        time_ms: cadence.time_at(idx as u64),
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced: field_order == 2 || field_order == 3,
    };
    FrameData::from_rgba16(width as u32, height as u32, rgba16, 8, false, color, media)
}

/// Stream a video frame from a RIFF AVI container (MJPEG, Uncompressed RGB/BGRA/UYVY/YUY2/I420,
/// ProRes, DNxHD, H.264, or OS fallback) using seek-based RIFF chunk indexing and R16-budgeted
/// per-frame reads (never reads the entire AVI into memory).
pub fn read_avi_frame(
    path: &Path,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let io_err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_err)?;
    let file_len = file.metadata().map_err(io_err)?.len();
    let mut riff = [0u8; 12];
    file.read_exact(&mut riff)
        .map_err(|_| "Invalid AVI RIFF header".to_owned())?;
    if &riff[0..4] != b"RIFF" || &riff[8..12] != b"AVI " {
        return Err("Invalid AVI RIFF header".into());
    }
    let mut width = 0usize;
    let mut height = 0usize;
    let mut bit_count = 24u16;
    let mut fourcc = [0u8; 4];
    let mut fps = (25u32, 1u32);
    let mut video_stream_num: Option<u8> = None;
    let mut current_stream_idx = 0u8;
    let mut current_is_vids = false;
    let mut frame_index: Vec<(u64, usize)> = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn walk_avi_file(
        file: &mut std::fs::File,
        start: u64,
        end_bound: u64,
        width: &mut usize,
        height: &mut usize,
        bit_count: &mut u16,
        fourcc: &mut [u8; 4],
        fps: &mut (u32, u32),
        video_stream_num: &mut Option<u8>,
        current_stream_idx: &mut u8,
        current_is_vids: &mut bool,
        frame_index: &mut Vec<(u64, usize)>,
    ) {
        let mut p = start;
        let mut chdr = [0u8; 8];
        while p + 8 <= end_bound {
            if file.seek(SeekFrom::Start(p)).is_err() || file.read_exact(&mut chdr).is_err() {
                break;
            }
            let id = &chdr[0..4];
            let sz = u32::from_le_bytes([chdr[4], chdr[5], chdr[6], chdr[7]]) as u64;
            let body_start = p + 8;
            let body_end = (body_start + sz).min(end_bound);
            if id == b"LIST" && body_end >= body_start + 4 {
                let mut ltype = [0u8; 4];
                if file.read_exact(&mut ltype).is_ok() {
                    if &ltype == b"strl" {
                        *current_is_vids = false;
                    }
                    walk_avi_file(
                        file,
                        body_start + 4,
                        body_end,
                        width,
                        height,
                        bit_count,
                        fourcc,
                        fps,
                        video_stream_num,
                        current_stream_idx,
                        current_is_vids,
                        frame_index,
                    );
                    if &ltype == b"strl" {
                        *current_stream_idx = current_stream_idx.saturating_add(1);
                    }
                }
            } else if id == b"avih" && sz >= 40 && sz <= 65_536 {
                let mut body = vec![0u8; sz as usize];
                if file.read_exact(&mut body).is_ok() {
                    let us_per_frame = u32::from_le_bytes([body[0], body[1], body[2], body[3]]);
                    if us_per_frame > 0 {
                        *fps = ((1_000_000 + us_per_frame / 2) / us_per_frame, 1);
                    }
                    *width = u32::from_le_bytes([body[32], body[33], body[34], body[35]]) as usize;
                    *height = u32::from_le_bytes([body[36], body[37], body[38], body[39]]) as usize;
                }
            } else if id == b"strh" && sz >= 28 && sz <= 65_536 {
                let mut body = vec![0u8; sz as usize];
                if file.read_exact(&mut body).is_ok() && &body[0..4] == b"vids" {
                    *current_is_vids = true;
                    if video_stream_num.is_none() {
                        *video_stream_num = Some(*current_stream_idx);
                    }
                    let scale = u32::from_le_bytes([body[20], body[21], body[22], body[23]]);
                    let rate = u32::from_le_bytes([body[24], body[25], body[26], body[27]]);
                    if scale > 0 && rate > 0 {
                        *fps = (rate, scale);
                    }
                }
            } else if id == b"strf" && *current_is_vids && sz >= 40 && sz <= 65_536 {
                let mut body = vec![0u8; sz as usize];
                if file.read_exact(&mut body).is_ok() {
                    *width =
                        i32::from_le_bytes([body[4], body[5], body[6], body[7]]).unsigned_abs()
                            as usize;
                    *height =
                        i32::from_le_bytes([body[8], body[9], body[10], body[11]]).unsigned_abs()
                            as usize;
                    *bit_count = u16::from_le_bytes([body[14], body[15]]);
                    fourcc.copy_from_slice(&body[16..20]);
                }
            } else if (&id[2..4] == b"dc" || &id[2..4] == b"db") && sz > 0 {
                let snum = ((id[0].wrapping_sub(b'0')) * 10).wrapping_add(id[1].wrapping_sub(b'0'));
                if video_stream_num.is_none_or(|v| v == snum) {
                    frame_index.push((body_start, (body_end - body_start) as usize));
                }
            }
            p = body_end + (sz & 1);
        }
    }

    walk_avi_file(
        &mut file,
        12,
        file_len,
        &mut width,
        &mut height,
        &mut bit_count,
        &mut fourcc,
        &mut fps,
        &mut video_stream_num,
        &mut current_stream_idx,
        &mut current_is_vids,
        &mut frame_index,
    );
    if frame_index.is_empty() || width == 0 || height == 0 {
        return decode_via_os_media_reader(path, selector, None, "avi", "avi_video", resident);
    }
    let idx = resolve_idx(selector, fps, frame_index.len())?;
    let (pkt_off, pkt_sz) = frame_index[idx];
    let mut pkt_buf = checked_byte_buffer(pkt_sz, resident)?;
    file.seek(SeekFrom::Start(pkt_off)).map_err(io_err)?;
    file.read_exact(&mut pkt_buf).map_err(io_err)?;
    let pkt = pkt_buf.as_slice();
    let res_with_pkt = resident.saturating_add(pkt.len());
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let color = ColorMetadata {
        space: "bt601".to_owned(),
        transfer: "bt709".to_owned(),
        primaries: "bt709".to_owned(),
        matrix: "bt601".to_owned(),
        range: "limited".to_owned(),
        ..Default::default()
    };

    let upper: [u8; 4] = [
        fourcc[0].to_ascii_uppercase(),
        fourcc[1].to_ascii_uppercase(),
        fourcc[2].to_ascii_uppercase(),
        fourcc[3].to_ascii_uppercase(),
    ];

    let mut frame = if &upper == b"MJPG" || (pkt.len() >= 2 && pkt[0] == 0xFF && pkt[1] == 0xD8) {
        let mut f = crate::preview_stills::decode_jpeg_bytes(pkt, res_with_pkt)?;
        f.media.codec = "mjpeg".to_owned();
        f
    } else if fourcc == [0, 0, 0, 0] || &upper == b"DIB " {
        // Uncompressed BGR24 / BGRA32 bottom-up DIB
        let bpp = usize::from(bit_count / 8).max(3);
        let stride = (width * bpp).div_ceil(4) * 4;
        if pkt.len() < stride * height {
            return Err("Truncated uncompressed AVI frame".into());
        }
        let mut rgba16 = checked_u16_buffer(width * height * 4, res_with_pkt)?;
        let has_alpha = bpp == 4;
        for y in 0..height {
            let src_y = (height - 1) - y;
            let row = &pkt[src_y * stride..src_y * stride + width * bpp];
            for x in 0..width {
                let d = (y * width + x) * 4;
                rgba16[d] = u16::from(row[x * bpp + 2]) * 257;
                rgba16[d + 1] = u16::from(row[x * bpp + 1]) * 257;
                rgba16[d + 2] = u16::from(row[x * bpp]) * 257;
                rgba16[d + 3] = if has_alpha { u16::from(row[x * bpp + 3]) * 257 } else { 65_535 };
            }
        }
        FrameData::from_rgba16(
            width as u32,
            height as u32,
            rgba16,
            8,
            has_alpha,
            ColorMetadata::default(),
            MediaMetadata {
                codec: if has_alpha { "raw_bgra8" } else { "raw_bgr8" }.to_owned(),
                ..Default::default()
            },
        )?
    } else if &upper == b"I420" || &upper == b"IYUV" || &upper == b"YV12" {
        let yl = width * height;
        let cl = (width / 2) * (height / 2);
        if pkt.len() < yl + 2 * cl {
            return Err("Truncated YUV420 AVI frame".into());
        }
        let (u, v) = if &upper == b"YV12" {
            (&pkt[yl + cl..yl + 2 * cl], &pkt[yl..yl + cl])
        } else {
            (&pkt[yl..yl + cl], &pkt[yl + cl..yl + 2 * cl])
        };
        let rgba16 =
            yuv420p_to_rgba16_public(&pkt[..yl], u, v, width, height, &color, res_with_pkt)?;
        FrameData::from_rgba16(
            width as u32,
            height as u32,
            rgba16,
            8,
            false,
            color,
            MediaMetadata {
                codec: "raw_yuv420".to_owned(),
                ..Default::default()
            },
        )?
    } else if &upper == b"UYVY" || &upper == b"2VUY" || &upper == b"YUY2" || &upper == b"YUYV" {
        let dec = mezzanine_codecs::decode_packed_422_8bit_within_budget(
            pkt,
            width,
            height,
            matches!(&upper, b"UYVY" | b"2VUY"),
            6,
            res_with_pkt,
        )?;
        FrameData::from_rgba16(
            dec.width,
            dec.height,
            dec.rgba16,
            8,
            false,
            color,
            MediaMetadata {
                codec: dec.codec,
                ..Default::default()
            },
        )?
    } else if &upper == b"V210" {
        let dec = mezzanine_codecs::decode_v210_within_budget(pkt, width, height, 1, res_with_pkt)?;
        FrameData::from_rgba16(
            dec.width,
            dec.height,
            dec.rgba16,
            10,
            false,
            color,
            MediaMetadata {
                codec: "v210".to_owned(),
                ..Default::default()
            },
        )?
    } else if &upper == b"APCN"
        || &upper == b"APCH"
        || &upper == b"APCS"
        || &upper == b"APCO"
        || &upper == b"AP4H"
    {
        let dec = mezzanine_codecs::decode_prores_frame_within_budget(pkt, res_with_pkt)?;
        FrameData::from_rgba16(
            dec.width,
            dec.height,
            dec.rgba16,
            dec.bit_depth,
            dec.has_alpha,
            color,
            MediaMetadata {
                codec: dec.codec,
                ..Default::default()
            },
        )?
    } else if matches!(&upper, b"AVDN" | b"AVDH") {
        let dec = mezzanine_codecs::decode_dnx_frame_within_budget(pkt, res_with_pkt)?;
        let primaries = match dec.primaries {
            9 => "bt2020",
            12 => "display_p3",
            5 | 6 => "bt601",
            _ => "bt709",
        };
        let transfer = match dec.transfer {
            16 => "pq",
            18 => "hlg",
            8 => "linear",
            13 => "srgb",
            6 => "bt601",
            _ => "bt709",
        };
        let matrix = match dec.matrix {
            9 => "bt2020nc",
            10 => "bt2020c",
            5 | 6 => "bt601",
            0 => "rgb",
            _ => "bt709",
        };
        let hdr = matches!(transfer, "pq" | "hlg") || primaries == "bt2020" || dec.bit_depth >= 10;
        let resolved_color = ColorMetadata {
            space: primaries.to_owned(),
            transfer: transfer.to_owned(),
            primaries: primaries.to_owned(),
            matrix: matrix.to_owned(),
            range: if dec.full_range { "full" } else { "limited" }.to_owned(),
            hdr,
            content_peak_nits: if hdr { 1000.0 } else { 100.0 },
            display_peak_nits: if hdr { 1000.0 } else { 100.0 },
            target_space: primaries.to_owned(),
            target_transfer: transfer.to_owned(),
            ..color
        };
        FrameData::from_rgba16(
            dec.width,
            dec.height,
            dec.rgba16,
            dec.bit_depth,
            dec.has_alpha,
            resolved_color,
            MediaMetadata {
                codec: dec.codec,
                has_alpha: dec.has_alpha,
                channels: if dec.has_alpha { 4 } else { 3 },
                interlaced: dec.interlaced,
                ..Default::default()
            },
        )?
    } else if &upper == b"H264" || &upper == b"AVC1" {
        let total_gop: usize = frame_index[..=idx].iter().map(|&(_, s)| s).sum();
        let mut concat = checked_byte_buffer(total_gop, resident)?;
        let mut cursor = 0usize;
        for &(foff, fsz) in &frame_index[..=idx] {
            file.seek(SeekFrom::Start(foff)).map_err(io_err)?;
            file.read_exact(&mut concat[cursor..cursor + fsz]).map_err(io_err)?;
            cursor += fsz;
        }
        let mut dec = BaselineH264Decoder::from_annexb(&concat)?;
        let pics = dec.decode_annexb_stream(&concat)?;
        let pic = pics.last().ok_or("AVI H.264 decoder produced no frame")?;
        let rgba16 = yuv420p_to_rgba16_public(
            &pic.y,
            &pic.u,
            &pic.v,
            pic.width,
            pic.height,
            &color,
            resident.saturating_add(concat.len()),
        )?;
        FrameData::from_rgba16(
            pic.width as u32,
            pic.height as u32,
            rgba16,
            8,
            false,
            color,
            MediaMetadata {
                codec: "h264".to_owned(),
                ..Default::default()
            },
        )?
    } else {
        return decode_via_os_media_reader(
            path,
            selector,
            Some(color),
            "avi",
            &String::from_utf8_lossy(&fourcc).to_ascii_lowercase(),
            resident,
        );
    };

    frame.media.kind = "video".to_owned();
    frame.media.container = "avi".to_owned();
    frame.media.frame_index = idx as u64;
    frame.media.frame_count = frame_index.len() as u64;
    frame.media.fps = fps;
    frame.media.time_ms = cadence.time_at(idx as u64);
    frame.media.duration_ms = cadence.time_at(frame_index.len() as u64);
    frame.media.timecode = format_smpte_timecode(idx as u64, fps);
    Ok(frame)
}

/// Stream a video frame from a Flash Video (`.flv`) container (AVC/H.264 and Enhanced FLV HEVC)
/// using seek-based tag indexing and R16-budgeted GOP reads (never loads the entire FLV file).
pub fn read_flv_frame(
    path: &Path,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let io_err = |e: std::io::Error| format!("{}: {e}", path.display());
    let mut file = std::fs::File::open(path).map_err(io_err)?;
    let file_len = file.metadata().map_err(io_err)?.len();
    let mut flv_hdr = [0u8; 9];
    file.read_exact(&mut flv_hdr)
        .map_err(|_| "Invalid FLV header".to_owned())?;
    if &flv_hdr[0..3] != b"FLV" {
        return Err("Invalid FLV header".into());
    }
    let hdr_len = u32::from_be_bytes([flv_hdr[5], flv_hdr[6], flv_hdr[7], flv_hdr[8]]) as u64;
    let mut pos = hdr_len + 4;
    let mut avcc: Option<Vec<u8>> = None;
    let mut hvcc: Option<Vec<u8>> = None;
    // (ts_ms, keyframe, payload_offset, payload_len)
    let mut sample_index: Vec<(u64, bool, u64, usize)> = Vec::new();
    let mut tag_hdr = [0u8; 11];
    let mut vhdr = [0u8; 8];

    while pos + 11 <= file_len {
        file.seek(SeekFrom::Start(pos)).map_err(io_err)?;
        if file.read_exact(&mut tag_hdr).is_err() {
            break;
        }
        let tag_type = tag_hdr[0];
        let body_len = ((usize::from(tag_hdr[1]) << 16)
            | (usize::from(tag_hdr[2]) << 8)
            | usize::from(tag_hdr[3])) as u64;
        let ts_ms = (u64::from(tag_hdr[7]) << 24)
            | (u64::from(tag_hdr[4]) << 16)
            | (u64::from(tag_hdr[5]) << 8)
            | u64::from(tag_hdr[6]);
        let body_off = pos + 11;
        if body_off + body_len > file_len {
            break;
        }
        if tag_type == 9 && body_len >= 5 {
            let head_read = (body_len as usize).min(8);
            file.read_exact(&mut vhdr[..head_read]).map_err(io_err)?;
            let is_ex = (vhdr[0] & 0x80) != 0;
            let frame_type = (vhdr[0] >> 4) & 0x07;
            let keyframe = frame_type == 1;
            if !is_ex && (vhdr[0] & 0x0F) == 7 {
                let pkt_type = vhdr[1];
                if pkt_type == 0 {
                    let cfg_len = (body_len - 5) as usize;
                    let mut cfg = checked_byte_buffer(cfg_len, resident)?;
                    file.seek(SeekFrom::Start(body_off + 5)).map_err(io_err)?;
                    file.read_exact(&mut cfg).map_err(io_err)?;
                    avcc = Some(cfg);
                } else if pkt_type == 1 {
                    sample_index.push((ts_ms, keyframe, body_off + 5, (body_len - 5) as usize));
                }
            } else if is_ex && body_len >= 8 {
                let pkt_type = vhdr[0] & 0x0F;
                if &vhdr[1..5] == b"hvc1" {
                    if pkt_type == 0 {
                        let cfg_len = (body_len - 5) as usize;
                        let mut cfg = checked_byte_buffer(cfg_len, resident)?;
                        file.seek(SeekFrom::Start(body_off + 5)).map_err(io_err)?;
                        file.read_exact(&mut cfg).map_err(io_err)?;
                        hvcc = Some(cfg);
                    } else if pkt_type == 1 && body_len > 8 {
                        sample_index.push((ts_ms, keyframe, body_off + 8, (body_len - 8) as usize));
                    } else if pkt_type == 3 {
                        sample_index.push((ts_ms, keyframe, body_off + 5, (body_len - 5) as usize));
                    }
                }
            }
        }
        pos = body_off + body_len + 4; // skip PreviousTagSize
    }
    if sample_index.is_empty() {
        return decode_via_os_media_reader(path, selector, None, "flv", "flv_video", resident);
    }
    let fps = if sample_index.len() >= 2 {
        let span = sample_index
            .last()
            .unwrap()
            .0
            .saturating_sub(sample_index[0].0)
            .max(1);
        let hz = (((sample_index.len() - 1) as f64 * 1000.0) / span as f64)
            .round()
            .clamp(1.0, 120.0) as u32;
        (hz, 1)
    } else {
        (30, 1)
    };
    let idx = resolve_idx(selector, fps, sample_index.len())?;
    let color = ColorMetadata {
        space: "bt709".to_owned(),
        transfer: "bt709".to_owned(),
        primaries: "bt709".to_owned(),
        matrix: "bt709".to_owned(),
        range: "limited".to_owned(),
        ..Default::default()
    };

    let (w, h, rgba16, codec_label) = if let Some(ref cfg) = avcc {
        let mut dec = BaselineH264Decoder::from_avcc(cfg)?;
        let start = sample_index[..=idx].iter().rposition(|s| s.1).unwrap_or(0);
        let mut last_pic = None;
        for s in &sample_index[start..=idx] {
            let mut pkt = checked_byte_buffer(s.3, resident)?;
            file.seek(SeekFrom::Start(s.2)).map_err(io_err)?;
            file.read_exact(&mut pkt).map_err(io_err)?;
            last_pic = Some(dec.decode_avcc_sample(&pkt)?);
        }
        let pic = last_pic.ok_or("FLV H.264 decoder produced no frame")?;
        let rgba16 = yuv420p_to_rgba16_public(&pic.y, &pic.u, &pic.v, pic.width, pic.height, &color, resident)?;
        (pic.width as u32, pic.height as u32, rgba16, "h264")
    } else if let Some(ref cfg) = hvcc {
        let mut pkts = Vec::with_capacity(idx + 1);
        let mut acc_res = resident;
        for s in &sample_index[..=idx] {
            let mut pkt = checked_byte_buffer(s.3, acc_res)?;
            file.seek(SeekFrom::Start(s.2)).map_err(io_err)?;
            file.read_exact(&mut pkt).map_err(io_err)?;
            acc_res = acc_res.saturating_add(pkt.len());
            pkts.push(pkt);
        }
        let (w, h, pics) = hevc::decode_hvcc_samples(cfg, &pkts)?;
        let rgb = pics.get(idx).ok_or("FLV HEVC decoder produced no frame")?;
        let mut rgba16 = checked_u16_buffer(w * h * 4, acc_res)?;
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            rgba16[i * 4] = u16::from(px[0]) * 257;
            rgba16[i * 4 + 1] = u16::from(px[1]) * 257;
            rgba16[i * 4 + 2] = u16::from(px[2]) * 257;
            rgba16[i * 4 + 3] = 65_535;
        }
        (w as u32, h as u32, rgba16, "hevc")
    } else {
        return decode_via_os_media_reader(path, selector, Some(color), "flv", "flv_video", resident);
    };

    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "flv".to_owned(),
        codec: codec_label.to_owned(),
        bit_depth: 8,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: sample_index.len() as u64,
        duration_ms: sample_index.last().map_or(0, |s| s.0),
        fps,
        pixel_aspect: (1, 1),
        time_ms: sample_index[idx].0,
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced: false,
    };
    FrameData::from_rgba16(w, h, rgba16, 8, false, color, media)
}

/// Decode Annex-B HEVC elementary stream (e.g. from MPEG-2 TS / M2TS) into a frame.
pub fn decode_hevc_annexb_frame(
    annexb: &[u8],
    selector: &FrameSelector,
    color: ColorMetadata,
    bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
    resident: usize,
) -> Result<FrameData, String> {
    // Split Annex-B start codes into NAL units, build hvcC from VPS/SPS/PPS, and decode access units.
    let mut nals: Vec<&[u8]> = Vec::new();
    let mut i = 0usize;
    let mut start = None;
    while i + 3 <= annexb.len() {
        let sc_len = if i + 4 <= annexb.len() && annexb[i..i + 4] == [0, 0, 0, 1] {
            4
        } else if annexb[i..i + 3] == [0, 0, 1] {
            3
        } else {
            0
        };
        if sc_len > 0 {
            if let Some(s) = start {
                if s < i {
                    nals.push(&annexb[s..i]);
                }
            }
            i += sc_len;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        if s < annexb.len() {
            nals.push(&annexb[s..]);
        }
    }
    let mut vps = Vec::new();
    let mut sps = Vec::new();
    let mut pps = Vec::new();
    let mut samples: Vec<Vec<u8>> = Vec::new();
    for nal in nals {
        if nal.len() < 2 {
            continue;
        }
        let ntype = (nal[0] >> 1) & 0x3F;
        match ntype {
            32 => vps.push(nal),
            33 => sps.push(nal),
            34 => pps.push(nal),
            0..=21 => {
                let mut sample = Vec::with_capacity(4 + nal.len());
                sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                sample.extend_from_slice(nal);
                samples.push(sample);
            }
            _ => {}
        }
    }
    if sps.is_empty() || pps.is_empty() || samples.is_empty() {
        return Err("HEVC transport stream missing VPS/SPS/PPS or picture slices".into());
    }
    // Build minimal hvcC record (ISO/IEC 14496-15).
    let mut hvcc = vec![0u8; 23];
    hvcc[0] = 1; // configurationVersion
    hvcc[21] = 0xFF; // lengthSizeMinusOne = 3 (4-byte lengths)
    let mut array_count = 0u8;
    let mut push_array = |hvcc: &mut Vec<u8>, ntype: u8, list: &[&[u8]]| {
        if list.is_empty() {
            return;
        }
        array_count += 1;
        hvcc.push(0x80 | (ntype & 0x3F));
        hvcc.extend_from_slice(&(list.len() as u16).to_be_bytes());
        for nal in list {
            hvcc.extend_from_slice(&(nal.len() as u16).to_be_bytes());
            hvcc.extend_from_slice(nal);
        }
    };
    push_array(&mut hvcc, 32, &vps);
    push_array(&mut hvcc, 33, &sps);
    push_array(&mut hvcc, 34, &pps);
    hvcc[22] = array_count;

    let fps = (25, 1);
    let idx = resolve_idx(selector, fps, samples.len())?;
    let (w, h, pics) = hevc::decode_hvcc_samples(&hvcc, &samples[..=idx])?;
    let rgb = pics.get(idx).ok_or("HEVC TS decoder produced no frame")?;
    let mut rgba16 = checked_u16_buffer(w * h * 4, resident)?;
    for (k, px) in rgb.chunks_exact(3).enumerate() {
        rgba16[k * 4] = u16::from(px[0]) * 257;
        rgba16[k * 4 + 1] = u16::from(px[1]) * 257;
        rgba16[k * 4 + 2] = u16::from(px[2]) * 257;
        rgba16[k * 4 + 3] = 65_535;
    }
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "mpeg2_ts".to_owned(),
        codec: "hevc".to_owned(),
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: samples.len() as u64,
        duration_ms: cadence.time_at(samples.len() as u64),
        fps,
        pixel_aspect: par,
        time_ms: cadence.time_at(idx as u64),
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16(w as u32, h as u32, rgba16, bit_depth, false, color, media)
}

/// Decode MPEG-2 video packet list from MKV (`V_MPEG2`).
pub fn decode_mpeg2_packets_frame(
    packets: &[Vec<u8>],
    fps: (u32, u32),
    color: ColorMetadata,
    bit_depth: u8,
    par: (u32, u32),
    interlaced: bool,
    selector: &FrameSelector,
    resident: usize,
) -> Result<FrameData, String> {
    let mut es = Vec::new();
    for p in packets {
        es.extend_from_slice(p);
    }
    let mut dec = Mpeg2Reader::new();
    dec.push(&es);
    dec.finish();
    let mut frames = Vec::new();
    loop {
        let batch = dec.next_pictures()?;
        if batch.is_empty() {
            break;
        }
        frames.extend(batch);
    }
    if frames.is_empty() {
        return Err("MKV MPEG-2 stream contains no decodable frames".into());
    }
    let idx = resolve_idx(selector, fps, frames.len())?;
    let pic = &frames[idx];
    let rgba16 = yuv420p_to_rgba16_public(&pic.y, &pic.cb, &pic.cr, pic.width, pic.height, &color, resident)?;
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let media = MediaMetadata {
        kind: "video".to_owned(),
        container: "mkv".to_owned(),
        codec: "mpeg2video".to_owned(),
        bit_depth,
        channels: 3,
        has_alpha: false,
        frame_index: idx as u64,
        frame_count: frames.len() as u64,
        duration_ms: cadence.time_at(frames.len() as u64),
        fps,
        pixel_aspect: par,
        time_ms: cadence.time_at(idx as u64),
        timecode: format_smpte_timecode(idx as u64, fps),
        interlaced,
    };
    FrameData::from_rgba16(pic.width as u32, pic.height as u32, rgba16, bit_depth, false, color, media)
}

fn resolve_idx(selector: &FrameSelector, fps: (u32, u32), count: usize) -> Result<usize, String> {
    if count == 0 {
        return Err("Source contains no frames".into());
    }
    let cadence = Cadence::from_parts(fps.0, fps.1);
    let req = if let Some(i) = selector.frame {
        i
    } else if let Some(ref tc) = selector.timecode {
        parse_smpte_timecode(tc, fps)?
    } else if let Some(ms) = selector.time_ms {
        cadence.frame_at(ms)
    } else {
        0
    };
    if req as usize >= count {
        return Err(format!(
            "Requested frame {req} is outside the source range (0..{})",
            count - 1
        ));
    }
    Ok(req as usize)
}
