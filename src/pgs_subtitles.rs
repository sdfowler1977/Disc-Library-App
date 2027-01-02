//! Pure-Rust Blu-ray HDMV PGS (`0x90`, `S_HDMV/PGS`) subtitle parser, Display Set
//! assembler, and optional PGS -> DVD VobSub (`mp4s` SPU) converter for MP4 delivery.
//!
//! - For lossless `.mkv` delivery: complete Display Sets (`PCS 0x16`, `WDS 0x17`,
//!   `PDS 0x14`, `ODS 0x15`, `END 0x80`) are preserved bit-for-bit as `S_HDMV/PGS`
//!   Matroska blocks with exact millisecond PTS.
//! - For `.mp4` compatibility delivery: PGS RLE bitmaps and 256-entry YCrCb+Alpha
//!   palettes are decoded in pure Rust, scaled to DVD coordinate space if needed,
//!   quantized to a 16-entry YUV CLUT + 4-color SPU bitmap, and encoded as standard
//!   DVD VobSub (`mp4s`) packets playable in VLC, MPV, Kodi, and Apple players.

use crate::media_pipeline::mux::{SubtitleSample, SubtitleTrack};
use crate::media_pipeline::mp4::SubtitleFormat;

pub const PGS_SEG_PDS: u8 = 0x14;
pub const PGS_SEG_ODS: u8 = 0x15;
pub const PGS_SEG_PCS: u8 = 0x16;
pub const PGS_SEG_WDS: u8 = 0x17;
pub const PGS_SEG_END: u8 = 0x80;

/// One complete Blu-ray PGS Display Set (all segments up to and including `END 0x80`).
#[derive(Debug, Clone)]
pub struct PgsDisplaySet {
    pub pts_ms: u64,
    /// Raw concatenated PGS segment payloads (`[seg_type, len_hi, len_lo, body...]`),
    /// exact Matroska `S_HDMV/PGS` block payload format!
    pub raw_segments: Vec<u8>,
}

/// Incremental assembler turning timed `.m2ts` PES payloads (stream type `0x90`)
/// into complete `PgsDisplaySet`s.
#[derive(Debug, Default)]
pub struct PgsAssembler {
    current_pts_ms: Option<u64>,
    current_buf: Vec<u8>,
    pub sets: Vec<PgsDisplaySet>,
}

impl PgsAssembler {
    pub fn push_pes_payload(&mut self, pts_ms: u64, payload: &[u8]) {
        let mut pos = 0usize;
        while pos + 3 <= payload.len() {
            let seg_type = payload[pos];
            let seg_len = u16::from_be_bytes([payload[pos + 1], payload[pos + 2]]) as usize;
            let total = 3 + seg_len;
            if pos + total > payload.len() {
                break;
            }
            if self.current_pts_ms.is_none() {
                self.current_pts_ms = Some(pts_ms);
            }
            self.current_buf.extend_from_slice(&payload[pos..pos + total]);
            if seg_type == PGS_SEG_END {
                let ts = self.current_pts_ms.take().unwrap_or(pts_ms);
                let raw_segments = std::mem::take(&mut self.current_buf);
                self.sets.push(PgsDisplaySet {
                    pts_ms: ts,
                    raw_segments,
                });
            }
            pos += total;
        }
    }

    pub fn push_pes_payload_checked(&mut self, pts_ms: u64, payload: &[u8]) -> Result<(), String> {
        let mut pos = 0usize;
        while pos < payload.len() {
            if pos + 3 > payload.len() {
                return Err("Truncated PGS subtitle segment header".into());
            }
            let seg_type = payload[pos];
            if !matches!(
                seg_type,
                PGS_SEG_PDS | PGS_SEG_ODS | PGS_SEG_PCS | PGS_SEG_WDS | PGS_SEG_END
            ) {
                return Err(format!("Invalid PGS subtitle segment type 0x{seg_type:02x}"));
            }
            let seg_len = u16::from_be_bytes([payload[pos + 1], payload[pos + 2]]) as usize;
            let total = 3 + seg_len;
            if pos + total > payload.len() {
                return Err("Truncated PGS subtitle segment payload".into());
            }
            if seg_type == PGS_SEG_END && seg_len != 0 {
                return Err("Invalid PGS END segment length".into());
            }
            if seg_type == PGS_SEG_PCS && seg_len < 11 {
                return Err("Truncated PGS presentation composition segment".into());
            }
            if self.current_pts_ms.is_none() {
                self.current_pts_ms = Some(pts_ms);
            }
            self.current_buf.extend_from_slice(&payload[pos..pos + total]);
            if seg_type == PGS_SEG_END {
                let ts = self.current_pts_ms.take().unwrap_or(pts_ms);
                let raw_segments = std::mem::take(&mut self.current_buf);
                self.sets.push(PgsDisplaySet {
                    pts_ms: ts,
                    raw_segments,
                });
            }
            pos += total;
        }
        Ok(())
    }

    pub fn finish(mut self) -> Vec<PgsDisplaySet> {
        if !self.current_buf.is_empty() {
            let ts = self.current_pts_ms.take().unwrap_or(0);
            self.sets.push(PgsDisplaySet {
                pts_ms: ts,
                raw_segments: self.current_buf,
            });
        }
        self.sets
    }

    pub fn finish_checked(self) -> Result<Vec<PgsDisplaySet>, String> {
        if !self.current_buf.is_empty() {
            return Err("Incomplete PGS subtitle display set".into());
        }
        Ok(self.sets)
    }
}

/// One decoded PGS palette entry (Y, Cr, Cb, Alpha).
#[derive(Debug, Clone, Copy, Default)]
pub struct PgsColor {
    pub y: u8,
    pub cr: u8,
    pub cb: u8,
    pub alpha: u8,
}

#[derive(Debug, Clone, Default)]
struct DecodedPgsCue {
    pts_ms: u64,
    video_w: u16,
    video_h: u16,
    x: u16,
    y: u16,
    w: u16,
    h: u16,
    forced: bool,
    indices: Vec<u8>,
    palette: Vec<PgsColor>,
}

#[derive(Debug, Clone, Copy)]
struct PcsObject {
    obj_id: u16,
    x: u16,
    y: u16,
    forced: bool,
    crop: Option<(u16, u16, u16, u16)>,
}

struct ResolvedPgsObject {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    forced: bool,
    indices: Vec<u8>,
}

/// Decodes Blu-ray HDMV PGS RLE bitmap stream into an indexed `w × h` pixel buffer.
pub fn decode_pgs_rle(rle: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut out = vec![0u8; w.saturating_mul(h)];
    if w == 0 || h == 0 {
        return out;
    }
    let mut x = 0usize;
    let mut y = 0usize;
    let mut i = 0usize;
    while i < rle.len() && y < h {
        let b = rle[i];
        i += 1;
        if b != 0 {
            if x < w {
                out[y * w + x] = b;
            }
            x += 1;
            continue;
        }
        if i >= rle.len() {
            break;
        }
        let flag = rle[i];
        i += 1;
        if flag == 0 {
            // End of line
            x = 0;
            y += 1;
            continue;
        }
        let two_byte_len = (flag & 0x40) != 0;
        let has_color = (flag & 0x80) != 0;
        let run_len = if two_byte_len {
            if i >= rle.len() {
                break;
            }
            let lo = rle[i] as usize;
            i += 1;
            ((flag as usize & 0x3F) << 8) | lo
        } else {
            (flag & 0x3F) as usize
        };
        let color = if has_color {
            if i >= rle.len() {
                break;
            }
            let c = rle[i];
            i += 1;
            c
        } else {
            0u8
        };
        for _ in 0..run_len {
            if x < w {
                out[y * w + x] = color;
            }
            x += 1;
        }
    }
    out
}

/// Decodes a sequence of `PgsDisplaySet`s into timed visible subtitle bitmaps
/// plus clear-screen events.
fn decode_display_sets(sets: &[PgsDisplaySet]) -> Vec<(u64, Option<DecodedPgsCue>)> {
    let mut events = Vec::new();
    let mut palettes: std::collections::HashMap<u8, [PgsColor; 256]> =
        std::collections::HashMap::new();
    let mut objects: std::collections::HashMap<u16, (u16, u16, Vec<u8>)> =
        std::collections::HashMap::new();

    for set in sets {
        let mut pos = 0usize;
        let bytes = &set.raw_segments;
        let mut pcs_video_w = 1920u16;
        let mut pcs_video_h = 1080u16;
        let mut pcs_palette_id = 0u8;
        let mut pcs_objects: Vec<PcsObject> = Vec::new();
        let mut saw_pcs = false;

        while pos + 3 <= bytes.len() {
            let seg_type = bytes[pos];
            let seg_len = u16::from_be_bytes([bytes[pos + 1], bytes[pos + 2]]) as usize;
            let body_start = pos + 3;
            let body_end = body_start + seg_len;
            if body_end > bytes.len() {
                break;
            }
            let body = &bytes[body_start..body_end];
            match seg_type {
                PGS_SEG_PCS if body.len() >= 11 => {
                    saw_pcs = true;
                    pcs_video_w = u16::from_be_bytes([body[0], body[1]]).max(16);
                    pcs_video_h = u16::from_be_bytes([body[2], body[3]]).max(16);
                    let comp_state = body[7];
                    if comp_state == 0x80 {
                        // Epoch start resets cached objects & palettes.
                        palettes.clear();
                        objects.clear();
                    }
                    pcs_palette_id = body[9];
                    let num_objs = body[10] as usize;
                    let mut p = 11usize;
                    for _ in 0..num_objs {
                        if p + 8 > body.len() {
                            break;
                        }
                        let obj_id = u16::from_be_bytes([body[p], body[p + 1]]);
                        let flags = body[p + 3];
                        let cropped = (flags & 0x80) != 0;
                        let forced = (flags & 0x40) != 0;
                        let ox = u16::from_be_bytes([body[p + 4], body[p + 5]]);
                        let oy = u16::from_be_bytes([body[p + 6], body[p + 7]]);
                        let crop = if cropped && p + 16 <= body.len() {
                            Some((
                                u16::from_be_bytes([body[p + 8], body[p + 9]]),
                                u16::from_be_bytes([body[p + 10], body[p + 11]]),
                                u16::from_be_bytes([body[p + 12], body[p + 13]]),
                                u16::from_be_bytes([body[p + 14], body[p + 15]]),
                            ))
                        } else {
                            None
                        };
                        pcs_objects.push(PcsObject {
                            obj_id,
                            x: ox,
                            y: oy,
                            forced,
                            crop,
                        });
                        p += if cropped { 16 } else { 8 };
                    }
                }
                PGS_SEG_PDS if body.len() >= 2 => {
                    let pal_id = body[0];
                    let entry = palettes.entry(pal_id).or_insert([PgsColor::default(); 256]);
                    for chunk in body[2..].chunks_exact(5) {
                        let idx = chunk[0] as usize;
                        entry[idx] = PgsColor {
                            y: chunk[1],
                            cr: chunk[2],
                            cb: chunk[3],
                            alpha: chunk[4],
                        };
                    }
                }
                PGS_SEG_ODS if body.len() >= 4 => {
                    let obj_id = u16::from_be_bytes([body[0], body[1]]);
                    let seq_flag = body[3];
                    let is_first = (seq_flag & 0x80) != 0;
                    if is_first && body.len() >= 11 {
                        let ow = u16::from_be_bytes([body[7], body[8]]);
                        let oh = u16::from_be_bytes([body[9], body[10]]);
                        objects.insert(obj_id, (ow, oh, body[11..].to_vec()));
                    } else if let Some(existing) = objects.get_mut(&obj_id) {
                        existing.2.extend_from_slice(&body[4..]);
                    }
                }
                _ => {}
            }
            pos = body_end;
        }

        if !saw_pcs {
            continue;
        }
        if pcs_objects.is_empty() {
            // Clear-screen Display Set closes the previous subtitle cue cleanly.
            events.push((set.pts_ms, None));
            continue;
        }
        let pal = palettes
            .get(&pcs_palette_id)
            .copied()
            .unwrap_or([PgsColor::default(); 256]);
        let mut resolved: Vec<ResolvedPgsObject> = Vec::with_capacity(pcs_objects.len());
        for obj in &pcs_objects {
            let Some((ow, oh, rle)) = objects.get(&obj.obj_id) else {
                continue;
            };
            let (ow, oh) = (*ow as usize, *oh as usize);
            if ow == 0 || oh == 0 {
                continue;
            }
            let decoded = decode_pgs_rle(rle, ow, oh);
            let (w, h, indices) = if let Some((cx, cy, cw, ch)) = obj.crop {
                let cx = (cx as usize).min(ow);
                let cy = (cy as usize).min(oh);
                let cw = (cw as usize).min(ow.saturating_sub(cx));
                let ch = (ch as usize).min(oh.saturating_sub(cy));
                if cw == 0 || ch == 0 {
                    continue;
                }
                let mut cropped = vec![0u8; cw * ch];
                for row in 0..ch {
                    let src_start = (cy + row) * ow + cx;
                    let dst_start = row * cw;
                    cropped[dst_start..dst_start + cw]
                        .copy_from_slice(&decoded[src_start..src_start + cw]);
                }
                (cw, ch, cropped)
            } else {
                (ow, oh, decoded)
            };
            resolved.push(ResolvedPgsObject {
                x: obj.x as usize,
                y: obj.y as usize,
                w,
                h,
                forced: obj.forced,
                indices,
            });
        }
        if resolved.is_empty() {
            continue;
        }
        let any_forced = resolved.iter().any(|obj| obj.forced);
        let (x, y, w, h, indices) = if resolved.len() == 1 {
            let single = resolved.pop().unwrap();
            (
                single.x.min(u16::MAX as usize) as u16,
                single.y.min(u16::MAX as usize) as u16,
                single.w.min(u16::MAX as usize) as u16,
                single.h.min(u16::MAX as usize) as u16,
                single.indices,
            )
        } else {
            let min_x = resolved.iter().map(|obj| obj.x).min().unwrap_or(0);
            let min_y = resolved.iter().map(|obj| obj.y).min().unwrap_or(0);
            let max_x = resolved
                .iter()
                .map(|obj| obj.x.saturating_add(obj.w))
                .max()
                .unwrap_or(min_x);
            let max_y = resolved
                .iter()
                .map(|obj| obj.y.saturating_add(obj.h))
                .max()
                .unwrap_or(min_y);
            let union_w = max_x.saturating_sub(min_x).min(u16::MAX as usize);
            let union_h = max_y.saturating_sub(min_y).min(u16::MAX as usize);
            if union_w == 0 || union_h == 0 {
                continue;
            }
            let bg_idx = if pal[0xFF].alpha == 0 {
                0xFFu8
            } else if pal[0].alpha == 0 {
                0u8
            } else {
                pal.iter().position(|c| c.alpha == 0).unwrap_or(0) as u8
            };
            let mut canvas = vec![bg_idx; union_w.saturating_mul(union_h)];
            for obj in &resolved {
                let ox = obj.x.saturating_sub(min_x);
                let oy = obj.y.saturating_sub(min_y);
                for py in 0..obj.h {
                    let dy = oy + py;
                    if dy >= union_h {
                        break;
                    }
                    for px in 0..obj.w {
                        let dx = ox + px;
                        if dx >= union_w {
                            break;
                        }
                        let idx = obj.indices[py * obj.w + px];
                        if pal[idx as usize].alpha > 0 {
                            canvas[dy * union_w + dx] = idx;
                        }
                    }
                }
            }
            (
                min_x.min(u16::MAX as usize) as u16,
                min_y.min(u16::MAX as usize) as u16,
                union_w as u16,
                union_h as u16,
                canvas,
            )
        };
        events.push((
            set.pts_ms,
            Some(DecodedPgsCue {
                pts_ms: set.pts_ms,
                video_w: pcs_video_w,
                video_h: pcs_video_h,
                x,
                y,
                w,
                h,
                forced: any_forced,
                indices,
                palette: pal.to_vec(),
            }),
        ));
    }
    events
}

/// One visible subtitle object of a presentation graphic, with the ink it
/// draws.
#[derive(Debug, Clone)]
pub struct PgsInk {
    /// The time the object appears, in milliseconds.
    pub pts_ms: u64,
    /// How long the object stays on screen, in milliseconds.
    pub duration_ms: u64,
    /// Whether the presentation graphic carries the forced display flag.
    pub forced: bool,
    /// The width of the object, in pixels.
    pub width: usize,
    /// The height of the object, in pixels.
    pub height: usize,
    /// The coverage of every pixel of the object, row by row: solid ink is 1.0.
    pub coverage: Vec<f32>,
    /// The palette index of every pixel of the object, row by row.
    pub indices: Vec<u8>,
}

/// The visible subtitles of a set of display sets, as the ink they draw.
///
/// The alpha channel of the palette decides visibility. When opaque pixels
/// include both bright subtitle fill and a dark outline, the outline is
/// separated from the ink so adjacent letters whose outlines touch remain
/// distinct glyphs.
pub fn pgs_display_sets_to_ink(sets: &[PgsDisplaySet]) -> Vec<PgsInk> {
    let events = decode_display_sets(sets);
    let mut out: Vec<PgsInk> = Vec::new();
    for (index, (_time, cue)) in events.iter().enumerate() {
        let Some(cue) = cue else { continue };
        let end = events
            .get(index + 1)
            .map(|(next, _)| *next)
            .unwrap_or(cue.pts_ms.saturating_add(2_000));

        let mut luma_hist = [0usize; 256];
        let mut opaque_count = 0usize;
        let mut bright_count = 0usize;
        let mut dark_count = 0usize;
        for &entry in &cue.indices {
            let color = cue.palette.get(entry as usize).copied().unwrap_or_default();
            if color.alpha >= 64 {
                luma_hist[color.y as usize] += 1;
                opaque_count += 1;
                if color.y >= 140 {
                    bright_count += 1;
                } else if color.y <= 90 {
                    dark_count += 1;
                }
            }
        }
        let mut p10_y = 0u8;
        let mut p90_y = 0u8;
        if opaque_count > 0 {
            let lo_target = opaque_count / 10;
            let hi_target = (opaque_count * 9) / 10;
            let mut acc = 0usize;
            let mut found_lo = false;
            for (y, &count) in luma_hist.iter().enumerate() {
                acc += count;
                if !found_lo && acc >= lo_target {
                    p10_y = y as u8;
                    found_lo = true;
                }
                if acc >= hi_target {
                    p90_y = y as u8;
                    break;
                }
            }
        }
        let has_dark_outline = opaque_count > 0
            && bright_count > 0
            && dark_count > 0
            && p90_y >= 150
            && p10_y <= 85
            && p90_y.saturating_sub(p10_y) >= 80
            && bright_count.saturating_mul(100) >= opaque_count.saturating_mul(12);
        let y_mid = (f32::from(p10_y) + f32::from(p90_y)) * 0.5;
        let y_hi = f32::from(p90_y).max(y_mid + 1.0);

        let mut coverage = vec![0f32; cue.indices.len()];
        for (pixel, entry) in cue.indices.iter().enumerate() {
            let color = cue
                .palette
                .get(*entry as usize)
                .copied()
                .unwrap_or_default();
            let alpha = f32::from(color.alpha) / 255.0;
            coverage[pixel] = if has_dark_outline {
                let luma_weight = ((f32::from(color.y) - y_mid) / (y_hi - y_mid)).clamp(0.0, 1.0);
                alpha * luma_weight
            } else {
                alpha
            };
        }
        out.push(PgsInk {
            pts_ms: cue.pts_ms,
            duration_ms: end.saturating_sub(cue.pts_ms).max(1),
            forced: cue.forced,
            width: cue.w as usize,
            height: cue.h as usize,
            coverage,
            indices: cue.indices.clone(),
        });
    }
    out
}

/// Encodes one DVD VobSub SPU row in 2-bit DVD RLE (bit-packed MSB first).
fn push_spu_rle_row(row: &[u8], out: &mut Vec<u8>) {
    let mut bit_buf = 0u8;
    let mut bits_used = 0u8;
    let mut emit_nibble = |n: u8, out: &mut Vec<u8>| {
        if bits_used == 0 {
            bit_buf = (n & 0x0F) << 4;
            bits_used = 4;
        } else {
            out.push(bit_buf | (n & 0x0F));
            bit_buf = 0;
            bits_used = 0;
        }
    };
    let mut i = 0usize;
    while i < row.len() {
        let color = row[i] & 3;
        let mut run = 1usize;
        while i + run < row.len() && (row[i + run] & 3) == color && run < 255 {
            run += 1;
        }
        i += run;
        let v = ((run as u16) << 2) | u16::from(color);
        if run <= 3 {
            emit_nibble((v & 0x0F) as u8, out);
        } else if run <= 15 {
            emit_nibble(((v >> 4) & 0x0F) as u8, out);
            emit_nibble((v & 0x0F) as u8, out);
        } else if run <= 63 {
            emit_nibble(0, out);
            emit_nibble(((v >> 4) & 0x0F) as u8, out);
            emit_nibble((v & 0x0F) as u8, out);
        } else {
            emit_nibble(0, out);
            emit_nibble(((v >> 8) & 0x0F) as u8, out);
            emit_nibble(((v >> 4) & 0x0F) as u8, out);
            emit_nibble((v & 0x0F) as u8, out);
        }
    }
    // Byte-align end of line.
    if bits_used != 0 {
        out.push(bit_buf);
    }
}

/// Converts a single decoded PGS subtitle bitmap into a standards-compliant DVD
/// VobSub (`mp4s`) SPU packet, mapping pixels into a 4-level luminance/alpha palette
/// (0 = transparent, 1 = dark outline, 2 = anti-alias gray, 3 = bright subtitle fill).
fn encode_spu_from_pgs(cue: &DecodedPgsCue, duration_ms: u64) -> Vec<u8> {
    let dst_w = 720usize;
    let dst_h = 480usize;
    let sx = dst_w as f64 / f64::from(cue.video_w.max(1));
    let sy = dst_h as f64 / f64::from(cue.video_h.max(1));
    let out_x = ((f64::from(cue.x) * sx).round() as usize).min(dst_w.saturating_sub(2));
    let out_y = ((f64::from(cue.y) * sy).round() as usize).min(dst_h.saturating_sub(2));
    let out_w = ((f64::from(cue.w) * sx).round() as usize)
        .max(2)
        .min(dst_w - out_x);
    let out_h = ((f64::from(cue.h) * sy).round() as usize)
        .max(2)
        .min(dst_h - out_y);

    let mut top_rle = Vec::with_capacity(out_w * out_h / 4);
    let mut bot_rle = Vec::with_capacity(out_w * out_h / 4);
    let mut row_buf = vec![0u8; out_w];
    for dy in 0..out_h {
        let src_y = ((dy * cue.h as usize) / out_h).min(cue.h as usize - 1);
        for dx in 0..out_w {
            let src_x = ((dx * cue.w as usize) / out_w).min(cue.w as usize - 1);
            let idx = cue.indices[src_y * cue.w as usize + src_x] as usize;
            let c = cue.palette.get(idx).copied().unwrap_or_default();
            row_buf[dx] = if c.alpha < 48 {
                0 // transparent background
            } else if c.y < 80 {
                1 // dark outline
            } else if c.y < 168 {
                2 // mid-tone / anti-alias
            } else {
                3 // bright text fill
            };
        }
        if dy % 2 == 0 {
            push_spu_rle_row(&row_buf, &mut top_rle);
        } else {
            push_spu_rle_row(&row_buf, &mut bot_rle);
        }
    }

    let top_off = 4u16;
    let bot_off = (4 + top_rle.len()).min(u16::MAX as usize) as u16;
    let ctrl_off = (4 + top_rle.len() + bot_rle.len()).min(u16::MAX as usize) as u16;

    // Control sequence 1 (start display at stm=0) + control sequence 2 (stop display).
    let x1 = out_x as u16;
    let x2 = (out_x + out_w - 1).min(dst_w - 1) as u16;
    let y1 = out_y as u16;
    let y2 = (out_y + out_h - 1).min(dst_h - 1) as u16;

    let mut ctrl1 = Vec::with_capacity(24);
    let next_ctrl_off = ctrl_off.saturating_add(24);
    ctrl1.extend_from_slice(&0u16.to_be_bytes()); // stm = 0
    ctrl1.extend_from_slice(&next_ctrl_off.to_be_bytes());
    ctrl1.extend_from_slice(&[0x03, 0x32, 0x10]); // SET_COLOR: e3=3, e2=2, e1=1, bg=0
    ctrl1.extend_from_slice(&[0x04, 0xFF, 0xF0]); // SET_CONTR: e3=15, e2=15, e1=15, bg=0
    ctrl1.push(0x05); // SET_DAREA (6 bytes)
    ctrl1.push((x1 >> 4) as u8);
    ctrl1.push((((x1 & 0x0F) as u8) << 4) | ((x2 >> 8) as u8 & 0x0F));
    ctrl1.push((x2 & 0xFF) as u8);
    ctrl1.push((y1 >> 4) as u8);
    ctrl1.push((((y1 & 0x0F) as u8) << 4) | ((y2 >> 8) as u8 & 0x0F));
    ctrl1.push((y2 & 0xFF) as u8);
    ctrl1.push(0x06); // SET_DSPXA
    ctrl1.extend_from_slice(&top_off.to_be_bytes());
    ctrl1.extend_from_slice(&bot_off.to_be_bytes());
    ctrl1.push(0x01); // STA_DSP
    ctrl1.push(0xFF); // CMD_END
    debug_assert_eq!(ctrl1.len(), 24);

    let stop_stm = ((duration_ms * 90) / 1024).clamp(1, u16::MAX as u64) as u16;
    let mut ctrl2 = Vec::with_capacity(6);
    ctrl2.extend_from_slice(&stop_stm.to_be_bytes());
    ctrl2.extend_from_slice(&next_ctrl_off.to_be_bytes()); // self-link = last sequence
    ctrl2.push(0x02); // STP_DSP
    ctrl2.push(0xFF); // CMD_END

    let total_len = (4 + top_rle.len() + bot_rle.len() + ctrl1.len() + ctrl2.len())
        .min(u16::MAX as usize);
    let mut spu = Vec::with_capacity(total_len);
    spu.extend_from_slice(&(total_len as u16).to_be_bytes());
    spu.extend_from_slice(&ctrl_off.to_be_bytes());
    spu.extend_from_slice(&top_rle);
    spu.extend_from_slice(&bot_rle);
    spu.extend_from_slice(&ctrl1);
    spu.extend_from_slice(&ctrl2);
    spu
}

/// Standard 16-entry YUV CLUT matching `encode_spu_from_pgs` (0=black bg, 1=dark outline,
/// 2=mid gray anti-alias, 3=crisp white fill).
pub fn default_pgs_vobsub_clut() -> [u8; 64] {
    let mut clut = [0u8; 64];
    let entries: [[u8; 4]; 4] = [
        [0x00, 0x10, 0x80, 0x80], // 0: transparent bg
        [0x00, 0x10, 0x80, 0x80], // 1: black outline
        [0x00, 0x80, 0x80, 0x80], // 2: mid-gray anti-alias
        [0x00, 0xEB, 0x80, 0x80], // 3: bright white fill
    ];
    for (i, e) in entries.iter().enumerate() {
        clut[i * 4..i * 4 + 4].copy_from_slice(e);
    }
    clut
}

/// Converts a Blu-ray PGS subtitle stream into a selectable DVD VobSub (`mp4s`)
/// track for MP4 container delivery.
pub fn pgs_track_to_vobsub(
    name: String,
    language: [u8; 3],
    enabled: bool,
    sets: &[PgsDisplaySet],
) -> SubtitleTrack {
    let events = decode_display_sets(sets);
    let mut samples = Vec::new();
    for i in 0..events.len() {
        let Some(ref cue) = events[i].1 else {
            continue;
        };
        let next_pts = events.get(i + 1).map(|(t, _)| *t);
        let dur_ms = match next_pts {
            Some(nt) if nt > cue.pts_ms => (nt - cue.pts_ms).clamp(250, 12_000),
            _ => 4000,
        };
        let data = encode_spu_from_pgs(cue, dur_ms);
        samples.push(SubtitleSample {
            pts_ms: cue.pts_ms,
            duration_ms: dur_ms,
            data,
        });
    }
    SubtitleTrack {
        name,
        language,
        width: 720,
        height: 480,
        palette_yuv: default_pgs_vobsub_clut(),
        enabled,
        format: SubtitleFormat::VobSub,
        samples,
    }
}

