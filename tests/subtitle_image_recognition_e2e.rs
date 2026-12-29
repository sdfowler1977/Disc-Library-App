//! End-to-end checks for subtitle image recognition across independently
//! rendered real TrueType subtitle media: VobSub streams (outlined and plain),
//! Blu-ray PGS `.sup` (including multi-object composition cues), Matroska
//! `.mkv` with `S_HDMV/PGS` tracks and `track_language` selection, playable
//! MP4/MKV movie -> `tx3g` timed-text output, CLI and served MCP/RPC surfaces,
//! and scoped error/non-overwrite isolation.

use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter},
    mp4::{self, Mp4Writer, SubtitleTrackSpec},
    profile::Colour,
    types::{MediaTags, MemoryPolicy},
};
use disc_library::motion_graphics::{Font, GlyphCoverage};
use disc_library::pgs_subtitles::{
    default_pgs_vobsub_clut, PGS_SEG_END, PGS_SEG_ODS, PGS_SEG_PCS, PGS_SEG_PDS,
};
use disc_library::web_page::fonts::decode_truetype_font;
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-subtitle-image-recognition-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl std::ops::Deref for ScratchDir {
    type Target = Path;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--subtitle-image-recognition", &request.to_string()])
        .output()
        .expect("run disc-library --subtitle-image-recognition");
    assert!(
        out.status.success(),
        "CLI subtitle_image_recognition failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--subtitle-image-recognition", &request.to_string()])
        .output()
        .expect("run disc-library --subtitle-image-recognition");
    assert!(
        !out.status.success(),
        "CLI subtitle_image_recognition was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

// ---------------------------------------------------------------------------
// Independent TrueType font subtitle media generators (zero shared OCR glyphs)
// ---------------------------------------------------------------------------

fn load_system_ttf(candidates: &[&str]) -> Font {
    let fallback = Font::new();
    for path in candidates {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(font) = decode_truetype_font(&bytes, &fallback) {
                return font;
            }
        }
    }
    panic!(
        "No independent TrueType font found among candidates: {candidates:?}"
    );
}

fn arial_font() -> Font {
    load_system_ttf(&[
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ])
}

fn verdana_font() -> Font {
    load_system_ttf(&[
        r"C:\Windows\Fonts\verdana.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ])
}

fn arial_italic_font() -> Font {
    load_system_ttf(&[
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\georgiai.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    ])
}

fn georgia_font() -> Font {
    load_system_ttf(&[
        r"C:\Windows\Fonts\georgia.ttf",
        r"C:\Windows\Fonts\times.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    ])
}

/// Render text lines using an independent TrueType font into a 2-bit/indexed
/// bitmap: `0` = transparent background, `1` = optional dark outline, `3` = bright text fill.
fn render_ttf_bitmap(font: &Font, lines: &[&str], with_outline: bool) -> (Vec<u8>, usize, usize) {
    let line_h = 36usize;
    let pad = 8usize;
    let mut max_w = 0usize;
    for line in lines {
        let mut pen = pad as f64;
        for ch in line.chars() {
            let adv = font.glyphs.get(&ch).map(|g| g.advance).unwrap_or(10.0);
            pen += adv + 1.0;
        }
        max_w = max_w.max(pen.ceil() as usize + pad);
    }
    let width = max_w.max(32);
    let height = pad * 2 + lines.len() * line_h;
    let mut fill = vec![false; width * height];
    for (li, line) in lines.iter().enumerate() {
        let mut pen = pad as f64;
        let y_off = pad + li * line_h;
        for ch in line.chars() {
            if let Some(g) = font.glyphs.get(&ch) {
                if let GlyphCoverage::Bitmap {
                    width: gw,
                    height: gh,
                    data,
                } = &g.coverage
                {
                    let px0 = pen.round() as usize;
                    for gy in 0..(*gh as usize) {
                        for gx in 0..(*gw as usize) {
                            let cov = data[gy * (*gw as usize) + gx];
                            if cov > 0.35 {
                                let dx = px0 + gx;
                                let dy = y_off + gy;
                                if dx < width && dy < height {
                                    fill[dy * width + dx] = true;
                                }
                            }
                        }
                    }
                }
                pen += g.advance + 1.0;
            } else {
                pen += 10.0;
            }
        }
    }
    let mut pixels = vec![0u8; width * height];
    for y in 0..height {
        for x in 0..width {
            if fill[y * width + x] {
                pixels[y * width + x] = 3;
            } else if with_outline {
                let mut near = false;
                for dy in -1i32..=1 {
                    for dx in -1i32..=1 {
                        let nx = x as i32 + dx;
                        let ny = y as i32 + dy;
                        if nx >= 0
                            && ny >= 0
                            && (nx as usize) < width
                            && (ny as usize) < height
                            && fill[ny as usize * width + nx as usize]
                        {
                            near = true;
                            break;
                        }
                    }
                    if near {
                        break;
                    }
                }
                if near {
                    pixels[y * width + x] = 1;
                }
            }
        }
    }
    (pixels, width, height)
}

/// Encode one 2-bit DVD VobSub RLE row (MSB-first nibbles + EOL).
fn encode_vobsub_row(row: &[u8]) -> Vec<u8> {
    let mut nibbles: Vec<u8> = Vec::new();
    let mut column = 0usize;
    while column < row.len() {
        let colour = row[column] & 3;
        let mut length = 1usize;
        while column + length < row.len() && (row[column + length] & 3) == colour {
            length += 1;
        }
        let mut left = length;
        while left > 0 {
            let take = left.min(63);
            let value = (take << 2) | colour as usize;
            if value < 16 {
                nibbles.push(value as u8);
            } else if value < 64 {
                nibbles.push((value >> 4) as u8);
                nibbles.push((value & 15) as u8);
            } else {
                nibbles.push(0);
                nibbles.push((value >> 4) as u8);
                nibbles.push((value & 15) as u8);
            }
            left -= take;
        }
        column += length;
    }
    nibbles.extend_from_slice(&[0, 0, 0, 0]);
    let mut bytes = Vec::with_capacity(nibbles.len() / 2 + 1);
    let mut index = 0usize;
    while index < nibbles.len() {
        let high = nibbles[index] & 0x0F;
        let low = nibbles.get(index + 1).copied().unwrap_or(0) & 0x0F;
        bytes.push((high << 4) | low);
        index += 2;
    }
    bytes
}

/// Build a raw `.sub` VobSub stream from `(pts_ms, bitmap, width, height)` frames.
fn build_vobsub_stream(frames: &[(u64, Vec<u8>, usize, usize)]) -> Vec<u8> {
    let mut stream = Vec::new();
    for (pts_ms, picture, width, height) in frames {
        let mut rle = Vec::new();
        for y in 0..*height {
            rle.extend_from_slice(&encode_vobsub_row(&picture[y * *width..(y + 1) * *width]));
        }
        let ticks = ((*pts_ms * 90) & 0x3FFF_FFFF) as u32;
        stream.extend_from_slice(&ticks.to_be_bytes());
        stream.extend_from_slice(&(rle.len() as u16).to_be_bytes());
        stream.extend_from_slice(&rle);
    }
    stream
}

/// Encode one interlaced DVD SPU RLE row (byte-aligned at end of `row.len()`
/// pixels without an extra `[0, 0, 0, 0]` terminator after full-width rows).
fn encode_spu_rle_row(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut bit_buf = 0u8;
    let mut bits_used = 0u8;
    let mut emit = |n: u8, out: &mut Vec<u8>| {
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
            emit((v & 0x0F) as u8, &mut out);
        } else if run <= 15 {
            emit(((v >> 4) & 0x0F) as u8, &mut out);
            emit((v & 0x0F) as u8, &mut out);
        } else if run <= 63 {
            emit(0, &mut out);
            emit(((v >> 4) & 0x0F) as u8, &mut out);
            emit((v & 0x0F) as u8, &mut out);
        } else {
            emit(0, &mut out);
            emit(((v >> 8) & 0x0F) as u8, &mut out);
            emit(((v >> 4) & 0x0F) as u8, &mut out);
            emit((v & 0x0F) as u8, &mut out);
        }
    }
    if bits_used != 0 {
        out.push(bit_buf);
    }
    out
}

/// Encode a standards-compliant DVD SPU packet (`mp4s`) for embedding into MP4.
fn encode_dvd_spu_packet(pixels: &[u8], width: usize, height: usize, duration_ms: u64) -> Vec<u8> {
    let mut top_rle = Vec::new();
    let mut bot_rle = Vec::new();
    for y in 0..height {
        let row = &pixels[y * width..(y + 1) * width];
        if y % 2 == 0 {
            top_rle.extend_from_slice(&encode_spu_rle_row(row));
        } else {
            bot_rle.extend_from_slice(&encode_spu_rle_row(row));
        }
    }
    let top_off = 4u16;
    let bot_off = (4 + top_rle.len()) as u16;
    let ctrl_off = (4 + top_rle.len() + bot_rle.len()) as u16;
    let x1 = 40u16;
    let x2 = (40 + width - 1) as u16;
    let y1 = 360u16;
    let y2 = (360 + height - 1) as u16;

    let mut ctrl1 = Vec::with_capacity(24);
    let next_ctrl_off = ctrl_off + 24;
    ctrl1.extend_from_slice(&0u16.to_be_bytes());
    ctrl1.extend_from_slice(&next_ctrl_off.to_be_bytes());
    ctrl1.extend_from_slice(&[0x03, 0x32, 0x10]); // SET_COLOR
    ctrl1.extend_from_slice(&[0x04, 0xFF, 0xF0]); // SET_CONTR
    ctrl1.push(0x05); // SET_DAREA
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
    assert_eq!(ctrl1.len(), 24);

    let stop_stm = ((duration_ms * 90) / 1024).clamp(1, u16::MAX as u64) as u16;
    let mut ctrl2 = Vec::with_capacity(6);
    ctrl2.extend_from_slice(&stop_stm.to_be_bytes());
    ctrl2.extend_from_slice(&next_ctrl_off.to_be_bytes());
    ctrl2.push(0x02); // STP_DSP
    ctrl2.push(0xFF); // CMD_END

    let total_len = 4 + top_rle.len() + bot_rle.len() + ctrl1.len() + ctrl2.len();
    let mut spu = Vec::with_capacity(total_len);
    spu.extend_from_slice(&(total_len as u16).to_be_bytes());
    spu.extend_from_slice(&ctrl_off.to_be_bytes());
    spu.extend_from_slice(&top_rle);
    spu.extend_from_slice(&bot_rle);
    spu.extend_from_slice(&ctrl1);
    spu.extend_from_slice(&ctrl2);
    spu
}

/// Encode indexed pixels (`0`=transparent, `1`=dark outline, `3`=white fill) into Blu-ray PGS RLE.
fn encode_pgs_rle(pixels: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut rle = Vec::new();
    for y in 0..height {
        let row = &pixels[y * width..(y + 1) * width];
        let mut x = 0usize;
        while x < width {
            let color = row[x];
            let mut run = 1usize;
            while x + run < width && row[x + run] == color && run < 63 {
                run += 1;
            }
            if color == 0 {
                rle.push(0x00);
                rle.push(run as u8);
            } else if run == 1 {
                rle.push(color);
            } else {
                rle.push(0x00);
                rle.push(0x80 | (run as u8));
                rle.push(color);
            }
            x += run;
        }
        rle.extend_from_slice(&[0x00, 0x00]); // EOL
    }
    rle
}

/// Build raw PGS Display Set segments (`[seg_type, len_hi, len_lo, body...]`)
/// carrying one or more composition objects `(obj_id, x, y, pixels, w, h)`
/// with a real Blu-ray palette (0=transparent, 1=black outline, 3=white fill).
fn build_pgs_display_set(objects: &[(u16, u16, u16, Vec<u8>, usize, usize)]) -> Vec<u8> {
    let mut ds = Vec::new();
    let mut pcs = vec![0u8; 11 + 8 * objects.len()];
    pcs[0..2].copy_from_slice(&1920u16.to_be_bytes());
    pcs[2..4].copy_from_slice(&1080u16.to_be_bytes());
    pcs[7] = 0x80; // Epoch start
    pcs[9] = 0; // palette_id
    pcs[10] = objects.len() as u8;
    for (idx, (obj_id, ox, oy, _, _, _)) in objects.iter().enumerate() {
        let p = 11 + idx * 8;
        pcs[p..p + 2].copy_from_slice(&obj_id.to_be_bytes());
        pcs[p + 2] = 0;
        pcs[p + 3] = 0;
        pcs[p + 4..p + 6].copy_from_slice(&ox.to_be_bytes());
        pcs[p + 6..p + 8].copy_from_slice(&oy.to_be_bytes());
    }
    ds.push(PGS_SEG_PCS);
    ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
    ds.extend_from_slice(&pcs);

    // PDS: 0=transparent, 1=dark outline (Y=16, A=255), 3=bright white fill (Y=235, A=255)
    let pds = vec![
        0u8, 0, // pal_id=0, ver=0
        0, 16, 128, 128, 0, // transparent bg
        1, 16, 128, 128, 255, // dark outline
        3, 235, 128, 128, 255, // bright white fill
    ];
    ds.push(PGS_SEG_PDS);
    ds.extend_from_slice(&(pds.len() as u16).to_be_bytes());
    ds.extend_from_slice(&pds);

    for (obj_id, _, _, pixels, w, h) in objects {
        let rle = encode_pgs_rle(pixels, *w, *h);
        let mut ods = Vec::new();
        ods.extend_from_slice(&obj_id.to_be_bytes());
        ods.push(0); // version
        ods.push(0xC0); // first + last
        let data_len = (4 + rle.len()) as u32;
        ods.extend_from_slice(&data_len.to_be_bytes()[1..4]);
        ods.extend_from_slice(&(*w as u16).to_be_bytes());
        ods.extend_from_slice(&(*h as u16).to_be_bytes());
        ods.extend_from_slice(&rle);
        ds.push(PGS_SEG_ODS);
        ds.extend_from_slice(&(ods.len() as u16).to_be_bytes());
        ds.extend_from_slice(&ods);
    }
    ds.extend_from_slice(&[PGS_SEG_END, 0, 0]);
    ds
}

fn build_pgs_clear_set() -> Vec<u8> {
    let mut ds = Vec::new();
    let mut pcs = vec![0u8; 11];
    pcs[0..2].copy_from_slice(&1920u16.to_be_bytes());
    pcs[2..4].copy_from_slice(&1080u16.to_be_bytes());
    ds.push(PGS_SEG_PCS);
    ds.extend_from_slice(&(pcs.len() as u16).to_be_bytes());
    ds.extend_from_slice(&pcs);
    ds.extend_from_slice(&[PGS_SEG_END, 0, 0]);
    ds
}

/// Wrap raw PGS display sets (`(pts_ms, raw_segments)`) into a standard
/// Blu-ray `.sup` file (`"PG"` + 4-byte PTS + 4-byte DTS + segment payload).
fn build_pgs_sup_file(sets: &[(u64, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (pts_ms, raw) in sets {
        let ticks = (*pts_ms * 90) as u32;
        let mut pos = 0usize;
        while pos + 3 <= raw.len() {
            let seg_len = u16::from_be_bytes([raw[pos + 1], raw[pos + 2]]) as usize;
            let end = (pos + 3 + seg_len).min(raw.len());
            out.extend_from_slice(b"PG");
            out.extend_from_slice(&ticks.to_be_bytes());
            out.extend_from_slice(&0u32.to_be_bytes()); // DTS
            out.extend_from_slice(&raw[pos..end]);
            pos = end;
        }
    }
    out
}

/// Write an independently rendered Arial VobSub stream (`"Hello world"`) and return its path.
fn write_source(folder: &Path) -> PathBuf {
    let font = arial_font();
    let (pixels, w, h) = render_ttf_bitmap(&font, &["Hello world"], false);
    let path = folder.join("words.sub");
    fs::write(&path, build_vobsub_stream(&[(1_000, pixels, w, h)])).unwrap();
    path
}

/// Encode a minimal playable H.264 video stream into an MP4 with a DVD VobSub subtitle track.
fn write_playable_mp4_with_vobsub(path: &Path, cues: &[(u64, u64, Vec<u8>, usize, usize)]) {
    let w = 64usize;
    let h = 48usize;
    let fps = 4u32;
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, fps, 250);
    let mut writer =
        Mp4Writer::create(path, w as u32, h as u32, fps, &MediaTags::default(), &[]).unwrap();
    writer.set_video_config(enc.avcc_record());
    let y = vec![115u8; w * h];
    let uv = vec![128u8; w * h / 4];
    for i in 0..24 {
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250_000, i == 0);
        writer
            .write_video_sample(&sample.avcc_sample, sample.keyframe)
            .unwrap();
    }
    let sub_idx = writer.add_subtitle(SubtitleTrackSpec {
        name: "English VobSub".to_string(),
        language_iso639_2: *b"eng",
        width: 720,
        height: 480,
        palette_yuv: default_pgs_vobsub_clut(),
        enabled: true,
    });
    for (pts_ms, dur_ms, pixels, pw, ph) in cues {
        let spu = encode_dvd_spu_packet(pixels, *pw, *ph, *dur_ms);
        writer
            .write_subtitle_sample(sub_idx, *pts_ms, *dur_ms, &spu)
            .unwrap();
    }
    writer.finish().unwrap();
}

/// Write a playable Matroska `.mkv` carrying H.264 video + one or more `S_HDMV/PGS` tracks.
fn write_playable_mkv_with_pgs(
    path: &Path,
    pgs_tracks: &[([u8; 3], &str, Vec<(u64, Vec<u8>)>)],
) {
    let w = 64usize;
    let h = 48usize;
    let fps = 4u32;
    let cpu = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut enc = RealH264Encoder::new(w, h, fps, 250);
    let y = vec![115u8; w * h];
    let uv = vec![128u8; w * h / 4];
    let mut video_frames = Vec::new();
    for i in 0..24 {
        let (sample, _) = enc.encode_yuv420p(&cpu, &y, &uv, &uv, i as u64 * 250_000, i == 0);
        video_frames.push((sample.avcc_sample, sample.keyframe));
    }
    let mut specs = vec![MkvTrackSpec {
        track_number: 1,
        codec_id: "V_MPEG4/ISO/AVC".to_string(),
        codec_private: enc.avcc_record(),
        language: *b"und",
        name: "Video".to_string(),
        default_track: true,
        kind: MkvTrackKind::Video {
            width: w as u32,
            height: h as u32,
            default_duration_ns: 1_000_000_000 / u64::from(fps),
            colour: Colour::default(),
            bits_per_channel: 8,
        },
    }];
    for (idx, (lang, name, _)) in pgs_tracks.iter().enumerate() {
        specs.push(MkvTrackSpec {
            track_number: (idx + 2) as u64,
            codec_id: "S_HDMV/PGS".to_string(),
            codec_private: Vec::new(),
            language: *lang,
            name: (*name).to_string(),
            default_track: idx == 0,
            kind: MkvTrackKind::Subtitle,
        });
    }
    let mut writer = MkvWriter::create(path, "Subtitle OCR Test", &specs).unwrap();
    for (i, (pkt, key)) in video_frames.iter().enumerate() {
        writer.write_block(1, (i as u64) * 250, *key, pkt).unwrap();
    }
    for (idx, (_, _, sets)) in pgs_tracks.iter().enumerate() {
        let track_num = (idx + 2) as u64;
        for (pts_ms, raw) in sets {
            writer.write_subtitle(track_num, *pts_ms, 2_000, raw).unwrap();
        }
    }
    writer.finish(Some(6_000)).unwrap();
}

/// Extract UTF-8 text from a serialized `tx3g` sample emitted by
/// `subtitles_chapters::tx3g_render_cues` (`[12B style][8B box][u16_be len][utf8]`).
fn decode_tx3g_text(sample: &[u8]) -> String {
    let mut out = String::new();
    let mut pos = 0usize;
    while pos + 22 <= sample.len() {
        let len = u16::from_be_bytes([sample[pos + 20], sample[pos + 21]]) as usize;
        if pos + 22 + len > sample.len() {
            break;
        }
        out.push_str(&String::from_utf8_lossy(&sample[pos + 22..pos + 22 + len]));
        pos += 22 + len;
    }
    out
}

// ---------------------------------------------------------------------------
// The command line: independent normal-font VobSub, PGS, MKV, and MP4/tx3g
// ---------------------------------------------------------------------------

#[test]
fn the_command_line_reads_the_words_of_image_subtitles() {
    let scratch = ScratchDir::new("cli");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "language": "eng",
        }),
    );
    assert_eq!(result["kind"], json!("vobsub-stream"));
    assert_eq!(result["cues"], json!(1));
    assert_eq!(result["words"], json!(2));
    assert!(
        result["confidence"].as_f64().unwrap_or(0.0) > 0.7,
        "normal TrueType words should be read with high confidence, got {result}"
    );
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("Hello") && text.contains("world"),
        "subtitles should hold the independently rendered words, got {text:?}"
    );
    assert!(
        text.starts_with("1\n00:00:01,000 -->"),
        "the subtitle should carry the time of the frame, got {text:?}"
    );
}

#[test]
fn real_normal_fonts_vobsub_with_outline_italic_and_serif() {
    let scratch = ScratchDir::new("cli-normal-fonts");
    let cases = [
        ("verdana-outlined", verdana_font(), true, "Good morning 2026"),
        ("arial-italic", arial_italic_font(), false, "Hello world"),
        ("georgia-serif", georgia_font(), false, "Good morning 2026"),
    ];
    for (tag, font, outlined, sentence) in cases {
        let (pixels, w, h) = render_ttf_bitmap(&font, &[sentence], outlined);
        let source = scratch.join(format!("{tag}.sub"));
        let output = scratch.join(format!("{tag}.srt"));
        fs::write(&source, build_vobsub_stream(&[(1_000, pixels, w, h)])).unwrap();
        let result = cli_ok(
            &scratch,
            &json!({
                "source": source.display().to_string(),
                "output": output.display().to_string(),
                "language": "eng",
            }),
        );
        assert_eq!(result["cues"], json!(1), "case {tag}");
        let srt = fs::read_to_string(&output).unwrap();
        assert!(
            srt.contains(sentence),
            "case {tag}: expected {sentence:?} in SRT, got {srt:?}"
        );
    }
}

#[test]
fn unrecognized_blank_subtitle_returns_scoped_error_and_never_overwrites() {
    let scratch = ScratchDir::new("cli-unrecognized");
    let source = scratch.join("blank.sub");
    // Valid VobSub stream whose decoded frame contains only background pixels (all 0s).
    let blank_pixels = vec![0u8; 64 * 20];
    fs::write(&source, build_vobsub_stream(&[(1_000, blank_pixels, 64, 20)])).unwrap();

    let output = scratch.join("existing.srt");
    fs::write(&output, "DO NOT OVERWRITE").unwrap();

    let err = cli_err(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "overwrite": true,
        }),
    );
    assert!(
        err.contains("subtitle_image_recognition"),
        "expected scoped operation error, got {err:?}"
    );
    assert_eq!(
        fs::read_to_string(&output).unwrap(),
        "DO NOT OVERWRITE",
        "existing output must never be overwritten when recognition fails"
    );
}

#[test]
fn pgs_multi_object_composition_reads_all_objects_in_sup_and_mkv() {
    let scratch = ScratchDir::new("pgs-multi-obj");
    let font = arial_font();
    let (p1, w1, h1) = render_ttf_bitmap(&font, &["Hello world"], true);
    let (p2, w2, h2) = render_ttf_bitmap(&font, &["Good morning"], true);

    // One PGS Display Set with TWO distinct composition objects stacked vertically.
    let ds = build_pgs_display_set(&[
        (1, 200, 820, p1, w1, h1),
        (2, 200, 890, p2, w2, h2),
    ]);
    let clear = build_pgs_clear_set();
    let sets = vec![(1_000, ds), (3_500, clear)];

    // 1. Standalone Blu-ray .sup file
    let sup_path = scratch.join("multi.sup");
    fs::write(&sup_path, build_pgs_sup_file(&sets)).unwrap();
    let sup_out = scratch.join("multi-sup.srt");
    let sup_res = cli_ok(
        &scratch,
        &json!({
            "source": sup_path.display().to_string(),
            "output": sup_out.display().to_string(),
            "language": "eng",
        }),
    );
    assert_eq!(sup_res["kind"], json!("presentation-sequence"));
    assert_eq!(sup_res["cues"], json!(1));
    let sup_srt = fs::read_to_string(&sup_out).unwrap();
    assert!(
        sup_srt.contains("Hello world") && sup_srt.contains("Good morning"),
        "SUP multi-object PGS must retain BOTH objects, got {sup_srt:?}"
    );

    // 2. Matroska .mkv container with S_HDMV/PGS multi-object track
    let mkv_path = scratch.join("multi.mkv");
    write_playable_mkv_with_pgs(&mkv_path, &[(*b"eng", "English PGS", sets)]);
    let mkv_out = scratch.join("multi-mkv.srt");
    let mkv_res = cli_ok(
        &scratch,
        &json!({
            "source": mkv_path.display().to_string(),
            "output": mkv_out.display().to_string(),
            "language": "eng",
        }),
    );
    assert_eq!(mkv_res["kind"], json!("matroska-subtitle-track"));
    assert_eq!(mkv_res["cues"], json!(1));
    let mkv_srt = fs::read_to_string(&mkv_out).unwrap();
    assert!(
        mkv_srt.contains("Hello world") && mkv_srt.contains("Good morning"),
        "MKV multi-object PGS must retain BOTH objects, got {mkv_srt:?}"
    );
}

#[test]
fn mkv_pgs_honors_track_language_selection() {
    let scratch = ScratchDir::new("mkv-lang");
    let font = arial_font();
    let (en_px, en_w, en_h) = render_ttf_bitmap(&font, &["Hello world"], true);
    let (fr_px, fr_w, fr_h) = render_ttf_bitmap(&font, &["Bonjour"], true);

    let eng_sets = vec![
        (1_000, build_pgs_display_set(&[(1, 200, 860, en_px, en_w, en_h)])),
        (3_000, build_pgs_clear_set()),
    ];
    let fra_sets = vec![
        (1_500, build_pgs_display_set(&[(1, 200, 860, fr_px, fr_w, fr_h)])),
        (3_500, build_pgs_clear_set()),
    ];
    let mkv_path = scratch.join("bilingual.mkv");
    write_playable_mkv_with_pgs(
        &mkv_path,
        &[
            (*b"eng", "English PGS", eng_sets),
            (*b"fra", "French PGS", fra_sets),
        ],
    );

    let fra_out = scratch.join("fra.srt");
    let res = cli_ok(
        &scratch,
        &json!({
            "source": mkv_path.display().to_string(),
            "output": fra_out.display().to_string(),
            "language": "fra",
            "track_language": "fra",
        }),
    );
    assert_eq!(res["kind"], json!("matroska-subtitle-track"));
    let srt = fs::read_to_string(&fra_out).unwrap();
    assert!(
        srt.contains("Bonjour"),
        "expected French track text when track_language=fra, got {srt:?}"
    );
}

#[test]
fn movie_tx3g_output_from_mp4_vobsub_convert_and_both_modes() {
    let scratch = ScratchDir::new("movie-tx3g-mp4");
    let font = arial_font();
    let (p1, w1, h1) = render_ttf_bitmap(&font, &["Hello world"], true);
    let (p2, w2, h2) = render_ttf_bitmap(&font, &["Good morning"], true);

    let source_mp4 = scratch.join("source.mp4");
    write_playable_mp4_with_vobsub(
        &source_mp4,
        &[
            (1_000, 2_000, p1, w1, h1),
            (3_500, 2_000, p2, w2, h2),
        ],
    );

    // 1. Convert mode: H.264 + tx3g timed-text track only
    let out_convert = scratch.join("converted.mp4");
    let res = cli_ok(
        &scratch,
        &json!({
            "source": source_mp4.display().to_string(),
            "output": out_convert.display().to_string(),
            "format": "tx3g",
            "mode": "convert",
            "language": "eng",
        }),
    );
    assert_eq!(res["kind"], json!("movie-subtitle-track"));
    assert_eq!(res["format"], json!("timed-text"));
    assert_eq!(res["cues"], json!(2));

    let tracks = mp4::read_tracks(&out_convert).expect("read output mp4 tracks");
    assert!(tracks.iter().any(|t| t.is_video()), "output mp4 keeps video");
    let tx3g = tracks
        .iter()
        .find(|t| t.codec == "tx3g")
        .expect("output mp4 carries tx3g track");
    assert!(
        !tracks.iter().any(|t| &t.handler == b"subp"),
        "convert mode omits original VobSub track"
    );
    let mut f = fs::File::open(&out_convert).unwrap();
    let mut decoded_texts = Vec::new();
    for idx in 0..tx3g.sizes.len() {
        let sample = mp4::read_sample(&mut f, tx3g, idx).unwrap();
        let text = decode_tx3g_text(&sample);
        if !text.is_empty() {
            decoded_texts.push(text);
        }
    }
    let joined = decoded_texts.join(" | ");
    assert!(
        joined.contains("Hello world") && joined.contains("Good morning"),
        "tx3g samples must carry recognized cues, got {joined:?}"
    );

    // 2. Both mode: keeps original VobSub AND adds recognized tx3g track
    let out_both = scratch.join("both.mp4");
    let res_both = cli_ok(
        &scratch,
        &json!({
            "source": source_mp4.display().to_string(),
            "output": out_both.display().to_string(),
            "format": "tx3g",
            "mode": "both",
            "language": "eng",
        }),
    );
    assert_eq!(res_both["mode"], json!("both"));
    let tracks_both = mp4::read_tracks(&out_both).expect("read both-mode mp4 tracks");
    assert!(
        tracks_both.iter().any(|t| t.codec == "tx3g"),
        "both mode carries tx3g track"
    );
    assert!(
        tracks_both.iter().any(|t| &t.handler == b"subp"),
        "both mode preserves original VobSub track"
    );
}

#[test]
fn movie_tx3g_output_from_mkv_pgs_source() {
    let scratch = ScratchDir::new("movie-tx3g-mkv");
    let font = verdana_font();
    let (px, w, h) = render_ttf_bitmap(&font, &["Hello world"], true);
    let sets = vec![
        (1_000, build_pgs_display_set(&[(1, 200, 860, px, w, h)])),
        (3_500, build_pgs_clear_set()),
    ];
    let mkv_path = scratch.join("source.mkv");
    write_playable_mkv_with_pgs(&mkv_path, &[(*b"eng", "English PGS", sets)]);

    let out_mp4 = scratch.join("from-mkv.mp4");
    let res = cli_ok(
        &scratch,
        &json!({
            "source": mkv_path.display().to_string(),
            "output": out_mp4.display().to_string(),
            "format": "tx3g",
            "mode": "convert",
            "language": "eng",
        }),
    );
    assert_eq!(res["kind"], json!("matroska-subtitle-track"));
    assert_eq!(res["format"], json!("timed-text"));
    assert_eq!(res["cues"], json!(1));

    let tracks = mp4::read_tracks(&out_mp4).expect("read output mp4 tracks");
    assert!(tracks.iter().any(|t| t.is_video()));
    let tx3g = tracks
        .iter()
        .find(|t| t.codec == "tx3g")
        .expect("MKV->MP4 output carries tx3g track");
    let mut f = fs::File::open(&out_mp4).unwrap();
    let mut found = String::new();
    for idx in 0..tx3g.sizes.len() {
        let sample = mp4::read_sample(&mut f, tx3g, idx).unwrap();
        let text = decode_tx3g_text(&sample);
        if !text.is_empty() {
            found.push_str(&text);
        }
    }
    assert!(
        found.contains("Hello world"),
        "expected recognized tx3g cue from MKV PGS, got {found:?}"
    );
}

#[test]
fn the_command_line_writes_the_format_that_was_asked_for() {
    let scratch = ScratchDir::new("cli-vtt");
    let source = write_source(&scratch);
    let output = scratch.join("words.vtt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "format": "vtt",
        }),
    );
    assert_eq!(result["format"], json!("webvtt"));
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.starts_with("WEBVTT"),
        "the timed text should carry its own heading, got {text:?}"
    );
}

#[test]
fn the_command_line_moves_the_cues_by_the_offset_that_was_asked_for() {
    let scratch = ScratchDir::new("cli-offset");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "offset_ms": 1500,
        }),
    );
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("00:00:02,500 -->"),
        "the cue should be moved by the offset, got {text:?}"
    );
}

#[test]
fn the_command_line_reads_the_frames_with_the_workers_that_were_asked_for() {
    let scratch = ScratchDir::new("cli-workers");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let result = cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "workers": 1,
        }),
    );
    assert_eq!(
        result["workers"],
        json!(1),
        "the worker count that was asked for should be used, got {result}"
    );
}

#[test]
fn the_command_line_writes_a_report_when_one_is_asked_for() {
    let scratch = ScratchDir::new("cli-report");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let report = scratch.join("words.json");
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "report": report.display().to_string(),
        }),
    );
    let text = fs::read_to_string(&report).unwrap();
    let written: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(written["cues"], json!(1));
    assert!(written["summary"].as_str().unwrap().contains("subtitles"));
}

#[test]
fn a_source_that_is_not_there_is_reported_and_nothing_is_written() {
    let scratch = ScratchDir::new("cli-missing");
    let output = scratch.join("words.srt");
    let error = cli_err(
        &scratch,
        &json!({
            "source": scratch.join("nowhere.sub").display().to_string(),
            "output": output.display().to_string(),
        }),
    );
    assert!(
        error.contains("subtitle_image_recognition"),
        "the error should name the operation, got {error:?}"
    );
    assert!(
        !output.exists(),
        "no subtitles should be written when the source cannot be read"
    );
}

#[test]
fn an_output_that_is_already_there_is_left_alone() {
    let scratch = ScratchDir::new("cli-kept");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    fs::write(&output, "keep me").unwrap();
    let error = cli_err(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
        }),
    );
    assert!(
        error.contains("already there"),
        "the error should say the output is already there, got {error:?}"
    );
    assert_eq!(
        fs::read_to_string(&output).unwrap(),
        "keep me",
        "the file that was already there should not be touched"
    );
    cli_ok(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "overwrite": true,
        }),
    );
    assert_ne!(
        fs::read_to_string(&output).unwrap(),
        "keep me",
        "the subtitles should be written over the file that was there"
    );
}

#[test]
fn an_unknown_format_is_refused_before_anything_is_read() {
    let scratch = ScratchDir::new("cli-format");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let error = cli_err(
        &scratch,
        &json!({
            "source": source.display().to_string(),
            "output": output.display().to_string(),
            "format": "ass",
        }),
    );
    assert!(
        error.contains("subtitle_image_recognition.format") && error.contains("ass"),
        "the error should name the format of the operation and the value that was refused, got {error:?}"
    );
    assert!(
        !output.exists(),
        "the subtitles should not be written when the format is refused"
    );
}

// ---------------------------------------------------------------------------
// The served surface (ordinary execution + scoped failure isolation)
// ---------------------------------------------------------------------------

struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            self.port,
            self.key.trim(),
            body.len(),
            body
        )
        .unwrap();
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("subtitle_image_recognition", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC subtitle_image_recognition success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("subtitle_image_recognition", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC subtitle_image_recognition error for {arguments}, got {res}"
        );
        res.to_string()
    }

    fn tool_names(&self) -> Vec<String> {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool(&self, name: &str) -> Value {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .find(|tool| tool["name"].as_str() == Some(name))
            .cloned()
            .unwrap_or_else(|| panic!("the catalog does not carry {name}"))
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn the_served_surface_reads_the_words_of_image_subtitles() {
    let scratch = ScratchDir::new("serve");
    let source = write_source(&scratch);
    let output = scratch.join("words.srt");
    let server = ServeHarness::start(&scratch);
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "subtitle_image_recognition"),
        "the catalog should carry the operation"
    );
    let tool = server.tool("subtitle_image_recognition");
    let properties = tool["inputSchema"]["properties"]
        .as_object()
        .expect("the operation holds its fields");
    for field in [
        "source",
        "output",
        "format",
        "mode",
        "language",
        "track_language",
        "offset_ms",
        "minimum_confidence",
        "review_threshold",
        "space_gap",
        "workers",
        "overwrite",
        "report",
    ] {
        assert!(
            properties.contains_key(field),
            "the operation should hold the {field} field, got {:?}",
            properties.keys().collect::<Vec<_>>()
        );
    }
    let result = server.call_ok(json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
    }));
    assert_eq!(result["cues"], json!(1));
    assert_eq!(result["words"], json!(2));
    let text = fs::read_to_string(&output).unwrap();
    assert!(
        text.contains("Hello") && text.contains("world"),
        "the subtitles should hold the independently rendered words, got {text:?}"
    );
}

#[test]
fn the_served_surface_reads_mkv_pgs_and_isolates_unrecognized_failure() {
    let scratch = ScratchDir::new("serve-mkv-and-isolation");
    let font = arial_font();
    let (px, w, h) = render_ttf_bitmap(&font, &["Hello world"], true);
    let mkv_path = scratch.join("clip.mkv");
    write_playable_mkv_with_pgs(
        &mkv_path,
        &[(
            *b"eng",
            "English PGS",
            vec![
                (1_000, build_pgs_display_set(&[(1, 200, 860, px, w, h)])),
                (3_000, build_pgs_clear_set()),
            ],
        )],
    );
    let blank_sub = scratch.join("blank.sub");
    fs::write(&blank_sub, build_vobsub_stream(&[(1_000, vec![0u8; 64 * 20], 64, 20)])).unwrap();
    let existing = scratch.join("keep.srt");
    fs::write(&existing, "ORIGINAL CONTENT").unwrap();

    let server = ServeHarness::start(&scratch);
    // 1. Ordinary MKV PGS success over RPC without any report/evidence artifact.
    let mkv_out = scratch.join("clip.srt");
    let ok = server.call_ok(json!({
        "source": mkv_path.display().to_string(),
        "output": mkv_out.display().to_string(),
    }));
    assert_eq!(ok["kind"], json!("matroska-subtitle-track"));
    assert!(fs::read_to_string(&mkv_out).unwrap().contains("Hello world"));

    // 2. Scoped failure on unrecognized blank subtitle with overwrite=true leaves output intact.
    let err = server.call_err(json!({
        "source": blank_sub.display().to_string(),
        "output": existing.display().to_string(),
        "overwrite": true,
    }));
    assert!(err.contains("subtitle_image_recognition"), "got {err}");
    assert_eq!(fs::read_to_string(&existing).unwrap(), "ORIGINAL CONTENT");

    // 3. Unrelated RPC workflow (`settings_get`) remains completely healthy on the same server.
    let settings = server.call_tool(
        "settings_get",
        json!({"key": "subtitle_image_recognition.format"}),
    );
    assert_eq!(
        settings["isError"],
        json!(false),
        "scoped failure must not affect unrelated workflows: {settings}"
    );
}

#[test]
fn the_served_surface_reports_a_source_that_is_not_there() {
    let scratch = ScratchDir::new("serve-missing");
    let server = ServeHarness::start(&scratch);
    let error = server.call_err(json!({
        "source": scratch.join("nowhere.sub").display().to_string(),
        "output": scratch.join("words.srt").display().to_string(),
    }));
    assert!(
        error.contains("subtitle_image_recognition"),
        "the error should name the operation, got {error}"
    );
    assert!(
        !scratch.join("words.srt").exists(),
        "no subtitles should be written when the source cannot be read"
    );
    let settings = server.call_tool(
        "settings_get",
        json!({"key": "subtitle_image_recognition.format"}),
    );
    assert_eq!(settings["isError"], json!(false));
}
