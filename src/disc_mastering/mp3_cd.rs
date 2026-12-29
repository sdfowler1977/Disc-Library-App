//! Pure-Rust MP3 CD authoring engine (ISO/IEC 11172-3 MPEG-1 Layer III encoder,
//! bitstream verifier, playback-only ID3v2.3 tagger, M3U playlist generator,
//! and atomic ISO 9660 / UDF disc image packager).

use super::cdda::{
    decode_audio_file, reject_output_source_collision, reject_path_traversal, resample_to_stereo,
    validate_new_iso_path, AtomicDirStager,
};
use super::flac::strip_leading_id3v2;
use super::iso_udf::{
    sanitize_volume_label, sha256_file, verify_iso_image, write_iso_image, DiscFilesystem,
    ImageInputEntry, ImagePayload, IsoImageReceipt, IsoImageSpec,
};
use super::mp3_dec::SYNTH_WINDOW_257;
use super::mp3_tables::{huff_table, COUNT1_A, SFB_LONG};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// ISO/IEC 11172-3 Table B.9 alias-reduction butterfly coefficients `c_i`.
const MP3_ALIAS_CI: [f64; 8] = [
    -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
];

/// Standard MPEG-1 Layer III bitrates (kbps), indexed by 4-bit `bitrate_index` (1..=14).
const MPEG1_L3_BITRATES: [u32; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];

/// Standard MPEG-2 / MPEG-2.5 Layer III bitrates (kbps), indexed by `1..=14`.
const MPEG2_L3_BITRATES: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// Input track descriptor for authoring an MP3 CD.
#[derive(Debug, Clone)]
pub struct Mp3CdTrackSpec {
    pub source_path: PathBuf,
    pub title: String,
    pub performer: String,
}

/// Complete specification for authoring an MP3 CD (directory and/or ISO 9660 + UDF `.iso`).
#[derive(Debug, Clone)]
pub struct Mp3CdAuthorSpec {
    pub volume_label: String,
    pub album_title: String,
    pub album_performer: String,
    pub genre: Option<String>,
    pub date: Option<String>,
    pub bitrate_kbps: u32,
    pub write_playlist: bool,
    pub tracks: Vec<Mp3CdTrackSpec>,
    pub filesystem: DiscFilesystem,
    pub finalize: bool,
    pub iso_output: Option<PathBuf>,
}

/// Per-track receipt emitted by `author_mp3_cd`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp3CdTrackReceipt {
    pub track_number: u16,
    pub disc_path: String,
    pub title: String,
    pub performer: String,
    pub source_kind: String,
    pub bitrate_kbps: u32,
    pub sample_rate: u32,
    pub frame_count: u32,
    pub duration_ms: u64,
    pub byte_len: u64,
    pub sha256: String,
}

/// Receipt returned after authoring an MP3 CD.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mp3CdReceipt {
    pub output_path: PathBuf,
    pub volume_label: String,
    pub album_title: String,
    pub album_performer: String,
    pub bitrate_kbps: u32,
    pub track_count: usize,
    pub total_bytes: u64,
    pub duration_ms: u64,
    pub playlist_written: bool,
    pub tracks: Vec<Mp3CdTrackReceipt>,
    pub file_sha256: BTreeMap<String, String>,
    pub iso_receipt: Option<IsoImageReceipt>,
}

struct Mp3FilterTables {
    c_win: [f64; 512],
    ana_cos: [[f64; 64]; 32],
    mdct_win: [f64; 36],
    mdct_cos: [[f64; 36]; 18],
    cs: [f64; 8],
    ca: [f64; 8],
}

fn filter_tables() -> &'static Mp3FilterTables {
    static TAB: OnceLock<Mp3FilterTables> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut c_win = [0.0f64; 512];
        // ISO/IEC 11172-3 Table C.1 analysis window: C[i] = +D[i] / 32.0 (unity gain & positive phase with D[i]).
        for i in 0..=256 {
            c_win[i] = (SYNTH_WINDOW_257[i] as f64) / (65536.0 * 32.0);
        }
        for i in 257..512 {
            let mirror = (SYNTH_WINDOW_257[512 - i] as f64) / (65536.0 * 32.0);
            c_win[i] = if (i & 63) == 0 { mirror } else { -mirror };
        }
        let mut ana_cos = [[0.0f64; 64]; 32];
        for k in 0..32 {
            for i in 0..64 {
                ana_cos[k][i] = (((2 * k + 1) as f64) * ((i as f64) - 16.0) * PI / 64.0).cos();
            }
        }
        let mut mdct_win = [0.0f64; 36];
        for n in 0..36 {
            mdct_win[n] = (PI * (n as f64 + 0.5) / 36.0).sin();
        }
        let mut mdct_cos = [[0.0f64; 36]; 18];
        for m in 0..18 {
            for n in 0..36 {
                mdct_cos[m][n] =
                    (PI / 36.0 * (2.0 * (n as f64) + 1.0 + 18.0) * (2.0 * (m as f64) + 1.0) * 0.5)
                        .cos()
                        / 9.0;
            }
        }
        let mut cs = [0.0f64; 8];
        let mut ca = [0.0f64; 8];
        for (i, &ci) in MP3_ALIAS_CI.iter().enumerate() {
            let denom = (1.0 + ci * ci).sqrt();
            cs[i] = 1.0 / denom;
            ca[i] = ci / denom;
        }
        Mp3FilterTables {
            c_win,
            ana_cos,
            mdct_win,
            mdct_cos,
            cs,
            ca,
        }
    })
}

struct Mp3BitWriter {
    buf: Vec<u8>,
    cur: u8,
    nbits: u8,
}

impl Mp3BitWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
            cur: 0,
            nbits: 0,
        }
    }

    #[inline]
    fn put(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
            self.nbits += 1;
            if self.nbits == 8 {
                self.buf.push(self.cur);
                self.cur = 0;
                self.nbits = 0;
            }
        }
    }

    #[inline]
    fn bit_len(&self) -> usize {
        self.buf.len() * 8 + usize::from(self.nbits)
    }

    fn append_bits_from(&mut self, other: &Mp3BitWriter) {
        for &b in &other.buf {
            self.put(u32::from(b), 8);
        }
        if other.nbits > 0 {
            self.put(u32::from(other.cur), other.nbits);
        }
    }

    fn into_padded_bytes(mut self, total_bytes: usize) -> Vec<u8> {
        if self.nbits > 0 {
            self.buf.push(self.cur << (8 - self.nbits));
        }
        self.buf.resize(total_bytes, 0);
        self.buf
    }
}

/// Exact ISO/IEC 11172-3 MPEG-1 Layer III CBR bitrates in kbps.
pub const VALID_MP3_BITRATES_KBPS: [u32; 14] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];

/// Validate an exact MPEG-1 Layer III bitrate (32..=320 kbps table) without silent snapping.
pub fn select_mpeg1_l3_bitrate_index(bitrate_kbps: u32) -> Result<(usize, u32), String> {
    for (idx, &br) in MPEG1_L3_BITRATES.iter().enumerate().skip(1) {
        if br == bitrate_kbps {
            return Ok((idx, br));
        }
    }
    Err(format!(
        "Unsupported MP3 bitrate {bitrate_kbps} kbps; expected an exact MPEG-1 Layer III bitrate (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, or 320)"
    ))
}

/// Validate an `author_mp3_cd` output path before any files or directories are created:
/// - rejects empty paths, NUL bytes, and `..` parent-directory traversal;
/// - allows `.iso` disc image files (`Ok(true)`) or extensionless directory paths (`Ok(false)`);
/// - rejects spoofed/non-ISO file extensions (such as `.mp4`, `.mp3`, `.wav`, `.cue`);
/// - refuses to overwrite an existing file or directory.
pub(crate) fn validate_mp3_cd_output_path(path: &Path) -> Result<bool, String> {
    reject_path_traversal(path, "output")?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| format!("Invalid author_mp3_cd output path {}", path.display()))?;
    if name == "." || name.ends_with('.') {
        return Err(format!(
            "author_mp3_cd output path {} must not end with '.'",
            path.display()
        ));
    }
    let is_iso = match path.extension() {
        None => false,
        Some(ext) if ext.to_str().is_some_and(|e| e.eq_ignore_ascii_case("iso")) => true,
        Some(ext) => {
            return Err(format!(
                "author_mp3_cd output path {} has unsupported file extension (.{}); provide a .iso disc image path or a directory path without a file extension",
                path.display(),
                ext.to_string_lossy()
            ));
        }
    };
    if fs::symlink_metadata(path).is_ok() || path.exists() {
        return Err(format!(
            "Output path {} already exists; refusing to overwrite existing output path",
            path.display()
        ));
    }
    Ok(is_iso)
}

struct PolyphaseChannelState {
    fifo: [f64; 512],
    prev_sb: [[f64; 18]; 32],
}

impl PolyphaseChannelState {
    fn new() -> Self {
        Self {
            fifo: [0.0; 512],
            prev_sb: [[0.0; 18]; 32],
        }
    }

    /// Analyze 576 PCM samples (`[-1.0, 1.0]`) into 576 MDCT spectral coefficients.
    fn analyze_granule(&mut self, samples_576: &[f64; 576]) -> [f64; 576] {
        let tab = filter_tables();
        let mut cur_sb = [[0.0f64; 18]; 32];

        for t in 0..18 {
            // Shift FIFO right by 32 and insert 32 new samples in reverse time order per ISO C.1.3.
            self.fifo.copy_within(0..480, 32);
            let base = t * 32;
            for i in 0..32 {
                self.fifo[31 - i] = samples_576[base + i];
            }

            let mut y = [0.0f64; 64];
            for j in 0..8 {
                let off = j * 64;
                for i in 0..64 {
                    y[i] += tab.c_win[off + i] * self.fifo[off + i];
                }
            }

            for k in 0..32 {
                let mut sum = 0.0f64;
                let row = &tab.ana_cos[k];
                for i in 0..64 {
                    sum += row[i] * y[i];
                }
                // Frequency inversion compensation on odd subbands & odd subband time indices.
                if (k & 1) != 0 && (t & 1) != 0 {
                    sum = -sum;
                }
                cur_sb[k][t] = sum;
            }
        }

        // 36-point sine-windowed MDCT per subband.
        let mut xr = [0.0f64; 576];
        for k in 0..32 {
            let mut xw = [0.0f64; 36];
            for n in 0..18 {
                xw[n] = self.prev_sb[k][n] * tab.mdct_win[n];
                xw[18 + n] = cur_sb[k][n] * tab.mdct_win[18 + n];
            }
            self.prev_sb[k] = cur_sb[k];

            let out_base = k * 18;
            for m in 0..18 {
                let crow = &tab.mdct_cos[m];
                let mut acc = 0.0f64;
                for n in 0..36 {
                    acc += xw[n] * crow[n];
                }
                xr[out_base + m] = acc;
            }
        }

        // Inverse of ISO/IEC 11172-3 Table B.9 alias-reduction butterfly so decoder butterfly cancels cleanly.
        for sb in 0..31 {
            let boundary = (sb + 1) * 18;
            for i in 0..8 {
                let lo = boundary - 1 - i;
                let hi = boundary + i;
                let bu = xr[lo];
                let bd = xr[hi];
                xr[lo] = bu * tab.cs[i] + bd * tab.ca[i];
                xr[hi] = bd * tab.cs[i] - bu * tab.ca[i];
            }
        }

        xr
    }
}

struct EncodedGranule {
    gain: u8,
    big_values: u16,
    table_select: [u8; 3],
    region0_count: u8,
    region1_count: u8,
    count1table_select: u8,
    bw: Mp3BitWriter,
}

fn best_table_for_region(q: &[i32; 576], start: usize, end: usize) -> (u8, usize) {
    if start >= end {
        return (0, 0);
    }
    let mut max_abs = 0i32;
    for &v in &q[start..end] {
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0 {
        return (0, 0);
    }
    let candidates: &[usize] = if max_abs <= 1 {
        &[1, 2, 3, 5, 6]
    } else if max_abs <= 2 {
        &[2, 3, 5, 6, 7, 8, 9]
    } else if max_abs <= 3 {
        &[5, 6, 7, 8, 9, 10, 11, 12]
    } else if max_abs <= 5 {
        &[7, 8, 9, 10, 11, 12, 13, 15]
    } else if max_abs <= 7 {
        &[10, 11, 12, 13, 15]
    } else if max_abs <= 15 {
        &[13, 15, 16, 24]
    } else {
        &[
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
        ]
    };

    let mut best_id = 31u8;
    let mut best_bits = usize::MAX;
    for &tid in candidates {
        let Some(tbl) = huff_table(tid) else {
            continue;
        };
        let max_val = (tbl.dim as i32 - 1)
            + if tbl.linbits > 0 {
                (1i32 << tbl.linbits) - 1
            } else {
                0
            };
        if max_abs > max_val {
            continue;
        }
        let mut bits = 0usize;
        let mut p = start;
        while p + 1 < end {
            let ax = q[p].unsigned_abs() as usize;
            let ay = q[p + 1].unsigned_abs() as usize;
            let tx = ax.min(tbl.dim - 1);
            let ty = ay.min(tbl.dim - 1);
            bits += usize::from(tbl.entries[tx * tbl.dim + ty].1);
            if ax >= 15 && tbl.linbits > 0 {
                bits += usize::from(tbl.linbits);
            }
            if ax > 0 {
                bits += 1;
            }
            if ay >= 15 && tbl.linbits > 0 {
                bits += usize::from(tbl.linbits);
            }
            if ay > 0 {
                bits += 1;
            }
            p += 2;
        }
        if bits < best_bits {
            best_bits = bits;
            best_id = tid as u8;
        }
    }
    (best_id, best_bits)
}

fn write_region_pairs(bw: &mut Mp3BitWriter, q: &[i32; 576], start: usize, end: usize, tid: u8) {
    if start >= end || tid == 0 {
        return;
    }
    let Some(tbl) = huff_table(usize::from(tid)) else {
        return;
    };
    let mut p = start;
    while p + 1 < end {
        let x = q[p];
        let y = q[p + 1];
        let ax = x.unsigned_abs() as usize;
        let ay = y.unsigned_abs() as usize;
        let tx = ax.min(tbl.dim - 1);
        let ty = ay.min(tbl.dim - 1);
        let (code, len) = tbl.entries[tx * tbl.dim + ty];
        bw.put(u32::from(code), len);
        if ax >= 15 && tbl.linbits > 0 {
            bw.put((ax - 15) as u32, tbl.linbits);
        }
        if ax > 0 {
            bw.put(u32::from(x < 0), 1);
        }
        if ay >= 15 && tbl.linbits > 0 {
            bw.put((ay - 15) as u32, tbl.linbits);
        }
        if ay > 0 {
            bw.put(u32::from(y < 0), 1);
        }
        p += 2;
    }
}

fn try_encode_granule_at_gain(xr: &[f64; 576], gain: u8) -> EncodedGranule {
    let inv_step = 2.0f64.powf(-0.25 * (f64::from(gain) - 210.0));
    let mut q = [0i32; 576];
    let mut last_nz = 0usize;
    for i in 0..576 {
        let scaled = xr[i].abs() * inv_step;
        let mag = ((scaled.powf(0.75) + 0.4054).floor() as i32).clamp(0, 8191);
        if mag > 0 {
            q[i] = if xr[i] < 0.0 { -mag } else { mag };
            last_nz = i + 1;
        }
    }
    if last_nz == 0 {
        return EncodedGranule {
            gain,
            big_values: 0,
            table_select: [0, 0, 0],
            region0_count: 0,
            region1_count: 0,
            count1table_select: 0,
            bw: Mp3BitWriter::with_capacity(0),
        };
    }

    // Split trailing {-1, 0, +1} quadruples into the `count1` region.
    let mut big_end = last_nz.next_multiple_of(2).min(576);
    let mut count1_end = big_end;
    while big_end >= 4 {
        let c = big_end - 4;
        if q[c].abs() <= 1 && q[c + 1].abs() <= 1 && q[c + 2].abs() <= 1 && q[c + 3].abs() <= 1 {
            big_end = c;
        } else {
            break;
        }
    }
    count1_end = big_end + ((count1_end - big_end) / 4) * 4;
    if count1_end < last_nz {
        count1_end = (count1_end + 4).min(576);
    }

    // Choose 44.1 kHz SFB region boundaries (region0_count in 0..=15, region1_count in 0..=7).
    let sfb = &SFB_LONG[0];
    let mut r0_cnt = 0usize;
    while r0_cnt < 15 && sfb[r0_cnt + 1] < (big_end / 3).max(4) {
        r0_cnt += 1;
    }
    let r1_start = sfb[r0_cnt + 1].min(big_end);
    let mut r1_cnt = 0usize;
    while r1_cnt < 7
        && r0_cnt + r1_cnt + 2 < 22
        && sfb[r0_cnt + r1_cnt + 2] < (big_end * 2 / 3).max(r1_start)
    {
        r1_cnt += 1;
    }
    let r2_start = sfb[(r0_cnt + r1_cnt + 2).min(22)].min(big_end);

    let (t0, b0) = best_table_for_region(&q, 0, r1_start);
    let (t1, b1) = best_table_for_region(&q, r1_start, r2_start);
    let (t2, b2) = best_table_for_region(&q, r2_start, big_end);

    // Pick count1 Table A vs Table B for trailing quads.
    let mut bits_qa = 0usize;
    let mut bits_qb = 0usize;
    let mut c = big_end;
    while c + 3 < count1_end {
        let m = ((usize::from(q[c] != 0)) << 3)
            | ((usize::from(q[c + 1] != 0)) << 2)
            | ((usize::from(q[c + 2] != 0)) << 1)
            | usize::from(q[c + 3] != 0);
        let signs = m.count_ones() as usize;
        bits_qa += usize::from(COUNT1_A[m].1) + signs;
        bits_qb += 4 + signs;
        c += 4;
    }
    let count1_sel = u8::from(bits_qb < bits_qa);
    let total_est_bits = b0 + b1 + b2 + bits_qa.min(bits_qb);

    let mut bw = Mp3BitWriter::with_capacity(total_est_bits / 8 + 8);
    write_region_pairs(&mut bw, &q, 0, r1_start, t0);
    write_region_pairs(&mut bw, &q, r1_start, r2_start, t1);
    write_region_pairs(&mut bw, &q, r2_start, big_end, t2);

    let mut c = big_end;
    while c + 3 < count1_end {
        let m = ((usize::from(q[c] != 0)) << 3)
            | ((usize::from(q[c + 1] != 0)) << 2)
            | ((usize::from(q[c + 2] != 0)) << 1)
            | usize::from(q[c + 3] != 0);
        if count1_sel == 0 {
            let (code, len) = COUNT1_A[m];
            bw.put(u32::from(code), len);
        } else {
            bw.put(((m ^ 0x0F) & 0x0F) as u32, 4);
        }
        for k in 0..4 {
            if q[c + k] != 0 {
                bw.put(u32::from(q[c + k] < 0), 1);
            }
        }
        c += 4;
    }

    EncodedGranule {
        gain,
        big_values: (big_end / 2) as u16,
        table_select: [t0, t1, t2],
        region0_count: r0_cnt as u8,
        region1_count: r1_cnt as u8,
        count1table_select: count1_sel,
        bw,
    }
}

fn encode_granule_best(xr: &[f64; 576], max_bits: usize) -> EncodedGranule {
    let max_abs = xr.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs < 1e-9 {
        return EncodedGranule {
            gain: 0,
            big_values: 0,
            table_select: [0, 0, 0],
            region0_count: 0,
            region1_count: 0,
            count1table_select: 0,
            bw: Mp3BitWriter::with_capacity(0),
        };
    }

    // Smallest legal global_gain that never overflows quantized magnitude 8191.
    let max_iq = 8191.0f64.powf(4.0 / 3.0);
    let min_gain = (210.0 + 4.0 * (max_abs / max_iq).log2()).ceil() as i32;
    let lo_bound = min_gain.clamp(1, 255) as u8;

    // Binary search for the smallest `gain` whose encoded granule fits in `max_bits`.
    let mut lo = lo_bound;
    let mut hi = 255u8;
    let mut best = try_encode_granule_at_gain(xr, hi);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand = try_encode_granule_at_gain(xr, mid);
        if cand.bw.bit_len() <= max_bits {
            best = cand;
            if mid == lo_bound {
                break;
            }
            hi = mid - 1;
        } else {
            if mid == 255 {
                break;
            }
            lo = mid + 1;
        }
    }
    best
}

/// Encode 44,100 Hz stereo floating-point PCM (`[L, R]`) into a compliant MPEG-1 Layer III CBR stream.
pub fn encode_stereo_44k1_to_mp3(
    stereo_44k1: &[[f32; 2]],
    bitrate_kbps: u32,
) -> Result<(Vec<u8>, u32, u32), String> {
    if stereo_44k1.is_empty() {
        return Err("Cannot encode empty audio track to MP3".to_owned());
    }
    let (br_idx, actual_kbps) = select_mpeg1_l3_bitrate_index(bitrate_kbps)?;
    let mut states = [PolyphaseChannelState::new(), PolyphaseChannelState::new()];

    // Append 1 trailing flush frame (1152 silence samples) so filterbank/MDCT delay tails emerge cleanly.
    let total_frames = stereo_44k1.len().div_ceil(1152) + 1;
    let approx_frame_bytes = (144_000 * actual_kbps as usize) / 44_100 + 1;
    let mut out = Vec::with_capacity(total_frames * approx_frame_bytes);
    let mut slot_rem = 0usize;
    let slot_num = (144_000 * actual_kbps as usize) % 44_100;

    for frame_idx in 0..total_frames {
        slot_rem += slot_num;
        let pad = usize::from(slot_rem >= 44_100);
        if pad != 0 {
            slot_rem -= 44_100;
        }
        let frame_bytes = (144_000 * actual_kbps as usize) / 44_100 + pad;
        let main_bytes = frame_bytes - 4 - 32;
        let per_gr_ch_max_bits = (main_bytes * 8) / 4;
        let base_sample = frame_idx * 1152;

        // 4-byte MPEG-1 Layer III header: sync=0xFFE, ID=1 (MPEG-1), layer=01 (III), protection_bit=1 (no CRC),
        // bitrate_index=br_idx, sampling_frequency=00 (44.1 kHz), padding_bit=pad, mode=00 (Stereo).
        let hdr: [u8; 4] = [0xFF, 0xFB, ((br_idx as u8) << 4) | ((pad as u8) << 1), 0x00];
        out.extend_from_slice(&hdr);

        let mut encoded: [[Option<EncodedGranule>; 2]; 2] = [[None, None], [None, None]];
        for gr in 0..2 {
            let gr_off = base_sample + gr * 576;
            for ch in 0..2 {
                let mut pcm_576 = [0.0f64; 576];
                for i in 0..576 {
                    if let Some(s) = stereo_44k1.get(gr_off + i) {
                        pcm_576[i] = f64::from(s[ch]).clamp(-1.0, 1.0);
                    }
                }
                let xr = states[ch].analyze_granule(&pcm_576);
                encoded[gr][ch] = Some(encode_granule_best(&xr, per_gr_ch_max_bits));
            }
        }

        // 32-byte stereo side information (256 bits) per ISO/IEC 11172-3 §2.4.1.7.
        let mut si = Mp3BitWriter::with_capacity(32);
        si.put(0, 9); // main_data_begin = 0 (self-contained CBR frame)
        si.put(0, 3); // private_bits = 0
        si.put(0, 8); // scfsi[0..2][0..4] = 0
        for gr in 0..2 {
            for ch in 0..2 {
                let eg = encoded[gr][ch].as_ref().unwrap();
                let p23_len = eg.bw.bit_len() as u32;
                si.put(p23_len, 12); // part2_3_length
                si.put(u32::from(eg.big_values), 9); // big_values
                si.put(u32::from(eg.gain), 8); // global_gain
                si.put(0, 4); // scalefac_compress = 0 (slen1=0, slen2=0)
                si.put(0, 1); // window_switching_flag = 0
                si.put(u32::from(eg.table_select[0]), 5);
                si.put(u32::from(eg.table_select[1]), 5);
                si.put(u32::from(eg.table_select[2]), 5);
                si.put(u32::from(eg.region0_count), 4);
                si.put(u32::from(eg.region1_count), 3);
                si.put(0, 1); // preflag = 0
                si.put(0, 1); // scalefac_scale = 0
                si.put(u32::from(eg.count1table_select), 1);
            }
        }
        out.extend_from_slice(&si.into_padded_bytes(32));

        let mut main_bw = Mp3BitWriter::with_capacity(main_bytes);
        for gr in 0..2 {
            for ch in 0..2 {
                let eg = encoded[gr][ch].as_ref().unwrap();
                main_bw.append_bits_from(&eg.bw);
            }
        }
        out.extend_from_slice(&main_bw.into_padded_bytes(main_bytes));
    }

    Ok((out, actual_kbps, total_frames as u32))
}

/// Inspect and validate a raw MP3 byte stream, returning `(frame_count, sample_rate, avg_bitrate_kbps, duration_ms, audio_frames_slice)`.
pub fn verify_mp3_bytes(bytes: &[u8]) -> Result<(u32, u32, u32, u64, &[u8]), String> {
    let mut body = strip_leading_id3v2(bytes);
    // Strip optional trailing 128-byte ID3v1 tag (`TAG`) so frame scanner sees clean audio end.
    if body.len() >= 128 && &body[body.len() - 128..body.len() - 125] == b"TAG" {
        body = &body[..body.len() - 128];
    }
    // Strip optional trailing APEv2 tag footer (`APETAGEX`) if present before/without ID3v1.
    if body.len() >= 32 && &body[body.len() - 32..body.len() - 24] == b"APETAGEX" {
        let ftr = &body[body.len() - 32..];
        let tag_size = u32::from_le_bytes([ftr[12], ftr[13], ftr[14], ftr[15]]) as usize;
        let flags = u32::from_le_bytes([ftr[20], ftr[21], ftr[22], ftr[23]]);
        let hdr_extra = if (flags & 0x8000_0000) != 0 { 32 } else { 0 };
        let total_ape = tag_size.saturating_add(hdr_extra);
        if tag_size >= 32 && total_ape < body.len() {
            body = &body[..body.len() - total_ape];
        }
    }
    if body.len() < 4 {
        return Err("MP3 stream is empty or truncated".to_owned());
    }

    let mut pos = 0usize;
    // Allow up to 4 KiB leading zero padding (only NUL bytes, never arbitrary garbage) before first valid frame.
    while pos < body.len() && pos < 4096 && body[pos] == 0 {
        pos += 1;
    }
    let start_pos = pos;
    let mut frames = 0u32;
    let mut first_sr = 0u32;
    let mut total_kbps = 0u64;
    let mut total_samples = 0u64;

    while pos + 4 <= body.len() {
        let Some((frame_len, sr, kbps, spf)) = parse_mp3_frame_header(&body[pos..pos + 4]) else {
            // Allow trailing zero padding at EOF after valid frames.
            if frames > 0 && body[pos..].iter().all(|&b| b == 0) {
                break;
            }
            return Err(format!(
                "Invalid or corrupt MPEG Layer III frame header at byte offset {pos}"
            ));
        };
        if pos + frame_len > body.len() {
            return Err(format!(
                "Truncated MPEG Layer III frame at byte offset {pos} (need {frame_len} bytes, remaining {})",
                body.len() - pos
            ));
        }
        if first_sr == 0 {
            first_sr = sr;
        } else if sr != first_sr {
            return Err(format!(
                "Inconsistent MP3 sample rate ({sr} Hz vs {first_sr} Hz)"
            ));
        }
        frames += 1;
        total_kbps += u64::from(kbps);
        total_samples += u64::from(spf);
        pos += frame_len;
    }

    if frames == 0 || first_sr == 0 {
        return Err("Input contains zero valid MPEG Layer III audio frames".to_owned());
    }
    let avg_kbps = (total_kbps / u64::from(frames)) as u32;
    let duration_ms = ((total_samples * 1000) / u64::from(first_sr)).max(1);
    Ok((
        frames,
        first_sr,
        avg_kbps,
        duration_ms,
        &body[start_pos..pos],
    ))
}

fn parse_mp3_frame_header(hdr: &[u8]) -> Option<(usize, u32, u32, u32)> {
    if hdr.len() < 4 || hdr[0] != 0xFF || (hdr[1] & 0xE0) != 0xE0 {
        return None;
    }
    let ver_bits = (hdr[1] >> 3) & 0x03;
    if ver_bits == 0x01 {
        return None; // reserved version
    }
    let layer_bits = (hdr[1] >> 1) & 0x03;
    if layer_bits != 0x01 {
        return None; // require Layer III
    }
    let br_idx = usize::from(hdr[2] >> 4);
    if br_idx == 0 || br_idx == 15 {
        return None;
    }
    let sr_idx = usize::from((hdr[2] >> 2) & 0x03);
    if sr_idx == 3 {
        return None;
    }
    let pad = usize::from((hdr[2] >> 1) & 0x01);

    let (sr, kbps, spf, coeff) = match ver_bits {
        0x03 => {
            // MPEG-1 Layer III
            let sr = [44_100u32, 48_000, 32_000][sr_idx];
            (sr, MPEG1_L3_BITRATES[br_idx], 1152u32, 144_000usize)
        }
        0x02 => {
            // MPEG-2 Layer III
            let sr = [22_050u32, 24_000, 16_000][sr_idx];
            (sr, MPEG2_L3_BITRATES[br_idx], 576u32, 72_000usize)
        }
        0x00 => {
            // MPEG-2.5 Layer III
            let sr = [11_025u32, 12_000, 8_000][sr_idx];
            (sr, MPEG2_L3_BITRATES[br_idx], 576u32, 72_000usize)
        }
        _ => return None,
    };
    let frame_len = (coeff * (kbps as usize)) / (sr as usize) + pad;
    if frame_len < 24 {
        return None;
    }
    Some((frame_len, sr, kbps, spf))
}

/// Build a clean, playback-only ID3v2.3 header (TIT2, TPE1, TALB, TRCK, optional TYER & TCON).
/// Zero encoder/application/provenance frames are ever written.
fn build_playback_id3v23(
    title: &str,
    performer: &str,
    album: &str,
    track_no: u16,
    total_tracks: u16,
    date: Option<&str>,
    genre: Option<&str>,
) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_text_frame = |dst: &mut Vec<u8>, id: &[u8; 4], val: &str| {
        let trimmed = val.trim();
        if trimmed.is_empty() {
            return;
        }
        // Use ISO-8859-1 (encoding 0x00) for pure ASCII, UTF-16 with BOM (encoding 0x01) otherwise.
        let mut payload = Vec::new();
        if trimmed.is_ascii() {
            payload.push(0x00);
            payload.extend_from_slice(trimmed.as_bytes());
        } else {
            payload.push(0x01);
            payload.extend_from_slice(&[0xFF, 0xFE]);
            for u in trimmed.encode_utf16() {
                payload.extend_from_slice(&u.to_le_bytes());
            }
        }
        dst.extend_from_slice(id);
        dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        dst.extend_from_slice(&[0x00, 0x00]); // flags = 0
        dst.extend_from_slice(&payload);
    };

    push_text_frame(&mut frames, b"TIT2", title);
    push_text_frame(&mut frames, b"TPE1", performer);
    push_text_frame(&mut frames, b"TALB", album);
    push_text_frame(&mut frames, b"TRCK", &format!("{track_no}/{total_tracks}"));
    if let Some(d) = date {
        let yr: String = d.chars().filter(char::is_ascii_digit).take(4).collect();
        if yr.len() == 4 {
            push_text_frame(&mut frames, b"TYER", &yr);
        }
    }
    if let Some(g) = genre {
        push_text_frame(&mut frames, b"TCON", g);
    }

    let sz = frames.len() as u32;
    let synchsafe = [
        ((sz >> 21) & 0x7F) as u8,
        ((sz >> 14) & 0x7F) as u8,
        ((sz >> 7) & 0x7F) as u8,
        (sz & 0x7F) as u8,
    ];
    let mut tag = Vec::with_capacity(10 + frames.len());
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[0x03, 0x00]); // ID3v2.3.0
    tag.push(0x00); // flags
    tag.extend_from_slice(&synchsafe);
    tag.extend_from_slice(&frames);
    tag
}

fn sanitize_mp3_filename_title(title: &str, fallback_idx: usize) -> String {
    let cleaned: String = title
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect::<String>()
        .trim()
        .to_owned();
    if cleaned.is_empty() {
        format!("Track_{fallback_idx:02}")
    } else {
        cleaned
    }
}

/// Author a complete MP3 CD image (`.iso`) or directory (+ optional `.iso`) from WAV, FLAC, PCM, or MP3 inputs.
pub fn author_mp3_cd(
    spec: &Mp3CdAuthorSpec,
    output_path: &Path,
    on_progress: &mut dyn FnMut(&str, u64, u64),
) -> Result<Mp3CdReceipt, String> {
    let output_is_iso = validate_mp3_cd_output_path(output_path)?;
    if let Some(ref iso_path) = spec.iso_output {
        validate_new_iso_path(iso_path, "iso_output")?;
        if iso_path == output_path {
            return Err("iso_output must differ from output path".to_owned());
        }
    }
    if spec.tracks.is_empty() {
        return Err("MP3 CD authoring requires at least 1 audio track".to_owned());
    }
    if spec.tracks.len() > 999 {
        return Err(format!(
            "MP3 CD track count {} exceeds 999-track indexing limit",
            spec.tracks.len()
        ));
    }
    for trk in &spec.tracks {
        reject_path_traversal(&trk.source_path, "source")?;
        reject_output_source_collision(output_path, &trk.source_path, "Output path")?;
        if let Some(ref iso_path) = spec.iso_output {
            reject_output_source_collision(iso_path, &trk.source_path, "iso_output")?;
        }
    }
    let (_, target_kbps) = select_mpeg1_l3_bitrate_index(spec.bitrate_kbps)?;

    let total_steps = (spec.tracks.len() as u64) + 2;
    let total_tracks_u16 = spec.tracks.len() as u16;
    let mut prepared_files: Vec<(String, Vec<u8>)> = Vec::with_capacity(spec.tracks.len() + 1);
    let mut track_receipts = Vec::with_capacity(spec.tracks.len());
    let mut playlist_lines = vec!["#EXTM3U".to_owned()];
    let mut total_bytes = 0u64;
    let mut total_duration_ms = 0u64;
    let mut file_sha256 = BTreeMap::new();

    for (idx, trk) in spec.tracks.iter().enumerate() {
        on_progress("encoding_mp3_tracks", idx as u64, total_steps);
        let track_no = (idx + 1) as u16;
        let is_mp3_ext = trk
            .source_path
            .extension()
            .and_then(|s| s.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("mp3"));

        let (raw_mp3_frames, frame_count, sample_rate, kbps, dur_ms, source_kind) = if is_mp3_ext {
            let src_bytes = fs::read(&trk.source_path).map_err(|e| {
                format!("Cannot read MP3 source {}: {e}", trk.source_path.display())
            })?;
            let (fc, sr, br, dur, clean_frames) = verify_mp3_bytes(&src_bytes)
                .map_err(|e| format!("Invalid MP3 source {}: {e}", trk.source_path.display()))?;
            let scrubbed_frames = super::mp3_dec::strip_mp3_encoder_tags(clean_frames);
            let (v_fc, v_sr, _, _, _) = verify_mp3_bytes(&scrubbed_frames)?;
            if v_fc != fc || v_sr != sr {
                return Err(
                    "MP3 passthrough frame verification mismatch after encoder-tag scrub"
                        .to_owned(),
                );
            }
            (scrubbed_frames, fc, sr, br, dur, "verified_mp3")
        } else {
            let pcm = decode_audio_file(&trk.source_path)?;
            let stereo_44k1 = resample_to_stereo(&pcm, 44_100);
            if stereo_44k1.is_empty() {
                return Err(format!(
                    "Track {} ({}) decoded to zero audio samples",
                    track_no,
                    trk.source_path.display()
                ));
            }
            let dur = ((stereo_44k1.len() as u64) * 1000 / 44_100).max(1);
            let (encoded, actual_kbps, fc) = encode_stereo_44k1_to_mp3(&stereo_44k1, target_kbps)?;
            // Independently verify our own generated MP3 frames before packaging!
            let (v_fc, v_sr, _, _, _) = verify_mp3_bytes(&encoded)?;
            if v_fc != fc || v_sr != 44_100 {
                return Err("Internal MP3 encoder verification mismatch".to_owned());
            }
            (encoded, fc, 44_100, actual_kbps, dur, "encoded_mp3")
        };

        let id3 = build_playback_id3v23(
            &trk.title,
            &trk.performer,
            &spec.album_title,
            track_no,
            total_tracks_u16,
            spec.date.as_deref(),
            spec.genre.as_deref(),
        );
        let mut final_mp3 = Vec::with_capacity(id3.len() + raw_mp3_frames.len());
        final_mp3.extend_from_slice(&id3);
        final_mp3.extend_from_slice(&raw_mp3_frames);

        let safe_title = sanitize_mp3_filename_title(&trk.title, idx + 1);
        let file_name = format!("{track_no:02}_{safe_title}.mp3");
        let sha = format!("{:x}", Sha256::digest(&final_mp3));
        let byte_len = final_mp3.len() as u64;

        let secs = (dur_ms / 1000).max(1);
        playlist_lines.push(format!(
            "#EXTINF:{secs},{} - {}",
            trk.performer.trim(),
            trk.title.trim()
        ));
        playlist_lines.push(file_name.clone());

        file_sha256.insert(file_name.clone(), sha.clone());
        total_bytes += byte_len;
        total_duration_ms += dur_ms;
        track_receipts.push(Mp3CdTrackReceipt {
            track_number: track_no,
            disc_path: file_name.clone(),
            title: trk.title.clone(),
            performer: trk.performer.clone(),
            source_kind: source_kind.to_owned(),
            bitrate_kbps: kbps,
            sample_rate,
            frame_count,
            duration_ms: dur_ms,
            byte_len,
            sha256: sha,
        });
        prepared_files.push((file_name, final_mp3));
    }

    if spec.write_playlist {
        let mut m3u = playlist_lines.join("\r\n");
        m3u.push_str("\r\n");
        let m3u_bytes = m3u.into_bytes();
        let sha = format!("{:x}", Sha256::digest(&m3u_bytes));
        total_bytes += m3u_bytes.len() as u64;
        file_sha256.insert("PLAYLIST.M3U".to_owned(), sha);
        prepared_files.push(("PLAYLIST.M3U".to_owned(), m3u_bytes));
    }

    on_progress("packaging_mp3_cd", spec.tracks.len() as u64, total_steps);
    let vol_label = sanitize_volume_label(&spec.volume_label);

    let iso_receipt = if output_is_iso {
        let entries: Vec<ImageInputEntry> = prepared_files
            .into_iter()
            .map(|(disc_path, bytes)| ImageInputEntry {
                disc_path,
                payload: ImagePayload::Bytes(bytes),
            })
            .collect();
        let iso_spec = IsoImageSpec {
            volume_label: vol_label.clone(),
            filesystem: spec.filesystem,
            entries,
            finalize: spec.finalize,
        };
        let r = write_iso_image(&iso_spec, output_path, on_progress)?;
        if let Err(e) = verify_iso_image(output_path) {
            let _ = fs::remove_file(output_path);
            return Err(e);
        }
        Some(r)
    } else {
        let stager = AtomicDirStager::new(output_path)?;
        let mut entries = Vec::with_capacity(prepared_files.len());
        for (name, bytes) in &prepared_files {
            let dst = stager.path().join(name);
            fs::write(&dst, bytes).map_err(|e| format!("Cannot write {}: {e}", dst.display()))?;
            let _ = sha256_file(&dst)?;
            entries.push(ImageInputEntry {
                disc_path: name.clone(),
                payload: ImagePayload::File(dst),
            });
        }
        let opt_iso = if let Some(ref iso_path) = spec.iso_output {
            let iso_spec = IsoImageSpec {
                volume_label: vol_label.clone(),
                filesystem: spec.filesystem,
                entries,
                finalize: spec.finalize,
            };
            let r = write_iso_image(&iso_spec, iso_path, on_progress)?;
            if let Err(e) = verify_iso_image(iso_path) {
                let _ = fs::remove_file(iso_path);
                return Err(e);
            }
            Some(r)
        } else {
            None
        };
        if let Err(e) = stager.commit() {
            if let Some(ref iso_path) = spec.iso_output {
                let _ = fs::remove_file(iso_path);
            }
            return Err(e);
        }
        opt_iso
    };

    on_progress("mp3_cd_complete", total_steps, total_steps);
    Ok(Mp3CdReceipt {
        output_path: output_path.to_path_buf(),
        volume_label: vol_label,
        album_title: spec.album_title.clone(),
        album_performer: spec.album_performer.clone(),
        bitrate_kbps: target_kbps,
        track_count: track_receipts.len(),
        total_bytes,
        duration_ms: total_duration_ms,
        playlist_written: spec.write_playlist,
        tracks: track_receipts,
        file_sha256,
        iso_receipt,
    })
}
