//! Pure-Rust ISO/IEC 11172-3 (MPEG-1) & ISO/IEC 13818-3 (MPEG-2 / MPEG-2.5)
//! Layer III (MP3) audio decoder.
//!
//! Supports CBR and VBR bitstreams, bit reservoir (`main_data_begin`), mono /
//! stereo / dual-channel / joint-stereo (Mid-Side + Intensity Stereo), long /
//! start / stop / short / mixed IMDCT blocks, all 32 ISO Huffman codebooks,
//! ID3v2/ID3v1 stripping, and Xing/Info/VBRI header detection.

use super::cdda::DecodedPcm;
use super::flac::strip_leading_id3v2;
use super::mp3_tables::{huff_table, COUNT1_A, SFB_LONG, SFB_SHORT};
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::path::Path;
use std::sync::OnceLock;

const MPEG1_BITRATES: [u32; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
const MPEG2_BITRATES: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
const SLEN1_MPEG1: [u8; 16] = [0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4];
const SLEN2_MPEG1: [u8; 16] = [0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3];
const PRETAB: [u8; 22] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
];
const ALIAS_CI: [f64; 8] = [
    -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
];

/// ISO/IEC 11172-3 Table B.3 synthesis window half (`D[0..=256]` scaled by 65536).
pub(crate) const SYNTH_WINDOW_257: [i32; 257] = [
    0, -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -4, -4, -5, -5, -6, -7, -7, -8, -9, -10,
    -11, -13, -14, -16, -17, -19, -21, -24, -26, -29, -31, -35, -38, -41, -45, -49, -53, -58, -63,
    -68, -73, -79, -85, -91, -97, -104, -111, -117, -125, -132, -139, -147, -154, -161, -169, -176,
    -183, -190, -196, -202, -208, 213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200,
    189, 177, 163, 146, 127, 106, 83, 57, 29, -2, -36, -72, -111, -153, -197, -244, -294, -347,
    -401, -459, -519, -581, -645, -711, -779, -848, -919, -991, -1064, -1137, -1210, -1283, -1356,
    -1428, -1498, -1567, -1634, -1698, -1759, -1817, -1870, -1919, -1962, -2001, -2032, -2057,
    -2075, -2085, -2087, -2080, -2063, 2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280,
    1131, 970, 794, 605, 402, 185, -45, -288, -545, -814, -1095, -1388, -1692, -2006, -2330, -2663,
    -3004, -3351, -3705, -4063, -4425, -4788, -5153, -5517, -5879, -6237, -6589, -6935, -7271,
    -7597, -7910, -8209, -8491, -8755, -8998, -9219, -9416, -9585, -9727, -9838, -9916, -9959,
    -9966, -9935, -9863, -9750, -9592, -9389, -9139, -8840, -8492, -8092, -7640, -7134, 6574, 5959,
    5288, 4561, 3776, 2935, 2037, 1082, 70, -998, -2122, -3300, -4533, -5818, -7154, -8540, -9975,
    -11455, -12980, -14548, -16155, -17799, -19478, -21189, -22929, -24694, -26482, -28289, -30112,
    -31947, -33791, -35640, -37489, -39336, -41176, -43006, -44821, -46617, -48390, -50137, -51853,
    -53534, -55178, -56778, -58333, -59838, -61289, -62684, -64019, -65290, -66494, -67629, -68692,
    -69679, -70590, -71420, -72169, -72835, -73415, -73908, -74313, -74630, -74856, -74992, 75038,
];

#[derive(Clone, Copy)]
enum HuffNode {
    Branch([u16; 2]),
    Leaf(u16),
}

struct HuffTree {
    nodes: Vec<HuffNode>,
    dim: usize,
    linbits: u8,
}

impl HuffTree {
    fn build(entries: &[(u16, u8)], dim: usize, linbits: u8) -> Self {
        let mut nodes = vec![HuffNode::Branch([u16::MAX, u16::MAX])];
        for (sym, &(code, len)) in entries.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let mut cur = 0usize;
            for bit_idx in (0..len).rev() {
                let bit = ((u32::from(code) >> bit_idx) & 1) as usize;
                if bit_idx == 0 {
                    let leaf_idx = nodes.len() as u16;
                    nodes.push(HuffNode::Leaf(sym as u16));
                    if let HuffNode::Branch(ref mut ch) = nodes[cur] {
                        ch[bit] = leaf_idx;
                    }
                } else {
                    let next = match nodes[cur] {
                        HuffNode::Branch(ch) => ch[bit],
                        HuffNode::Leaf(_) => u16::MAX,
                    };
                    if next == u16::MAX {
                        let new_idx = nodes.len() as u16;
                        nodes.push(HuffNode::Branch([u16::MAX, u16::MAX]));
                        if let HuffNode::Branch(ref mut ch) = nodes[cur] {
                            ch[bit] = new_idx;
                        }
                        cur = usize::from(new_idx);
                    } else {
                        cur = usize::from(next);
                    }
                }
            }
        }
        Self {
            nodes,
            dim,
            linbits,
        }
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>, end_bit: usize) -> Option<u16> {
        let mut cur = 0usize;
        while br.pos < end_bit {
            let bit = br.read_bit()?;
            let next = match self.nodes[cur] {
                HuffNode::Branch(ch) => ch[bit as usize],
                HuffNode::Leaf(v) => return Some(v),
            };
            if next == u16::MAX {
                return None;
            }
            cur = usize::from(next);
            if let HuffNode::Leaf(v) = self.nodes[cur] {
                return Some(v);
            }
        }
        None
    }
}

struct DecTables {
    trees: Vec<Option<HuffTree>>,
    count1_a: HuffTree,
    pow43: Vec<f64>,
    d_win: [f64; 512],
    syn_cos: [[f64; 32]; 64],
    imdct_long_cos: [[f64; 18]; 36],
    imdct_short_cos: [[f64; 6]; 12],
    win_long: [[f64; 36]; 4],
    win_short: [f64; 12],
    cs: [f64; 8],
    ca: [f64; 8],
}

fn dec_tables() -> &'static DecTables {
    static TAB: OnceLock<DecTables> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut trees = Vec::with_capacity(32);
        for id in 0..32 {
            trees.push(huff_table(id).map(|t| HuffTree::build(t.entries, t.dim, t.linbits)));
        }
        let count1_a = HuffTree::build(&COUNT1_A, 16, 0);

        let mut pow43 = Vec::with_capacity(8208);
        for i in 0..8208u32 {
            pow43.push(f64::from(i).powf(4.0 / 3.0));
        }

        let mut d_win = [0.0f64; 512];
        for i in 0..=256 {
            d_win[i] = f64::from(SYNTH_WINDOW_257[i]) / 65536.0;
        }
        for i in 257..512 {
            let m = f64::from(SYNTH_WINDOW_257[512 - i]) / 65536.0;
            d_win[i] = if (i & 63) == 0 { m } else { -m };
        }

        let mut syn_cos = [[0.0f64; 32]; 64];
        for i in 0..64 {
            for k in 0..32 {
                syn_cos[i][k] = (((16 + i) as f64) * ((2 * k + 1) as f64) * PI / 64.0).cos();
            }
        }

        let mut imdct_long_cos = [[0.0f64; 18]; 36];
        for n in 0..36 {
            for k in 0..18 {
                imdct_long_cos[n][k] =
                    (PI / 72.0 * (2.0 * (n as f64) + 19.0) * (2.0 * (k as f64) + 1.0)).cos();
            }
        }

        let mut imdct_short_cos = [[0.0f64; 6]; 12];
        for n in 0..12 {
            for k in 0..6 {
                imdct_short_cos[n][k] =
                    (PI / 24.0 * (2.0 * (n as f64) + 7.0) * (2.0 * (k as f64) + 1.0)).cos();
            }
        }

        let mut win_long = [[0.0f64; 36]; 4];
        for i in 0..36 {
            win_long[0][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        for i in 0..18 {
            win_long[1][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }
        for i in 18..24 {
            win_long[1][i] = 1.0;
        }
        for i in 24..30 {
            win_long[1][i] = (PI / 12.0 * ((i - 18) as f64 + 0.5)).sin();
        }
        for i in 6..12 {
            win_long[3][i] = (PI / 12.0 * ((i - 6) as f64 + 0.5)).sin();
        }
        for i in 12..18 {
            win_long[3][i] = 1.0;
        }
        for i in 18..36 {
            win_long[3][i] = (PI / 36.0 * (i as f64 + 0.5)).sin();
        }

        let mut win_short = [0.0f64; 12];
        for i in 0..12 {
            win_short[i] = (PI / 12.0 * (i as f64 + 0.5)).sin();
        }

        let mut cs = [0.0f64; 8];
        let mut ca = [0.0f64; 8];
        for (i, &ci) in ALIAS_CI.iter().enumerate() {
            let denom = (1.0 + ci * ci).sqrt();
            cs[i] = 1.0 / denom;
            ca[i] = ci / denom;
        }

        DecTables {
            trees,
            count1_a,
            pow43,
            d_win,
            syn_cos,
            imdct_long_cos,
            imdct_short_cos,
            win_long,
            win_short,
            cs,
            ca,
        }
    })
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn from_bit_pos(data: &'a [u8], pos: usize) -> Self {
        Self { data, pos }
    }

    #[inline]
    fn read_bit(&mut self) -> Option<u32> {
        let byte_idx = self.pos >> 3;
        let bit_idx = 7 - (self.pos & 7);
        let b = *self.data.get(byte_idx)?;
        self.pos += 1;
        Some(u32::from((b >> bit_idx) & 1))
    }

    #[inline]
    fn read_bits(&mut self, n: usize) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.pos + n > self.data.len() * 8 {
            return None;
        }
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Some(v)
    }
}

#[derive(Debug, Clone, Copy)]
struct Mp3Header {
    mpeg1: bool,
    crc_protected: bool,
    sample_rate: u32,
    sf_idx: usize,
    channels: usize,
    mode: u8,
    mode_ext: u8,
    frame_len: usize,
    side_info_len: usize,
    granules: usize,
}

fn parse_header(hdr: &[u8]) -> Option<Mp3Header> {
    if hdr.len() < 4 || hdr[0] != 0xFF || (hdr[1] & 0xE0) != 0xE0 {
        return None;
    }
    let ver_bits = (hdr[1] >> 3) & 0x03;
    if ver_bits == 0x01 {
        return None;
    }
    let layer_bits = (hdr[1] >> 1) & 0x03;
    if layer_bits != 0x01 {
        return None; // Layer III only
    }
    let crc_protected = (hdr[1] & 0x01) == 0;
    let br_idx = usize::from(hdr[2] >> 4);
    if br_idx == 0 || br_idx == 15 {
        return None;
    }
    let sr_idx = usize::from((hdr[2] >> 2) & 0x03);
    if sr_idx == 3 {
        return None;
    }
    let pad = usize::from((hdr[2] >> 1) & 0x01);
    let mode = (hdr[3] >> 6) & 0x03;
    let mode_ext = (hdr[3] >> 4) & 0x03;
    let channels = if mode == 3 { 1 } else { 2 };

    let (mpeg1, sample_rate, sf_idx, bitrate_kbps, coeff, granules) = match ver_bits {
        0x03 => (
            true,
            [44_100u32, 48_000, 32_000][sr_idx],
            sr_idx,
            MPEG1_BITRATES[br_idx],
            144_000usize,
            2usize,
        ),
        0x02 => (
            false,
            [22_050u32, 24_000, 16_000][sr_idx],
            3 + sr_idx,
            MPEG2_BITRATES[br_idx],
            72_000usize,
            1usize,
        ),
        0x00 => (
            false,
            [11_025u32, 12_000, 8_000][sr_idx],
            6 + sr_idx,
            MPEG2_BITRATES[br_idx],
            72_000usize,
            1usize,
        ),
        _ => return None,
    };

    let frame_len = (coeff * (bitrate_kbps as usize)) / (sample_rate as usize) + pad;
    let side_info_len = match (mpeg1, channels) {
        (true, 1) => 17,
        (true, _) => 32,
        (false, 1) => 9,
        (false, _) => 17,
    };
    let hdr_total = 4 + if crc_protected { 2 } else { 0 } + side_info_len;
    if frame_len < hdr_total {
        return None;
    }

    Some(Mp3Header {
        mpeg1,
        crc_protected,
        sample_rate,
        sf_idx,
        channels,
        mode,
        mode_ext,
        frame_len,
        side_info_len,
        granules,
    })
}

/// Returns `true` if `bytes` looks like an MPEG Layer III (MP3) audio stream.
pub fn looks_like_mp3_bytes(bytes: &[u8]) -> bool {
    let body = strip_leading_id3v2(bytes);
    let max_scan = body.len().min(4096);
    for pos in 0..max_scan.saturating_sub(3) {
        if let Some(h) = parse_header(&body[pos..]) {
            if pos + h.frame_len <= body.len() {
                if pos + h.frame_len + 4 <= body.len() {
                    if parse_header(&body[pos + h.frame_len..]).is_some() {
                        return true;
                    }
                } else {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Default, Clone, Copy)]
struct GranuleInfo {
    part2_3_length: usize,
    big_values: usize,
    global_gain: i32,
    scalefac_compress: usize,
    window_switching: bool,
    block_type: u8,
    mixed_block: bool,
    table_select: [usize; 3],
    subblock_gain: [i32; 3],
    region0_count: usize,
    region1_count: usize,
    preflag: bool,
    scalefac_scale: bool,
    count1table_select: u8,
}

#[derive(Default, Clone)]
struct ScaleFactors {
    long: [u8; 22],
    short: [[u8; 3]; 13],
    slen: [u8; 4],
}

fn parse_side_info(
    hdr: &Mp3Header,
    si: &[u8],
) -> Option<(usize, [[u8; 4]; 2], [[GranuleInfo; 2]; 2])> {
    let mut br = BitReader::new(si);
    let main_data_begin = if hdr.mpeg1 {
        br.read_bits(9)? as usize
    } else {
        br.read_bits(8)? as usize
    };
    let priv_bits = match (hdr.mpeg1, hdr.channels) {
        (true, 1) => 5,
        (true, _) => 3,
        (false, 1) => 1,
        (false, _) => 2,
    };
    let _ = br.read_bits(priv_bits)?;

    let mut scfsi = [[0u8; 4]; 2];
    if hdr.mpeg1 {
        for ch in 0..hdr.channels {
            for band in 0..4 {
                scfsi[ch][band] = br.read_bit()? as u8;
            }
        }
    }

    let mut gr_info = [[GranuleInfo::default(); 2]; 2];
    for gr in 0..hdr.granules {
        for ch in 0..hdr.channels {
            let mut g = GranuleInfo {
                part2_3_length: br.read_bits(12)? as usize,
                big_values: (br.read_bits(9)? as usize).min(288),
                global_gain: br.read_bits(8)? as i32,
                scalefac_compress: br.read_bits(if hdr.mpeg1 { 4 } else { 9 })? as usize,
                window_switching: br.read_bit()? != 0,
                ..GranuleInfo::default()
            };
            if g.window_switching {
                g.block_type = br.read_bits(2)? as u8;
                g.mixed_block = br.read_bit()? != 0;
                g.table_select[0] = br.read_bits(5)? as usize;
                g.table_select[1] = br.read_bits(5)? as usize;
                g.table_select[2] = 0;
                g.subblock_gain[0] = br.read_bits(3)? as i32;
                g.subblock_gain[1] = br.read_bits(3)? as i32;
                g.subblock_gain[2] = br.read_bits(3)? as i32;
                g.region0_count = if g.block_type == 2 && !g.mixed_block {
                    8
                } else {
                    7
                };
                g.region1_count = 36;
            } else {
                g.block_type = 0;
                g.mixed_block = false;
                g.table_select[0] = br.read_bits(5)? as usize;
                g.table_select[1] = br.read_bits(5)? as usize;
                g.table_select[2] = br.read_bits(5)? as usize;
                g.region0_count = br.read_bits(4)? as usize;
                g.region1_count = br.read_bits(3)? as usize;
            }
            if hdr.mpeg1 {
                g.preflag = br.read_bit()? != 0;
            }
            g.scalefac_scale = br.read_bit()? != 0;
            g.count1table_select = br.read_bit()? as u8;
            gr_info[gr][ch] = g;
        }
    }

    Some((main_data_begin, scfsi, gr_info))
}

fn read_scalefactors_mpeg1(
    br: &mut BitReader<'_>,
    gr: usize,
    scfsi: &[u8; 4],
    g: &GranuleInfo,
    sf: &mut ScaleFactors,
) {
    let s1 = usize::from(SLEN1_MPEG1[g.scalefac_compress & 0xF]);
    let s2 = usize::from(SLEN2_MPEG1[g.scalefac_compress & 0xF]);
    if g.window_switching && g.block_type == 2 {
        if g.mixed_block {
            for sfb in 0..8 {
                sf.long[sfb] = br.read_bits(s1).unwrap_or(0) as u8;
            }
            for sfb in 3..6 {
                for w in 0..3 {
                    sf.short[sfb][w] = br.read_bits(s1).unwrap_or(0) as u8;
                }
            }
            for sfb in 6..12 {
                for w in 0..3 {
                    sf.short[sfb][w] = br.read_bits(s2).unwrap_or(0) as u8;
                }
            }
        } else {
            for sfb in 0..6 {
                for w in 0..3 {
                    sf.short[sfb][w] = br.read_bits(s1).unwrap_or(0) as u8;
                }
            }
            for sfb in 6..12 {
                for w in 0..3 {
                    sf.short[sfb][w] = br.read_bits(s2).unwrap_or(0) as u8;
                }
            }
        }
    } else {
        if gr == 0 || scfsi[0] == 0 {
            for sfb in 0..6 {
                sf.long[sfb] = br.read_bits(s1).unwrap_or(0) as u8;
            }
        }
        if gr == 0 || scfsi[1] == 0 {
            for sfb in 6..11 {
                sf.long[sfb] = br.read_bits(s1).unwrap_or(0) as u8;
            }
        }
        if gr == 0 || scfsi[2] == 0 {
            for sfb in 11..16 {
                sf.long[sfb] = br.read_bits(s2).unwrap_or(0) as u8;
            }
        }
        if gr == 0 || scfsi[3] == 0 {
            for sfb in 16..21 {
                sf.long[sfb] = br.read_bits(s2).unwrap_or(0) as u8;
            }
        }
    }
}

fn read_scalefactors_mpeg2(
    br: &mut BitReader<'_>,
    hdr: &Mp3Header,
    ch: usize,
    g: &mut GranuleInfo,
    sf: &mut ScaleFactors,
) {
    const NR_TABLE: [[[usize; 4]; 3]; 6] = [
        [[6, 5, 5, 5], [9, 9, 9, 9], [6, 9, 9, 9]],
        [[6, 5, 7, 3], [9, 9, 12, 6], [6, 9, 12, 6]],
        [[11, 10, 0, 0], [18, 18, 0, 0], [15, 18, 0, 0]],
        [[7, 7, 7, 0], [12, 12, 12, 0], [6, 15, 12, 0]],
        [[6, 6, 6, 3], [12, 9, 9, 6], [6, 12, 9, 6]],
        [[8, 8, 5, 0], [15, 12, 9, 0], [6, 18, 9, 0]],
    ];

    let is_intensity_r = hdr.mode == 1 && (hdr.mode_ext & 1) != 0 && ch == 1;
    let sfc = g.scalefac_compress;
    let (slen, nr_idx) = if !is_intensity_r {
        if sfc < 400 {
            let sl0 = (sfc >> 4) / 5;
            let sl1 = (sfc >> 4) % 5;
            let sl2 = (sfc & 0xF) >> 2;
            let sl3 = sfc & 0x3;
            g.preflag = false;
            ([sl0 as u8, sl1 as u8, sl2 as u8, sl3 as u8], 0usize)
        } else if sfc < 500 {
            let v = sfc - 400;
            let sl0 = (v >> 2) / 5;
            let sl1 = (v >> 2) % 5;
            let sl2 = v & 0x3;
            g.preflag = false;
            ([sl0 as u8, sl1 as u8, sl2 as u8, 0], 1usize)
        } else {
            let v = sfc - 500;
            let sl0 = v / 3;
            let sl1 = v % 3;
            g.preflag = true;
            ([sl0 as u8, sl1 as u8, 0, 0], 2usize)
        }
    } else {
        let is_sfc = sfc >> 1;
        g.preflag = false;
        if is_sfc < 180 {
            let sl0 = is_sfc / 36;
            let sl1 = (is_sfc % 36) / 6;
            let sl2 = is_sfc % 6;
            ([sl0 as u8, sl1 as u8, sl2 as u8, 0], 3usize)
        } else if is_sfc < 244 {
            let v = is_sfc - 180;
            let sl0 = (v & 0x3F) >> 4;
            let sl1 = (v & 0xF) >> 2;
            let sl2 = v & 0x3;
            ([sl0 as u8, sl1 as u8, sl2 as u8, 0], 4usize)
        } else {
            let v = is_sfc - 244;
            let sl0 = v / 3;
            let sl1 = v % 3;
            ([sl0 as u8, sl1 as u8, 0, 0], 5usize)
        }
    };
    sf.slen = slen;

    let block_idx = if g.window_switching && g.block_type == 2 {
        if g.mixed_block {
            2
        } else {
            1
        }
    } else {
        0
    };
    let nr = NR_TABLE[nr_idx][block_idx];
    let mut vals = Vec::with_capacity(45);
    for p in 0..4 {
        let bits = usize::from(slen[p]);
        for _ in 0..nr[p] {
            vals.push(br.read_bits(bits).unwrap_or(0) as u8);
        }
    }
    let mut it = vals.into_iter();
    if g.window_switching && g.block_type == 2 {
        if g.mixed_block {
            for sfb in 0..6 {
                sf.long[sfb] = it.next().unwrap_or(0);
            }
            for sfb in 3..12 {
                for w in 0..3 {
                    sf.short[sfb][w] = it.next().unwrap_or(0);
                }
            }
        } else {
            for sfb in 0..12 {
                for w in 0..3 {
                    sf.short[sfb][w] = it.next().unwrap_or(0);
                }
            }
        }
    } else {
        for sfb in 0..21 {
            sf.long[sfb] = it.next().unwrap_or(0);
        }
    }
}

fn decode_huffman(
    br: &mut BitReader<'_>,
    hdr: &Mp3Header,
    g: &GranuleInfo,
    part2_3_end: usize,
) -> ([i32; 576], usize) {
    let tab = dec_tables();
    let mut is = [0i32; 576];
    let big_end = (g.big_values * 2).min(576);

    let (r1, r2) = if g.window_switching && g.block_type == 2 {
        let r1 = if g.mixed_block {
            if hdr.mpeg1 {
                36
            } else {
                SFB_LONG[hdr.sf_idx][6]
            }
        } else {
            3 * SFB_SHORT[hdr.sf_idx][3]
        };
        (r1.min(big_end), big_end)
    } else if g.window_switching {
        (SFB_LONG[hdr.sf_idx][8].min(big_end), big_end)
    } else {
        let r1 = SFB_LONG[hdr.sf_idx][(g.region0_count + 1).min(22)].min(big_end);
        let r2 = SFB_LONG[hdr.sf_idx][(g.region0_count + g.region1_count + 2).min(22)].min(big_end);
        (r1, r2)
    };

    let regions = [
        (0, r1, g.table_select[0]),
        (r1, r2, g.table_select[1]),
        (r2, big_end, g.table_select[2]),
    ];
    let mut idx = 0usize;
    for (start, end, table_id) in regions {
        idx = start;
        if start >= end {
            continue;
        }
        if table_id == 0 {
            idx = end;
            continue;
        }
        let Some(ref tree) = tab.trees.get(table_id).and_then(|o| o.as_ref()) else {
            idx = end;
            continue;
        };
        let mut p = start;
        while p + 1 < end && br.pos < part2_3_end {
            let Some(sym) = tree.decode(br, part2_3_end) else {
                break;
            };
            let mut x = (usize::from(sym) / tree.dim) as i32;
            let mut y = (usize::from(sym) % tree.dim) as i32;
            if x == 15 && tree.linbits > 0 {
                if br.pos + usize::from(tree.linbits) > part2_3_end {
                    break;
                }
                x += br.read_bits(usize::from(tree.linbits)).unwrap_or(0) as i32;
            }
            if x != 0 {
                if br.pos >= part2_3_end {
                    break;
                }
                if br.read_bit().unwrap_or(0) != 0 {
                    x = -x;
                }
            }
            if y == 15 && tree.linbits > 0 {
                if br.pos + usize::from(tree.linbits) > part2_3_end {
                    break;
                }
                y += br.read_bits(usize::from(tree.linbits)).unwrap_or(0) as i32;
            }
            if y != 0 {
                if br.pos >= part2_3_end {
                    break;
                }
                if br.read_bit().unwrap_or(0) != 0 {
                    y = -y;
                }
            }
            is[p] = x;
            is[p + 1] = y;
            p += 2;
        }
        idx = end;
    }

    // Count1 quadruples (values in {-1, 0, +1})
    while idx + 3 < 576 && br.pos < part2_3_end {
        let quad = if g.count1table_select == 0 {
            let Some(sym) = tab.count1_a.decode(br, part2_3_end) else {
                break;
            };
            sym as u32
        } else {
            if br.pos + 4 > part2_3_end {
                break;
            }
            (br.read_bits(4).unwrap_or(0) ^ 0x0F) & 0x0F
        };
        let vals = [
            ((quad >> 3) & 1) as i32,
            ((quad >> 2) & 1) as i32,
            ((quad >> 1) & 1) as i32,
            (quad & 1) as i32,
        ];
        for (k, &mag) in vals.iter().enumerate() {
            if mag != 0 {
                if br.pos >= part2_3_end {
                    is[idx + k] = 0;
                    break;
                }
                let sign = br.read_bit().unwrap_or(0);
                is[idx + k] = if sign != 0 { -1 } else { 1 };
            }
        }
        idx += 4;
    }

    (is, idx.min(576))
}

fn requantize(
    hdr: &Mp3Header,
    g: &GranuleInfo,
    sf: &ScaleFactors,
    is: &[i32; 576],
    nonzero_end: usize,
) -> [f64; 576] {
    let tab = dec_tables();
    let mut xr = [0.0f64; 576];
    let sf_mult = if g.scalefac_scale { 1.0f64 } else { 0.5f64 };
    let base_gain = f64::from(g.global_gain - 210) * 0.25;

    let iq = |val: i32| -> f64 {
        let a = val.unsigned_abs() as usize;
        let mag = if a < tab.pow43.len() {
            tab.pow43[a]
        } else {
            (a as f64).powf(4.0 / 3.0)
        };
        if val < 0 {
            -mag
        } else {
            mag
        }
    };

    if g.window_switching && g.block_type == 2 {
        let sfb_l = &SFB_LONG[hdr.sf_idx];
        let sfb_s = &SFB_SHORT[hdr.sf_idx];
        let mut i = 0usize;
        if g.mixed_block {
            let long_bands = if hdr.mpeg1 { 8 } else { 6 };
            for sfb in 0..long_bands {
                let start = sfb_l[sfb];
                let end = sfb_l[sfb + 1].min(nonzero_end);
                let pre = if g.preflag { PRETAB[sfb] } else { 0 };
                let exp = base_gain - sf_mult * f64::from(sf.long[sfb] + pre);
                let scale = 2.0f64.powf(exp);
                for k in start..end {
                    if is[k] != 0 {
                        xr[k] = iq(is[k]) * scale;
                    }
                }
                i = sfb_l[sfb + 1];
            }
            for sfb in 3..13 {
                let width = sfb_s[sfb + 1] - sfb_s[sfb];
                for w in 0..3 {
                    let s = if sfb < 12 { sf.short[sfb][w] } else { 0 };
                    let exp =
                        base_gain - 2.0 * f64::from(g.subblock_gain[w]) - sf_mult * f64::from(s);
                    let scale = 2.0f64.powf(exp);
                    for _ in 0..width {
                        if i < nonzero_end && is[i] != 0 {
                            xr[i] = iq(is[i]) * scale;
                        }
                        i += 1;
                    }
                }
            }
        } else {
            for sfb in 0..13 {
                let width = sfb_s[sfb + 1] - sfb_s[sfb];
                for w in 0..3 {
                    let s = if sfb < 12 { sf.short[sfb][w] } else { 0 };
                    let exp =
                        base_gain - 2.0 * f64::from(g.subblock_gain[w]) - sf_mult * f64::from(s);
                    let scale = 2.0f64.powf(exp);
                    for _ in 0..width {
                        if i < nonzero_end && is[i] != 0 {
                            xr[i] = iq(is[i]) * scale;
                        }
                        i += 1;
                    }
                }
            }
        }
    } else {
        let sfb_l = &SFB_LONG[hdr.sf_idx];
        for sfb in 0..22 {
            let start = sfb_l[sfb];
            let end = sfb_l[sfb + 1].min(nonzero_end);
            if start >= end {
                continue;
            }
            let s = if sfb < 21 { sf.long[sfb] } else { 0 };
            let pre = if g.preflag { PRETAB[sfb] } else { 0 };
            let exp = base_gain - sf_mult * f64::from(s + pre);
            let scale = 2.0f64.powf(exp);
            for k in start..end {
                if is[k] != 0 {
                    xr[k] = iq(is[k]) * scale;
                }
            }
        }
    }
    xr
}

fn process_stereo(
    hdr: &Mp3Header,
    g0: &GranuleInfo,
    g1: &GranuleInfo,
    sf1: &ScaleFactors,
    nz1: usize,
    xr: &mut [[f64; 576]; 2],
) {
    if hdr.channels != 2 || hdr.mode != 1 {
        return;
    }
    let ms = (hdr.mode_ext & 2) != 0;
    let is_stereo = (hdr.mode_ext & 1) != 0;

    let mut is_bound = 576usize;
    if is_stereo && !(g0.window_switching && g0.block_type == 2) {
        let sfb_l = &SFB_LONG[hdr.sf_idx];
        let mut first_zero_sfb = 21usize;
        for sfb in 0..21 {
            if sfb_l[sfb] >= nz1 {
                first_zero_sfb = sfb;
                break;
            }
        }
        is_bound = sfb_l[first_zero_sfb];
        for sfb in first_zero_sfb..21 {
            let pos = sf1.long[sfb];
            let start = sfb_l[sfb];
            let end = sfb_l[sfb + 1].min(576);
            if hdr.mpeg1 {
                if pos < 7 {
                    let t = (f64::from(pos) * PI / 12.0).tan();
                    let k_l = t / (1.0 + t);
                    let k_r = 1.0 / (1.0 + t);
                    for i in start..end {
                        let v = xr[0][i];
                        xr[0][i] = v * k_l;
                        xr[1][i] = v * k_r;
                    }
                } else if ms {
                    for i in start..end {
                        let m = xr[0][i];
                        let s = xr[1][i];
                        xr[0][i] = (m + s) * FRAC_1_SQRT_2;
                        xr[1][i] = (m - s) * FRAC_1_SQRT_2;
                    }
                }
            } else {
                let k = if (g1.scalefac_compress & 1) == 0 {
                    2.0f64.powf(-0.25)
                } else {
                    FRAC_1_SQRT_2
                };
                if pos != 0 {
                    let gain = k.powi(i32::from(pos.div_ceil(2)));
                    let left_att = (pos & 1) != 0;
                    for i in start..end {
                        let v = xr[0][i];
                        if left_att {
                            xr[0][i] = v * gain;
                            xr[1][i] = v;
                        } else {
                            xr[0][i] = v;
                            xr[1][i] = v * gain;
                        }
                    }
                } else {
                    for i in start..end {
                        xr[1][i] = xr[0][i];
                    }
                }
            }
        }
    }

    if ms {
        for i in 0..is_bound {
            let m = xr[0][i];
            let s = xr[1][i];
            xr[0][i] = (m + s) * FRAC_1_SQRT_2;
            xr[1][i] = (m - s) * FRAC_1_SQRT_2;
        }
    }
}

fn reorder_short(hdr: &Mp3Header, g: &GranuleInfo, xr: &mut [f64; 576]) {
    if !(g.window_switching && g.block_type == 2) {
        return;
    }
    let sfb_s = &SFB_SHORT[hdr.sf_idx];
    let mut dst = [0.0f64; 576];
    let start_sfb = if g.mixed_block {
        dst[..36].copy_from_slice(&xr[..36]);
        3usize
    } else {
        0usize
    };
    let mut src_idx = if g.mixed_block { 36usize } else { 0usize };
    for sfb in start_sfb..13 {
        let sfb_start = sfb_s[sfb];
        let sfb_end = sfb_s[sfb + 1];
        let width = sfb_end - sfb_start;
        for w in 0..3 {
            for j in 0..width {
                let out_pos = sfb_start * 3 + j * 3 + w;
                if out_pos < 576 && src_idx < 576 {
                    dst[out_pos] = xr[src_idx];
                }
                src_idx += 1;
            }
        }
    }
    *xr = dst;
}

fn antialias(g: &GranuleInfo, xr: &mut [f64; 576]) {
    let tab = dec_tables();
    let sb_max = if g.window_switching && g.block_type == 2 {
        if g.mixed_block {
            1usize
        } else {
            return;
        }
    } else {
        31usize
    };
    for sb in 0..sb_max {
        let boundary = (sb + 1) * 18;
        for i in 0..8 {
            let lo = boundary - 1 - i;
            let hi = boundary + i;
            let bu = xr[lo];
            let bd = xr[hi];
            xr[lo] = bu * tab.cs[i] - bd * tab.ca[i];
            xr[hi] = bd * tab.cs[i] + bu * tab.ca[i];
        }
    }
}

struct SynthChannelState {
    overlap: [[f64; 18]; 32],
    v_buf: [f64; 1024],
}

impl SynthChannelState {
    fn new() -> Self {
        Self {
            overlap: [[0.0; 18]; 32],
            v_buf: [0.0; 1024],
        }
    }

    fn hybrid_and_synth(&mut self, g: &GranuleInfo, xr: &[f64; 576], out_576: &mut [f32; 576]) {
        let tab = dec_tables();
        let mut sb_samples = [[0.0f64; 18]; 32];

        for sb in 0..32 {
            let btype = if g.window_switching && g.mixed_block && sb < 2 {
                0usize
            } else {
                usize::from(g.block_type)
            };
            let mut raw = [0.0f64; 36];
            if btype == 2 {
                // 3 short 12-point IMDCTs overlapped at offsets 6, 12, 18.
                for w in 0..3 {
                    let mut x6 = [0.0f64; 6];
                    for k in 0..6 {
                        x6[k] = xr[sb * 18 + k * 3 + w];
                    }
                    for n in 0..12 {
                        let mut acc = 0.0f64;
                        let crow = &tab.imdct_short_cos[n];
                        for k in 0..6 {
                            acc += x6[k] * crow[k];
                        }
                        raw[6 + w * 6 + n] += acc * tab.win_short[n];
                    }
                }
            } else {
                let win = &tab.win_long[btype.min(3)];
                let x18 = &xr[sb * 18..sb * 18 + 18];
                for n in 0..36 {
                    let mut acc = 0.0f64;
                    let crow = &tab.imdct_long_cos[n];
                    for k in 0..18 {
                        acc += x18[k] * crow[k];
                    }
                    raw[n] = acc * win[n];
                }
            }

            for n in 0..18 {
                let mut val = raw[n] + self.overlap[sb][n];
                if (sb & 1) != 0 && (n & 1) != 0 {
                    val = -val;
                }
                sb_samples[sb][n] = val;
                self.overlap[sb][n] = raw[18 + n];
            }
        }

        // 32-band ISO/IEC 11172-3 Fig A.2 polyphase synthesis filterbank.
        for t in 0..18 {
            self.v_buf.copy_within(0..960, 64);
            for i in 0..64 {
                let row = &tab.syn_cos[i];
                let mut acc = 0.0f64;
                for k in 0..32 {
                    acc += row[k] * sb_samples[k][t];
                }
                self.v_buf[i] = acc;
            }
            let mut u = [0.0f64; 512];
            for i in 0..8 {
                let u_off = i * 64;
                let v_off = i * 128;
                for j in 0..32 {
                    u[u_off + j] = self.v_buf[v_off + j];
                    u[u_off + 32 + j] = self.v_buf[v_off + 96 + j];
                }
            }
            let mut w = [0.0f64; 512];
            for i in 0..512 {
                w[i] = u[i] * tab.d_win[i];
            }
            let base = t * 32;
            for j in 0..32 {
                let mut s = 0.0f64;
                for i in 0..16 {
                    s += w[j + 32 * i];
                }
                out_576[base + j] = s.clamp(-1.0, 1.0) as f32;
            }
        }
    }
}

/// Detect Xing / Info / VBRI metadata-only header frame and extract optional LAME delay & padding.
fn inspect_xing_vbri_frame(hdr: &Mp3Header, frame: &[u8]) -> Option<(usize, usize)> {
    let hdr_bytes = 4 + if hdr.crc_protected { 2 } else { 0 };
    let xing_off = hdr_bytes + hdr.side_info_len;
    if xing_off + 8 <= frame.len()
        && (&frame[xing_off..xing_off + 4] == b"Xing" || &frame[xing_off..xing_off + 4] == b"Info")
    {
        let flags = u32::from_be_bytes([
            frame[xing_off + 4],
            frame[xing_off + 5],
            frame[xing_off + 6],
            frame[xing_off + 7],
        ]);
        let mut p = xing_off + 8;
        if (flags & 1) != 0 {
            p += 4;
        }
        if (flags & 2) != 0 {
            p += 4;
        }
        if (flags & 4) != 0 {
            p += 100;
        }
        if (flags & 8) != 0 {
            p += 4;
        }
        // Encoder info tag (optional): encoder delay (12 bits) + padding (12 bits) at p + 21..p + 24.
        if p + 24 <= frame.len() && (&frame[p..p + 4] == b"LAME" || &frame[p..p + 4] == b"Lavc") {
            let b0 = usize::from(frame[p + 21]);
            let b1 = usize::from(frame[p + 22]);
            let b2 = usize::from(frame[p + 23]);
            let delay = (b0 << 4) | (b1 >> 4);
            let padding = ((b1 & 0x0F) << 8) | b2;
            return Some((delay, padding));
        }
        return Some((0, 0));
    }
    let vbri_off = hdr_bytes + 32;
    if vbri_off + 4 <= frame.len() && &frame[vbri_off..vbri_off + 4] == b"VBRI" {
        return Some((0, 0));
    }
    None
}

fn ancillary_contains_encoder_tag(anc: &[u8]) -> bool {
    const ENCODER_TOKENS: &[&[u8]] = &[
        b"lavc",
        b"lavf",
        b"lame",
        b"gogo",
        b"shine",
        b"helix",
        b"blade",
        b"fhg",
        b"fraunhofer",
        b"twolame",
        b"toolame",
        b"ffmpeg",
        b"libav",
        b"xing",
        b"audacity",
        b"itunes",
        b"nero",
        b"x264",
        b"x265",
        b"handbrake",
        b"makemkv",
        b"mkvmerge",
        b"mp4box",
        b"gpac",
        b"matroska",
        b"media foundation",
        b"disclib",
        b"disc library",
        b"disc-library",
    ];
    if anc.len() < 4 {
        return false;
    }
    let lower: Vec<u8> = anc.iter().map(|b| b.to_ascii_lowercase()).collect();
    for tok in ENCODER_TOKENS {
        if lower.windows(tok.len()).any(|w| w == *tok) {
            return true;
        }
    }
    // Also detect generic ASCII encoder version tags such as `Enc60.31` or `Codec 3.100`
    // in unused ancillary padding (`<3+ letters>[sep]<digits>.<digits>`).
    let mut i = 0usize;
    while i + 6 <= anc.len() {
        let mut letters = 0usize;
        while i + letters < anc.len() && anc[i + letters].is_ascii_alphabetic() {
            letters += 1;
        }
        if letters >= 3 {
            let mut j = i + letters;
            while j < anc.len() && matches!(anc[j], b' ' | b'-' | b'_' | b'/' | b'v' | b'V') {
                j += 1;
            }
            let d1_start = j;
            while j < anc.len() && anc[j].is_ascii_digit() {
                j += 1;
            }
            if j > d1_start && j + 1 < anc.len() && anc[j] == b'.' && anc[j + 1].is_ascii_digit() {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Strip or zeroize third-party encoder tags (`Lavc60.31`, `LAME3.100`, `Lavf...`, etc.)
/// inside Xing/Info/VBRI header frames and unused ancillary padding bytes while keeping
/// every MPEG Layer III frame header, side info, seek TOC, and coded audio bit intact.
pub(crate) fn strip_mp3_encoder_tags(clean_frames: &[u8]) -> Vec<u8> {
    struct FrameMainSpan {
        file_main_off: usize,
        cum_main_off: usize,
        main_len: usize,
        is_meta_header: bool,
        main_data_begin: usize,
        part2_3_bytes: usize,
    }

    let mut out = clean_frames.to_vec();
    let mut spans: Vec<FrameMainSpan> = Vec::new();
    let mut pos = 0usize;
    let mut cum_main = 0usize;
    let mut frame_idx = 0usize;

    while pos + 4 <= out.len() {
        let Some(hdr) = parse_header(&out[pos..]) else {
            break;
        };
        if pos + hdr.frame_len > out.len() {
            break;
        }
        let hdr_bytes = 4 + if hdr.crc_protected { 2 } else { 0 };
        let si_end = hdr_bytes + hdr.side_info_len;
        let main_len = hdr.frame_len.saturating_sub(si_end);

        let mut handled_meta = false;
        if frame_idx == 0 {
            let mut candidate_offs = [
                hdr_bytes + hdr.side_info_len,
                hdr_bytes + 32,
                hdr_bytes + 17,
                hdr_bytes + 9,
            ];
            for xing_off in candidate_offs.iter_mut() {
                if *xing_off + 8 <= hdr.frame_len
                    && (&out[pos + *xing_off..pos + *xing_off + 4] == b"Xing"
                        || &out[pos + *xing_off..pos + *xing_off + 4] == b"Info")
                {
                    let flags = u32::from_be_bytes([
                        out[pos + *xing_off + 4],
                        out[pos + *xing_off + 5],
                        out[pos + *xing_off + 6],
                        out[pos + *xing_off + 7],
                    ]);
                    let mut p = *xing_off + 8;
                    if (flags & 1) != 0 {
                        p += 4;
                    }
                    if (flags & 2) != 0 {
                        p += 4;
                    }
                    if (flags & 4) != 0 {
                        p += 100;
                    }
                    if (flags & 8) != 0 {
                        p += 4;
                    }
                    let scrub_start = p.min(hdr.frame_len);
                    out[pos + scrub_start..pos + hdr.frame_len].fill(0);
                    handled_meta = true;
                    break;
                }
            }
            if !handled_meta {
                let vbri_off = hdr_bytes + 32;
                if vbri_off + 26 <= hdr.frame_len
                    && &out[pos + vbri_off..pos + vbri_off + 4] == b"VBRI"
                {
                    let toc_entries = usize::from(u16::from_be_bytes([
                        out[pos + vbri_off + 18],
                        out[pos + vbri_off + 19],
                    ]));
                    let entry_size = usize::from(u16::from_be_bytes([
                        out[pos + vbri_off + 22],
                        out[pos + vbri_off + 23],
                    ]));
                    let scrub_start =
                        (vbri_off + 26 + toc_entries.saturating_mul(entry_size)).min(hdr.frame_len);
                    out[pos + scrub_start..pos + hdr.frame_len].fill(0);
                    handled_meta = true;
                }
            }
        }

        if handled_meta {
            spans.push(FrameMainSpan {
                file_main_off: pos + si_end,
                cum_main_off: cum_main,
                main_len,
                is_meta_header: true,
                main_data_begin: 0,
                part2_3_bytes: 0,
            });
        } else if let Some((mdb, _, gr_info)) =
            parse_side_info(&hdr, &out[pos + hdr_bytes..pos + si_end])
        {
            let mut total_p23_bits = 0usize;
            for gr in 0..hdr.granules {
                for ch in 0..hdr.channels {
                    total_p23_bits += gr_info[gr][ch].part2_3_length;
                }
            }
            spans.push(FrameMainSpan {
                file_main_off: pos + si_end,
                cum_main_off: cum_main,
                main_len,
                is_meta_header: false,
                main_data_begin: mdb,
                part2_3_bytes: total_p23_bits.div_ceil(8),
            });
        } else {
            spans.push(FrameMainSpan {
                file_main_off: pos + si_end,
                cum_main_off: cum_main,
                main_len,
                is_meta_header: true,
                main_data_begin: 0,
                part2_3_bytes: 0,
            });
        }

        cum_main += main_len;
        pos += hdr.frame_len;
        frame_idx += 1;
    }

    if cum_main == 0 {
        return out;
    }

    let mut used = vec![false; cum_main];
    let mut cum_to_file = vec![0usize; cum_main];
    for sp in &spans {
        for i in 0..sp.main_len {
            cum_to_file[sp.cum_main_off + i] = sp.file_main_off + i;
        }
        if sp.is_meta_header {
            used[sp.cum_main_off..sp.cum_main_off + sp.main_len].fill(true);
        } else {
            let start = sp.cum_main_off.saturating_sub(sp.main_data_begin);
            let end = (start + sp.part2_3_bytes).min(cum_main);
            if start < end {
                used[start..end].fill(true);
            }
        }
    }

    let mut cur = 0usize;
    while cur < cum_main {
        if used[cur] {
            cur += 1;
            continue;
        }
        let run_start = cur;
        while cur < cum_main && !used[cur] {
            cur += 1;
        }
        let run_end = cur;
        let anc: Vec<u8> = (run_start..run_end)
            .map(|idx| out[cum_to_file[idx]])
            .collect();
        if ancillary_contains_encoder_tag(&anc) {
            for idx in run_start..run_end {
                out[cum_to_file[idx]] = 0;
            }
        }
    }

    out
}

/// Decode an MPEG-1 / MPEG-2 / MPEG-2.5 Layer III (MP3) byte buffer into normalized floating-point PCM.
pub fn decode_mp3_bytes(bytes: &[u8], path: &Path) -> Result<DecodedPcm, String> {
    let (_, _, _, _, body) = super::mp3_cd::verify_mp3_bytes(bytes)
        .map_err(|e| format!("Invalid MP3 input {}: {e}", path.display()))?;

    let mut pos = 0usize;
    let mut sample_rate = 0u32;
    let mut channels = 0usize;
    let mut reservoir: Vec<u8> = Vec::with_capacity(4096);
    let mut synth = [SynthChannelState::new(), SynthChannelState::new()];
    let mut samples: Vec<f32> = Vec::new();
    let mut decoded_frames = 0usize;
    let mut trim_lead_frames = 0usize;
    let mut trim_tail_frames = 0usize;
    let mut first_frame = true;

    while pos + 4 <= body.len() {
        let Some(hdr) = parse_header(&body[pos..]) else {
            if decoded_frames > 0 && body[pos..].iter().all(|&b| b == 0) {
                break;
            }
            return Err(format!(
                "Invalid MPEG Layer III frame header in {} at byte offset {pos}",
                path.display()
            ));
        };
        if pos + hdr.frame_len > body.len() {
            return Err(format!(
                "Truncated MPEG Layer III frame in {} at byte offset {pos}",
                path.display()
            ));
        }
        let frame = &body[pos..pos + hdr.frame_len];
        pos += hdr.frame_len;

        if first_frame {
            first_frame = false;
            if let Some((delay, padding)) = inspect_xing_vbri_frame(&hdr, frame) {
                // Decoder synthesis delay is 529 samples on top of encoder delay.
                if delay > 0 {
                    trim_lead_frames = delay + 529;
                }
                if padding > 529 {
                    trim_tail_frames = padding - 529;
                }
                continue;
            }
        }

        if sample_rate == 0 {
            sample_rate = hdr.sample_rate;
            channels = hdr.channels;
        } else if hdr.sample_rate != sample_rate || hdr.channels != channels {
            continue;
        }

        let si_start = 4 + if hdr.crc_protected { 2 } else { 0 };
        let si_end = si_start + hdr.side_info_len;
        let Some((main_data_begin, scfsi, mut gr_info)) =
            parse_side_info(&hdr, &frame[si_start..si_end])
        else {
            continue;
        };
        let frame_main = &frame[si_end..];
        let prev_len = reservoir.len();
        reservoir.extend_from_slice(frame_main);

        if main_data_begin > prev_len {
            // Bit reservoir underflow at stream head; keep reservoir for next frame.
            if reservoir.len() > 2048 {
                let drop_n = reservoir.len() - 2048;
                reservoir.drain(..drop_n);
            }
            continue;
        }
        let main_start_byte = prev_len - main_data_begin;
        let mut bit_cursor = main_start_byte * 8;
        let mut sfs = [ScaleFactors::default(), ScaleFactors::default()];

        for gr in 0..hdr.granules {
            let mut xr_ch = [[0.0f64; 576]; 2];
            let mut nz_ch = [0usize; 2];

            for ch in 0..hdr.channels {
                let g = &mut gr_info[gr][ch];
                let part2_start = bit_cursor;
                let part2_3_end = (part2_start + g.part2_3_length).min(reservoir.len() * 8);
                let mut br = BitReader::from_bit_pos(&reservoir, part2_start);

                if g.part2_3_length > 0 {
                    if hdr.mpeg1 {
                        read_scalefactors_mpeg1(&mut br, gr, &scfsi[ch], g, &mut sfs[ch]);
                    } else {
                        read_scalefactors_mpeg2(&mut br, &hdr, ch, g, &mut sfs[ch]);
                    }
                    let (is, nz) = decode_huffman(&mut br, &hdr, g, part2_3_end);
                    nz_ch[ch] = nz;
                    xr_ch[ch] = requantize(&hdr, g, &sfs[ch], &is, nz);
                }
                bit_cursor = part2_3_end;
            }

            if hdr.channels == 2 {
                process_stereo(
                    &hdr,
                    &gr_info[gr][0],
                    &gr_info[gr][1],
                    &sfs[1],
                    nz_ch[1],
                    &mut xr_ch,
                );
            }

            let mut pcm_l = [0.0f32; 576];
            let mut pcm_r = [0.0f32; 576];
            for ch in 0..hdr.channels {
                reorder_short(&hdr, &gr_info[gr][ch], &mut xr_ch[ch]);
                antialias(&gr_info[gr][ch], &mut xr_ch[ch]);
                if ch == 0 {
                    synth[0].hybrid_and_synth(&gr_info[gr][0], &xr_ch[0], &mut pcm_l);
                } else {
                    synth[1].hybrid_and_synth(&gr_info[gr][1], &xr_ch[1], &mut pcm_r);
                }
            }

            if hdr.channels == 1 {
                samples.extend_from_slice(&pcm_l);
            } else {
                samples.reserve(576 * 2);
                for i in 0..576 {
                    samples.push(pcm_l[i]);
                    samples.push(pcm_r[i]);
                }
            }
        }

        decoded_frames += 1;
        if reservoir.len() > 2048 {
            let drop_n = reservoir.len() - 2048;
            reservoir.drain(..drop_n);
        }
    }

    if decoded_frames == 0 || sample_rate == 0 || samples.is_empty() {
        return Err(format!(
            "MP3 input {} contains zero decodable MPEG Layer III frames",
            path.display()
        ));
    }

    let total_pcm_frames = samples.len() / channels.max(1);
    let lead_trim = trim_lead_frames.min(total_pcm_frames.saturating_sub(1));
    let tail_trim = trim_tail_frames.min(total_pcm_frames.saturating_sub(lead_trim + 1));
    if lead_trim > 0 || tail_trim > 0 {
        let start = lead_trim * channels;
        let end = (total_pcm_frames - tail_trim) * channels;
        samples = samples[start..end].to_vec();
    }

    Ok(DecodedPcm {
        sample_rate,
        channels,
        samples,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::disc_mastering::mp3_cd::encode_stereo_44k1_to_mp3;
    use std::f64::consts::PI;

    #[test]
    fn mp3_encoder_decoder_roundtrip_matches_pitch_rms_and_waveform() {
        let sr = 44_100usize;
        let mut stereo = Vec::with_capacity(sr);
        for i in 0..sr {
            let t = i as f64 / sr as f64;
            // Asymmetric multi-harmonic waveform (tests exact phase polarity, pitch, and multi-tone fidelity).
            let l =
                (0.35 * (2.0 * PI * 440.0 * t).sin() + 0.15 * (2.0 * PI * 880.0 * t).cos()) as f32;
            let r =
                (0.35 * (2.0 * PI * 660.0 * t).sin() + 0.15 * (2.0 * PI * 1320.0 * t).cos()) as f32;
            stereo.push([l, r]);
        }
        let (mp3_bytes, kbps, frames) = encode_stereo_44k1_to_mp3(&stereo, 192).unwrap();
        assert_eq!(kbps, 192);
        assert!(frames >= 38);

        let dec = decode_mp3_bytes(&mp3_bytes, Path::new("mem.mp3")).unwrap();
        assert_eq!(dec.sample_rate, 44_100);
        assert_eq!(dec.channels, 2);
        let dec_l: Vec<f64> = dec
            .samples
            .chunks_exact(2)
            .map(|c| f64::from(c[0]))
            .collect();
        let dec_r: Vec<f64> = dec
            .samples
            .chunks_exact(2)
            .map(|c| f64::from(c[1]))
            .collect();
        let src_l: Vec<f64> = stereo.iter().map(|s| f64::from(s[0])).collect();
        let src_r: Vec<f64> = stereo.iter().map(|s| f64::from(s[1])).collect();

        // Check best positive correlation & RMS ratio near exact 1057-sample hybrid filterbank delay.
        for (label, src, out) in [("L", &src_l, &dec_l), ("R", &src_r, &dec_r)] {
            let a = &src[6000..30000];
            let rms_a = (a.iter().map(|v| v * v).sum::<f64>() / a.len() as f64).sqrt();
            let mut best_corr = -2.0f64;
            let mut best_lag = 0usize;
            let mut best_rms = 0.0f64;
            for lag in 900..1200 {
                let b = &out[6000 + lag..30000 + lag];
                let num: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
                let rms_b = (b.iter().map(|v| v * v).sum::<f64>() / b.len() as f64).sqrt();
                let c = num / (rms_a * rms_b * a.len() as f64);
                if c > best_corr {
                    best_corr = c;
                    best_lag = lag;
                    best_rms = rms_b;
                }
            }
            let db = 20.0 * (best_rms / rms_a).log10();
            assert!(
                best_corr > 0.995,
                "{label} MP3 roundtrip correlation too low: {best_corr:.5} at lag {best_lag}"
            );
            assert!(
                db.abs() < 0.3,
                "{label} MP3 roundtrip RMS drift too large: {db:+.3} dB"
            );
        }
    }
}
