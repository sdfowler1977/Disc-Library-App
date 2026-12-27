//! ISO/IEC 11172-3 and ISO/IEC 13818-3 MPEG-1/2 Audio Layer I and Layer II
//! framing, bit allocation, dequantization, and 32-subband polyphase synthesis.

use std::f64::consts::PI;
use std::sync::OnceLock;

/// Parsed header parameters of a single MPEG-1/2 Layer I or Layer II audio frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mp2FrameInfo {
    /// MPEG audio layer (1 or 2).
    pub layer: u8,
    /// True for MPEG-2 Lower Sampling Frequencies (16/22.05/24 kHz) and MPEG-2.5 (8/11.025/12 kHz).
    pub lsf: bool,
    /// Bitrate in kilobits per second.
    pub bitrate_kbps: u32,
    /// Sampling rate in hertz.
    pub sample_rate: u32,
    /// Decoded channel count (1 for mono, 2 for stereo/joint-stereo/dual-channel).
    pub channels: u16,
    /// Total frame size in bytes, including header and optional CRC.
    pub frame_bytes: usize,
    /// Decoded PCM samples per channel in this frame (384 for Layer I, 1152 for Layer II).
    pub samples_per_channel: usize,
}

/// Complete MPEG audio syncframes split out of a byte buffer.
#[derive(Debug, Clone)]
pub struct SyncFrames {
    pub frames: Vec<Vec<u8>>,
    pub consumed: usize,
}

/// Decoded interleaved floating-point PCM audio from an MPEG Layer I/II stream.
#[derive(Debug, Clone)]
pub struct DecodedMp2Pcm {
    pub sample_rate: u32,
    pub channels: usize,
    /// Interleaved samples normalized to `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
}

const BITRATES_MPEG1_L1: [u32; 15] = [
    0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448,
];
const BITRATES_MPEG1_L2: [u32; 15] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384,
];
const BITRATES_LSF_L1: [u32; 15] = [
    0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256,
];
const BITRATES_LSF_L2: [u32; 15] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160,
];

/// Magnitude integers (`|C[i]| * 65536 * 32`) of the symmetric 512-tap ISO/IEC 11172-3
/// Table 3-B.3 lowpass prototype half-window `0..=256`.
const WINDOW_MAG_HALF: [i32; 257] = [
    0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 5,
    5, 6, 7, 7, 8, 9, 10, 11, 13, 14, 16, 17, 19, 21, 24, 26,
    29, 31, 35, 38, 41, 45, 49, 53, 58, 63, 68, 73, 79, 85, 91, 97,
    104, 111, 117, 125, 132, 139, 147, 154, 161, 169, 176, 183, 190, 196, 202, 208,
    213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200, 189, 177, 163,
    146, 127, 106, 83, 57, 29, 2, 36, 72, 111, 153, 197, 244, 294, 347, 401,
    459, 519, 581, 645, 711, 779, 848, 919, 991, 1064, 1137, 1210, 1283, 1356, 1428, 1498,
    1567, 1634, 1698, 1759, 1817, 1870, 1919, 1962, 2001, 2032, 2057, 2075, 2085, 2087, 2080, 2063,
    2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280, 1131, 970, 794, 605, 402, 185,
    45, 288, 545, 814, 1095, 1388, 1692, 2006, 2330, 2663, 3004, 3351, 3705, 4063, 4425, 4788,
    5153, 5517, 5879, 6237, 6589, 6935, 7271, 7597, 7910, 8209, 8491, 8755, 8998, 9219, 9416, 9585,
    9727, 9838, 9916, 9959, 9966, 9935, 9863, 9750, 9592, 9389, 9139, 8840, 8492, 8092, 7640, 7134,
    6574, 5959, 5288, 4561, 3776, 2935, 2037, 1082, 70, 998, 2122, 3300, 4533, 5818, 7154, 8540,
    9975, 11455, 12980, 14548, 16155, 17799, 19478, 21189, 22929, 24694, 26482, 28289, 30112, 31947, 33791, 35640,
    37489, 39336, 41176, 43006, 44821, 46617, 48390, 50137, 51853, 53534, 55178, 56778, 58333, 59838, 61289, 62684,
    64019, 65290, 66494, 67629, 68692, 69679, 70590, 71420, 72169, 72835, 73415, 73908, 74313, 74630, 74856, 74992,
    75038,
];

/// ISO/IEC 11172-3 Annex B and ISO/IEC 13818-3 Table B.1 Layer II quantization rows.
const QUANT_ROWS: [[u32; 16]; 6] = [
    // Row 0: nbal=2 (Tables B.2a/B.2b upper subbands 23..29)
    [0, 3, 5, 65535, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    // Row 1: nbal=3 (Tables B.2a/B.2b mid-upper subbands 11..22)
    [0, 3, 5, 7, 9, 15, 31, 65535, 0, 0, 0, 0, 0, 0, 0, 0],
    // Row 2: nbal=4 (Tables B.2a/B.2b mid-lower subbands 3..10)
    [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 65535],
    // Row 3: nbal=4 (Tables B.2a/B.2b low subbands 0..2)
    [0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535],
    // Row 4: nbal=4/3/2 (Tables B.2c/B.2d all subbands; ISO 13818-3 Table B.1 subbands 4..29)
    [0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767],
    // Row 5: nbal=4 (ISO 13818-3 Table B.1 low subbands 0..3)
    [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383],
];

struct SynthesisTables {
    window_d: [f64; 512],
    cos_mat: [[f64; 32]; 64],
    scalefactors: [f64; 64],
}

fn synth_tables() -> &'static SynthesisTables {
    static TABLES: OnceLock<SynthesisTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut c_half = [0i32; 257];
        c_half[256] = WINDOW_MAG_HALF[256];
        c_half[255] = WINDOW_MAG_HALF[255];
        for i in (1..=254).rev() {
            let pred = 2 * c_half[i + 1] - c_half[i + 2];
            let m = WINDOW_MAG_HALF[i];
            c_half[i] = if (m - pred).abs() <= (-m - pred).abs() {
                m
            } else {
                -m
            };
        }
        let mut h = [0.0f64; 512];
        for i in 1..256 {
            let v = f64::from(c_half[i]) / 65536.0;
            h[i] = v;
            h[512 - i] = v;
        }
        h[256] = f64::from(c_half[256]) / 65536.0;

        let mut window_d = [0.0f64; 512];
        for i in 0..512 {
            let sign = if ((i / 64) & 1) != 0 { -1.0 } else { 1.0 };
            window_d[i] = h[i] * sign;
        }

        let mut cos_mat = [[0.0f64; 32]; 64];
        for (i, row) in cos_mat.iter_mut().enumerate() {
            for (k, slot) in row.iter_mut().enumerate() {
                *slot = ((16 + i) as f64 * (2 * k + 1) as f64 * PI / 64.0).cos();
            }
        }

        let mut scalefactors = [0.0f64; 64];
        for (i, slot) in scalefactors.iter_mut().enumerate().take(63) {
            *slot = 2.0 * 2.0f64.powf(-(i as f64) / 3.0);
        }

        SynthesisTables {
            window_d,
            cos_mat,
            scalefactors,
        }
    })
}

/// Parse the 4-byte header of an MPEG-1/2/2.5 Layer I or Layer II syncframe.
pub fn parse_frame_header(data: &[u8]) -> Option<Mp2FrameInfo> {
    if data.len() < 4 {
        return None;
    }
    let b0 = data[0];
    let b1 = data[1];
    let b2 = data[2];
    let b3 = data[3];
    if b0 != 0xFF || (b1 & 0xE0) != 0xE0 {
        return None;
    }
    let version_id = (b1 >> 3) & 0x03;
    if version_id == 1 {
        return None;
    }
    let layer_bits = (b1 >> 1) & 0x03;
    let layer = match layer_bits {
        3 => 1,
        2 => 2,
        _ => return None,
    };
    let bitrate_idx = usize::from((b2 >> 4) & 0x0F);
    if bitrate_idx == 0 || bitrate_idx >= 15 {
        return None;
    }
    let sr_idx = usize::from((b2 >> 2) & 0x03);
    if sr_idx >= 3 {
        return None;
    }
    let lsf = version_id != 3;
    let sample_rate = match version_id {
        3 => [44_100, 48_000, 32_000][sr_idx],
        2 => [22_050, 24_000, 16_000][sr_idx],
        0 => [11_025, 12_000, 8_000][sr_idx],
        _ => return None,
    };
    let bitrate_kbps = match (lsf, layer) {
        (false, 1) => BITRATES_MPEG1_L1[bitrate_idx],
        (false, 2) => BITRATES_MPEG1_L2[bitrate_idx],
        (true, 1) => BITRATES_LSF_L1[bitrate_idx],
        (true, 2) => BITRATES_LSF_L2[bitrate_idx],
        _ => return None,
    };
    if bitrate_kbps == 0 {
        return None;
    }
    let padding = usize::from((b2 >> 1) & 1);
    let mode = (b3 >> 6) & 0x03;
    let channels = if mode == 3 { 1u16 } else { 2u16 };
    let (frame_bytes, samples_per_channel) = if layer == 1 {
        let slots = (12 * bitrate_kbps as usize * 1000) / sample_rate as usize + padding;
        (slots * 4, 384)
    } else {
        let bytes = (144 * bitrate_kbps as usize * 1000) / sample_rate as usize + padding;
        (bytes, 1152)
    };
    let min_header = if (b1 & 1) == 0 { 6 } else { 4 };
    if frame_bytes < min_header {
        return None;
    }
    Some(Mp2FrameInfo {
        layer,
        lsf,
        bitrate_kbps,
        sample_rate,
        channels,
        frame_bytes,
        samples_per_channel,
    })
}

/// Return true when `data` begins with (or quickly synchronizes to) a valid
/// MPEG Layer I/II audio elementary stream. Requires two consecutive valid
/// syncframes with matching layer and sample rate, or one exact syncframe
/// spanning the whole buffer.
pub fn looks_like_mpeg_audio(data: &[u8]) -> bool {
    let limit = data.len().min(4096);
    let mut pos = 0usize;
    if data.len() >= 10 && &data[..3] == b"ID3" {
        let tag_size = ((usize::from(data[6] & 0x7F)) << 21)
            | ((usize::from(data[7] & 0x7F)) << 14)
            | ((usize::from(data[8] & 0x7F)) << 7)
            | usize::from(data[9] & 0x7F);
        pos = (10 + tag_size).min(data.len());
    }
    let search_end = (pos + limit).min(data.len());
    while pos + 4 <= search_end {
        if let Some(first) = parse_frame_header(&data[pos..]) {
            let next_pos = pos + first.frame_bytes;
            if next_pos == data.len() {
                return true;
            }
            if next_pos + 4 <= data.len() {
                if let Some(second) = parse_frame_header(&data[next_pos..]) {
                    if second.layer == first.layer && second.sample_rate == first.sample_rate {
                        return true;
                    }
                }
            }
        }
        pos += 1;
    }
    false
}

/// Split a byte buffer into complete MPEG Layer I/II syncframes.
pub fn split_syncframes(buffer: &[u8]) -> SyncFrames {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    if buffer.len() >= 10 && &buffer[..3] == b"ID3" {
        let tag_size = ((usize::from(buffer[6] & 0x7F)) << 21)
            | ((usize::from(buffer[7] & 0x7F)) << 14)
            | ((usize::from(buffer[8] & 0x7F)) << 7)
            | usize::from(buffer[9] & 0x7F);
        if 10 + tag_size <= buffer.len() {
            pos = 10 + tag_size;
        }
    }
    let mut locked_format: Option<(u8, u32)> = None;
    while pos + 4 <= buffer.len() {
        if buffer[pos] != 0xFF || (buffer[pos + 1] & 0xE0) != 0xE0 {
            pos += 1;
            continue;
        }
        let Some(info) = parse_frame_header(&buffer[pos..]) else {
            pos += 1;
            continue;
        };
        if let Some((layer, rate)) = locked_format {
            if info.layer != layer || info.sample_rate != rate {
                pos += 1;
                continue;
            }
        } else {
            // Confirm sync against the following frame when enough bytes exist.
            let next = pos + info.frame_bytes;
            if next + 4 <= buffer.len() {
                let confirmed = parse_frame_header(&buffer[next..])
                    .is_some_and(|n| n.layer == info.layer && n.sample_rate == info.sample_rate);
                if !confirmed {
                    pos += 1;
                    continue;
                }
            }
            locked_format = Some((info.layer, info.sample_rate));
        }
        if pos + info.frame_bytes > buffer.len() {
            break;
        }
        frames.push(buffer[pos..pos + info.frame_bytes].to_vec());
        pos += info.frame_bytes;
    }
    SyncFrames {
        frames,
        consumed: pos,
    }
}

struct FrameBits<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> FrameBits<'a> {
    fn new(data: &'a [u8], start_bit: usize) -> Self {
        Self {
            data,
            bit: start_bit,
        }
    }

    fn take(&mut self, count: u8) -> Result<u32, String> {
        let mut val = 0u32;
        for _ in 0..count {
            let byte_idx = self.bit >> 3;
            let Some(&byte) = self.data.get(byte_idx) else {
                return Err("Truncated MPEG audio frame".into());
            };
            val = (val << 1) | u32::from((byte >> (7 - (self.bit & 7))) & 1);
            self.bit += 1;
        }
        Ok(val)
    }
}

/// Select `(sblimit, [(nbal, row_index); 32])` per ISO/IEC 11172-3 §2.4.2.3 & ISO/IEC 13818-3 Table B.1.
fn layer2_alloc_table(lsf: bool, sample_rate: u32, bitrate_per_ch: u32) -> (usize, [(u8, usize); 32]) {
    let mut table = [(0u8, 0usize); 32];
    if lsf {
        for slot in table.iter_mut().take(4) {
            *slot = (4, 5);
        }
        for slot in table.iter_mut().take(11).skip(4) {
            *slot = (3, 4);
        }
        for slot in table.iter_mut().take(30).skip(11) {
            *slot = (2, 4);
        }
        return (30, table);
    }
    if bitrate_per_ch <= 48 {
        let sblimit = if sample_rate == 32_000 { 12 } else { 8 };
        for slot in table.iter_mut().take(2) {
            *slot = (4, 4);
        }
        for slot in table.iter_mut().take(sblimit).skip(2) {
            *slot = (3, 4);
        }
        return (sblimit, table);
    }
    let sblimit = if bitrate_per_ch <= 80 || sample_rate == 48_000 {
        27
    } else {
        30
    };
    for slot in table.iter_mut().take(3) {
        *slot = (4, 3);
    }
    for slot in table.iter_mut().take(11).skip(3) {
        *slot = (4, 2);
    }
    for slot in table.iter_mut().take(23).skip(11) {
        *slot = (3, 1);
    }
    for slot in table.iter_mut().take(sblimit).skip(23) {
        *slot = (2, 0);
    }
    (sblimit, table)
}

/// Stateful MPEG-1/2 Layer I and Layer II decoder preserving the 1024-element
/// polyphase synthesis filterbank ring buffer across consecutive frames.
pub struct Mp2Decoder {
    v_buf: [[f64; 1024]; 2],
    sample_rate: Option<u32>,
    channels: Option<usize>,
}

impl Default for Mp2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mp2Decoder {
    pub fn new() -> Self {
        Self {
            v_buf: [[0.0; 1024]; 2],
            sample_rate: None,
            channels: None,
        }
    }

    pub fn sample_rate(&self) -> Option<u32> {
        self.sample_rate
    }

    pub fn channels(&self) -> Option<usize> {
        self.channels
    }

    fn synth_subband_slice(v: &mut [f64; 1024], subbands: &[f64; 32], out: &mut [f32; 32]) {
        let tab = synth_tables();
        v.copy_within(0..960, 64);
        for (i, row) in tab.cos_mat.iter().enumerate() {
            let mut sum = 0.0f64;
            for k in 0..32 {
                let s = subbands[k];
                if s != 0.0 {
                    sum += row[k] * s;
                }
            }
            v[i] = sum;
        }
        for (j, slot) in out.iter_mut().enumerate() {
            let mut acc = 0.0f64;
            for i in 0..8 {
                acc += v[i * 128 + j] * tab.window_d[i * 64 + j];
                acc += v[i * 128 + 96 + j] * tab.window_d[i * 64 + 32 + j];
            }
            *slot = acc.clamp(-1.0, 1.0) as f32;
        }
    }

    /// Decode one complete Layer I or Layer II syncframe and append interleaved
    /// `f32` PCM samples to `out`.
    pub fn decode_frame(&mut self, frame: &[u8], out: &mut Vec<f32>) -> Result<Mp2FrameInfo, String> {
        let info = parse_frame_header(frame).ok_or("Invalid MPEG audio frame header")?;
        if frame.len() < info.frame_bytes {
            return Err("Truncated MPEG audio syncframe".into());
        }
        let ch = usize::from(info.channels);
        if let Some(prev_sr) = self.sample_rate {
            if prev_sr != info.sample_rate {
                return Err("MPEG audio sample rate changes mid-stream".into());
            }
        }
        if let Some(prev_ch) = self.channels {
            if prev_ch != ch {
                return Err("MPEG audio channel count changes mid-stream".into());
            }
        }
        self.sample_rate = Some(info.sample_rate);
        self.channels = Some(ch);

        let has_crc = (frame[1] & 1) == 0;
        let start_bit = if has_crc { 48 } else { 32 };
        let mut br = FrameBits::new(&frame[..info.frame_bytes], start_bit);
        let mode = (frame[3] >> 6) & 0x03;
        let mode_ext = usize::from((frame[3] >> 4) & 0x03);
        let jsbound = if mode == 1 { (mode_ext + 1) * 4 } else { 32 };

        if info.layer == 1 {
            self.decode_layer1(&mut br, ch, jsbound, out)?;
        } else {
            let br_per_ch = if ch == 1 {
                info.bitrate_kbps
            } else {
                info.bitrate_kbps / 2
            };
            self.decode_layer2(&mut br, info.lsf, info.sample_rate, br_per_ch, ch, jsbound, out)?;
        }
        Ok(info)
    }

    fn decode_layer1(
        &mut self,
        br: &mut FrameBits<'_>,
        ch: usize,
        jsbound: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        let tab = synth_tables();
        let jsb = jsbound.min(32);
        let mut alloc = [[0u8; 32]; 2];
        for sb in 0..jsb {
            for c_i in 0..ch {
                let a = br.take(4)? as u8;
                if a == 15 {
                    return Err("Invalid MPEG Layer I bit allocation".into());
                }
                alloc[c_i][sb] = a;
            }
        }
        for sb in jsb..32 {
            let a = br.take(4)? as u8;
            if a == 15 {
                return Err("Invalid MPEG Layer I joint bit allocation".into());
            }
            alloc[0][sb] = a;
            alloc[1][sb] = a;
        }
        let mut sf = [[0.0f64; 32]; 2];
        for sb in 0..32 {
            for c_i in 0..ch {
                if alloc[c_i][sb] != 0 {
                    sf[c_i][sb] = tab.scalefactors[br.take(6)? as usize];
                }
            }
        }
        out.reserve(384 * ch);
        for _ in 0..12 {
            let mut sub = [[0.0f64; 32]; 2];
            for sb in 0..jsb {
                for c_i in 0..ch {
                    let a = alloc[c_i][sb];
                    if a != 0 {
                        let nbits = a + 1;
                        let nlevels = (1u32 << nbits) - 1;
                        let q = br.take(nbits)?;
                        let norm = (2.0 * f64::from(q) - f64::from(nlevels - 1)) / f64::from(nlevels);
                        sub[c_i][sb] = norm * sf[c_i][sb];
                    }
                }
            }
            for sb in jsb..32 {
                let a = alloc[0][sb];
                if a != 0 {
                    let nbits = a + 1;
                    let nlevels = (1u32 << nbits) - 1;
                    let q = br.take(nbits)?;
                    let norm = (2.0 * f64::from(q) - f64::from(nlevels - 1)) / f64::from(nlevels);
                    sub[0][sb] = norm * sf[0][sb];
                    sub[1][sb] = norm * sf[1][sb];
                }
            }
            let mut pcm_ch = [[0.0f32; 32]; 2];
            for c_i in 0..ch {
                Self::synth_subband_slice(&mut self.v_buf[c_i], &sub[c_i], &mut pcm_ch[c_i]);
            }
            for s in 0..32 {
                for pcm in pcm_ch.iter().take(ch) {
                    out.push(pcm[s]);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_layer2(
        &mut self,
        br: &mut FrameBits<'_>,
        lsf: bool,
        sample_rate: u32,
        bitrate_per_ch: u32,
        ch: usize,
        jsbound: usize,
        out: &mut Vec<f32>,
    ) -> Result<(), String> {
        let tab = synth_tables();
        let (sblimit, alloc_tbl) = layer2_alloc_table(lsf, sample_rate, bitrate_per_ch);
        let jsb = jsbound.min(sblimit);

        let mut nlevels = [[0u32; 32]; 2];
        for sb in 0..jsb {
            let (nbal, row_idx) = alloc_tbl[sb];
            for nl_ch in nlevels.iter_mut().take(ch) {
                let idx = br.take(nbal)? as usize;
                nl_ch[sb] = QUANT_ROWS[row_idx][idx];
            }
        }
        for sb in jsb..sblimit {
            let (nbal, row_idx) = alloc_tbl[sb];
            let idx = br.take(nbal)? as usize;
            let nl = QUANT_ROWS[row_idx][idx];
            nlevels[0][sb] = nl;
            nlevels[1][sb] = nl;
        }

        let mut scfsi = [[0u8; 32]; 2];
        for sb in 0..sblimit {
            for c_i in 0..ch {
                if nlevels[c_i][sb] != 0 {
                    scfsi[c_i][sb] = br.take(2)? as u8;
                }
            }
        }

        let mut sf = [[[0.0f64; 3]; 32]; 2];
        for sb in 0..sblimit {
            for c_i in 0..ch {
                if nlevels[c_i][sb] != 0 {
                    match scfsi[c_i][sb] {
                        0 => {
                            sf[c_i][sb][0] = tab.scalefactors[br.take(6)? as usize];
                            sf[c_i][sb][1] = tab.scalefactors[br.take(6)? as usize];
                            sf[c_i][sb][2] = tab.scalefactors[br.take(6)? as usize];
                        }
                        1 => {
                            let v0 = tab.scalefactors[br.take(6)? as usize];
                            let v2 = tab.scalefactors[br.take(6)? as usize];
                            sf[c_i][sb] = [v0, v0, v2];
                        }
                        2 => {
                            let v0 = tab.scalefactors[br.take(6)? as usize];
                            sf[c_i][sb] = [v0, v0, v0];
                        }
                        _ => {
                            let v0 = tab.scalefactors[br.take(6)? as usize];
                            let v1 = tab.scalefactors[br.take(6)? as usize];
                            sf[c_i][sb] = [v0, v1, v1];
                        }
                    }
                }
            }
        }

        let read_triplet = |br: &mut FrameBits<'_>, nl: u32| -> Result<[f64; 3], String> {
            let q = match nl {
                3 => {
                    let c = br.take(5)?;
                    if c >= 27 {
                        return Err("Invalid MPEG Layer II 3-level grouped codeword".into());
                    }
                    [c % 3, (c / 3) % 3, c / 9]
                }
                5 => {
                    let c = br.take(7)?;
                    if c >= 125 {
                        return Err("Invalid MPEG Layer II 5-level grouped codeword".into());
                    }
                    [c % 5, (c / 5) % 5, c / 25]
                }
                9 => {
                    let c = br.take(10)?;
                    if c >= 729 {
                        return Err("Invalid MPEG Layer II 9-level grouped codeword".into());
                    }
                    [c % 9, (c / 9) % 9, c / 81]
                }
                _ => {
                    let nbits = (32 - (nl + 1).leading_zeros() - 1) as u8;
                    [br.take(nbits)?, br.take(nbits)?, br.take(nbits)?]
                }
            };
            let denom = f64::from(nl);
            let bias = f64::from(nl - 1);
            Ok([
                (2.0 * f64::from(q[0]) - bias) / denom,
                (2.0 * f64::from(q[1]) - bias) / denom,
                (2.0 * f64::from(q[2]) - bias) / denom,
            ])
        };

        out.reserve(1152 * ch);
        for gr in 0..12 {
            let part = gr / 4;
            let mut sub = [[[0.0f64; 32]; 3]; 2];
            for sb in 0..jsb {
                for c_i in 0..ch {
                    let nl = nlevels[c_i][sb];
                    if nl != 0 {
                        let vals = read_triplet(br, nl)?;
                        let scale = sf[c_i][sb][part];
                        for t in 0..3 {
                            sub[c_i][t][sb] = vals[t] * scale;
                        }
                    }
                }
            }
            for sb in jsb..sblimit {
                let nl = nlevels[0][sb];
                if nl != 0 {
                    let vals = read_triplet(br, nl)?;
                    let s0 = sf[0][sb][part];
                    let s1 = sf[1][sb][part];
                    for t in 0..3 {
                        sub[0][t][sb] = vals[t] * s0;
                        sub[1][t][sb] = vals[t] * s1;
                    }
                }
            }
            for t in 0..3 {
                let mut pcm_ch = [[0.0f32; 32]; 2];
                for c_i in 0..ch {
                    Self::synth_subband_slice(&mut self.v_buf[c_i], &sub[c_i][t], &mut pcm_ch[c_i]);
                }
                for s in 0..32 {
                    for pcm in pcm_ch.iter().take(ch) {
                        out.push(pcm[s]);
                    }
                }
            }
        }
        Ok(())
    }
}

/// Decode an entire MPEG-1/2 Layer I or Layer II elementary stream buffer into
/// interleaved floating-point PCM samples.
pub fn decode_pcm(stream: &[u8]) -> Result<DecodedMp2Pcm, String> {
    let split = split_syncframes(stream);
    if split.frames.is_empty() {
        return Err("No decodable MPEG Layer I/II audio syncframes found".into());
    }
    let mut decoder = Mp2Decoder::new();
    let mut samples = Vec::new();
    for frame in &split.frames {
        decoder.decode_frame(frame, &mut samples)?;
    }
    let sample_rate = decoder.sample_rate().ok_or("Empty MPEG audio stream")?;
    let channels = decoder.channels().ok_or("Empty MPEG audio stream")?;
    Ok(DecodedMp2Pcm {
        sample_rate,
        channels,
        samples,
    })
}

// ---------------------------------------------------------------------------
// ISO/IEC 11172-3 / ISO/IEC 13818-3 MPEG Audio Layer II Encoder
// ---------------------------------------------------------------------------

struct AnalysisTables {
    window_c: [f64; 512],
    cos_mat: [[f64; 64]; 32],
}

fn analysis_tables() -> &'static AnalysisTables {
    static TABLES: OnceLock<AnalysisTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let synth = synth_tables();
        // ISO/IEC 11172-3 Table 3-B.3: analysis window C[i] carries the same
        // alternating 64-sample block signs as synthesis window D[i] = 32 * C[i].
        let mut window_c = [0.0f64; 512];
        for i in 0..512 {
            window_c[i] = synth.window_d[i] / 32.0;
        }
        let mut cos_mat = [[0.0f64; 64]; 32];
        for (k, row) in cos_mat.iter_mut().enumerate() {
            for (i, slot) in row.iter_mut().enumerate() {
                *slot = ((2 * k + 1) as f64 * (i as f64 - 16.0) * PI / 64.0).cos();
            }
        }
        AnalysisTables { window_c, cos_mat }
    })
}

fn mp2_header_params(
    sample_rate: u32,
    channels: usize,
    bitrate_kbps: u32,
) -> Result<(u8, u8, u8, bool, u32, usize), String> {
    if !(1..=2).contains(&channels) {
        return Err(format!(
            "MPEG Layer II encoder supports 1 or 2 channels (got {channels})"
        ));
    }
    let (version_id, lsf, sr_idx) = match sample_rate {
        44_100 => (3u8, false, 0u8),
        48_000 => (3u8, false, 1u8),
        32_000 => (3u8, false, 2u8),
        22_050 => (2u8, true, 0u8),
        24_000 => (2u8, true, 1u8),
        16_000 => (2u8, true, 2u8),
        11_025 => (0u8, true, 0u8),
        12_000 => (0u8, true, 1u8),
        8_000 => (0u8, true, 2u8),
        other => {
            return Err(format!(
                "Unsupported MPEG Layer II sample rate {other} Hz (expected 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, or 8000)"
            ))
        }
    };
    let table = if lsf {
        &BITRATES_LSF_L2
    } else {
        &BITRATES_MPEG1_L2
    };
    // Pick nearest valid Layer II bitrate >= requested (or max available),
    // ensuring stereo MPEG-1 uses >= 128 kbps when possible for clean 27-subband coding.
    let target = if bitrate_kbps == 0 {
        if channels == 2 {
            if lsf { 128 } else { 256 }
        } else if lsf {
            64
        } else {
            128
        }
    } else {
        bitrate_kbps
    };
    let mut best_idx = 1usize;
    let mut best_diff = u32::MAX;
    for (idx, &br) in table.iter().enumerate().skip(1) {
        if br == 0 {
            continue;
        }
        // ISO/IEC 11172-3 forbids certain low-bitrate stereo / high-bitrate mono combos
        if !lsf && channels == 2 && br < 64 {
            continue;
        }
        if !lsf && channels == 1 && br > 192 {
            continue;
        }
        let diff = br.abs_diff(target);
        if diff < best_diff || (diff == best_diff && br >= target) {
            best_diff = diff;
            best_idx = idx;
        }
    }
    let chosen_br = table[best_idx];
    let frame_bytes = (144 * chosen_br as usize * 1000) / sample_rate as usize;
    Ok((version_id, best_idx as u8, sr_idx, lsf, chosen_br, frame_bytes))
}

fn bits_per_triplet(nl: u32) -> usize {
    match nl {
        0 => 0,
        3 => 5,
        5 => 7,
        9 => 10,
        _ => {
            let nbits = (32 - (nl + 1).leading_zeros() - 1) as usize;
            nbits * 3
        }
    }
}

fn choose_scalefactor_index(peak: f64, scalefactors: &[f64; 64]) -> usize {
    if peak <= 1e-12 {
        return 62;
    }
    // Find largest index (smallest scalefactor) >= peak
    let mut best = 0usize;
    for (idx, &sf) in scalefactors.iter().enumerate().take(63) {
        if sf >= peak {
            best = idx;
        } else {
            break;
        }
    }
    best
}

fn quantize_sample_to_level(val: f64, sf: f64, nl: u32) -> u32 {
    if sf <= 1e-15 || nl == 0 {
        return nl / 2;
    }
    let norm = (val / sf).clamp(-1.0, 1.0);
    // Inverse of decoder: (2*q - (nl-1)) / nl == norm  =>  q = (norm*nl + (nl-1)) / 2
    let q = ((norm * f64::from(nl) + f64::from(nl - 1)) * 0.5).round();
    q.clamp(0.0, f64::from(nl - 1)) as u32
}

struct Mp2BitWriter {
    buf: Vec<u8>,
    bit_pos: usize,
}

impl Mp2BitWriter {
    fn new(frame_bytes: usize) -> Self {
        Self {
            buf: vec![0u8; frame_bytes],
            bit_pos: 0,
        }
    }

    fn put(&mut self, val: u32, width: u8) {
        for shift in (0..width).rev() {
            let b = ((val >> shift) & 1) as u8;
            let byte_idx = self.bit_pos >> 3;
            if byte_idx < self.buf.len() {
                self.buf[byte_idx] |= b << (7 - (self.bit_pos & 7));
            }
            self.bit_pos += 1;
        }
    }
}

/// Stateful MPEG-1/2 Audio Layer II encoder using the exact ISO/IEC 11172-3
/// 32-subband polyphase analysis filterbank.
pub struct Mp2Encoder {
    sample_rate: u32,
    channels: usize,
    version_id: u8,
    bitrate_idx: u8,
    sr_idx: u8,
    lsf: bool,
    bitrate_kbps: u32,
    frame_bytes: usize,
    fifo: [[f64; 512]; 2],
}

impl Mp2Encoder {
    pub fn new(sample_rate: u32, channels: usize, bitrate_kbps: u32) -> Result<Self, String> {
        let (version_id, bitrate_idx, sr_idx, lsf, chosen_br, frame_bytes) =
            mp2_header_params(sample_rate, channels, bitrate_kbps)?;
        Ok(Self {
            sample_rate,
            channels,
            version_id,
            bitrate_idx,
            sr_idx,
            lsf,
            bitrate_kbps: chosen_br,
            frame_bytes,
            fifo: [[0.0; 512]; 2],
        })
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    pub fn frame_bytes(&self) -> usize {
        self.frame_bytes
    }

    fn analyze_32(&mut self, ch: usize, pcm32: &[f64; 32]) -> [f64; 32] {
        let tab = analysis_tables();
        let x = &mut self.fifo[ch];
        x.copy_within(0..480, 32);
        for (j, &s) in pcm32.iter().enumerate() {
            x[31 - j] = s;
        }
        let mut y = [0.0f64; 64];
        for i in 0..64 {
            let mut acc = 0.0f64;
            for j in 0..8 {
                let idx = i + 64 * j;
                acc += x[idx] * tab.window_c[idx];
            }
            y[i] = acc;
        }
        let mut sb = [0.0f64; 32];
        for k in 0..32 {
            let mut acc = 0.0f64;
            let row = &tab.cos_mat[k];
            for i in 0..64 {
                acc += row[i] * y[i];
            }
            sb[k] = acc;
        }
        sb
    }

    /// Encode one 1152-sample/channel block of interleaved `f32` PCM (`1152 * channels`)
    /// into one exact ISO/IEC 11172-3 Layer II syncframe.
    pub fn encode_frame(&mut self, interleaved_f32: &[f32]) -> Vec<u8> {
        let ch = self.channels;
        let synth = synth_tables();
        let mut subbands = [[[0.0f64; 36]; 32]; 2];

        for t in 0..36usize {
            for c_i in 0..ch {
                let mut block = [0.0f64; 32];
                for s in 0..32usize {
                    let frame_idx = t * 32 + s;
                    let idx = frame_idx * ch + c_i;
                    block[s] = f64::from(interleaved_f32.get(idx).copied().unwrap_or(0.0));
                }
                let analyzed = self.analyze_32(c_i, &block);
                for sb in 0..32 {
                    subbands[c_i][sb][t] = analyzed[sb];
                }
            }
        }

        let br_per_ch = if ch == 1 {
            self.bitrate_kbps
        } else {
            self.bitrate_kbps / 2
        };
        let (sblimit, alloc_tbl) = layer2_alloc_table(self.lsf, self.sample_rate, br_per_ch);

        // Compute per-part (3 parts of 12 samples) scalefactor index and peak energy
        let mut sf_idx = [[[62usize; 3]; 32]; 2];
        let mut scfsi = [[2u8; 32]; 2];
        let mut sb_peak = [[0.0f64; 32]; 2];
        for sb in 0..sblimit {
            for c_i in 0..ch {
                let mut max_all = 0.0f64;
                for part in 0..3 {
                    let mut peak = 0.0f64;
                    for t in (part * 12)..((part + 1) * 12) {
                        let a = subbands[c_i][sb][t].abs();
                        if a > peak {
                            peak = a;
                        }
                    }
                    if peak > max_all {
                        max_all = peak;
                    }
                    sf_idx[c_i][sb][part] = choose_scalefactor_index(peak, &synth.scalefactors);
                }
                sb_peak[c_i][sb] = max_all;
                let s0 = sf_idx[c_i][sb][0];
                let s1 = sf_idx[c_i][sb][1];
                let s2 = sf_idx[c_i][sb][2];
                if s0 == s1 && s1 == s2 {
                    scfsi[c_i][sb] = 2; // 1 scalefactor (6 bits)
                } else if s0 == s1 {
                    scfsi[c_i][sb] = 1; // 2 scalefactors (12 bits)
                } else if s1 == s2 {
                    scfsi[c_i][sb] = 3; // 2 scalefactors (12 bits)
                } else {
                    scfsi[c_i][sb] = 0; // 3 scalefactors (18 bits)
                }
            }
        }

        // Fixed header + bit allocation table bits
        let alloc_header_bits: usize = (0..sblimit)
            .map(|sb| usize::from(alloc_tbl[sb].0) * ch)
            .sum();
        let total_bits = self.frame_bytes * 8;
        let mut avail_bits = total_bits.saturating_sub(32 + alloc_header_bits);

        let sf_bits_for = |c_i: usize, sb: usize| -> usize {
            let n_sf = match scfsi[c_i][sb] {
                2 => 1,
                1 | 3 => 2,
                _ => 3,
            };
            2 + n_sf * 6 // 2-bit scfsi + 6-bit scalefactors
        };

        // Greedy psychoacoustic/SNR bit allocation across subbands
        let mut alloc_idx = [[0usize; 32]; 2];
        let mut cur_snr_db = [[0.0f64; 32]; 2];
        for sb in 0..sblimit {
            for c_i in 0..ch {
                let p = sb_peak[c_i][sb];
                cur_snr_db[c_i][sb] = if p > 1e-9 { 20.0 * p.log10() } else { -120.0 };
            }
        }

        loop {
            let mut best: Option<(usize, usize, usize, usize, f64)> = None;
            for sb in 0..sblimit {
                let (nbal, row_idx) = alloc_tbl[sb];
                let max_idx = (1usize << nbal) - 1;
                let row = &QUANT_ROWS[row_idx];
                // Subtle perceptual weighting favoring voice/music bands 0..18
                let weight_db = if sb < 12 {
                    6.0
                } else if sb < 20 {
                    2.0
                } else {
                    -3.0
                };
                for c_i in 0..ch {
                    let cur = alloc_idx[c_i][sb];
                    let next = cur + 1;
                    if next > max_idx || row[next] == 0 {
                        continue;
                    }
                    let old_nl = row[cur];
                    let new_nl = row[next];
                    let old_sample_bits = 12 * bits_per_triplet(old_nl);
                    let new_sample_bits = 12 * bits_per_triplet(new_nl);
                    let extra_sf = if cur == 0 { sf_bits_for(c_i, sb) } else { 0 };
                    let cost = (new_sample_bits - old_sample_bits) + extra_sf;
                    if cost > avail_bits {
                        continue;
                    }
                    let quant_snr_db = if old_nl == 0 {
                        0.0
                    } else {
                        20.0 * f64::from(old_nl).log10()
                    };
                    let need_db = cur_snr_db[c_i][sb] + weight_db - quant_snr_db;
                    if sb_peak[c_i][sb] <= 1e-7 && cur > 0 {
                        continue;
                    }
                    if best.is_none_or(|b| need_db > b.4) {
                        best = Some((c_i, sb, next, cost, need_db));
                    }
                }
            }
            let Some((c_i, sb, next_idx, cost, need_db)) = best else {
                break;
            };
            if need_db < -90.0 && alloc_idx[c_i][sb] > 0 {
                break;
            }
            alloc_idx[c_i][sb] = next_idx;
            avail_bits -= cost;
        }

        // Assemble ISO/IEC 11172-3 Layer II syncframe
        let mut bw = Mp2BitWriter::new(self.frame_bytes);
        bw.put(0x7FF, 11); // syncword
        bw.put(u32::from(self.version_id), 2);
        bw.put(2, 2); // Layer II
        bw.put(1, 1); // no CRC
        bw.put(u32::from(self.bitrate_idx), 4);
        bw.put(u32::from(self.sr_idx), 2);
        bw.put(0, 1); // padding = 0
        bw.put(0, 1); // private = 0
        let mode = if ch == 1 { 3u32 } else { 0u32 }; // Mono or Stereo
        bw.put(mode, 2);
        bw.put(0, 2); // mode_extension
        bw.put(0, 1); // copyright
        bw.put(1, 1); // original
        bw.put(0, 2); // emphasis

        // Bit allocation table
        for sb in 0..sblimit {
            let (nbal, _) = alloc_tbl[sb];
            for c_i in 0..ch {
                bw.put(alloc_idx[c_i][sb] as u32, nbal);
            }
        }
        // SCFSI
        for sb in 0..sblimit {
            for c_i in 0..ch {
                if alloc_idx[c_i][sb] != 0 {
                    bw.put(u32::from(scfsi[c_i][sb]), 2);
                }
            }
        }
        // Scalefactors
        for sb in 0..sblimit {
            for c_i in 0..ch {
                if alloc_idx[c_i][sb] != 0 {
                    match scfsi[c_i][sb] {
                        0 => {
                            bw.put(sf_idx[c_i][sb][0] as u32, 6);
                            bw.put(sf_idx[c_i][sb][1] as u32, 6);
                            bw.put(sf_idx[c_i][sb][2] as u32, 6);
                        }
                        1 => {
                            bw.put(sf_idx[c_i][sb][0] as u32, 6);
                            bw.put(sf_idx[c_i][sb][2] as u32, 6);
                        }
                        2 => {
                            bw.put(sf_idx[c_i][sb][0] as u32, 6);
                        }
                        _ => {
                            bw.put(sf_idx[c_i][sb][0] as u32, 6);
                            bw.put(sf_idx[c_i][sb][1] as u32, 6);
                        }
                    }
                }
            }
        }
        // 12 granules of 3 samples per subband
        for gr in 0..12usize {
            let part = gr / 4;
            for sb in 0..sblimit {
                let (_, row_idx) = alloc_tbl[sb];
                for c_i in 0..ch {
                    let aidx = alloc_idx[c_i][sb];
                    if aidx == 0 {
                        continue;
                    }
                    let nl = QUANT_ROWS[row_idx][aidx];
                    let sf_val = match scfsi[c_i][sb] {
                        0 => synth.scalefactors[sf_idx[c_i][sb][part]],
                        1 => synth.scalefactors[if part < 2 {
                            sf_idx[c_i][sb][0]
                        } else {
                            sf_idx[c_i][sb][2]
                        }],
                        2 => synth.scalefactors[sf_idx[c_i][sb][0]],
                        _ => synth.scalefactors[if part == 0 {
                            sf_idx[c_i][sb][0]
                        } else {
                            sf_idx[c_i][sb][1]
                        }],
                    };
                    let mut q = [0u32; 3];
                    for t in 0..3 {
                        q[t] = quantize_sample_to_level(
                            subbands[c_i][sb][gr * 3 + t],
                            sf_val,
                            nl,
                        );
                    }
                    match nl {
                        3 => bw.put(q[0] + 3 * q[1] + 9 * q[2], 5),
                        5 => bw.put(q[0] + 5 * q[1] + 25 * q[2], 7),
                        9 => bw.put(q[0] + 9 * q[1] + 81 * q[2], 10),
                        _ => {
                            let nbits = (32 - (nl + 1).leading_zeros() - 1) as u8;
                            bw.put(q[0], nbits);
                            bw.put(q[1], nbits);
                            bw.put(q[2], nbits);
                        }
                    }
                }
            }
        }
        bw.buf
    }
}

/// Encode interleaved floating-point PCM (`[-1.0, 1.0]`) into an ISO/IEC 11172-3
/// MPEG Audio Layer II elementary stream (1152 samples/channel per syncframe).
pub fn encode_pcm(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    bitrate_kbps: u32,
) -> Result<Vec<u8>, String> {
    let mut enc = Mp2Encoder::new(sample_rate, channels, bitrate_kbps)?;
    let frame_samples = 1152 * channels;
    let total_frames = samples.len().div_ceil(frame_samples).max(1);
    let mut out = Vec::with_capacity(total_frames * enc.frame_bytes());
    let mut chunk = vec![0.0f32; frame_samples];
    for f in 0..total_frames {
        let start = f * frame_samples;
        let end = (start + frame_samples).min(samples.len());
        chunk.fill(0.0);
        if start < end {
            chunk[..end - start].copy_from_slice(&samples[start..end]);
        }
        out.extend_from_slice(&enc.encode_frame(&chunk));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid MPEG-1 Layer II stereo 48 kHz 192 kbps frame with
    /// subband 1 excited by a non-zero tone so unit tests exercise bit allocation,
    /// scalefactors, dequantization, and polyphase synthesis without external tools.
    fn synthetic_mp2_frame(subband0_code: u32) -> Vec<u8> {
        // Header: 0xFF, 0xFD (MPEG-1, Layer II, no CRC), 0xA4 (192 kbps, 48 kHz, no pad), 0x00 (Stereo)
        // Frame size = 144 * 192000 / 48000 = 576 bytes.
        let mut out = vec![0u8; 576];
        out[0] = 0xFF;
        out[1] = 0xFD;
        out[2] = 0xA4;
        out[3] = 0x00;

        let mut bit_pos = 32usize;
        let mut put = |val: u32, width: u8| {
            for shift in (0..width).rev() {
                let b = ((val >> shift) & 1) as u8;
                out[bit_pos >> 3] |= b << (7 - (bit_pos & 7));
                bit_pos += 1;
            }
        };

        // Table B.2a (sblimit=27): allocate index 2 (7 levels, 3-bit ungrouped) on sb=0 for L & R, 0 elsewhere.
        put(2, 4); // sb 0, L
        put(2, 4); // sb 0, R
        for sb in 1..27 {
            let nbal = if sb < 11 { 4 } else if sb < 23 { 3 } else { 2 };
            put(0, nbal);
            put(0, nbal);
        }
        // scfsi for sb 0 L and R: 2 (single scalefactor for all 3 parts)
        put(2, 2);
        put(2, 2);
        // scalefactor index = 6 (1.0 * 2 * 2^(-2) = 0.5) for L, 9 (0.25) for R
        put(6, 6);
        put(9, 6);
        // 12 granules * 3 samples each on sb 0 L and R (3 bits per sample for 7-level ungrouped)
        for gr in 0..12u32 {
            let code_l = (subband0_code + gr) % 7;
            let code_r = (6 - (gr % 7)).min(6);
            for _ in 0..3 {
                put(code_l, 3);
            }
            for _ in 0..3 {
                put(code_r, 3);
            }
        }
        out
    }

    #[test]
    fn mp2_header_and_multi_frame_synthesis_produce_audible_stereo_pcm() {
        let mut stream = Vec::new();
        for i in 0..4 {
            stream.extend_from_slice(&synthetic_mp2_frame(i + 1));
        }
        assert!(looks_like_mpeg_audio(&stream));
        let info = parse_frame_header(&stream).expect("valid header");
        assert_eq!(info.layer, 2);
        assert!(!info.lsf);
        assert_eq!(info.sample_rate, 48_000);
        assert_eq!(info.channels, 2);
        assert_eq!(info.bitrate_kbps, 192);
        assert_eq!(info.frame_bytes, 576);
        assert_eq!(info.samples_per_channel, 1152);

        let decoded = decode_pcm(&stream).expect("decode stream");
        assert_eq!(decoded.sample_rate, 48_000);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples.len(), 4 * 1152 * 2);
        assert!(
            decoded.samples.iter().any(|s| s.abs() > 0.02),
            "expected non-silent synthesized subband output"
        );
    }

    #[test]
    fn adts_aac_header_is_not_mistaken_for_mp2() {
        let adts = [0xFF, 0xF1, 0x4C, 0x80, 0x01, 0x3F, 0xFC, 0xDE, 0x04, 0x00];
        assert!(parse_frame_header(&adts).is_none());
        assert!(!looks_like_mpeg_audio(&adts));
    }

    #[test]
    fn mp2_encode_decode_round_trip_preserves_stereo_tone() {
        let sr = 48_000u32;
        let frames = 4 * 1152usize;
        let mut pcm = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(sr);
            let l = (2.0 * PI * 440.0 * t).sin() as f32 * 0.5;
            let r = (2.0 * PI * 880.0 * t).sin() as f32 * 0.4;
            pcm.push(l);
            pcm.push(r);
        }
        let encoded = encode_pcm(&pcm, 2, sr, 256).expect("encode mp2");
        assert!(looks_like_mpeg_audio(&encoded));
        let decoded = decode_pcm(&encoded).expect("decode mp2");
        assert_eq!(decoded.sample_rate, sr);
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.samples.len(), pcm.len());
        // Measure energy in steady-state region (skipping initial polyphase filter delay ~480 samples)
        let steady = &decoded.samples[1024 * 2..];
        let rms: f64 = (steady.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>()
            / steady.len() as f64)
            .sqrt();
        assert!(rms > 0.25 && rms < 0.45, "unexpected decoded MP2 RMS: {rms:.4}");
        // Verify best-lag correlation with source tone > 0.90
        let mut best_corr = 0.0f64;
        for lag in 440..540usize {
            let mut dot = 0.0f64;
            let mut e_src = 0.0f64;
            let mut e_dec = 0.0f64;
            for i in 1200..(frames - 600) {
                let s = f64::from(pcm[i * 2]);
                let d = f64::from(decoded.samples[(i + lag) * 2]);
                dot += s * d;
                e_src += s * s;
                e_dec += d * d;
            }
            let corr = dot / (e_src * e_dec).sqrt().max(1e-12);
            if corr > best_corr {
                best_corr = corr;
            }
        }
        assert!(best_corr > 0.90, "MP2 round-trip correlation too low: {best_corr:.4}");
    }
}
