//! DTS Coherent Acoustics core decoder (ETSI TS 102 114 V1.3.1 (2011-08)).
//!
//! The decoder reads a raw DTS core substream and reconstructs the audio to
//! PCM.  The core substream carries the audio of the primary channels, coded
//! with the mid-tread linear quantizers of clause 5.5 and reconstructed with
//! the 32 band synthesis filter bank of clause C.2.5.
//!
//! The frequency extension (X96) and the extension substream belong to
//! DTS-HD and are not part of the core, so they are not decoded.
//!
//! ADPCM-predicted subbands use the four-tap coefficient vectors indexed by
//! PMODE/PVQ. High-frequency VQ subbands remain silent because their separate
//! 32-sample codebook is not part of this core decoder.
#![allow(dead_code)]

use std::sync::mpsc::{channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;

use super::dts_adpcm_tables;
use super::dts_tables::{self, CodeBook};

/// The sync word of a DTS core frame (clause 5.3.1).
pub const SYNC_WORD: u32 = 0x7FFE_8001;

/// The sync word of an extension substream (DTS-HD).
pub const EXTENSION_SYNC_WORD: u32 = 0x6458_2025;

/// The smallest number of bytes a core frame may have.
const MINIMUM_FRAME_BYTES: usize = 96;

/// The number of subband samples of one subframe.
const PCM_BLOCK_SAMPLES: u32 = 32;

/// The number of subbands of the synthesis filter bank.
pub(crate) const SUBBANDS: usize = 32;

/// The number of subband samples of one subsubframe.
const SUBSUBFRAME_SAMPLES: usize = 8;

/// The largest number of quantization index bits that can be signalled.
const MAX_ABITS: usize = 26;

/// The largest number of primary channels of the core substream.
pub(crate) const MAX_CHANNELS: usize = 8;

/// The number of quantization levels of the quantizers, indexed by ABITS
/// (table 5-26).
///
/// The quantizers of ABITS 11 and above carry no code book, their indexes are
/// transmitted as they are.
const LEVELS: [u32; 27] = [
    0, 3, 5, 7, 9, 13, 17, 25, 33, 65, 129, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536,
    131_072, 262_144, 524_288, 1_048_576, 2_097_152, 4_194_304, 8_388_608,
];

/// The number of Huffman code books of a quantization group (table 5-26).
///
/// The last group of every ABITS is the block code for ABITS up to 7 and the
/// unencoded quantizer for the larger ABITS.
const GROUP_BOOKS: [u32; 27] = [
    0, 1, 3, 3, 3, 3, 7, 7, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// The scale factor adjustment values (table 5-27).
const ADJUSTMENTS: [f64; 4] = [1.0, 1.125, 1.25, 1.4375];

/// The core audio sampling frequencies (table 5-5).
///
/// The two rates above the range of the core encoder are named the way the
/// reference decoders name them, so a stream that carries one is read rather
/// than refused.
const SAMPLE_RATES: [u32; 16] = [
    0, 8_000, 16_000, 32_000, 0, 0, 11_025, 22_050, 44_100, 0, 0, 12_000, 24_000, 48_000, 96_000,
    192_000,
];

/// The number of channels of the channel arrangements of table 5-4.
const AMODE_CHANNELS: [usize; 16] = [1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 6, 6, 6, 7, 8, 8];

/// The front and the surround channel pair of the channel arrangements of
/// table 5-4.
///
/// A sum and difference coded pair of channels is decoded back into the two
/// channels it was coded from.  `None` marks an arrangement without such a
/// pair.
const AMODE_PAIRS: [(Option<(usize, usize)>, Option<(usize, usize)>); 16] = [
    (None, None),                 // A
    (None, None),                 // A + B
    (Some((0, 1)), None),         // L + R
    (Some((0, 1)), None),         // (L+R) + (L-R)
    (Some((0, 1)), None),         // LT + RT
    (Some((1, 2)), None),         // C + L + R
    (Some((0, 1)), None),         // L + R + S
    (Some((1, 2)), None),         // C + L + R + S
    (Some((0, 1)), Some((2, 3))), // L + R + SL + SR
    (Some((1, 2)), Some((3, 4))), // C + L + R + SL + SR
    (Some((2, 3)), Some((4, 5))), // CL + CR + L + R + SL + SR
    (Some((1, 2)), None),         // C + L + R + LR + RR + OV
    (Some((2, 3)), Some((4, 5))), // CF + CR + LF + RF + LR + RR
    (Some((3, 4)), Some((5, 6))), // CL + C + CR + L + R + SL + SR
    (Some((2, 3)), None),         // CL + CR + L + R + SL1 + SL2 + SR1 + SR2
    (Some((3, 4)), None),         // CL + C + CR + L + R + SL + S + SR
];

/// The gain of the synthesis filter bank.
///
/// The modulation constants of clause C.2.5 give a gain that is the square
/// root of two larger than the one of the reference decoders, so the samples
/// are scaled down by that factor.
const FILTER_SCALE: f64 = 0.707_106_781_186_547_6;

/// The full scale of the samples of a subband, which is 2^23.
const FULL_SCALE: f64 = 8_388_608.0;

/// Turn a reconstructed sample into a 16 bit PCM sample.
fn to_pcm16(value: f64) -> i16 {
    value.round().clamp(-32768.0, 32767.0) as i16
}

/// The table of the checksum with the polynomial 0x1021.
fn crc16_table() -> &'static [u16; 256] {
    static TABLE: OnceLock<[u16; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [0u16; 256];
        for (index, slot) in table.iter_mut().enumerate() {
            let mut value = (index as u16) << 8;
            for _ in 0..8 {
                if value & 0x8000 != 0 {
                    value = (value << 1) ^ 0x1021;
                } else {
                    value <<= 1;
                }
            }
            *slot = value;
        }
        table
    })
}

/// The checksum of the bytes.
///
/// The polynomial is 0x1021, the register starts at 0xffff and it is fed
/// most significant bit first.  The checksum of the header of an extension
/// substream is the one this function leaves over the header.
fn crc16(bytes: &[u8]) -> u16 {
    let table = crc16_table();
    let mut crc = 0xffffu16;
    for byte in bytes {
        crc = (crc << 8) ^ table[((crc >> 8) ^ u16::from(*byte)) as usize & 0xff];
    }
    crc
}

/// The sample resolutions the core header may name (table 5-4).
///
/// The codes four and seven name no resolution, so a frame that carries one
/// of them is not a frame of the standard.
const PCM_RESOLUTIONS: [u32; 8] = [16, 16, 20, 20, 0, 24, 24, 0];

/// The header of one DTS core frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtsFrameInfo {
    /// The frame type: 1 for a normal frame, 0 for a termination frame.
    pub frame_type: u8,
    /// The size of the frame in bytes.
    pub frame_bytes: usize,
    /// The number of PCM sample blocks of the frame.
    pub blocks: u32,
    /// The number of audio channels the arrangement carries.
    pub channels: usize,
    /// The core audio sampling frequency in hertz.
    pub sample_rate: u32,
    /// The audio channel arrangement of the frame.
    pub amode: u32,
    /// Whether the frame carries a low frequency effects channel.
    pub has_lfe: bool,
    /// Whether the frame carries the optional checksum words of the core.
    pub has_checksum: bool,
}

/// The extension a DTS core frame announces (clause 5.3.1).
///
/// The core frame carries an extension identifier and a flag that tells
/// whether an extension substream follows the core frame.  The extension
/// itself belongs to DTS-HD and to DTS-ES and is not part of the core, so it
/// is reported but not decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DtsExtension {
    /// The frame carries no extension.
    None,
    /// The frame carries the frequency extension of DTS 96/24.
    Frequency,
    /// The frame carries the frequency extension and a channel extension.
    FrequencyAndChannel,
    /// The frame announces a channel extension.
    ///
    /// The identifiers the specification reserves are reported here as well,
    /// because they mark a core frame whose extension this decoder cannot
    /// reconstruct.
    Channel,
}

impl DtsExtension {
    /// The extension an extension identifier announces.
    fn from_id(id: u8) -> Self {
        match id {
            0 => Self::None,
            1 => Self::Frequency,
            2 => Self::FrequencyAndChannel,
            _ => Self::Channel,
        }
    }

    /// The name of the extension.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Frequency => "frequency (X96)",
            Self::FrequencyAndChannel => "frequency and channel (X96 and Xch)",
            Self::Channel => "channel (Xch)",
        }
    }
}

/// The speaker of every channel of the channel arrangements of table 5-4.
///
/// The names follow the WAVE channel mask, so a decoded core stream can be
/// written as a WAVE file with the speakers in the order a player expects.
pub fn speakers(amode: u32, has_lfe: bool) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = match amode {
        0 => vec!["C"],
        1 | 2 | 3 | 4 => vec!["L", "R"],
        5 => vec!["C", "L", "R"],
        6 => vec!["L", "R", "S"],
        7 => vec!["C", "L", "R", "S"],
        8 => vec!["L", "R", "Ls", "Rs"],
        9 => vec!["C", "L", "R", "Ls", "Rs"],
        10 => vec!["Cl", "Cr", "L", "R", "Ls", "Rs"],
        11 => vec!["C", "L", "R", "Lr", "Rr", "Ov"],
        12 => vec!["Cf", "Cr", "Lf", "Rf", "Lr", "Rr"],
        13 => vec!["Cl", "C", "Cr", "L", "R", "Ls", "Rs"],
        14 => vec!["Cl", "Cr", "L", "R", "Ls1", "Ls2", "Rs1", "Rs2"],
        15 => vec!["Cl", "C", "Cr", "L", "R", "Ls", "S", "Rs"],
        _ => Vec::new(),
    };
    if has_lfe {
        out.push("Lfe");
    }
    out
}

/// The WAVE channel mask of a channel arrangement.
///
/// An arrangement that carries a speaker the standard mask does not name, a
/// front centre left channel for instance, has no standard mask and reports
/// zero.
pub fn wave_channel_mask(amode: u32, has_lfe: bool) -> u16 {
    let mut mask = 0u16;
    for speaker in speakers(amode, has_lfe) {
        let bit = match speaker {
            "L" => 0x0001,
            "R" => 0x0002,
            "C" => 0x0004,
            "Lfe" => 0x0008,
            "Ls" | "Ls1" | "Ls2" | "S" => 0x0010,
            "Rs" | "Rs1" | "Rs2" => 0x0020,
            _ => return 0,
        };
        mask |= bit;
    }
    mask
}

/// The order of the channels of a WAVE file for a channel arrangement.
///
/// Every entry names the channel of the core stream that belongs at that
/// place.  A speaker the standard order does not name keeps its place after
/// the named ones, so no channel is dropped.
pub fn wave_order(amode: u32, has_lfe: bool) -> Vec<usize> {
    let names = speakers(amode, has_lfe);
    let mut order: Vec<Option<usize>> = vec![None; 6];
    for (index, speaker) in names.iter().enumerate() {
        let slot = match *speaker {
            "L" => Some(0),
            "R" => Some(1),
            "C" => Some(2),
            "Lfe" => Some(3),
            "Ls" | "Ls1" | "Ls2" | "S" => Some(4),
            "Rs" | "Rs1" | "Rs2" => Some(5),
            _ => None,
        };
        let target = match slot {
            Some(slot) if order[slot].is_none() => slot,
            _ => {
                // A speaker the standard order does not name keeps its place
                // after the named ones.
                let free = (6..order.len()).find(|&index| order[index].is_none());
                match free {
                    Some(free) => free,
                    None => {
                        order.push(None);
                        order.len() - 1
                    }
                }
            }
        };
        order[target] = Some(index);
    }
    order.into_iter().flatten().collect()
}

/// A reader that walks a frame bit by bit.
struct BitReader<'a> {
    data: &'a [u8],
    bit: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit: 0 }
    }

    /// Read one bit.  Bits past the end of the frame read as zero.
    fn bit(&mut self) -> u32 {
        let byte = match self.data.get(self.bit >> 3) {
            Some(byte) => *byte,
            None => return 0,
        };
        let value = u32::from((byte >> (7 - (self.bit & 7))) & 1);
        self.bit += 1;
        value
    }

    /// Read `count` bits, most significant bit first.
    fn get(&mut self, count: u32) -> u32 {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | self.bit();
        }
        value
    }

    /// Read `count` bits as a two's complement number.
    fn sign(&mut self, count: u32) -> i32 {
        let value = self.get(count) as i32;
        let half = 1i32 << (count - 1);
        if value >= half {
            value - (1i32 << count)
        } else {
            value
        }
    }

    /// Skip the bits up to the next byte boundary.
    fn align(&mut self) {
        while self.bit & 7 != 0 {
            self.bit();
        }
    }

    /// The number of bits that were read.
    fn position(&self) -> usize {
        self.bit
    }
}

impl CodeBook {
    /// Decode one quantization level.
    ///
    /// The code is prefix free, so the reader keeps taking bits until the code
    /// matches one of the entries of its length.
    fn decode(&self, reader: &mut BitReader<'_>) -> Result<i32, String> {
        let mut code = 0u32;
        for length in 1..=self.max_len as usize {
            code = (code << 1) | reader.bit();
            let start = self.offsets[length] as usize;
            let end = self.offsets[length + 1] as usize;
            if start == end {
                continue;
            }
            let wanted = code as u16;
            let found = self.entries[start..end].binary_search_by(|entry| entry.1.cmp(&wanted));
            if let Ok(found) = found {
                return Ok(i32::from(self.entries[start + found].2));
            }
        }
        Err("DTS: invalid Huffman code".into())
    }
}

/// The position of a number of quantization levels in the tables of annex D.
fn level_index(levels: u32) -> usize {
    match levels {
        3 => 0,
        5 => 1,
        7 => 2,
        9 => 3,
        13 => 4,
        17 => 5,
        25 => 6,
        33 => 7,
        65 => 8,
        129 => 9,
        _ => 0,
    }
}

/// Look up a scale factor in the 6 bit root square table (table D.1.1).
fn rms6(index: i32) -> f64 {
    let last = dts_tables::RMS6.len() as i32 - 1;
    dts_tables::RMS6[index.clamp(0, last) as usize] as f64
}

/// Look up a scale factor in the 7 bit root square table (table D.1.2).
fn rms7(index: i32) -> f64 {
    let last = dts_tables::RMS7.len() as i32 - 1;
    dts_tables::RMS7[index.clamp(0, last) as usize] as f64
}

/// Look up a joint intensity scale factor (table D.3).
fn joint_scale(index: i32) -> f64 {
    let last = dts_tables::JOINT_SCALE.len() as i32 - 1;
    dts_tables::JOINT_SCALE[index.clamp(0, last) as usize] as f64
}

/// The step size of a quantizer (tables D.2.1 and D.2.2).
pub(crate) fn step_size(abits: u32, lossless: bool) -> f64 {
    let table = if lossless {
        &dts_tables::STEP_LOSSLESS
    } else {
        &dts_tables::STEP_LOSSY
    };
    table[abits.min(table.len() as u32 - 1) as usize] as f64
}

/// The channel arrangement of table 5-4 that carries the given number of
/// primary channels.
pub(crate) fn amode_of(channels: usize) -> Result<u32, String> {
    AMODE_CHANNELS
        .iter()
        .position(|count| *count == channels)
        .map(|index| index as u32)
        .ok_or_else(|| format!("DTS: no channel arrangement carries {channels} primary channels"))
}

/// The code of a core audio sampling frequency (table 5-5).
pub(crate) fn sample_rate_code(sample_rate: u32) -> Result<u32, String> {
    SAMPLE_RATES
        .iter()
        .position(|rate| *rate == sample_rate && *rate != 0)
        .map(|index| index as u32)
        .ok_or_else(|| format!("DTS: {sample_rate} Hz is no core audio sampling frequency"))
}

/// Decode one scale factor quantization index (table 5-24).
fn decode_scale_index(shuff: usize, reader: &mut BitReader<'_>) -> Result<i32, String> {
    match shuff {
        0..=4 => dts_tables::BOOKS[dts_tables::SCALE_BOOKS[shuff] as usize].decode(reader),
        5 => Ok(reader.get(6) as i32),
        6 => Ok(reader.get(7) as i32),
        _ => Err(format!(
            "DTS: invalid scale factor code book selection {shuff}"
        )),
    }
}

/// Decode the eight quantization indexes of one subband and subsubframe.
///
/// A Huffman coded group gives one code book per sample, the last group of
/// ABITS up to 7 is the block code of clause C.2.1 and the last group of the
/// larger ABITS carries the raw quantizer indexes.
fn decode_quantizers(
    abits: u32,
    group: u32,
    sample_count: usize,
    reader: &mut BitReader<'_>,
) -> Result<[i32; SUBSUBFRAME_SAMPLES], String> {
    let mut out = [0i32; SUBSUBFRAME_SAMPLES];
    if sample_count > SUBSUBFRAME_SAMPLES {
        return Err(format!(
            "DTS: invalid subsubframe sample count {sample_count}"
        ));
    }
    if abits as usize > MAX_ABITS {
        return Err(format!("DTS: invalid ABITS value {abits}"));
    }
    if abits == 0 {
        return Ok(out);
    }
    if abits > 10 {
        // The quantizers of ABITS 11 and above carry no further encoding
        // (table 5-26), so their indexes are transmitted as they are.
        let bits = abits - 3;
        for value in out.iter_mut().take(sample_count) {
            *value = reader.sign(bits);
        }
        return Ok(out);
    }
    let levels = LEVELS[abits as usize];
    let books = GROUP_BOOKS[abits as usize];
    if group > books {
        return Err(format!(
            "DTS: invalid quantizer group {group} for ABITS {abits}"
        ));
    }
    if group == books {
        if abits <= 7 {
            return decode_block_code(levels, sample_count, reader);
        }
        let bits = abits - 3;
        for value in out.iter_mut().take(sample_count) {
            *value = reader.sign(bits);
        }
        return Ok(out);
    }
    let index = dts_tables::AUDIO_BOOKS[group as usize][level_index(levels)];
    if index == u16::MAX {
        return Err(format!(
            "DTS: no code book for group {group} and {levels} quantization levels"
        ));
    }
    let book = &dts_tables::BOOKS[index as usize];
    for value in out.iter_mut().take(sample_count) {
        *value = book.decode(reader)?;
    }
    Ok(out)
}

/// Decode the block code of clause C.2.1.
///
/// The block code is one mixed radix number that holds four samples; every
/// sample is the remainder of the number modulo the number of levels.
fn decode_block_code(
    levels: u32,
    sample_count: usize,
    reader: &mut BitReader<'_>,
) -> Result<[i32; SUBSUBFRAME_SAMPLES], String> {
    let slot = level_index(levels);
    let (first, count) = dts_tables::BLOCK_LEVELS[slot];
    let width = dts_tables::BLOCK_WIDTH_BY_LEVEL[slot].1;
    let count = count as i64;
    let mut out = [0i32; SUBSUBFRAME_SAMPLES];
    for block in 0..sample_count.div_ceil(4) {
        let mut code = i64::from(reader.get(width));
        if code >= count * count * count * count {
            return Err("DTS: block code out of range".into());
        }
        for value in out[block * 4..(block * 4 + 4).min(sample_count)].iter_mut() {
            *value = first + (code % count) as i32;
            code /= count;
        }
    }
    Ok(out)
}

/// The primary audio coding header of clause 5.3.2.
struct CodingHeader {
    /// The number of audio subframes of the frame.
    subframes: usize,
    /// The number of primary audio channels.
    channels: usize,
    /// The number of active subbands of every channel.
    subs: [usize; MAX_CHANNELS],
    /// The first subband of every channel that is coded with vector
    /// quantization.
    vqsub: [usize; MAX_CHANNELS],
    /// The source channel of every jointly coded channel.
    joinx: [usize; MAX_CHANNELS],
    /// The code book of the transient mode of every channel.
    thuff: [usize; MAX_CHANNELS],
    /// The code book of the scale factors of every channel.
    shuff: [usize; MAX_CHANNELS],
    /// The code book of the bit allocation of every channel.
    bhuff: [usize; MAX_CHANNELS],
    /// The code book selection of every quantization index size.
    sel: [[u32; MAX_ABITS]; MAX_CHANNELS],
    /// The scale factor adjustment of every quantization index size.
    adj: [[f64; MAX_ABITS]; MAX_CHANNELS],
    /// The checksum of the header, extracted but not tested.
    ahcrc: Option<u16>,
}

/// The primary audio coding side information of clause 5.4.1.
struct SideInfo {
    /// The number of subsubframes of the subframe.
    ssc: usize,
    /// The number of samples in the final partial subsubframe, or zero when
    /// the subframe ends on a complete group of eight samples.
    psc: usize,
    /// Whether every subband of every channel uses ADPCM prediction.
    pmode: [[bool; SUBBANDS]; MAX_CHANNELS],
    /// The ADPCM coefficient vector index of every predicted subband.
    pvq: [[u16; SUBBANDS]; MAX_CHANNELS],
    /// The number of bits of the quantizer of every subband.
    abits: [[u32; SUBBANDS]; MAX_CHANNELS],
    /// The subsubframe of the transient of every subband.
    tmode: [[u32; SUBBANDS]; MAX_CHANNELS],
    /// The scale factor before a transient.
    scales: [[f64; SUBBANDS]; MAX_CHANNELS],
    /// The scale factor after a transient.
    scale2: [[f64; SUBBANDS]; MAX_CHANNELS],
    /// The code book of the joint scale factors of every channel.
    join_shuff: [usize; MAX_CHANNELS],
    /// The scale factor of every jointly coded subband.
    join_scales: [[f64; SUBBANDS]; MAX_CHANNELS],
    /// The checksum of the side information, extracted but not tested.
    sicrc: Option<u16>,
}

/// The header of a DTS core frame (clause 5.3.1).
#[derive(Debug, Clone, Copy)]
struct FrameHeader {
    frame_type: u8,
    /// The number of PCM samples to pad at the end of a termination frame.
    pad_samples: usize,
    cpf: bool,
    blocks: u32,
    frame_bytes: usize,
    amode: u32,
    sample_rate: u32,
    rate: u32,
    dynf: bool,
    timef: bool,
    auxf: bool,
    aspf: bool,
    lff: u32,
    /// Whether ADPCM predictor history from the preceding frame is used.
    hflag: bool,
    filts: bool,
    sumf: bool,
    sums: bool,
    ext_audio_id: u8,
    ext_audio: bool,
    hcrc: Option<u16>,
}

/// Read the header of a DTS core frame (clause 5.3.1).
///
/// The header of a frame that does not follow the standard is refused, so a
/// stream that carries rubbish is reported rather than decoded into noise.
fn read_frame_header(reader: &mut BitReader<'_>) -> Result<FrameHeader, String> {
    let sync = reader.get(32);
    if sync != SYNC_WORD {
        return Err(format!("DTS: bad sync word {sync:08x}"));
    }
    let frame_type = reader.get(1) as u8;
    let short = reader.get(5);
    match frame_type {
        1 if short != PCM_BLOCK_SAMPLES - 1 => {
            return Err("DTS: a normal frame must set SHORT to 31".into());
        }
        0 if short >= PCM_BLOCK_SAMPLES - 1 => {
            return Err("DTS: a termination frame must set SHORT from 0 to 30".into());
        }
        _ => {}
    }
    let cpf = reader.get(1) == 1;
    let nblks = reader.get(7);
    if nblks < 5 {
        return Err(format!(
            "DTS: the frame carries invalid NBLKS value {nblks}"
        ));
    }
    let blocks = nblks + 1;
    if frame_type == 1 && !matches!(blocks, 8 | 16 | 32 | 64 | 128) {
        return Err(format!("DTS: the frame carries {blocks} sample blocks"));
    }
    let frame_bytes = reader.get(14) as usize + 1;
    if frame_bytes < MINIMUM_FRAME_BYTES {
        return Err(format!("DTS: the frame is {frame_bytes} bytes long"));
    }
    let amode = reader.get(6);
    if amode as usize >= AMODE_CHANNELS.len() {
        return Err(format!("DTS: unknown channel arrangement {amode}"));
    }
    let sfreq = reader.get(4);
    let sample_rate = SAMPLE_RATES[sfreq as usize];
    if sample_rate == 0 {
        return Err(format!("DTS: unknown sampling frequency {sfreq}"));
    }
    let rate = reader.get(5);
    if reader.get(1) != 0 {
        return Err("DTS: the reserved bit of the frame header is set".into());
    }
    let dynf = reader.get(1) == 1;
    let timef = reader.get(1) == 1;
    let auxf = reader.get(1) == 1;
    let _hdcd = reader.get(1);
    let ext_audio_id = reader.get(3) as u8;
    let ext_audio = reader.get(1) == 1;
    let aspf = reader.get(1) == 1;
    let lff = reader.get(2);
    if lff == 3 {
        return Err("DTS: the frame names no low frequency channel".into());
    }
    let hflag = reader.get(1) == 1;
    // The checksum of the header is extracted but not tested, because the
    // specification says that the test shall not be applied.
    let hcrc = if cpf {
        Some(reader.get(16) as u16)
    } else {
        None
    };
    let filts = reader.get(1) == 1;
    let _vernum = reader.get(4);
    let _chist = reader.get(2);
    let pcmr = reader.get(3);
    if PCM_RESOLUTIONS[pcmr as usize] == 0 {
        return Err(format!("DTS: the frame names the sample resolution {pcmr}"));
    }
    let sumf = reader.get(1) == 1;
    let sums = reader.get(1) == 1;
    let _dialnorm = reader.get(4);
    Ok(FrameHeader {
        frame_type,
        pad_samples: if frame_type == 0 {
            short as usize + 1
        } else {
            0
        },
        cpf,
        blocks,
        frame_bytes,
        amode,
        sample_rate,
        rate,
        dynf,
        timef,
        auxf,
        aspf,
        lff,
        hflag,
        filts,
        sumf,
        sums,
        ext_audio_id,
        ext_audio,
        hcrc,
    })
}

/// Read the primary audio coding header (clause 5.3.2).
fn parse_coding_header(
    reader: &mut BitReader<'_>,
    cpf: bool,
    frame: &FrameHeader,
) -> Result<CodingHeader, String> {
    let subframes = reader.get(4) as usize + 1;
    let channels = reader.get(3) as usize + 1;
    if channels > MAX_CHANNELS {
        return Err(format!(
            "DTS: {channels} primary channels are not supported"
        ));
    }
    let expected = AMODE_CHANNELS[frame.amode as usize];
    if channels != expected {
        return Err(format!(
            "DTS: the coding header names {channels} primary channels, but AMODE {} names {expected}",
            frame.amode
        ));
    }
    let mut header = CodingHeader {
        subframes,
        channels,
        subs: [0; MAX_CHANNELS],
        vqsub: [0; MAX_CHANNELS],
        joinx: [0; MAX_CHANNELS],
        thuff: [0; MAX_CHANNELS],
        shuff: [0; MAX_CHANNELS],
        bhuff: [0; MAX_CHANNELS],
        sel: [[0; MAX_ABITS]; MAX_CHANNELS],
        adj: [[1.0; MAX_ABITS]; MAX_CHANNELS],
        ahcrc: None,
    };
    for channel in 0..channels {
        let subs = reader.get(5) as usize + 2;
        if subs > SUBBANDS {
            return Err(format!(
                "DTS: channel {channel} names {subs} active subbands, at most {SUBBANDS} are available"
            ));
        }
        header.subs[channel] = subs;
    }
    for channel in 0..channels {
        let vqsub = reader.get(5) as usize + 1;
        if vqsub > header.subs[channel] {
            return Err(format!(
                "DTS: channel {channel} starts vector coding at subband {vqsub}, beyond its {} active subbands",
                header.subs[channel]
            ));
        }
        header.vqsub[channel] = vqsub;
    }
    for slot in header.joinx.iter_mut().take(channels) {
        *slot = reader.get(3) as usize;
    }
    for channel in 0..channels {
        if header.joinx[channel] > channels {
            return Err(format!(
                "DTS: channel {channel} names missing joint-intensity source {}",
                header.joinx[channel]
            ));
        }
    }
    for slot in header.thuff.iter_mut().take(channels) {
        *slot = reader.get(2) as usize;
    }
    for slot in header.shuff.iter_mut().take(channels) {
        *slot = reader.get(3) as usize;
    }
    for slot in header.bhuff.iter_mut().take(channels) {
        *slot = reader.get(3) as usize;
    }

    // The code book selection is indexed by the number of quantization index
    // bits, not by the subband (clause 5.3.2).
    for channel in 0..channels {
        header.sel[channel][0] = reader.get(1);
    }
    for index in 1..5 {
        for channel in 0..channels {
            header.sel[channel][index] = reader.get(2);
        }
    }
    for index in 5..10 {
        for channel in 0..channels {
            header.sel[channel][index] = reader.get(3);
        }
    }
    for channel in 0..channels {
        if header.sel[channel][0] == 0 {
            header.adj[channel][0] = ADJUSTMENTS[reader.get(2) as usize];
        }
    }
    for index in 1..5 {
        for channel in 0..channels {
            if header.sel[channel][index] < 3 {
                header.adj[channel][index] = ADJUSTMENTS[reader.get(2) as usize];
            }
        }
    }
    for index in 5..10 {
        for channel in 0..channels {
            if header.sel[channel][index] < 7 {
                header.adj[channel][index] = ADJUSTMENTS[reader.get(2) as usize];
            }
        }
    }
    // The checksum of the header is the last field of the header.  It is
    // extracted but not tested, because the specification says that the test
    // shall not be applied.
    if cpf {
        header.ahcrc = Some(reader.get(16) as u16);
    }
    Ok(header)
}

/// Read the primary audio coding side information (clause 5.4.1).
fn parse_side_info(
    reader: &mut BitReader<'_>,
    header: &CodingHeader,
    frame: &FrameHeader,
) -> Result<SideInfo, String> {
    let ssc = reader.get(2) as usize + 1;
    let psc = reader.get(3) as usize;
    if psc > 0 && frame.frame_type != 0 {
        return Err("DTS: a partial subsubframe is only valid in a termination frame".into());
    }
    let mut info = SideInfo {
        ssc,
        psc,
        pmode: [[false; SUBBANDS]; MAX_CHANNELS],
        pvq: [[0; SUBBANDS]; MAX_CHANNELS],
        abits: [[0; SUBBANDS]; MAX_CHANNELS],
        tmode: [[0; SUBBANDS]; MAX_CHANNELS],
        scales: [[0.0; SUBBANDS]; MAX_CHANNELS],
        scale2: [[0.0; SUBBANDS]; MAX_CHANNELS],
        join_shuff: [0; MAX_CHANNELS],
        join_scales: [[0.0; SUBBANDS]; MAX_CHANNELS],
        sicrc: None,
    };
    for channel in 0..header.channels {
        for band in 0..header.subs[channel] {
            info.pmode[channel][band] = reader.get(1) == 1;
        }
    }
    for channel in 0..header.channels {
        for band in 0..header.subs[channel] {
            if info.pmode[channel][band] {
                info.pvq[channel][band] = reader.get(12) as u16;
            }
        }
    }
    for channel in 0..header.channels {
        let select = header.bhuff[channel];
        for band in 0..header.vqsub[channel] {
            info.abits[channel][band] = match select {
                0..=4 => dts_tables::BOOKS[dts_tables::ABITS_BOOKS[select] as usize]
                    .decode(reader)? as u32,
                5 => reader.get(4),
                6 => reader.get(5),
                _ => return Err(format!("DTS: invalid bit allocation code book {select}")),
            };
            if info.abits[channel][band] > MAX_ABITS as u32 {
                return Err(format!(
                    "DTS: channel {channel} subband {band} names invalid ABITS value {}",
                    info.abits[channel][band]
                ));
            }
        }
    }
    if ssc > 1 {
        for channel in 0..header.channels {
            let select = header.thuff[channel];
            for band in 0..header.vqsub[channel] {
                if info.abits[channel][band] > 0 {
                    info.tmode[channel][band] = dts_tables::BOOKS
                        [dts_tables::TMODE_BOOKS[select] as usize]
                        .decode(reader)? as u32;
                }
            }
        }
    }
    for channel in 0..header.channels {
        let select = header.shuff[channel];
        let table = if select == 6 { rms7 } else { rms6 };
        let mut sum = 0i32;
        for band in 0..header.vqsub[channel] {
            if info.abits[channel][band] > 0 {
                let index = decode_scale_index(select, reader)?;
                sum = if select < 5 { sum + index } else { index };
                info.scales[channel][band] = table(sum);
                if info.tmode[channel][band] > 0 {
                    let index = decode_scale_index(select, reader)?;
                    sum = if select < 5 { sum + index } else { index };
                    info.scale2[channel][band] = table(sum);
                }
            }
        }
        // The high frequency subbands carry a scale factor as well.
        for band in header.vqsub[channel]..header.subs[channel] {
            let index = decode_scale_index(select, reader)?;
            sum = if select < 5 { sum + index } else { index };
            info.scales[channel][band] = table(sum);
        }
    }
    for channel in 0..header.channels {
        if header.joinx[channel] > 0 {
            info.join_shuff[channel] = reader.get(3) as usize;
        }
    }
    for channel in 0..header.channels {
        if header.joinx[channel] > 0 {
            let source = header.joinx[channel] - 1;
            if source >= header.channels {
                return Err("DTS: joint intensity coding names a missing source channel".into());
            }
            for band in header.subs[channel]..header.subs[source] {
                let index = decode_scale_index(info.join_shuff[channel], reader)?;
                info.join_scales[channel][band] = joint_scale(index + 64);
            }
        }
    }
    if frame.dynf {
        let _range = reader.get(8);
    }
    // The checksum of the side information is extracted but not tested,
    // because the specification says that the test shall not be applied.
    if frame.cpf {
        info.sicrc = Some(reader.get(16) as u16);
    }
    Ok(info)
}

/// The state that the reconstruction carries from frame to frame.
struct DecoderState {
    /// The decimated low frequency effects samples of the last subframe.
    lfe_history: Vec<f64>,
    /// The four reconstructed samples retained for each primary channel and
    /// subband by the inverse ADPCM predictor.
    adpcm_history: [[[f64; 4]; SUBBANDS]; MAX_CHANNELS],
}

impl DecoderState {
    /// A state that holds no samples yet.
    fn new() -> Self {
        Self {
            lfe_history: Vec::new(),
            adpcm_history: [[[0.0; 4]; SUBBANDS]; MAX_CHANNELS],
        }
    }
}

/// The subband samples of one frame.
struct FrameSound {
    /// The samples of every channel: `samples[channel][band][time]`.
    samples: Vec<Vec<Vec<f64>>>,
    /// The number of active subbands of every channel.
    bands: Vec<usize>,
    /// The number of subband samples of the frame.
    total: usize,
    /// Whether the reconstruction uses the perfect filter.
    perfect: bool,
    /// The number of trailing PCM samples that the termination frame asks
    /// the decoder to pad in its output buffers.
    pad_samples: usize,
}

/// The 32 band synthesis filter bank of clause C.2.5.
struct FilterBank {
    /// The modulation outputs and their history.
    x: [f64; 512],
    /// The output samples of the two filter halves.
    z: [f64; 64],
    /// The filter coefficients of the 512 taps.
    coeff: [f64; 512],
}

/// The cosine modulation coefficients of clause C.2.5.
fn modulation() -> &'static [f64; 544] {
    static MODULATION: OnceLock<[f64; 544]> = OnceLock::new();
    MODULATION.get_or_init(|| {
        use std::f64::consts::PI;
        let mut out = [0.0f64; 544];
        let mut index = 0usize;
        for k in 0..16 {
            for i in 0..16 {
                out[index] = (((2 * i + 1) as f64) * ((2 * k + 1) as f64) * PI / 64.0).cos();
                index += 1;
            }
        }
        for k in 0..16 {
            for i in 0..16 {
                out[index] = ((i as f64) * ((2 * k + 1) as f64) * PI / 32.0).cos();
                index += 1;
            }
        }
        for k in 0..16 {
            out[index] = 0.25 / (2.0 * (((2 * k + 1) as f64) * PI / 128.0).cos());
            index += 1;
        }
        for k in 0..16 {
            out[index] = -0.25 / (2.0 * (((2 * k + 1) as f64) * PI / 128.0).sin());
            index += 1;
        }
        out
    })
}

impl FilterBank {
    fn new(perfect: bool) -> Self {
        let mut bank = Self {
            x: [0.0; 512],
            z: [0.0; 64],
            coeff: [0.0; 512],
        };
        bank.set_perfect(perfect);
        bank
    }

    /// Take the filter of the perfect or of the non perfect reconstruction
    /// (table D.8).
    fn set_perfect(&mut self, perfect: bool) {
        let column = if perfect { 0 } else { 1 };
        for (slot, row) in self.coeff.iter_mut().zip(dts_tables::FIR32.iter()) {
            *slot = row[column] as f64;
        }
    }

    /// Reconstruct the PCM samples of one channel (clause C.2.5).
    ///
    /// `input` holds one sample of every subband for every step of time, so
    /// `input[time][band]`.  The subbands that are not active are zero.
    fn interpolate(&mut self, input: &[Vec<f64>], out: &mut Vec<f64>) {
        let cos = modulation();
        for sample in input {
            let mut sum = [0.0f64; 16];
            let mut diff = [0.0f64; 16];
            let mut index = 0usize;
            for k in 0..16 {
                let mut acc = 0.0;
                for i in 0..16 {
                    acc += (sample[2 * i] + sample[2 * i + 1]) * cos[index];
                    index += 1;
                }
                sum[k] = acc;
            }
            for k in 0..16 {
                let mut acc = 0.0;
                for i in 0..16 {
                    if i > 0 {
                        acc += (sample[2 * i] + sample[2 * i - 1]) * cos[index];
                    } else {
                        acc += sample[0] * cos[index];
                    }
                    index += 1;
                }
                diff[k] = acc;
            }
            for k in 0..16 {
                self.x[k] = cos[index] * (sum[k] + diff[k]);
                index += 1;
            }
            for k in 0..16 {
                self.x[SUBBANDS - k - 1] = cos[index] * (sum[k] - diff[k]);
                index += 1;
            }
            for i in 0..SUBBANDS {
                let k = SUBBANDS - 1 - i;
                let mut acc = 0.0;
                let mut j = 0usize;
                while j < 512 {
                    acc += self.coeff[i + j] * (self.x[i + j] - self.x[j + k]);
                    j += 64;
                }
                self.z[i] += acc;
            }
            for i in 0..SUBBANDS {
                let k = SUBBANDS - 1 - i;
                let mut acc = 0.0;
                let mut j = 0usize;
                while j < 512 {
                    acc += self.coeff[SUBBANDS + i + j] * (-self.x[i + j] - self.x[j + k]);
                    j += 64;
                }
                self.z[SUBBANDS + i] += acc;
            }
            for value in self.z.iter().take(SUBBANDS) {
                out.push(value * FILTER_SCALE);
            }
            for i in (SUBBANDS..512).rev() {
                self.x[i] = self.x[i - SUBBANDS];
            }
            for i in 0..SUBBANDS {
                self.z[i] = self.z[i + SUBBANDS];
                self.z[i + SUBBANDS] = 0.0;
            }
        }
    }
}

/// Interpolate the low frequency effects channel (clause C.2.6).
///
/// The decimated samples are spread over the samples of the frame by the
/// interpolation filter of table D.8.
///
/// The reference decoders hold this channel in a 23 bit fixed point format,
/// where the full scale is 2^23.  A 16 bit sample is 2^8 times smaller, so
/// the interpolated channel is scaled down by that factor.
fn interpolate_lfe(samples: &[f64], lff: u32, history: &mut Vec<f64>, out: &mut Vec<i16>) {
    let factor = if lff == 1 { 128 } else { 64 };
    let column = if lff == 1 { 3 } else { 2 };
    let taps = 512 / factor;
    // The filter reaches back over the samples of the last subframe.
    let mut window = history.clone();
    window.extend_from_slice(samples);
    let offset = history.len();
    for index in 0..samples.len() {
        for k in 0..factor {
            let mut acc = 0.0;
            for j in 0..taps {
                // The filter reaches back over the samples of the last
                // subframe; the ones before the start of the stream are
                // silent.
                let value = match (offset + index).checked_sub(j) {
                    Some(position) if position < window.len() => window[position],
                    _ => 0.0,
                };
                acc += value * dts_tables::FIR32[k + j * factor][column] as f64;
            }
            out.push(to_pcm16(acc / 256.0));
        }
    }
    // Keep the samples the filter of the next subframe reaches back over.
    let keep = taps.min(window.len());
    history.clear();
    history.extend_from_slice(&window[window.len() - keep..]);
}

/// Decode one DTS core frame into the subband samples of its channels.
///
/// The samples of the low frequency channel are appended to the plane of that
/// channel, since the filter of clause C.2.6 reaches back over the samples
/// of the last subframe and cannot run beside the other channels.
fn dequantize_frame(
    reader: &mut BitReader<'_>,
    frame: &FrameHeader,
    coding: &CodingHeader,
    state: &mut DecoderState,
    lfe_plane: &mut Vec<i16>,
) -> Result<FrameSound, String> {
    let channels = coding.channels;
    // The blocks of the frame header count the subband samples of the frame;
    // every subband sample becomes 32 PCM samples of the channel.
    let total = frame.blocks as usize;
    let mut samples: Vec<Vec<Vec<f64>>> = vec![vec![vec![0.0; total]; SUBBANDS]; channels];
    let lossless = frame.rate == 0x1f;
    let mut sample_cursor = 0usize;
    let lfe_start = lfe_plane.len();
    if !frame.hflag {
        state.adpcm_history = [[[0.0; 4]; SUBBANDS]; MAX_CHANNELS];
    }

    for subframe in 0..coding.subframes {
        let history_before_subframe = state.adpcm_history;
        let side = parse_side_info(reader, coding, frame)?;
        if side.psc > 0 && subframe + 1 != coding.subframes {
            return Err("DTS: a partial subsubframe must end the termination frame".into());
        }
        let subframe_samples = if side.psc > 0 {
            (side.ssc - 1) * SUBSUBFRAME_SAMPLES + side.psc
        } else {
            side.ssc * SUBSUBFRAME_SAMPLES
        };
        let base = sample_cursor;
        sample_cursor = sample_cursor
            .checked_add(subframe_samples)
            .ok_or("DTS: the frame sample count overflows")?;
        if sample_cursor > total {
            return Err(format!(
                "DTS: subframe samples exceed the frame's {total} sample blocks"
            ));
        }

        // The high frequency subbands are coded with a vector quantizer whose
        // code book the specification does not publish, so they stay silent.
        for channel in 0..channels {
            for _band in coding.vqsub[channel]..coding.subs[channel] {
                let _vq = reader.get(10);
            }
        }

        // The low frequency effects channel is coded at a lower rate.
        let mut lfe_dec = Vec::new();
        if frame.lff > 0 {
            let count = 2 * frame.lff as usize * side.ssc;
            for _ in 0..count {
                lfe_dec.push(reader.sign(8) as f64);
            }
            let index = reader.get(8) as i32;
            let scale = rms7(index) * 0.035;
            for value in lfe_dec.iter_mut() {
                *value = (*value * scale).clamp(-FULL_SCALE, FULL_SCALE);
            }
        }

        for subsubframe in 0..side.ssc {
            let sample_count = if side.psc > 0 && subsubframe + 1 == side.ssc {
                side.psc
            } else {
                SUBSUBFRAME_SAMPLES
            };
            for channel in 0..channels {
                for band in 0..coding.vqsub[channel] {
                    let abits = side.abits[channel][band];
                    let group = coding.sel[channel][abits.saturating_sub(1) as usize];
                    let quantizers = decode_quantizers(abits, group, sample_count, reader)?;
                    let mut transient = side.tmode[channel][band];
                    if transient == 0 {
                        transient = side.ssc as u32;
                    }
                    let scale = if subsubframe < transient as usize {
                        side.scales[channel][band]
                    } else {
                        side.scale2[channel][band]
                    };
                    let factor = step_size(abits, lossless)
                        * scale
                        * coding.adj[channel][abits.saturating_sub(1) as usize];
                    for m in 0..sample_count {
                        let index = base + subsubframe * SUBSUBFRAME_SAMPLES + m;
                        let residual = factor * quantizers[m] as f64;
                        let predictor =
                            side.pmode[channel][band].then_some(side.pvq[channel][band]);
                        let value = inverse_adpcm_sample(
                            residual,
                            predictor,
                            &mut state.adpcm_history[channel][band],
                        );
                        // The samples of a subband are held in a range where
                        // the full scale is 2^23, so a sample that reaches
                        // beyond it saturates.
                        samples[channel][band][index] = value.clamp(-FULL_SCALE, FULL_SCALE);
                    }
                }
            }
            if subsubframe == side.ssc - 1 || frame.aspf {
                let dsync = reader.get(16);
                if dsync != 0xffff {
                    return Err(format!(
                        "DTS: bad DSYNC word {dsync:04x} in subframe {subframe}"
                    ));
                }
            }
        }

        // Joint intensity coding (clause C.2.3).
        for channel in 0..channels {
            if coding.joinx[channel] > 0 {
                let source = coding.joinx[channel] - 1;
                for band in coding.subs[channel]..coding.subs[source] {
                    for index in base..(base + subframe_samples).min(total) {
                        samples[channel][band][index] =
                            side.join_scales[channel][band] * samples[source][band][index];
                    }
                }
            }
        }

        // The next subframe's predictor starts from the reconstructed
        // subbands after joint coding. During audio unpacking the predictor
        // history above follows the coded residuals, so copy the final
        // subframe samples back into it here. Sum/difference is a later
        // output transform and stays outside the predictor history.
        for channel in 0..channels {
            for band in 0..SUBBANDS {
                let mut history = history_before_subframe[channel][band];
                for index in base..base + subframe_samples {
                    history.copy_within(0..3, 1);
                    history[0] = samples[channel][band][index];
                }
                state.adpcm_history[channel][band] = history;
            }
        }
        for channel in channels..MAX_CHANNELS {
            state.adpcm_history[channel] = [[0.0; 4]; SUBBANDS];
        }

        // Sum and difference decoding (clause C.2.4).
        let (front, surround) = AMODE_PAIRS[(frame.amode as usize).min(15)];
        if frame.sumf || frame.amode == 3 {
            if let Some((left, right)) = front {
                sum_difference(&mut samples, left, right, base, base + subframe_samples);
            }
        }
        if frame.sums {
            if let Some((left, right)) = surround {
                sum_difference(&mut samples, left, right, base, base + subframe_samples);
            }
        }

        if frame.lff > 0 {
            interpolate_lfe(&lfe_dec, frame.lff, &mut state.lfe_history, lfe_plane);
        }
    }

    if sample_cursor != total {
        return Err(format!(
            "DTS: subframes carry {sample_cursor} subband samples, but the frame declares {total}"
        ));
    }

    // The optional information of clause 5.6 follows the audio data.  Its
    // checksum is extracted but not tested, because the specification says
    // that the test shall not be applied.
    read_optional_information(reader, frame)?;

    if frame.lff > 0 {
        let expected = total * SUBBANDS;
        let end = lfe_plane.len();
        let generated = end.saturating_sub(lfe_start);
        if generated > expected {
            lfe_plane.truncate(lfe_start + expected);
        } else if generated < expected {
            let fill = lfe_plane.last().copied().unwrap_or(0);
            lfe_plane.resize(lfe_start + expected, fill);
        }
        if frame.pad_samples > 0 && expected > frame.pad_samples {
            let pad_start = lfe_start + expected - frame.pad_samples;
            let fill = lfe_plane[pad_start - 1];
            lfe_plane[pad_start..lfe_start + expected].fill(fill);
        }
    }

    // The number of active subbands of a jointly coded channel follows the
    // source channel (clause C.2.5).
    let mut bands = coding.subs;
    for channel in 0..channels {
        if coding.joinx[channel] > 0 {
            let source = coding.joinx[channel] - 1;
            bands[channel] = bands[channel].max(coding.subs[source]);
        }
    }

    Ok(FrameSound {
        samples,
        bands: bands.to_vec(),
        total,
        perfect: frame.filts,
        pad_samples: frame.pad_samples,
    })
}

/// Reconstruct one subband sample with the active four-tap ADPCM predictor.
///
/// PVQ entries are signed Q13 coefficients. Predictor history is maintained
/// even while prediction is inactive, so a later frame with HFLAG set can
/// resume from the samples actually reconstructed by the decoder.
fn inverse_adpcm_sample(residual: f64, pvq: Option<u16>, history: &mut [f64; 4]) -> f64 {
    let sample = if let Some(index) = pvq {
        let coefficients = dts_adpcm_tables::ADPCM_VQ_Q13[index as usize];
        residual
            + coefficients
                .iter()
                .zip(history.iter())
                .map(|(coefficient, previous)| f64::from(*coefficient) * *previous / 8192.0)
                .sum::<f64>()
    } else {
        residual
    }
    .clamp(-FULL_SCALE, FULL_SCALE - 1.0);
    history.copy_within(0..3, 1);
    history[0] = sample;
    sample
}

/// Read the optional information that follows the audio data (clause 5.6).
///
/// The information carries a time stamp, the auxiliary data of the frame and
/// the checksum of the audio data.  The specification does not apply the
/// checksum test to the core, so the word is extracted and dropped.
fn read_optional_information(
    reader: &mut BitReader<'_>,
    frame: &FrameHeader,
) -> Result<(), String> {
    if frame.timef {
        let _times = reader.get(32);
    }
    let count = if frame.auxf { reader.get(6) } else { 0 };
    // The auxiliary data starts at a byte boundary.
    let _padding = reader.align();
    for _ in 0..count {
        let _aux = reader.get(8);
    }
    if frame.cpf && frame.dynf {
        let _ocrc = reader.get(16);
    }
    Ok(())
}

/// Reconstruct the samples of one channel from its subband samples.
///
/// The filter bank of clause C.2.5 turns the samples of the subbands into
/// the samples of the channel.  Every channel owns a filter bank of its own,
/// so the channels are reconstructed beside each other.
fn synthesize(bank: &mut FilterBank, samples: &[Vec<f64>], bands: usize, total: usize) -> Vec<i16> {
    let mut input: Vec<Vec<f64>> = Vec::with_capacity(total);
    for index in 0..total {
        let mut sample = vec![0.0f64; SUBBANDS];
        for band in 0..bands {
            sample[band] = samples[band][index];
        }
        input.push(sample);
    }
    let mut out = Vec::with_capacity(total * SUBBANDS);
    bank.interpolate(&input, &mut out);
    out.into_iter().map(to_pcm16).collect()
}

/// Decode a sum and difference coded pair of channels.
fn sum_difference(
    samples: &mut [Vec<Vec<f64>>],
    left: usize,
    right: usize,
    base: usize,
    total: usize,
) {
    if right >= samples.len() {
        return;
    }
    for band in 0..SUBBANDS {
        for index in base..total {
            let a = samples[left][band][index];
            let b = samples[right][band][index];
            samples[left][band][index] = a + b;
            samples[right][band][index] = a - b;
        }
    }
}

/// True when the data starts with the sync word of a DTS core frame.
pub fn looks_like_dts(data: &[u8]) -> bool {
    data.len() >= 4 && u32::from_be_bytes([data[0], data[1], data[2], data[3]]) == SYNC_WORD
}

/// Read the header of the DTS core frame that starts the data.
pub fn parse_frame_header(frame: &[u8]) -> Option<DtsFrameInfo> {
    let mut reader = BitReader::new(frame);
    let header = read_frame_header(&mut reader).ok()?;
    Some(DtsFrameInfo {
        frame_type: header.frame_type,
        frame_bytes: header.frame_bytes,
        blocks: header.blocks,
        channels: AMODE_CHANNELS[(header.amode as usize).min(15)],
        sample_rate: header.sample_rate,
        amode: header.amode,
        has_lfe: header.lff > 0,
        has_checksum: header.cpf,
    })
}

/// The sound of a decoded DTS core stream.
#[derive(Debug, Clone)]
pub struct DtsPcm {
    /// The rate the sound was recorded at.
    pub sample_rate: u32,
    /// The number of channels.
    pub channels: usize,
    /// The planes of the channels, the low frequency effects channel last.
    pub planes: Vec<Vec<i16>>,
    /// The channel arrangement of the core frames.
    pub amode: u32,
}

impl DtsPcm {
    /// The speakers of the decoded channels.
    pub fn speakers(&self) -> Vec<&'static str> {
        speakers(self.amode, self.planes.len() > primary_channels(self.amode))
    }

    /// The speakers of the decoded channels in the order a WAVE file holds them.
    pub fn wave_speakers(&self) -> Vec<&'static str> {
        let has_lfe = self.planes.len() > primary_channels(self.amode);
        let names = speakers(self.amode, has_lfe);
        wave_order(self.amode, has_lfe)
            .into_iter()
            .map(|index| names.get(index).copied().unwrap_or("C"))
            .collect()
    }

    /// The WAVE channel mask of the decoded channels.
    ///
    /// An arrangement the standard mask does not name reports zero.
    pub fn wave_channel_mask(&self) -> u16 {
        wave_channel_mask(self.amode, self.planes.len() > primary_channels(self.amode))
    }

    /// The planes of the channels in the order a WAVE file holds them.
    pub fn into_wave(self) -> Self {
        let has_lfe = self.planes.len() > primary_channels(self.amode);
        let order = wave_order(self.amode, has_lfe);
        let mut planes = Vec::with_capacity(self.planes.len());
        for channel in order {
            match self.planes.get(channel) {
                Some(plane) => planes.push(plane.clone()),
                None => planes.push(Vec::new()),
            }
        }
        DtsPcm {
            sample_rate: self.sample_rate,
            channels: planes.len(),
            planes,
            amode: self.amode,
        }
    }
}

/// The number of primary channels of a channel arrangement (table 5-4).
fn primary_channels(amode: u32) -> usize {
    AMODE_CHANNELS[(amode as usize).min(15)]
}

/// How a DTS core stream is treated while it plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtsPlaybackMode {
    /// Decode the core stream into sound.
    Decode,
    /// Keep the original stream and report what it carries.
    Passthrough,
}

impl DtsPlaybackMode {
    /// The mode a name stands for.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "decode" => Some(Self::Decode),
            "passthrough" => Some(Self::Passthrough),
            _ => None,
        }
    }

    /// The name of the mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Passthrough => "passthrough",
        }
    }
}

impl Default for DtsPlaybackMode {
    fn default() -> Self {
        Self::Decode
    }
}

/// The configuration of the DTS core decoder while a program runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DtsPlaybackConfig {
    /// Whether the core stream is decoded or passed through.
    pub mode: DtsPlaybackMode,
    /// The number of channels the decoded sound carries.  Zero keeps the
    /// arrangement of the stream.
    pub channels: usize,
}

impl Default for DtsPlaybackConfig {
    fn default() -> Self {
        Self {
            mode: DtsPlaybackMode::Decode,
            channels: 0,
        }
    }
}

/// The configuration cell the running program shares.
fn shared_playback_config_cell() -> &'static Mutex<DtsPlaybackConfig> {
    static CONFIG: OnceLock<Mutex<DtsPlaybackConfig>> = OnceLock::new();
    CONFIG.get_or_init(|| Mutex::new(DtsPlaybackConfig::default()))
}

/// The DTS configuration the process is running under.
///
/// The settings registry owns the saved value; this holds the one the running
/// program applies, so the playback engine and the operation read the same
/// settings.
pub fn shared_playback_config() -> DtsPlaybackConfig {
    *shared_playback_config_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Replace the DTS configuration the process runs under and return the
/// configuration that was in force.
pub fn set_shared_playback_config(config: DtsPlaybackConfig) -> DtsPlaybackConfig {
    let mut cell = shared_playback_config_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *cell, config)
}

/// Mix the decoded planes down to the requested number of channels.
///
/// A request of zero keeps the arrangement of the stream.  Mono mixes every
/// channel that is not the low frequency channel, stereo keeps the front
/// channels and folds the surrounds into them, and six channels keep the
/// surround arrangement.
pub fn downmix(
    planes: &[Vec<i16>],
    speakers: &[&str],
    channels: usize,
) -> Result<Vec<Vec<i16>>, String> {
    if channels == 0 || channels == planes.len() {
        return Ok(planes.to_vec());
    }
    let frames = planes.first().map_or(0, Vec::len);
    match channels {
        1 => {
            let sources: Vec<(usize, f64)> = (0..planes.len())
                .filter(|index| speakers.get(*index) != Some(&"Lfe"))
                .map(|index| (index, 1.0))
                .collect();
            let share = 1.0 / sources.len().max(1) as f64;
            let equal: Vec<(usize, f64)> =
                sources.iter().map(|(index, _)| (*index, share)).collect();
            Ok(vec![mix_planes(planes, &equal)])
        }
        2 => {
            let left = [
                ("L", 1.0),
                ("Cl", 1.0),
                ("C", 0.7071),
                ("Ls", 0.7071),
                ("Ls1", 0.7071),
                ("Ls2", 0.7071),
                ("Cf", 0.7071),
                ("Lr", 0.5),
                ("Ov", 0.5),
            ];
            let right = [
                ("R", 1.0),
                ("Cr", 1.0),
                ("C", 0.7071),
                ("Rs", 0.7071),
                ("Rs1", 0.7071),
                ("Rs2", 0.7071),
                ("Cf", 0.7071),
                ("Rr", 0.5),
                ("Ov", 0.5),
            ];
            let mut left_sources: Vec<(usize, f64)> = Vec::new();
            let mut right_sources: Vec<(usize, f64)> = Vec::new();
            for (name, gain) in left {
                if let Some(index) = plane_of(speakers, &[name]) {
                    left_sources.push((index, gain));
                }
            }
            for (name, gain) in right {
                if let Some(index) = plane_of(speakers, &[name]) {
                    right_sources.push((index, gain));
                }
            }
            // A stream that carries no front channels plays through its
            // centre channel.
            if left_sources.is_empty() || right_sources.is_empty() {
                if let Some(centre) = plane_of(speakers, &["C"]) {
                    if left_sources.is_empty() {
                        left_sources.push((centre, 0.7071));
                    }
                    if right_sources.is_empty() {
                        right_sources.push((centre, 0.7071));
                    }
                }
            }
            Ok(vec![
                mix_planes(planes, &left_sources),
                mix_planes(planes, &right_sources),
            ])
        }
        6 => {
            let layout = ["L", "R", "C", "Lfe", "Ls", "Rs"];
            let mut out = Vec::with_capacity(6);
            for name in layout {
                let index = plane_of(speakers, &[name]);
                match index {
                    Some(index) => out.push(planes[index].clone()),
                    None => out.push(vec![0i16; frames]),
                }
            }
            Ok(out)
        }
        other => Err(format!(
            "DTS: cannot mix to {other} channels (expected 0, 1, 2 or 6)"
        )),
    }
}

/// The plane of a speaker.
fn plane_of(speakers: &[&str], names: &[&str]) -> Option<usize> {
    names
        .iter()
        .find_map(|name| speakers.iter().position(|speaker| speaker == name))
}

/// Mix the given planes into one, with a gain for each source.
fn mix_planes(planes: &[Vec<i16>], sources: &[(usize, f64)]) -> Vec<i16> {
    let frames = planes.first().map_or(0, Vec::len);
    let mut out = vec![0i16; frames];
    for (index, gain) in sources {
        let Some(plane) = planes.get(*index) else {
            continue;
        };
        for (position, sample) in out.iter_mut().enumerate() {
            let value = f64::from(plane.get(position).copied().unwrap_or_default());
            *sample = clamp_sample(f64::from(*sample) + value * gain);
        }
    }
    out
}

/// Keep a mixed sample inside the range of a 16 bit sample.
fn clamp_sample(value: f64) -> i16 {
    value.round().clamp(-32768.0, 32767.0) as i16
}

/// What a DTS core stream carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DtsStreamInfo {
    /// The number of core frames in the stream.
    pub frames: usize,
    /// The rate the core audio was recorded at.
    pub sample_rate: u32,
    /// The number of primary channels of the core frames.
    pub channels: usize,
    /// The channel arrangement of the core frames.
    pub amode: u32,
    /// Whether the core frames carry a low frequency effects channel.
    pub has_lfe: bool,
    /// The extension the core frames announce.
    pub extension: DtsExtension,
    /// Whether an extension substream follows the core frames.
    pub has_extension_substream: bool,
    /// The header of the extension substream that follows the core frames.
    pub extension_header: Option<DtsExtensionHeader>,
    /// The number of bytes that follow the last core frame.
    pub extension_bytes: usize,
    /// The number of PCM sample blocks of a frame.
    pub blocks: u32,
    /// Whether the core frames carry the optional checksum words.
    pub core_crc: bool,
    /// The number of bytes that follow the last core frame and that do not
    /// form an extension substream, such as the rest of a truncated frame.
    pub truncated_bytes: usize,
}

/// The header of an extension substream.
///
/// The extension substreams of DTS-HD carry a header of their own, whose
/// checksum is the only checksum of a DTS stream that the specification
/// applies a test to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DtsExtensionHeader {
    /// The index of the extension substream.
    pub index: u8,
    /// Whether the header names a wide frame.
    pub wide: bool,
    /// The number of bytes of the header.
    pub header_bytes: usize,
    /// The number of bytes of the frame.
    pub frame_bytes: usize,
    /// Whether the checksum of the header matches.
    pub crc_ok: bool,
}

/// Read the header of an extension substream.
///
/// The checksum of the header covers the bytes from the index of the
/// extension to the end of the header, the stored word included, so a header
/// whose checksum does not match is reported as broken.
pub fn parse_extension_header(data: &[u8]) -> Result<DtsExtensionHeader, String> {
    if data.len() < 8 {
        return Err("DTS: the extension substream is too short for its header".into());
    }
    let mut reader = BitReader::new(data);
    let sync = reader.get(32);
    if sync != EXTENSION_SYNC_WORD {
        return Err(format!("DTS: bad extension sync word {sync:08x}"));
    }
    let _user = reader.get(8);
    let index = reader.get(2) as u8;
    let wide = reader.get(1) == 1;
    let header_bytes = reader.get(if wide { 12 } else { 8 }) as usize + 1;
    let frame_bytes = reader.get(if wide { 20 } else { 16 }) as usize + 1;
    if header_bytes > data.len() {
        return Err(format!(
            "DTS: the extension header names {header_bytes} bytes, the substream carries {}",
            data.len()
        ));
    }
    if frame_bytes < header_bytes {
        return Err(format!(
            "DTS: the extension frame of {frame_bytes} bytes is shorter than its header"
        ));
    }
    let crc_ok = crc16(&data[5..header_bytes]) == 0;
    Ok(DtsExtensionHeader {
        index,
        wide,
        header_bytes,
        frame_bytes,
        crc_ok,
    })
}

/// Read what a DTS core stream carries without decoding its audio.
///
/// The extension substream of DTS-HD and of DTS-ES is not part of the core,
/// so the bytes that follow the core frames are reported rather than decoded.
pub fn inspect_stream(stream: &[u8]) -> Result<DtsStreamInfo, String> {
    let mut frames = 0usize;
    let mut sample_rate = 0u32;
    let mut amode = 0u32;
    let mut has_lfe = false;
    let mut blocks = 0u32;
    let mut core_crc = false;
    let mut extension = DtsExtension::None;
    let mut has_extension_substream = false;
    let mut offset = 0usize;
    while let Some(sync) = find_sync(&stream[offset..]) {
        let start = offset + sync;
        let mut reader = BitReader::new(&stream[start..]);
        let header = match read_frame_header(&mut reader) {
            Ok(header) => header,
            Err(_) => {
                offset = start + 1;
                continue;
            }
        };
        if stream.len() - start < header.frame_bytes {
            break;
        }
        if frames == 0 {
            sample_rate = header.sample_rate;
            amode = header.amode;
            has_lfe = header.lff > 0;
            blocks = header.blocks;
            core_crc = header.cpf;
            extension = DtsExtension::from_id(header.ext_audio_id);
            has_extension_substream = header.ext_audio;
        }
        frames += 1;
        offset = start + header.frame_bytes;
    }
    if frames == 0 {
        // A stream that carries no core frame holds nothing this decoder can
        // read, so the reason is named.
        if stream.len() >= 4
            && u32::from_be_bytes([stream[0], stream[1], stream[2], stream[3]])
                == EXTENSION_SYNC_WORD
        {
            return Err(
                "DTS: the stream carries an extension substream of DTS-HD and no core frame".into(),
            );
        }
        return Err("DTS: no core frames found in the stream".into());
    }
    let extension_header = parse_extension_header(&stream[offset..]).ok();
    let trailing = stream.len() - offset;
    Ok(DtsStreamInfo {
        frames,
        sample_rate,
        channels: primary_channels(amode),
        amode,
        has_lfe,
        extension,
        has_extension_substream,
        extension_header,
        extension_bytes: trailing,
        blocks,
        core_crc,
        // The bytes that follow the last core frame are an extension
        // substream or the rest of a frame that was cut short.
        truncated_bytes: if extension_header.is_some() {
            0
        } else {
            trailing
        },
    })
}

/// The core frames of a buffer.
#[derive(Debug, Clone, Default)]
pub struct DtsSyncFrames {
    /// The frames of the buffer.
    pub frames: Vec<Vec<u8>>,
    /// The number of bytes the frames cover.
    pub consumed: usize,
}

/// Split a buffer into the DTS core frames it holds.
///
/// The bytes that do not belong to a frame are left out, so a caller can
/// tell a core stream from a container that carries one.
pub fn split_syncframes(buffer: &[u8]) -> DtsSyncFrames {
    let mut out = DtsSyncFrames::default();
    let mut offset = 0usize;
    while let Some(sync) = find_sync(&buffer[offset..]) {
        let start = offset + sync;
        let mut reader = BitReader::new(&buffer[start..]);
        let header = match read_frame_header(&mut reader) {
            Ok(header) => header,
            Err(_) => {
                offset = start + 1;
                continue;
            }
        };
        if buffer.len() - start < header.frame_bytes {
            break;
        }
        out.frames
            .push(buffer[start..start + header.frame_bytes].to_vec());
        offset = start + header.frame_bytes;
    }
    out.consumed = offset;
    out
}

/// Decode a DTS core elementary stream into sound.
///
/// The channels are reconstructed with the number of workers the resource
/// policy of the host allows.
pub fn decode_pcm(stream: &[u8]) -> Result<DtsPcm, String> {
    decode_pcm_with_workers(stream, 0)
}

/// Decode a DTS core elementary stream into sound with a number of workers.
///
/// A count of zero leaves the choice to the resource policy of the host.
pub fn decode_pcm_with_workers(stream: &[u8], requested: usize) -> Result<DtsPcm, String> {
    let mut decoder = DtsStreamDecoder::with_workers(requested);
    decoder.decode_chunk_planes(stream)?;
    let mut planes = decoder.collect_planes();
    if !decoder.lfe_plane.is_empty() {
        planes.push(std::mem::take(&mut decoder.lfe_plane));
    }
    Ok(DtsPcm {
        sample_rate: decoder.sample_rate.unwrap_or(0),
        channels: planes.len(),
        planes,
        amode: decoder.amode.unwrap_or(0),
    })
}

/// A message that the workers of the reconstruction receive.
enum WorkerMessage {
    /// A frame whose subband samples are ready to be reconstructed.
    Frame(Arc<FrameSound>),
    /// Hand the samples of the channels back to the caller.
    Flush(Sender<Vec<Vec<i16>>>),
    /// Stop the worker.
    Stop,
}

/// The workers that reconstruct the channels of the core frames.
///
/// Every channel owns a filter bank of its own and the filter bank of a
/// channel reaches back over the samples of the last frame, so the channels
/// are reconstructed beside each other and the frames follow each other.
struct ChannelWorkers {
    /// The messages that every worker receives.
    senders: Vec<SyncSender<WorkerMessage>>,
    /// The threads of the workers.
    handles: Vec<JoinHandle<()>>,
    /// The number of channels of the stream.
    channels: usize,
    /// The number of workers that reconstruct the channels.
    workers: usize,
}

impl ChannelWorkers {
    /// Start the workers that reconstruct the channels of a stream.
    fn new(channels: usize, requested: usize) -> Result<Self, String> {
        let workers = resolve_workers(requested, channels);
        let mut senders = Vec::new();
        senders
            .try_reserve_exact(workers)
            .map_err(|error| format!("DTS: cannot allocate {workers} worker queues: {error}"))?;
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(workers)
            .map_err(|error| format!("DTS: cannot allocate {workers} worker handles: {error}"))?;
        for index in 0..workers {
            let (sender, messages) = std::sync::mpsc::sync_channel::<WorkerMessage>(2);
            // The channels are shared out over the workers, so that every
            // worker holds a block of the channels of the stream. An explicit
            // count may exceed the number of channels, leaving some workers
            // without a channel while preserving the requested count.
            let channels_per_worker = channels / workers;
            let remainder = channels % workers;
            let first = index * channels_per_worker + index.min(remainder);
            let count = channels_per_worker + usize::from(index < remainder);
            let handle = std::thread::Builder::new()
                .name(format!("dts-channel-{index}"))
                .spawn(move || run_worker(messages, first, count))
                .map_err(|error| format!("DTS: the worker cannot start: {error}"))?;
            senders.push(sender);
            handles.push(handle);
        }
        Ok(Self {
            senders,
            handles,
            channels,
            workers,
        })
    }

    /// Hand a frame to the workers.
    fn push(&self, frame: Arc<FrameSound>) -> Result<(), String> {
        for sender in &self.senders {
            sender
                .send(WorkerMessage::Frame(frame.clone()))
                .map_err(|_| "DTS: the worker stopped".to_owned())?;
        }
        Ok(())
    }

    /// Take the samples that the workers reconstructed since the last call.
    fn take(&self) -> Result<Vec<Vec<i16>>, String> {
        let mut planes = Vec::with_capacity(self.channels);
        for sender in &self.senders {
            let (answer, reply) = channel();
            sender
                .send(WorkerMessage::Flush(answer))
                .map_err(|_| "DTS: the worker stopped".to_owned())?;
            let samples = reply
                .recv()
                .map_err(|_| "DTS: the worker stopped".to_owned())?;
            planes.extend(samples);
        }
        Ok(planes)
    }
}

impl Drop for ChannelWorkers {
    fn drop(&mut self) {
        for sender in &self.senders {
            let _ = sender.send(WorkerMessage::Stop);
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// The number of workers that reconstruct the channels of a stream.
///
/// An explicit count is kept exactly as requested. A count of zero follows
/// the host resource policy and is assigned across the independent channels.
pub fn resolve_workers(requested: usize, channels: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    // The topology of the pipeline carries the resource mode of the host, so
    // the path is taken through the library itself: the module travels into
    // harnesses that compile it beside the library.
    let topology = disc_library::media_pipeline::active_topology(false);
    topology.resolve_workers(0, channels.max(1)).max(1)
}

/// Reconstruct the channels of the frames that a worker receives.
fn run_worker(messages: Receiver<WorkerMessage>, first: usize, count: usize) {
    let mut banks: Vec<FilterBank> = (0..count).map(|_| FilterBank::new(false)).collect();
    let mut planes: Vec<Vec<i16>> = vec![Vec::new(); count];
    let mut perfect = false;
    while let Ok(message) = messages.recv() {
        match message {
            WorkerMessage::Frame(frame) => {
                if perfect != frame.perfect {
                    for bank in banks.iter_mut() {
                        bank.set_perfect(frame.perfect);
                    }
                    perfect = frame.perfect;
                }
                for index in 0..count {
                    let channel = first + index;
                    let samples = synthesize(
                        &mut banks[index],
                        &frame.samples[channel],
                        frame.bands[channel],
                        frame.total,
                    );
                    if frame.pad_samples > 0 && samples.len() > frame.pad_samples {
                        let valid = samples.len() - frame.pad_samples;
                        let fill = samples[valid - 1];
                        planes[index].extend_from_slice(&samples[..valid]);
                        planes[index].extend(std::iter::repeat_n(fill, frame.pad_samples));
                    } else {
                        planes[index].extend_from_slice(&samples);
                    }
                }
            }
            WorkerMessage::Flush(reply) => {
                let _ = reply.send(std::mem::take(&mut planes));
                planes = vec![Vec::new(); count];
            }
            WorkerMessage::Stop => break,
        }
    }
}

/// A streaming DTS core decoder.
pub struct DtsStreamDecoder {
    /// The bytes that hold no complete frame yet.
    pending: Vec<u8>,
    /// The workers that reconstruct the channels of the frames.
    workers: Option<ChannelWorkers>,
    /// The samples of the channels that were reconstructed but not taken yet.
    collected: Vec<Vec<i16>>,
    /// The decoded samples of the low frequency effects channel.
    lfe_plane: Vec<i16>,
    /// The state of the reconstruction.
    state: DecoderState,
    /// The rate of the stream, once the first frame was read.
    sample_rate: Option<u32>,
    /// The number of channels of the stream, once the first frame was read.
    channels: Option<usize>,
    /// The channel arrangement of the stream, once the first frame was read.
    amode: Option<u32>,
    /// Whether the stream carries a low frequency effects channel, once the
    /// first frame was read.
    has_lfe: Option<bool>,
    /// The number of core frames that were read from the stream.
    frames: usize,
    /// The number of bytes that were read from the stream.
    bytes_consumed: u64,
    /// The number of workers the caller asked for, where zero leaves the
    /// choice to the resource policy of the host.
    requested_workers: usize,
}

impl Default for DtsStreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl DtsStreamDecoder {
    pub fn new() -> Self {
        Self::with_workers(0)
    }

    /// A decoder that reconstructs the channels with a number of workers.
    ///
    /// A count of zero leaves the choice to the resource policy of the host.
    pub fn with_workers(requested: usize) -> Self {
        Self {
            pending: Vec::new(),
            workers: None,
            collected: Vec::new(),
            lfe_plane: Vec::new(),
            state: DecoderState::new(),
            sample_rate: None,
            channels: None,
            amode: None,
            has_lfe: None,
            frames: 0,
            bytes_consumed: 0,
            requested_workers: requested,
        }
    }

    /// The number of workers that reconstruct the channels of the stream.
    ///
    /// The count is known once the first frame of the stream was read.
    pub fn workers(&self) -> usize {
        self.workers.as_ref().map_or(0, |workers| workers.workers)
    }

    pub fn sample_rate(&self) -> Option<u32> {
        self.sample_rate
    }

    pub fn channels(&self) -> Option<usize> {
        self.channels
    }

    /// The channel arrangement of the stream, once the first frame was read.
    pub fn amode(&self) -> Option<u32> {
        self.amode
    }

    /// The number of core frames that were read from the stream.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// The speakers of the decoded channels.
    pub fn speakers(&self) -> Vec<&'static str> {
        let Some(amode) = self.amode else {
            return Vec::new();
        };
        speakers(amode, self.has_lfe())
    }

    /// The speakers of the decoded channels in the order a WAVE file holds
    /// them.
    pub fn wave_speakers(&self) -> Vec<&'static str> {
        let Some(amode) = self.amode else {
            return Vec::new();
        };
        let has_lfe = self.has_lfe();
        let names = speakers(amode, has_lfe);
        wave_order(amode, has_lfe)
            .into_iter()
            .map(|index| names.get(index).copied().unwrap_or("C"))
            .collect()
    }

    /// The WAVE channel mask of the decoded channels.
    pub fn wave_channel_mask(&self) -> u16 {
        let Some(amode) = self.amode else {
            return 0;
        };
        wave_channel_mask(amode, self.has_lfe())
    }

    /// Whether the stream carries a low frequency effects channel.
    fn has_lfe(&self) -> bool {
        self.has_lfe.unwrap_or(false)
    }

    /// Push compressed DTS bytes and append all newly decoded samples to the
    /// planes of the channels.
    ///
    /// The planes hold every sample that was decoded since the last call to
    /// `take_wave_planes`, so a caller can hand the sound over in one piece.
    pub fn decode_chunk_planes(&mut self, chunk: &[u8]) -> Result<(), String> {
        self.pending.extend_from_slice(chunk);
        let mut offset = 0usize;
        while let Some(sync) = find_sync(&self.pending[offset..]) {
            let start = offset + sync;
            let mut reader = BitReader::new(&self.pending[start..]);
            let header = match read_frame_header(&mut reader) {
                Ok(header) => header,
                Err(_) => {
                    offset = start + 1;
                    continue;
                }
            };
            if self.pending.len() - start < header.frame_bytes {
                break;
            }
            let frame = self.pending[start..start + header.frame_bytes].to_vec();
            let mut reader = BitReader::new(&frame);
            let header = read_frame_header(&mut reader)?;
            let coding = parse_coding_header(&mut reader, header.cpf, &header)?;
            if self.sample_rate.is_none() {
                self.sample_rate = Some(header.sample_rate);
                self.channels = Some(coding.channels + usize::from(header.lff > 0));
                self.amode = Some(header.amode);
                self.has_lfe = Some(header.lff > 0);
                self.workers = Some(ChannelWorkers::new(
                    coding.channels,
                    self.requested_workers,
                )?);
            }
            let sound = dequantize_frame(
                &mut reader,
                &header,
                &coding,
                &mut self.state,
                &mut self.lfe_plane,
            )?;
            let workers = self
                .workers
                .as_ref()
                .ok_or("DTS: the stream carries no channels")?;
            if workers.channels != coding.channels {
                return Err(format!(
                    "DTS: the frame carries {} channels, the stream carries {}",
                    coding.channels, workers.channels
                ));
            }
            workers.push(Arc::new(sound))?;
            self.frames += 1;
            offset = start + header.frame_bytes;
        }
        if offset > 0 {
            self.pending.drain(..offset);
            self.bytes_consumed += offset as u64;
        }
        Ok(())
    }

    /// Take the samples that the workers reconstructed.
    fn flush_planes(&mut self) {
        if let Some(workers) = self.workers.as_ref() {
            if let Ok(planes) = workers.take() {
                for (index, plane) in planes.into_iter().enumerate() {
                    match self.collected.get_mut(index) {
                        Some(slot) => slot.extend_from_slice(&plane),
                        None => self.collected.push(plane),
                    }
                }
            }
        }
    }

    /// Take the samples that the workers reconstructed.
    fn collect_planes(&mut self) -> Vec<Vec<i16>> {
        self.flush_planes();
        std::mem::take(&mut self.collected)
    }

    /// Take the samples decoded so far in the order a WAVE file holds them.
    ///
    /// The state of the reconstruction is kept, so the next chunk continues
    /// the sound where this one stopped.
    pub fn take_wave_planes(&mut self) -> Vec<Vec<i16>> {
        let mut slots: Vec<Option<Vec<i16>>> =
            self.collect_planes().into_iter().map(Some).collect();
        let lfe = std::mem::take(&mut self.lfe_plane);
        let has_lfe = self.has_lfe() && !lfe.is_empty();
        if has_lfe {
            slots.push(Some(lfe));
        }
        let primary = slots.len() - usize::from(has_lfe);
        self.collected = vec![Vec::new(); primary];
        let Some(amode) = self.amode else {
            return slots
                .into_iter()
                .map(|slot| slot.unwrap_or_default())
                .collect();
        };
        let order = wave_order(amode, has_lfe);
        let mut out = Vec::with_capacity(slots.len());
        for channel in order {
            out.push(
                slots
                    .get_mut(channel)
                    .and_then(|slot| slot.take())
                    .unwrap_or_default(),
            );
        }
        out
    }

    /// Push compressed DTS bytes and append all newly decoded interleaved
    /// `f32` samples to `out`.
    ///
    /// The samples are scaled into the range of minus one to one.
    pub fn decode_chunk(&mut self, chunk: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        let before = self.collected.first().map_or(0, |plane| plane.len());
        self.decode_chunk_planes(chunk)?;
        self.flush_planes();
        let count = self.collected.len();
        let produced = self.collected.first().map_or(0, |plane| plane.len()) - before;
        for index in 0..produced {
            for channel in 0..count {
                out.push(self.collected[channel][before + index] as f32 / 32768.0);
            }
            if !self.lfe_plane.is_empty() {
                out.push(self.lfe_plane[before + index] as f32 / 32768.0);
            }
        }
        Ok(())
    }

    /// Ensure no truncated partial frame remains at stream end.
    pub fn finish(&mut self) -> Result<(), String> {
        if !self.pending.is_empty() {
            return Err(format!(
                "DTS: truncated trailing frame ({} bytes)",
                self.pending.len()
            ));
        }
        Ok(())
    }
}

/// Find the next sync word of a DTS core frame.
fn find_sync(data: &[u8]) -> Option<usize> {
    if data.len() < 4 {
        return None;
    }
    (0..=data.len() - 4).find(|&index| {
        u32::from_be_bytes([
            data[index],
            data[index + 1],
            data[index + 2],
            data[index + 3],
        ]) == SYNC_WORD
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build the few malformed bit fields used by these parser tests without
    /// depending on the production encoder module. Some integration test
    /// crates include this decoder module on its own.
    struct BitWriter {
        bytes: Vec<u8>,
        bit_len: usize,
    }

    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                bit_len: 0,
            }
        }

        fn put(&mut self, value: u32, width: usize) {
            for shift in (0..width).rev() {
                if self.bit_len % 8 == 0 {
                    self.bytes.push(0);
                }
                if (value >> shift) & 1 != 0 {
                    let bit = 7 - self.bit_len % 8;
                    self.bytes[self.bit_len / 8] |= 1 << bit;
                }
                self.bit_len += 1;
            }
        }

        fn into_bytes(self) -> Vec<u8> {
            self.bytes
        }
    }

    fn frame_header(frame_type: u8, amode: u32) -> FrameHeader {
        FrameHeader {
            frame_type,
            pad_samples: 0,
            cpf: false,
            blocks: 8,
            frame_bytes: MINIMUM_FRAME_BYTES,
            amode,
            sample_rate: 48_000,
            rate: 0,
            dynf: false,
            timef: false,
            auxf: false,
            aspf: false,
            lff: 0,
            hflag: false,
            filts: false,
            sumf: false,
            sums: false,
            ext_audio_id: 0,
            ext_audio: false,
            hcrc: None,
        }
    }

    fn coding_header() -> CodingHeader {
        CodingHeader {
            subframes: 1,
            channels: 1,
            subs: [2; MAX_CHANNELS],
            vqsub: [2; MAX_CHANNELS],
            joinx: [0; MAX_CHANNELS],
            thuff: [0; MAX_CHANNELS],
            shuff: [5; MAX_CHANNELS],
            bhuff: [6; MAX_CHANNELS],
            sel: [[0; MAX_ABITS]; MAX_CHANNELS],
            adj: [[1.0; MAX_ABITS]; MAX_CHANNELS],
            ahcrc: None,
        }
    }

    #[test]
    fn a_subband_count_beyond_the_filter_bank_is_refused() {
        let mut writer = BitWriter::new();
        writer.put(0, 4); // one subframe
        writer.put(0, 3); // one primary channel
        writer.put(31, 5); // 33 active subbands
        let bytes = writer.into_bytes();
        let mut reader = BitReader::new(&bytes);
        let error = parse_coding_header(&mut reader, false, &frame_header(1, 0))
            .err()
            .expect("33 subbands must be rejected before array access");
        assert!(error.contains("33 active subbands"), "{error}");
    }

    #[test]
    fn a_primary_channel_count_that_disagrees_with_amode_is_refused() {
        let mut writer = BitWriter::new();
        writer.put(0, 4); // one subframe
        writer.put(0, 3); // one primary channel
        let bytes = writer.into_bytes();
        let mut reader = BitReader::new(&bytes);
        let error = parse_coding_header(&mut reader, false, &frame_header(1, 5))
            .err()
            .expect("AMODE 5 requires three primary channels");
        assert!(error.contains("AMODE 5 names 3"), "{error}");
    }

    #[test]
    fn a_raw_abits_value_beyond_the_selector_table_is_refused() {
        let mut writer = BitWriter::new();
        writer.put(0, 2); // one subsubframe
        writer.put(0, 3); // no partial subsubframe
        writer.put(0, 2); // PMODE is off for both subbands
        writer.put(31, 5); // the first raw ABITS value
        let bytes = writer.into_bytes();
        let mut reader = BitReader::new(&bytes);
        let error = parse_side_info(&mut reader, &coding_header(), &frame_header(1, 0))
            .err()
            .expect("ABITS 31 must be rejected before selector access");
        assert!(error.contains("invalid ABITS value 31"), "{error}");
    }

    #[test]
    fn direct_quantizer_decode_refuses_an_abits_selector_overrun() {
        let mut reader = BitReader::new(&[]);
        let error = decode_quantizers(27, 0, SUBSUBFRAME_SAMPLES, &mut reader)
            .expect_err("the selector table ends at ABITS 26");
        assert!(error.contains("invalid ABITS value 27"), "{error}");
    }

    #[test]
    fn direct_quantizer_decode_refuses_a_group_beyond_its_codebooks() {
        let mut reader = BitReader::new(&[]);
        let error = decode_quantizers(1, 7, SUBSUBFRAME_SAMPLES, &mut reader)
            .err()
            .expect("ABITS 1 has only one encoded group and its block code");
        assert!(error.contains("invalid quantizer group 7"), "{error}");
    }

    #[test]
    fn inverse_adpcm_applies_the_pvq_vector_to_reconstructed_history() {
        let mut history = [10.0, 20.0, 30.0, 40.0];
        let coefficients = dts_adpcm_tables::ADPCM_VQ_Q13[0];
        let expected = 100.0
            + coefficients
                .iter()
                .zip(history.iter())
                .map(|(coefficient, previous)| f64::from(*coefficient) * *previous / 8192.0)
                .sum::<f64>();
        let sample = inverse_adpcm_sample(100.0, Some(0), &mut history);
        assert!((sample - expected).abs() < f64::EPSILON);
        assert_eq!(history, [sample, 10.0, 20.0, 30.0]);
    }

    #[test]
    fn explicit_worker_counts_are_preserved_above_the_channel_count() {
        assert_eq!(resolve_workers(64, 2), 64);
    }
}
