//! An in-house encoder of DTS Coherent Acoustics core frames.
//!
//! The frames follow clause 5.3 of the specification: the frame header, the
//! primary audio coding header, the side information of every subframe and
//! the audio data of the subbands.  The sound is carried by the subbands the
//! plan names, whose quantizers are written with the block code of clause
//! C.2.1, so the frames decode with every decoder that reads the core of
//! the standard.

use super::dts;
use super::dts_adpcm_tables;
use super::dts_tables;

/// The number of quantization index bits the encoder writes.
///
/// Seven bits give the block code of clause C.2.1, which holds four
/// quantizers in one mixed radix number.
const ENCODER_ABITS: u32 = 7;

/// The number of subsubframes of every subframe.
///
/// One subsubframe of eight samples keeps the side information of a frame
/// small and writes the transient mode of no subband.
const ENCODER_SSC: usize = 1;
/// The number of subband samples held by one subsubframe.
const ENCODER_SUBSUBFRAME_SAMPLES: usize = 8;

/// The number of quantization levels of the block code (table D.6).
const ENCODER_LEVELS: usize = 6;

/// The bit rate the encoder writes into the frame header.
const ENCODER_RATE: u32 = 15;

/// The revision of the encoder the frame header names.
const ENCODER_REVISION: u32 = 8;

/// The full scale of the samples a decoder holds, which is 2^23.
const FULL_SCALE: f64 = 8_388_608.0;

/// A writer that walks a frame bit by bit, most significant bit first.
#[derive(Debug, Default)]
pub struct BitWriter {
    /// The bytes written so far.
    bytes: Vec<u8>,
    /// The byte that is being filled.
    current: u8,
    /// The number of bits of the current byte that are written.
    used: u32,
}

impl BitWriter {
    /// A writer that holds no bits yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// Write the lowest `bits` bits of the value, most significant first.
    pub fn put(&mut self, value: u32, bits: u32) {
        for index in (0..bits).rev() {
            let bit = ((value >> index) & 1) as u8;
            self.current = (self.current << 1) | bit;
            self.used += 1;
            if self.used == 8 {
                self.bytes.push(self.current);
                self.current = 0;
                self.used = 0;
            }
        }
    }

    /// Write a two's complement number of `bits` bits.
    pub fn put_signed(&mut self, value: i32, bits: u32) {
        let mask = if bits >= 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        self.put((value as u32) & mask, bits);
    }

    /// Pad the frame to the next byte boundary.
    pub fn align(&mut self) {
        while self.used != 0 {
            self.put(0, 1);
        }
    }

    /// The number of bits written so far.
    pub fn bit_length(&self) -> usize {
        self.bytes.len() * 8 + self.used as usize
    }

    /// The bytes written so far, with the last byte padded with zeros.
    fn padded(&self) -> Vec<u8> {
        let mut bytes = self.bytes.clone();
        if self.used > 0 {
            bytes.push(self.current << (8 - self.used));
        }
        bytes
    }

    /// The checksum of the bits between two positions of the frame.
    ///
    /// The checksum of the core covers the fields it protects, and those
    /// fields do not always end on a byte boundary, so the last byte of the
    /// range is padded with zeros.
    pub fn checksum(&self, start: usize, end: usize) -> u16 {
        crc16_bits(&self.padded(), start, end)
    }

    /// The bytes written so far.
    pub fn into_bytes(mut self) -> Vec<u8> {
        self.align();
        self.bytes
    }
}

/// The sound one DTS core frame carries.
#[derive(Debug, Clone, Default)]
pub struct DtsCorePlan {
    /// The rate the sound was recorded at.
    pub sample_rate: u32,
    /// The number of primary channels.
    pub channels: usize,
    /// Whether the frame carries a low frequency effects channel.
    pub has_lfe: bool,
    /// The number of PCM sample blocks of the frame.
    pub blocks: u32,
    /// The subband samples of every channel: `bands[channel][band][time]`.
    pub bands: Vec<Vec<Vec<f64>>>,
    /// The decimated samples of the low frequency effects channel.
    ///
    /// The values are the ones the decoder holds after it applied the scale
    /// factor of the channel.
    pub lfe: Vec<f64>,
    /// Whether the frame carries the optional checksum words of the core.
    pub cpf: bool,
    /// The identifier of the extension the frame announces.
    pub ext_audio_id: u8,
    /// Whether the frame announces an extension substream.
    pub ext_audio: bool,
}

/// Optional frame syntax the in-house writer uses for decoder regression
/// fixtures and for callers that need a termination frame or ADPCM bands.
#[derive(Debug, Clone, Default)]
pub struct DtsEncodeOptions {
    /// Write a termination frame with a partial or full final subsubframe.
    pub termination: bool,
    /// The number of output samples to pad at the end of a termination frame.
    /// Values 0 through 30 are valid; normal frames always use 31.
    pub short: u8,
    /// Per-channel, per-subband 12-bit ADPCM coefficient-vector indexes.
    /// `None` leaves the subband unpredicted.
    pub adpcm_pvq: Vec<Vec<Option<u16>>>,
}

/// The quantizers of one subband and the scale factor that carries them.
#[derive(Debug, Clone)]
struct BandPlan {
    /// The number of bits of the quantizer of the band.
    abits: u32,
    /// The index of the scale factor of the band.
    scale: u32,
    /// The quantizer of every sample of the band.
    values: Vec<i32>,
    /// The ADPCM coefficient vector, when the band is predicted.
    adpcm_pvq: Option<u16>,
}

/// The smallest size a frame of the core substream may have.
const MINIMUM_FRAME_BYTES: usize = 96;

/// The sync word of an extension substream.
const EXTENSION_SYNC_WORD: u32 = 0x6458_2025;

/// The checksum of the bits of the bytes, with the polynomial 0x1021.
///
/// The seed of the checksum is 0xffff and the bits are taken most
/// significant bit first, as the checksum of the core of the specification
/// asks for.
fn crc16_bits_from(crc: u16, bytes: &[u8], start: usize, end: usize) -> u16 {
    let mut crc = crc;
    for bit in start..end {
        let byte = bytes[bit >> 3];
        let value = ((byte >> (7 - (bit & 7))) & 1) as u16;
        crc ^= value << 15;
        let top = crc & 0x8000;
        crc <<= 1;
        if top != 0 {
            crc ^= 0x1021;
        }
    }
    crc
}

/// The checksum of the bits between two positions of the bytes.
fn crc16_bits(bytes: &[u8], start: usize, end: usize) -> u16 {
    crc16_bits_from(0xffff, bytes, start, end)
}

/// The checksum of the bytes, with the polynomial 0x1021.
///
/// The writer keeps its own checksum, so the fixtures it writes are read by
/// a piece of code that does not share the tables of the reader.
fn crc16(bytes: &[u8]) -> u16 {
    crc16_bits(bytes, 0, bytes.len() * 8)
}

/// The checksum of the bytes that follow a checksum.
fn extend_crc(crc: u16, bytes: &[u8]) -> u16 {
    crc16_bits_from(crc, bytes, 0, bytes.len() * 8)
}

/// The word that leaves the checksum of the bytes at zero.
///
/// The checksum of a header covers the word that holds it, so the word that
/// cancels the checksum of the bytes before it is the one the writer looks
/// for.
fn cancelling_word(bytes: &[u8]) -> u16 {
    let head = crc16(bytes);
    for high in 0u16..256 {
        let first = extend_crc(head, &[high as u8]);
        for low in 0u16..256 {
            let word = [high as u8, low as u8];
            if extend_crc(first, &word[1..]) == 0 {
                return u16::from_be_bytes(word);
            }
        }
    }
    0
}

/// Write the header of an extension substream.
///
/// The header carries a checksum over its own bytes, from the index of the
/// extension to the end of the header, so the writer looks for the word
/// that cancels the checksum of the bytes before it.
pub fn encode_extension_header(header_bytes: usize, frame_bytes: usize) -> Result<Vec<u8>, String> {
    if header_bytes < 16 || header_bytes % 4 != 0 {
        return Err(format!(
            "DTS: an extension header of {header_bytes} bytes is not allowed"
        ));
    }
    if frame_bytes < header_bytes || frame_bytes > 0x10_0000 {
        return Err(format!(
            "DTS: an extension frame of {frame_bytes} bytes does not fit its header"
        ));
    }
    let mut writer = BitWriter::new();
    writer.put(EXTENSION_SYNC_WORD, 32);
    writer.put(0, 8); // the user defined byte
    writer.put(0, 2); // the index of the extension
    writer.put(0, 1); // the header names a short frame
    writer.put(header_bytes as u32 - 1, 8);
    writer.put(frame_bytes as u32 - 1, 16);
    let mut header = writer.into_bytes();
    header.resize(header_bytes, 0);
    // The checksum covers the bytes from the index of the extension to the
    // end of the header, the word included.
    let word = cancelling_word(&header[5..header_bytes - 2]);
    header[header_bytes - 2] = (word >> 8) as u8;
    header[header_bytes - 1] = (word & 0xff) as u8;
    Ok(header)
}

/// Write one DTS core frame that carries the sound of the plan.
///
/// The frame is written twice, because the header names the size of the
/// frame and the size is only known once the frame is complete.
pub fn encode_core_frame(plan: &DtsCorePlan) -> Result<Vec<u8>, String> {
    encode_core_frame_with_options(plan, &DtsEncodeOptions::default())
}

/// Write one DTS core frame with the requested termination and ADPCM syntax.
pub fn encode_core_frame_with_options(
    plan: &DtsCorePlan,
    options: &DtsEncodeOptions,
) -> Result<Vec<u8>, String> {
    let payload = build_frame(plan, 0, options)?;
    // A frame of the core substream holds at least 96 bytes, and its size is
    // a multiple of four, so a reader that walks the frames finds every one
    // of them.
    let size = payload.len().max(MINIMUM_FRAME_BYTES);
    let size = (size + 3) & !3;
    if size > 0x4000 {
        return Err(format!(
            "DTS: a frame of {size} bytes does not fit into the frame size field"
        ));
    }
    let mut frame = build_frame(plan, size - 1, options)?;
    frame.resize(size, 0);
    Ok(frame)
}

/// Write the frames of a plan that carries a tone in its lowest subband.
///
/// The tone is written into the lowest subband of every channel, which is
/// the subband that holds the lowest frequencies of the sound.
pub fn encode_tone_stream(
    sample_rate: u32,
    channels: usize,
    has_lfe: bool,
    blocks: u32,
    frames: usize,
    frequency: f64,
    amplitude: f64,
    checksum: bool,
) -> Result<Vec<u8>, String> {
    let mut stream = Vec::new();
    for frame in 0..frames {
        let plan = tone_plan(
            sample_rate,
            channels,
            has_lfe,
            blocks,
            frequency,
            amplitude,
            tone_phase(sample_rate, frequency, frame * blocks as usize),
        );
        let mut plan = plan;
        plan.cpf = checksum;
        stream.extend_from_slice(&encode_core_frame(&plan)?);
    }
    Ok(stream)
}

/// The phase of a tone that ran for a number of samples of a subband.
///
/// The samples of a subband run at a thirty second of the rate of the
/// sound, so the phase of the tone follows the samples of the subband.
pub fn tone_phase(sample_rate: u32, frequency: f64, samples: usize) -> f64 {
    let band_rate = f64::from(sample_rate) / 32.0;
    2.0 * std::f64::consts::PI * frequency * (samples as f64 / band_rate)
}

/// The plan of a frame that carries a tone in its lowest subband.
///
/// The phase of the tone moves on with the frame, so the frames of a stream
/// carry a continuous tone.
pub fn tone_plan(
    sample_rate: u32,
    channels: usize,
    has_lfe: bool,
    blocks: u32,
    frequency: f64,
    amplitude: f64,
    phase: f64,
) -> DtsCorePlan {
    let times = blocks as usize;
    // The samples of a subband run at a thirty second of the rate of the
    // sound.
    let band_rate = f64::from(sample_rate) / 32.0;
    let mut bands = vec![Vec::new(); channels];
    for channel in 0..channels {
        let mut band = Vec::with_capacity(times);
        for time in 0..times {
            let angle = 2.0 * std::f64::consts::PI * frequency * (time as f64 / band_rate) + phase;
            band.push(amplitude * angle.sin());
        }
        bands[channel] = vec![band];
    }
    let mut lfe = Vec::new();
    if has_lfe {
        let count = 2 * times / 8;
        lfe = vec![0.035; count];
    }
    DtsCorePlan {
        sample_rate,
        channels,
        has_lfe,
        blocks,
        bands,
        lfe,
        ..DtsCorePlan::default()
    }
}

/// Write the frame of a plan.
fn build_frame(
    plan: &DtsCorePlan,
    frame_bytes: usize,
    options: &DtsEncodeOptions,
) -> Result<Vec<u8>, String> {
    let channels = plan.channels;
    if channels == 0 || channels > dts::MAX_CHANNELS {
        return Err(format!("DTS: {channels} channels cannot be encoded"));
    }
    let blocks = plan.blocks;
    if (options.termination && !(6..=128).contains(&blocks))
        || (!options.termination && !matches!(blocks, 8 | 16 | 32 | 64 | 128))
    {
        return Err(format!("DTS: {blocks} sample blocks cannot be encoded"));
    }
    if options.termination && options.short > 30 {
        return Err(format!(
            "DTS: termination SHORT {} is outside 0 to 30",
            options.short
        ));
    }
    for (channel, bands) in options.adpcm_pvq.iter().enumerate() {
        for (band, index) in bands.iter().enumerate() {
            if let Some(index) = index {
                if *index as usize >= dts_adpcm_tables::ADPCM_VQ_Q13.len() {
                    return Err(format!(
                        "DTS: ADPCM PVQ index {index} at channel {channel}, band {band} is outside the 12-bit range"
                    ));
                }
            }
        }
    }
    let subframes = blocks.div_ceil(8) as usize;
    if subframes > 16 {
        return Err(format!("DTS: {subframes} subframes cannot be encoded"));
    }
    let amode = dts::amode_of(channels)?;
    let sfreq = dts::sample_rate_code(plan.sample_rate)?;
    let lff = u32::from(plan.has_lfe);

    // The active subbands of every channel and the quantizers of their
    // samples.
    let mut subs = vec![0usize; channels];
    let mut bands: Vec<Vec<BandPlan>> = vec![Vec::new(); channels];
    for channel in 0..channels {
        // A channel that carries no sound gets no quantizers, so the decoder
        // leaves it silent without reading any bits for it.
        let source = plan.bands.get(channel).map_or(&[][..], Vec::as_slice);
        let mut highest = 0usize;
        for (index, band) in source.iter().enumerate() {
            if band.iter().any(|value| *value != 0.0) {
                highest = index + 1;
            }
        }
        let active = highest.clamp(2, dts::SUBBANDS);
        subs[channel] = active;
        let mut plans = Vec::with_capacity(active);
        for index in 0..active {
            let samples = source.get(index).map_or(&[][..], |band| band.as_slice());
            let pvq = options
                .adpcm_pvq
                .get(channel)
                .and_then(|bands| bands.get(index))
                .copied()
                .flatten();
            plans.push(quantize_band(samples, blocks as usize, pvq));
        }
        bands[channel] = plans;
    }

    let mut writer = BitWriter::new();
    let cpf = plan.cpf;

    // The frame header of clause 5.3.1.
    writer.put(dts::SYNC_WORD, 32);
    writer.put(u32::from(!options.termination), 1);
    writer.put(
        if options.termination {
            u32::from(options.short)
        } else {
            31
        },
        5,
    );
    writer.put(u32::from(cpf), 1); // the frame carries the optional checksums
    writer.put(blocks - 1, 7);
    writer.put(frame_bytes as u32, 14);
    writer.put(amode, 6);
    writer.put(sfreq, 4);
    writer.put(ENCODER_RATE, 5);
    writer.put(0, 1); // the reserved bit
    writer.put(0, 1); // no dynamic range
    writer.put(0, 1); // no time stamp
    writer.put(0, 1); // no auxiliary data
    writer.put(0, 1); // no high definition coding
    writer.put(u32::from(plan.ext_audio_id) & 0x07, 3); // the extension
    writer.put(u32::from(plan.ext_audio), 1); // the frame announces an extension
    writer.put(0, 1); // the adaptive sync flag
    writer.put(lff, 2);
    writer.put(0, 1); // no header history
    if cpf {
        // The checksum of the header covers the header up to this field.
        let checksum = writer.checksum(0, writer.bit_length());
        writer.put(u32::from(checksum), 16);
    }
    writer.put(1, 1); // the perfect reconstruction filter
    writer.put(ENCODER_REVISION, 4);
    writer.put(0, 2); // no copy history
    writer.put(0, 3); // the resolution of the samples
    writer.put(0, 1); // no sum coding
    writer.put(0, 1); // no difference coding
    writer.put(0, 4); // the mixing level

    // The primary audio coding header of clause 5.3.2.
    writer.put(subframes as u32 - 1, 4);
    writer.put(channels as u32 - 1, 3);
    for channel in 0..channels {
        writer.put(subs[channel] as u32 - 2, 5);
    }
    for channel in 0..channels {
        // Every active subband carries quantizers, so no subband is coded
        // with the vector quantizer.
        writer.put(subs[channel] as u32 - 1, 5);
    }
    for _ in 0..channels {
        writer.put(0, 3); // no joint intensity coding
    }
    for _ in 0..channels {
        writer.put(0, 2); // the code book of the transient mode
    }
    for _ in 0..channels {
        writer.put(5, 3); // the scale factors are written as they are
    }
    for _ in 0..channels {
        writer.put(5, 3); // the bit allocation is written as it is
    }
    for _ in 0..channels {
        writer.put(1, 1); // the code book selection
    }
    for _ in 1..5 {
        for _ in 0..channels {
            writer.put(3, 2);
        }
    }
    for _ in 5..10 {
        for _ in 0..channels {
            writer.put(7, 3);
        }
    }
    if cpf {
        // The checksum of the header and of the coding header is the last
        // field of the coding header.
        let checksum = writer.checksum(0, writer.bit_length());
        writer.put(u32::from(checksum), 16);
    }

    for subframe in 0..subframes {
        // The side information of clause 5.4.1.
        let side_start = writer.bit_length();
        writer.put(ENCODER_SSC as u32 - 1, 2);
        let partial_samples = if options.termination && subframe + 1 == subframes {
            blocks as usize % (ENCODER_SUBSUBFRAME_SAMPLES * ENCODER_SSC)
        } else {
            0
        };
        writer.put(partial_samples as u32, 3);
        for channel in 0..channels {
            for band in 0..subs[channel] {
                writer.put(u32::from(bands[channel][band].adpcm_pvq.is_some()), 1);
            }
        }
        for channel in 0..channels {
            for band in 0..subs[channel] {
                if let Some(pvq) = bands[channel][band].adpcm_pvq {
                    writer.put(u32::from(pvq), 12);
                }
            }
        }
        for channel in 0..channels {
            for band in 0..subs[channel] {
                writer.put(bands[channel][band].abits, 4);
            }
        }
        // One subsubframe writes no transient mode.
        for channel in 0..channels {
            for band in 0..subs[channel] {
                if bands[channel][band].abits > 0 {
                    writer.put(bands[channel][band].scale, 6);
                }
            }
        }
        // Every active subband carries quantizers, so no subband follows the
        // vector quantized ones, and no channel is jointly coded.
        if cpf {
            // The checksum of the side information is the last field of the
            // side information.
            let checksum = writer.checksum(side_start, writer.bit_length());
            writer.put(u32::from(checksum), 16);
        }

        // The audio data of the subframe.
        if lff > 0 {
            let count = 2 * lff as usize * ENCODER_SSC;
            for index in 0..count {
                let value = plan
                    .lfe
                    .get(subframe * count + index)
                    .copied()
                    .unwrap_or_default();
                writer.put_signed(lfe_sample(value), 8);
            }
            writer.put(0, 8); // the scale factor of the channel
        }
        for _ in 0..ENCODER_SSC {
            for channel in 0..channels {
                for band in 0..subs[channel] {
                    let sample_count = if partial_samples > 0 {
                        partial_samples
                    } else {
                        ENCODER_SUBSUBFRAME_SAMPLES
                    };
                    write_quantizers(&mut writer, &bands[channel][band], subframe, sample_count);
                }
            }
            // The sync word of the subframe.
            writer.put(0xffff, 16);
        }
    }

    Ok(writer.into_bytes())
}

/// Quantize the samples of one subband.
///
/// A band that carries no sound gets no quantizer, so the decoder leaves it
/// silent without reading any bits for it.
fn quantize_band(samples: &[f64], blocks: usize, adpcm_pvq: Option<u16>) -> BandPlan {
    let mut values = vec![0i32; blocks];
    let coefficients = adpcm_pvq.map(|index| {
        dts_adpcm_tables::ADPCM_VQ_Q13[index as usize].map(|value| f64::from(value) / 8192.0)
    });
    let mut history = [0.0f64; 4];
    let residuals = samples
        .iter()
        .take(blocks)
        .map(|sample| {
            let residual = if let Some(coefficients) = coefficients {
                *sample
                    - coefficients
                        .iter()
                        .zip(history.iter())
                        .map(|(coefficient, previous)| coefficient * previous)
                        .sum::<f64>()
            } else {
                *sample
            };
            history.copy_within(0..3, 1);
            history[0] = *sample;
            residual
        })
        .collect::<Vec<_>>();
    let peak = residuals
        .iter()
        .fold(0.0f64, |peak, value| peak.max(value.abs()));
    if peak <= 0.0 {
        return BandPlan {
            abits: 0,
            scale: 0,
            values,
            adpcm_pvq,
        };
    }
    let (_, count) = dts_tables::BLOCK_LEVELS[ENCODER_LEVELS];
    let limit = (count / 2) as f64;
    let step = dts::step_size(ENCODER_ABITS, false);
    // A decoder scales the quantizer with the step size and the scale
    // factor of the band and holds the result in a range where the full
    // scale is 2^23, so the scale factor has to carry the band into that
    // range.  The smallest one that holds the band without clipping it
    // leaves the most resolution for the quantizer.
    let mut chosen = dts_tables::RMS6.len() - 1;
    for (index, value) in dts_tables::RMS6.iter().enumerate() {
        if f64::from(*value) * step * limit >= peak * FULL_SCALE {
            chosen = index;
            break;
        }
    }
    let unit = step * f64::from(dts_tables::RMS6[chosen]) / FULL_SCALE;
    for (index, sample) in residuals.iter().enumerate() {
        values[index] = (sample / unit).round().clamp(-limit, limit) as i32;
    }
    BandPlan {
        abits: ENCODER_ABITS,
        scale: chosen as u32,
        values,
        adpcm_pvq,
    }
}

/// Write the quantizers of one subband of one subframe.
///
/// The block code of clause C.2.1 holds four samples in one mixed radix
/// number, so the number of the samples runs from the least significant
/// digit upwards.
fn write_quantizers(writer: &mut BitWriter, band: &BandPlan, subframe: usize, sample_count: usize) {
    if band.abits == 0 {
        return;
    }
    let (first, count) = dts_tables::BLOCK_LEVELS[ENCODER_LEVELS];
    let width = dts_tables::BLOCK_WIDTH_BY_LEVEL[ENCODER_LEVELS].1;
    let count = count as u64;
    let base = 8 * ENCODER_SSC * subframe;
    for block in 0..sample_count.div_ceil(4) {
        let mut code = 0u64;
        for index in (0..4).rev() {
            let value = band
                .values
                .get(base + block * 4 + index)
                .copied()
                .unwrap_or_default()
                - first;
            code += (value as u64) * count.pow(index as u32);
        }
        writer.put(code as u32, width);
    }
}

/// The sample of the low frequency effects channel that carries a value.
///
/// The decoder scales the samples of the channel with the scale factor of
/// the channel, which the encoder writes as the first entry of the table of
/// the seven bit indices.
fn lfe_sample(value: f64) -> i32 {
    let scale = f64::from(dts_tables::RMS7[0]) * 0.035;
    (value / scale).round().clamp(-128.0, 127.0) as i32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::dts;

    #[test]
    fn the_writer_holds_the_bits_of_a_frame() {
        let mut writer = BitWriter::new();
        writer.put(0b1011, 4);
        writer.put(0xffff, 16);
        writer.put_signed(-1, 8);
        // The writer pads the last byte of a frame with zeros.
        assert_eq!(
            writer.into_bytes(),
            vec![0b1011_1111, 0xff, 0xff, 0b1111_0000]
        );
    }

    #[test]
    fn a_frame_carries_the_sound_of_its_plan() {
        let plan = tone_plan(48_000, 1, false, 16, 100.0, 1.0, 0.0);
        let frame = encode_core_frame(&plan).unwrap();
        let header = dts::parse_frame_header(&frame).unwrap();
        assert_eq!(header.sample_rate, 48_000);
        assert_eq!(header.channels, 1);
        assert_eq!(header.blocks, 16);
        assert!(!header.has_lfe);
    }

    #[test]
    fn a_frame_that_carries_nothing_stays_silent() {
        let plan = DtsCorePlan {
            sample_rate: 48_000,
            channels: 1,
            blocks: 16,
            ..DtsCorePlan::default()
        };
        let frame = encode_core_frame(&plan).unwrap();
        let sound = dts::decode_pcm(&frame).unwrap();
        assert_eq!(sound.planes.len(), 1);
        assert!(sound.planes[0].iter().all(|sample| *sample == 0));
    }

    #[test]
    fn a_frame_that_carries_the_checksums_decodes_into_the_same_sound() {
        let mut plan = tone_plan(48_000, 2, false, 16, 100.0, 1.0, 0.0);
        plan.cpf = true;
        let frame = encode_core_frame(&plan).unwrap();
        let header = dts::parse_frame_header(&frame).unwrap();
        assert!(header.has_checksum);
        let sound = dts::decode_pcm(&frame).unwrap();
        assert_eq!(sound.planes.len(), 2);
        assert!(sound.planes[0].iter().any(|sample| *sample != 0));

        let plain = encode_core_frame(&tone_plan(48_000, 2, false, 16, 100.0, 1.0, 0.0)).unwrap();
        let plain_sound = dts::decode_pcm(&plain).unwrap();
        assert_eq!(sound.planes, plain_sound.planes);
    }

    #[test]
    fn a_termination_frame_decodes_its_partial_subsubframe_and_pads_output() {
        for (blocks, short) in [(6, 0), (9, 3), (6, 30)] {
            let plan = tone_plan(48_000, 1, false, blocks, 100.0, 1.0, 0.0);
            let options = DtsEncodeOptions {
                termination: true,
                short,
                ..DtsEncodeOptions::default()
            };
            let frame = encode_core_frame_with_options(&plan, &options).unwrap();
            let header = dts::parse_frame_header(&frame).unwrap();
            assert_eq!(header.frame_type, 0);
            assert_eq!(header.blocks, blocks);

            let sound = dts::decode_pcm(&frame).unwrap();
            let samples = &sound.planes[0];
            assert_eq!(samples.len(), blocks as usize * 32);
            assert!(samples.iter().any(|sample| *sample != 0));
            let padding = usize::from(short) + 1;
            assert!(samples[samples.len() - padding..]
                .iter()
                .all(|sample| *sample == samples[samples.len() - padding - 1]));
        }
    }

    #[test]
    fn a_frame_with_an_adpcm_band_decodes() {
        let plan = tone_plan(48_000, 1, false, 16, 100.0, 1.0, 0.0);
        let plain_frame = encode_core_frame(&plan).unwrap();
        let options = DtsEncodeOptions {
            adpcm_pvq: vec![vec![Some(0)]],
            ..DtsEncodeOptions::default()
        };
        let frame = encode_core_frame_with_options(&plan, &options).unwrap();
        let sound = dts::decode_pcm(&frame).unwrap();
        assert!(sound.planes[0].iter().any(|sample| *sample != 0));

        let plain = dts::decode_pcm(&plain_frame).unwrap();
        let reference = &plain.planes[0];
        let decoded = &sound.planes[0];
        let reference_rms = (reference
            .iter()
            .map(|sample| f64::from(*sample).powi(2))
            .sum::<f64>()
            / reference.len() as f64)
            .sqrt();
        let error_rms = (reference
            .iter()
            .zip(decoded)
            .map(|(expected, actual)| (f64::from(*expected) - f64::from(*actual)).powi(2))
            .sum::<f64>()
            / reference.len() as f64)
            .sqrt();
        assert!(
            error_rms / reference_rms < 0.25,
            "the PMODE predictor was not applied: reference RMS {reference_rms}, error RMS {error_rms}"
        );
    }

    #[test]
    fn an_adpcm_vector_index_must_fit_in_twelve_bits() {
        let plan = tone_plan(48_000, 1, false, 16, 100.0, 1.0, 0.0);
        let options = DtsEncodeOptions {
            adpcm_pvq: vec![vec![Some(4096)]],
            ..DtsEncodeOptions::default()
        };
        assert!(encode_core_frame_with_options(&plan, &options).is_err());
    }

    #[test]
    fn the_checksum_of_a_frame_follows_its_bits() {
        let mut writer = BitWriter::new();
        writer.put(0x7ffe, 16);
        writer.put(0x8001, 16);
        // The checksum of the bits of a range equals the checksum of the
        // bytes of that range.
        assert_eq!(writer.checksum(0, 32), crc16(&[0x7f, 0xfe, 0x80, 0x01]));
        assert_eq!(writer.checksum(0, 16), crc16(&[0x7f, 0xfe]));
    }

    /// Write a fixture to the path of the environment variable
    /// `DTS_FIXTURE_OUT`, so a reference decoder can be pointed at it.
    #[test]
    #[ignore = "writes a fixture for a reference decoder"]
    fn write_a_fixture() {
        let Ok(path) = std::env::var("DTS_FIXTURE_OUT") else {
            return;
        };
        let stream = encode_tone_stream(48_000, 1, false, 16, 40, 100.0, 1.0, false).unwrap();
        std::fs::write(path, stream).unwrap();
    }
}
