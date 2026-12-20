//! Self-contained MPEG-1 Layer III elementary stream encoder.
//!
//! This encoder uses the standard long-block hybrid transform and MPEG Huffman
//! pair codebook 15 with bounded per-granule bit allocation.

use std::f64::consts::PI;

struct Bits {
    bytes: Vec<u8>,
    used: usize,
}

impl Bits {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            used: 0,
        }
    }
    fn put(&mut self, value: u32, count: usize) {
        for bit in (0..count).rev() {
            if self.used % 8 == 0 {
                self.bytes.push(0);
            }
            if (value >> bit) & 1 != 0 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (7 - self.used % 8);
            }
            self.used += 1;
        }
    }
    fn len(&self) -> usize {
        self.used
    }
}

const RATES: [u32; 3] = [44_100, 48_000, 32_000];

fn nearest_rate(rate: u32) -> Result<(u32, u32), String> {
    if rate == 0 {
        return Err("audio sample rate must be positive".into());
    }
    let (index, &target) = RATES
        .iter()
        .enumerate()
        .min_by_key(|(_, candidate)| rate.abs_diff(**candidate))
        .unwrap();
    Ok((target, index as u32))
}

fn pcm_at(
    input: &[f32],
    rate: u32,
    channels: usize,
    out_rate: u32,
    index: usize,
    channel: usize,
) -> f64 {
    let position = index as f64 * rate as f64 / out_rate as f64;
    let base = position.floor() as usize;
    let frac = position - base as f64;
    let sample = |n: usize| -> f64 {
        input
            .get(n.saturating_mul(channels).saturating_add(channel))
            .copied()
            .unwrap_or(0.0)
            .clamp(-1.0, 1.0) as f64
    };
    sample(base) * (1.0 - frac) + sample(base.saturating_add(1)) * frac
}

fn spectrum(
    input: &[f32],
    rate: u32,
    channels: usize,
    out_rate: u32,
    granule: usize,
    ch: usize,
) -> [f64; 576] {
    let mut sub = [[0.0f64; 32]; 36];
    for slot in 0..36 {
        let latest = granule as isize * 576 + (slot as isize - 18) * 32 + 31;
        let mut folded = [0.0; 64];
        for (n, &coefficient) in ANALYSIS_WINDOW.iter().enumerate() {
            let pos = latest - n as isize;
            if pos >= 0 {
                folded[n % 64] +=
                    coefficient * pcm_at(input, rate, channels, out_rate, pos as usize, ch);
            }
        }
        for band in 0..32 {
            let mut sum = 0.0;
            for (k, &value) in folded.iter().enumerate() {
                sum += value * ((2 * band + 1) as f64 * (k as f64 - 16.0) * PI / 64.0).cos();
            }
            sub[slot][band] = if band % 2 == 1 && slot % 2 == 1 {
                -sum
            } else {
                sum
            };
        }
    }
    let mut result = [0.0; 576];
    for band in 0..32 {
        for line in 0..18 {
            let mut sum = 0.0;
            for slot in 0..36 {
                let window = (PI / 36.0 * (slot as f64 + 0.5)).sin();
                sum += sub[slot][band]
                    * window
                    * (PI / 18.0 * (slot as f64 + 18.5) * (line as f64 + 0.5)).cos();
            }
            result[band * 18 + line] = sum;
        }
    }
    // Undo the decoder's adjacent-band alias butterflies before quantization.
    const ALIAS: [f64; 8] = [
        -0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037,
    ];
    for band in 1..32 {
        for (i, &c) in ALIAS.iter().enumerate() {
            let cs = 1.0 / (1.0 + c * c).sqrt();
            let ca = c * cs;
            let upper = band * 18 - i - 1;
            let lower = band * 18 + i;
            let a = result[upper];
            let b = result[lower];
            result[upper] = cs * a + ca * b;
            result[lower] = -ca * a + cs * b;
        }
    }
    result
}

fn granule_bits(spectral: &[f64; 576], budget: usize) -> Result<(Bits, u32), String> {
    let peak = spectral.iter().fold(0.0f64, |p, &v| p.max(v.abs()));
    let initial_gain = if peak > 0.0 {
        (210.0 + 4.0 * (peak / (8.0 * 15.0f64.powf(4.0 / 3.0))).log2())
            .ceil()
            .clamp(0.0, 255.0) as u32
    } else {
        210
    };
    for gain in initial_gain..=255 {
        let unit = 2.0f64.powf((gain as f64 - 210.0) / 4.0);
        let mut q = [0i8; 576];
        for (i, &v) in spectral.iter().enumerate() {
            let estimate = (v.abs() / (8.0 * unit)).powf(0.75);
            let magnitude = if estimate < 0.8 {
                0.0
            } else {
                estimate.round()
            };
            q[i] = if v < 0.0 {
                -(magnitude.min(15.0) as i8)
            } else {
                magnitude.min(15.0) as i8
            };
        }
        let last = q.iter().rposition(|&x| x != 0).map_or(0, |i| (i + 2) / 2);
        let mut bits = Bits::new();
        for pair in 0..last {
            let x = q[2 * pair];
            let y = q[2 * pair + 1];
            let index = x.unsigned_abs() as usize * 16 + y.unsigned_abs() as usize;
            bits.put(HUFFMAN_CODES[index] as u32, HUFFMAN_LENGTHS[index] as usize);
            if x != 0 {
                bits.put(u32::from(x < 0), 1);
            }
            if y != 0 {
                bits.put(u32::from(y < 0), 1);
            }
        }
        if bits.len() <= budget.min(4095) {
            return Ok((bits, (last as u32) | (gain << 16)));
        }
    }
    Err("MP3 granule exceeds bit budget".into())
}

pub(super) fn encode(samples: &[f32], rate: u32, channels: u16) -> Result<Vec<u8>, String> {
    if channels != 1 && channels != 2 {
        return Err("MP3 supports mono or stereo input".into());
    }
    if samples.is_empty() {
        return Err("cannot encode empty audio".into());
    }
    if !samples.len().is_multiple_of(channels as usize) {
        return Err("incomplete audio frame".into());
    }
    if samples.iter().any(|x| !x.is_finite()) {
        return Err("non-finite audio sample".into());
    }
    let (out_rate, rate_index) = nearest_rate(rate)?;
    let channel_count = channels as usize;
    let input_frames = samples.len() / channel_count;
    let output_frames_u128 = (input_frames as u128)
        .checked_mul(out_rate as u128)
        .and_then(|n| n.checked_add(rate as u128 - 1))
        .ok_or("audio sample count overflow")?
        / rate as u128;
    let output_frames = usize::try_from(output_frames_u128)
        .map_err(|_| "audio sample count exceeds platform limit")?;
    let frames = output_frames.div_ceil(1152);
    let largest_frame = (144_000u32 * 320).div_ceil(out_rate) as usize;
    frames
        .checked_mul(largest_frame)
        .ok_or("MP3 output size exceeds platform limit")?;
    let mut output = Vec::new();
    let mut padding_acc = 0u32;
    for frame in 0..frames {
        padding_acc += 144_000 * 320 % out_rate;
        let pad = u32::from(padding_acc >= out_rate);
        if pad != 0 {
            padding_acc -= out_rate;
        }
        let frame_size = (144_000 * 320 / out_rate + pad) as usize;
        let next_len = output
            .len()
            .checked_add(frame_size)
            .ok_or("MP3 output size overflow")?;
        output
            .try_reserve(frame_size)
            .map_err(|_| "insufficient memory for MP3 output")?;
        let side_size = if channel_count == 1 { 17 } else { 32 };
        let capacity = frame_size - 4 - side_size;
        let mut data = Bits::new();
        let mut info = [(0u32, 0u32); 4];
        for gr in 0..2 {
            for ch in 0..channel_count {
                let spec = spectrum(samples, rate, channel_count, out_rate, frame * 2 + gr, ch);
                let (bits, fields) = granule_bits(
                    &spec,
                    (capacity * 8 / (2 * channel_count)).saturating_sub(8),
                )?;
                if bits.len() > 4095 {
                    return Err("MP3 granule exceeds bit limit".into());
                }
                info[gr * channel_count + ch] = (bits.len() as u32, fields);
                for i in 0..bits.len() {
                    data.put(u32::from(bits.bytes[i / 8] & (1 << (7 - i % 8)) != 0), 1);
                }
            }
        }
        if data.bytes.len() > capacity {
            return Err("MP3 frame exceeds bitrate capacity".into());
        }
        let mut side = Bits::new();
        side.put(0, 9); // No bit reservoir: each frame stands alone.
        side.put(0, if channel_count == 1 { 5 } else { 3 });
        for _ in 0..channel_count {
            side.put(0, 4);
        } // scfsi
        for gr in 0..2 {
            for ch in 0..channel_count {
                let (length, fields) = info[gr * channel_count + ch];
                side.put(length, 12);
                side.put(fields & 0xffff, 9); // big_values
                side.put(fields >> 16, 8); // global_gain
                side.put(0, 4); // scalefac_compress
                side.put(0, 1); // long window
                for _ in 0..3 {
                    side.put(15, 5);
                } // Huffman table 15
                side.put(7, 4); // region0_count
                side.put(5, 3); // region1_count
                side.put(0, 1); // preflag
                side.put(0, 1); // scalefac_scale
                side.put(0, 1); // count1table_select
            }
        }
        debug_assert_eq!(side.bytes.len(), side_size);
        let mut header = Bits::new();
        header.put(0x7ff, 11);
        header.put(3, 2); // MPEG-1
        header.put(1, 2); // Layer III
        header.put(1, 1); // no CRC
        header.put(14, 4); // 320 kbit/s
        header.put(rate_index, 2);
        header.put(pad, 1);
        header.put(0, 1);
        header.put(if channel_count == 1 { 3 } else { 0 }, 2);
        header.put(0, 6);
        output.extend_from_slice(&header.bytes);
        output.extend_from_slice(&side.bytes);
        output.extend_from_slice(&data.bytes);
        output.resize(next_len, 0);
    }
    Ok(output)
}

// Standard MPEG analysis prototype window (ISO/IEC 11172-3, Annex C).
const ANALYSIS_WINDOW: [f64; 512] = [
    0.000000000,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000477,
    -0.000000954,
    -0.000000954,
    -0.000000954,
    -0.000000954,
    -0.000001431,
    -0.000001431,
    -0.000001907,
    -0.000001907,
    -0.000002384,
    -0.000002384,
    -0.000002861,
    -0.000003338,
    -0.000003338,
    -0.000003815,
    -0.000004292,
    -0.000004768,
    -0.000005245,
    -0.000006199,
    -0.000006676,
    -0.000007629,
    -0.000008106,
    -0.000009060,
    -0.000010014,
    -0.000011444,
    -0.000012398,
    -0.000013828,
    -0.000014782,
    -0.000016689,
    -0.000018120,
    -0.000019550,
    -0.000021458,
    -0.000023365,
    -0.000025272,
    -0.000027657,
    -0.000030041,
    -0.000032425,
    -0.000034809,
    -0.000037670,
    -0.000040531,
    -0.000043392,
    -0.000046253,
    -0.000049591,
    -0.000052929,
    -0.000055790,
    -0.000059605,
    -0.000062943,
    -0.000066280,
    -0.000070095,
    -0.000073433,
    -0.000076771,
    -0.000080585,
    -0.000083923,
    -0.000087261,
    -0.000090599,
    -0.000093460,
    -0.000096321,
    -0.000099182,
    0.000101566,
    0.000103951,
    0.000105858,
    0.000107288,
    0.000108242,
    0.000108719,
    0.000108719,
    0.000108242,
    0.000106812,
    0.000105381,
    0.000102520,
    0.000099182,
    0.000095367,
    0.000090122,
    0.000084400,
    0.000077724,
    0.000069618,
    0.000060558,
    0.000050545,
    0.000039577,
    0.000027180,
    0.000013828,
    -0.000000954,
    -0.000017166,
    -0.000034332,
    -0.000052929,
    -0.000072956,
    -0.000093937,
    -0.000116348,
    -0.000140190,
    -0.000165462,
    -0.000191212,
    -0.000218868,
    -0.000247478,
    -0.000277042,
    -0.000307560,
    -0.000339031,
    -0.000371456,
    -0.000404358,
    -0.000438213,
    -0.000472546,
    -0.000507355,
    -0.000542164,
    -0.000576973,
    -0.000611782,
    -0.000646591,
    -0.000680923,
    -0.000714302,
    -0.000747204,
    -0.000779152,
    -0.000809669,
    -0.000838757,
    -0.000866413,
    -0.000891685,
    -0.000915051,
    -0.000935555,
    -0.000954151,
    -0.000968933,
    -0.000980854,
    -0.000989437,
    -0.000994205,
    -0.000995159,
    -0.000991821,
    -0.000983715,
    0.000971317,
    0.000953674,
    0.000930786,
    0.000902653,
    0.000868797,
    0.000829220,
    0.000783920,
    0.000731945,
    0.000674248,
    0.000610352,
    0.000539303,
    0.000462532,
    0.000378609,
    0.000288486,
    0.000191689,
    0.000088215,
    -0.000021458,
    -0.000137329,
    -0.000259876,
    -0.000388145,
    -0.000522137,
    -0.000661850,
    -0.000806808,
    -0.000956535,
    -0.001111031,
    -0.001269817,
    -0.001432419,
    -0.001597881,
    -0.001766682,
    -0.001937389,
    -0.002110004,
    -0.002283096,
    -0.002457142,
    -0.002630711,
    -0.002803326,
    -0.002974033,
    -0.003141880,
    -0.003306866,
    -0.003467083,
    -0.003622532,
    -0.003771782,
    -0.003914356,
    -0.004048824,
    -0.004174709,
    -0.004290581,
    -0.004395962,
    -0.004489899,
    -0.004570484,
    -0.004638195,
    -0.004691124,
    -0.004728317,
    -0.004748821,
    -0.004752159,
    -0.004737377,
    -0.004703045,
    -0.004649162,
    -0.004573822,
    -0.004477024,
    -0.004357815,
    -0.004215240,
    -0.004049301,
    -0.003858566,
    -0.003643036,
    -0.003401756,
    0.003134727,
    0.002841473,
    0.002521515,
    0.002174854,
    0.001800537,
    0.001399517,
    0.000971317,
    0.000515938,
    0.000033379,
    -0.000475883,
    -0.001011848,
    -0.001573563,
    -0.002161503,
    -0.002774239,
    -0.003411293,
    -0.004072189,
    -0.004756451,
    -0.005462170,
    -0.006189346,
    -0.006937027,
    -0.007703304,
    -0.008487225,
    -0.009287834,
    -0.010103703,
    -0.010933399,
    -0.011775017,
    -0.012627602,
    -0.013489246,
    -0.014358521,
    -0.015233517,
    -0.016112804,
    -0.016994476,
    -0.017876148,
    -0.018756866,
    -0.019634247,
    -0.020506859,
    -0.021372318,
    -0.022228718,
    -0.023074150,
    -0.023907185,
    -0.024725437,
    -0.025527000,
    -0.026310921,
    -0.027073860,
    -0.027815342,
    -0.028532982,
    -0.029224873,
    -0.029890060,
    -0.030526638,
    -0.031132698,
    -0.031706810,
    -0.032248020,
    -0.032754898,
    -0.033225536,
    -0.033659935,
    -0.034055710,
    -0.034412861,
    -0.034730434,
    -0.035007000,
    -0.035242081,
    -0.035435200,
    -0.035586357,
    -0.035694122,
    -0.035758972,
    0.035780907,
    0.035758972,
    0.035694122,
    0.035586357,
    0.035435200,
    0.035242081,
    0.035007000,
    0.034730434,
    0.034412861,
    0.034055710,
    0.033659935,
    0.033225536,
    0.032754898,
    0.032248020,
    0.031706810,
    0.031132698,
    0.030526638,
    0.029890060,
    0.029224873,
    0.028532982,
    0.027815342,
    0.027073860,
    0.026310921,
    0.025527000,
    0.024725437,
    0.023907185,
    0.023074150,
    0.022228718,
    0.021372318,
    0.020506859,
    0.019634247,
    0.018756866,
    0.017876148,
    0.016994476,
    0.016112804,
    0.015233517,
    0.014358521,
    0.013489246,
    0.012627602,
    0.011775017,
    0.010933399,
    0.010103703,
    0.009287834,
    0.008487225,
    0.007703304,
    0.006937027,
    0.006189346,
    0.005462170,
    0.004756451,
    0.004072189,
    0.003411293,
    0.002774239,
    0.002161503,
    0.001573563,
    0.001011848,
    0.000475883,
    -0.000033379,
    -0.000515938,
    -0.000971317,
    -0.001399517,
    -0.001800537,
    -0.002174854,
    -0.002521515,
    -0.002841473,
    0.003134727,
    0.003401756,
    0.003643036,
    0.003858566,
    0.004049301,
    0.004215240,
    0.004357815,
    0.004477024,
    0.004573822,
    0.004649162,
    0.004703045,
    0.004737377,
    0.004752159,
    0.004748821,
    0.004728317,
    0.004691124,
    0.004638195,
    0.004570484,
    0.004489899,
    0.004395962,
    0.004290581,
    0.004174709,
    0.004048824,
    0.003914356,
    0.003771782,
    0.003622532,
    0.003467083,
    0.003306866,
    0.003141880,
    0.002974033,
    0.002803326,
    0.002630711,
    0.002457142,
    0.002283096,
    0.002110004,
    0.001937389,
    0.001766682,
    0.001597881,
    0.001432419,
    0.001269817,
    0.001111031,
    0.000956535,
    0.000806808,
    0.000661850,
    0.000522137,
    0.000388145,
    0.000259876,
    0.000137329,
    0.000021458,
    -0.000088215,
    -0.000191689,
    -0.000288486,
    -0.000378609,
    -0.000462532,
    -0.000539303,
    -0.000610352,
    -0.000674248,
    -0.000731945,
    -0.000783920,
    -0.000829220,
    -0.000868797,
    -0.000902653,
    -0.000930786,
    -0.000953674,
    0.000971317,
    0.000983715,
    0.000991821,
    0.000995159,
    0.000994205,
    0.000989437,
    0.000980854,
    0.000968933,
    0.000954151,
    0.000935555,
    0.000915051,
    0.000891685,
    0.000866413,
    0.000838757,
    0.000809669,
    0.000779152,
    0.000747204,
    0.000714302,
    0.000680923,
    0.000646591,
    0.000611782,
    0.000576973,
    0.000542164,
    0.000507355,
    0.000472546,
    0.000438213,
    0.000404358,
    0.000371456,
    0.000339031,
    0.000307560,
    0.000277042,
    0.000247478,
    0.000218868,
    0.000191212,
    0.000165462,
    0.000140190,
    0.000116348,
    0.000093937,
    0.000072956,
    0.000052929,
    0.000034332,
    0.000017166,
    0.000000954,
    -0.000013828,
    -0.000027180,
    -0.000039577,
    -0.000050545,
    -0.000060558,
    -0.000069618,
    -0.000077724,
    -0.000084400,
    -0.000090122,
    -0.000095367,
    -0.000099182,
    -0.000102520,
    -0.000105381,
    -0.000106812,
    -0.000108242,
    -0.000108719,
    -0.000108719,
    -0.000108242,
    -0.000107288,
    -0.000105858,
    -0.000103951,
    0.000101566,
    0.000099182,
    0.000096321,
    0.000093460,
    0.000090599,
    0.000087261,
    0.000083923,
    0.000080585,
    0.000076771,
    0.000073433,
    0.000070095,
    0.000066280,
    0.000062943,
    0.000059605,
    0.000055790,
    0.000052929,
    0.000049591,
    0.000046253,
    0.000043392,
    0.000040531,
    0.000037670,
    0.000034809,
    0.000032425,
    0.000030041,
    0.000027657,
    0.000025272,
    0.000023365,
    0.000021458,
    0.000019550,
    0.000018120,
    0.000016689,
    0.000014782,
    0.000013828,
    0.000012398,
    0.000011444,
    0.000010014,
    0.000009060,
    0.000008106,
    0.000007629,
    0.000006676,
    0.000006199,
    0.000005245,
    0.000004768,
    0.000004292,
    0.000003815,
    0.000003338,
    0.000003338,
    0.000002861,
    0.000002384,
    0.000002384,
    0.000001907,
    0.000001907,
    0.000001431,
    0.000001431,
    0.000000954,
    0.000000954,
    0.000000954,
    0.000000954,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
    0.000000477,
];

// MPEG Layer III Huffman codebook 15 from the standard table.
const HUFFMAN_CODES: [u16; 256] = [
    7, 12, 18, 53, 47, 76, 124, 108, 89, 123, 108, 119, 107, 81, 122, 63, 13, 5, 16, 27, 46, 36,
    61, 51, 42, 70, 52, 83, 65, 41, 59, 36, 19, 17, 15, 24, 41, 34, 59, 48, 40, 64, 50, 78, 62, 80,
    56, 33, 29, 28, 25, 43, 39, 63, 55, 93, 76, 59, 93, 72, 54, 75, 50, 29, 52, 22, 42, 40, 67, 57,
    95, 79, 72, 57, 89, 69, 49, 66, 46, 27, 77, 37, 35, 66, 58, 52, 91, 74, 62, 48, 79, 63, 90, 62,
    40, 38, 125, 32, 60, 56, 50, 92, 78, 65, 55, 87, 71, 51, 73, 51, 70, 30, 109, 53, 49, 94, 88,
    75, 66, 122, 91, 73, 56, 42, 64, 44, 21, 25, 90, 43, 41, 77, 73, 63, 56, 92, 77, 66, 47, 67,
    48, 53, 36, 20, 71, 34, 67, 60, 58, 49, 88, 76, 67, 106, 71, 54, 38, 39, 23, 15, 109, 53, 51,
    47, 90, 82, 58, 57, 48, 72, 57, 41, 23, 27, 62, 9, 86, 42, 40, 37, 70, 64, 52, 43, 70, 55, 42,
    25, 29, 18, 11, 11, 118, 68, 30, 55, 50, 46, 74, 65, 49, 39, 24, 16, 22, 13, 14, 7, 91, 44, 39,
    38, 34, 63, 52, 45, 31, 52, 28, 19, 14, 8, 9, 3, 123, 60, 58, 53, 47, 43, 32, 22, 37, 24, 17,
    12, 15, 10, 2, 1, 71, 37, 34, 30, 28, 20, 17, 26, 21, 16, 10, 6, 8, 6, 2, 0,
];
const HUFFMAN_LENGTHS: [u8; 256] = [
    3, 4, 5, 7, 7, 8, 9, 9, 9, 10, 10, 11, 11, 11, 12, 13, 4, 3, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10,
    10, 11, 11, 5, 5, 5, 6, 7, 7, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 6, 6, 6, 7, 7, 8, 8, 9, 9, 9,
    10, 10, 10, 11, 11, 11, 7, 6, 7, 7, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 8, 7, 7, 8, 8, 8,
    9, 9, 9, 9, 10, 10, 11, 11, 11, 12, 9, 7, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 12, 12, 9,
    8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11, 11, 12, 9, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 12, 12, 12, 9, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 10, 9, 9, 9, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 12, 13, 12, 10, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12,
    12, 13, 11, 10, 9, 10, 10, 10, 11, 11, 11, 11, 11, 11, 12, 12, 13, 13, 11, 10, 10, 10, 10, 11,
    11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 12, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13,
    12, 13, 12, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 13, 13, 13, 13,
];
