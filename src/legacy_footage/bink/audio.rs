//! Bink transform sound decoding. Packet input includes its decoded-byte count.

const CRITICAL_HZ: [u32; 25] = [
    100, 200, 300, 400, 510, 630, 770, 920, 1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700,
    4400, 5300, 6400, 7700, 9500, 12000, 15500, 24500,
];
const RUN: [usize; 16] = [2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 64];

struct Bits<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn read(&mut self, n: usize) -> Result<u32, String> {
        if n > 32
            || self
                .pos
                .checked_add(n)
                .is_none_or(|e| e > self.bytes.len() * 8)
        {
            return Err("Truncated Bink sound block".into());
        }
        let mut v = 0;
        for i in 0..n {
            v |= u32::from((self.bytes[(self.pos + i) / 8] >> ((self.pos + i) % 8)) & 1) << i;
        }
        self.pos += n;
        Ok(v)
    }
    fn align32(&mut self) -> Result<(), String> {
        let end = self
            .pos
            .checked_add(31)
            .ok_or("Bink sound bit offset overflow")?
            & !31;
        if end > self.bytes.len() * 8 {
            return Err("Truncated Bink sound alignment".into());
        }
        self.pos = end;
        Ok(())
    }
}

pub(super) struct Decoder {
    channels: usize,
    frame_len: usize,
    bands: Vec<usize>,
    root: f32,
    maximum: usize,
    previous: Vec<Vec<f32>>,
    first: bool,
}

impl Decoder {
    pub(super) fn new(rate: u32, flags: u16, max_decoded_bytes: u32) -> Result<Self, String> {
        if flags & 0x1000 == 0 {
            return Err("Bink RDFT sound decoding is not implemented".into());
        }
        if rate == 0 || rate > 384_000 {
            return Err("Invalid Bink sound rate".into());
        }
        let channels = if flags & 0x2000 != 0 { 2 } else { 1 };
        let frame_len = if rate < 22050 {
            512
        } else if rate < 44100 {
            1024
        } else {
            2048
        };
        let half_rate = rate.div_ceil(2);
        let mut count = 1;
        while count < 25 && half_rate > CRITICAL_HZ[count - 1] {
            count += 1;
        }
        let mut bands = vec![2];
        for &hz in &CRITICAL_HZ[..count - 1] {
            bands.push(((hz as usize * frame_len) / half_rate as usize) & !1);
        }
        bands.push(frame_len);
        let root = (frame_len as f32).sqrt() / 32768.0;
        Ok(Self {
            channels,
            frame_len,
            bands,
            root,
            maximum: max_decoded_bytes as usize,
            previous: vec![vec![0.0; frame_len / 16]; channels],
            first: true,
        })
    }
    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    fn scalar(bits: &mut Bits<'_>) -> Result<f32, String> {
        let exponent = bits.read(5)? as i32;
        let mantissa = bits.read(23)? as f32;
        let sign = bits.read(1)?;
        let value = mantissa * 2.0f32.powi(exponent - 23);
        Ok(if sign == 0 { value } else { -value })
    }

    fn block(&mut self, bits: &mut Bits<'_>) -> Result<Vec<f32>, String> {
        bits.read(2)?;
        let advance = self.frame_len - self.frame_len / 16;
        let mut planar = Vec::with_capacity(self.channels);
        for ch in 0..self.channels {
            let mut coeff = vec![0.0f32; self.frame_len];
            coeff[0] = Self::scalar(bits)? * self.root;
            coeff[1] = Self::scalar(bits)? * self.root;
            let quant_bits = 8;
            let mut quant = Vec::with_capacity(self.bands.len() - 1);
            for _ in 0..self.bands.len() - 1 {
                quant.push(
                    ((bits.read(quant_bits)?.min(95) as f32) * 0.15289164787221954).exp()
                        * self.root,
                );
            }
            let mut band = 0;
            let mut i = 2;
            while i < self.frame_len {
                let span = if bits.read(1)? != 0 {
                    RUN[bits.read(4)? as usize] * 8
                } else {
                    8
                };
                let end = (i + span).min(self.frame_len);
                let width = bits.read(4)? as usize;
                if width == 0 {
                    i = end;
                    while band + 1 < quant.len() && self.bands[band + 1] < i {
                        band += 1;
                    }
                    continue;
                }
                while i < end {
                    while band + 1 < quant.len() && self.bands[band + 1] <= i {
                        band += 1;
                    }
                    let magnitude = bits.read(width)? as f32;
                    if magnitude != 0.0 {
                        coeff[i] =
                            magnitude * quant[band] * if bits.read(1)? == 0 { 1.0 } else { -1.0 };
                    }
                    i += 1;
                }
            }
            // Inverse DCT-II, normalized to the transform's sample convention.
            let n = self.frame_len;
            let mut samples = inverse_cosine(&coeff);
            let overlap = n / 16;
            if !self.first {
                for (i, value) in samples[..overlap].iter_mut().enumerate() {
                    let weight = (i * self.channels + ch) as f32 / (overlap * self.channels) as f32;
                    *value = self.previous[ch][i] * (1.0 - weight) + *value * weight;
                }
            }
            self.previous[ch].copy_from_slice(&samples[n - overlap..]);
            planar.push(samples);
        }
        self.first = false;
        let mut interleaved = Vec::with_capacity(advance * self.channels);
        for i in 0..advance {
            for channel in &planar {
                interleaved.push(channel[i]);
            }
        }
        Ok(interleaved)
    }

    pub(super) fn decode_packet(&mut self, packet: &[u8]) -> Result<Vec<f32>, String> {
        if packet.len() < 4 {
            return Err("Bink sound packet has no sample count".into());
        }
        let decoded_bytes = u32::from_le_bytes(
            packet[..4]
                .try_into()
                .map_err(|_| "Bink sound count is truncated")?,
        ) as usize;
        if decoded_bytes == 0 {
            return Ok(Vec::new());
        }
        if decoded_bytes > self.maximum {
            return Err("Bink sound packet exceeds declared decoded size".into());
        }
        let bytes_per_block = (self.frame_len - self.frame_len / 16) * self.channels * 2;
        if decoded_bytes % (self.channels * 2) != 0 {
            return Err("Bink sound packet has an invalid decoded sample count".into());
        }
        let blocks = decoded_bytes.div_ceil(bytes_per_block);
        let mut bits = Bits {
            bytes: packet,
            pos: 32,
        };
        let mut output = Vec::new();
        output
            .try_reserve_exact(blocks * bytes_per_block / 2)
            .map_err(|_| "Not enough memory for Bink sound")?;
        for index in 0..blocks {
            output.extend(
                self.block(&mut bits)
                    .map_err(|e| format!("Bink sound block {index} at bit {}: {e}", bits.pos))?,
            );
            bits.align32()?;
        }
        output.truncate(decoded_bytes / 2);
        Ok(output)
    }
}

// The even, phase-shifted spectrum of a real inverse Fourier transform is
// mathematically the inverse cosine series used by this sound format.
fn inverse_cosine(coeff: &[f32]) -> Vec<f32> {
    let size = coeff.len() * 2;
    let mut real = vec![0.0f64; size];
    let mut imag = vec![0.0f64; size];
    real[0] = 4.0 * coeff[0] as f64;
    for (k, &value) in coeff.iter().enumerate().skip(1) {
        let phase = std::f64::consts::PI * k as f64 / size as f64;
        let (s, c) = phase.sin_cos();
        real[k] = 2.0 * value as f64 * c;
        imag[k] = 2.0 * value as f64 * s;
        real[size - k] = real[k];
        imag[size - k] = -imag[k];
    }
    let mut j = 0;
    for i in 1..size {
        let mut bit = size >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            real.swap(i, j);
            imag.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= size {
        let angle = std::f64::consts::TAU / len as f64;
        let (step_s, step_c) = angle.sin_cos();
        for start in (0..size).step_by(len) {
            let (mut wr, mut wi) = (1.0, 0.0);
            for offset in 0..len / 2 {
                let a = start + offset;
                let b = a + len / 2;
                let vr = real[b] * wr - imag[b] * wi;
                let vi = real[b] * wi + imag[b] * wr;
                real[b] = real[a] - vr;
                imag[b] = imag[a] - vi;
                real[a] += vr;
                imag[a] += vi;
                let next = wr * step_c - wi * step_s;
                wi = wr * step_s + wi * step_c;
                wr = next;
            }
        }
        len <<= 1;
    }
    real[..coeff.len()]
        .iter()
        .map(|v| (v / size as f64) as f32)
        .collect()
}
