//! The MQ arithmetic coder of a JPEG 2000 code-block (ITU-T T.800 Annex C).
//!
//! The coder carries nineteen adaptive binary contexts. Nine of them select the
//! significance context of a coefficient, five carry the sign context, three the
//! magnitude refinement context, one the run-length context of an aggregated
//! column and one the uniform context. Each context owns a probability state
//! that walks the forty-seven state table entries of the standard.
//!
//! The decoder reads a code-block chunk, the encoder writes one. Both keep the
//! context states across chunks, which is what lets a code-block be split into
//! several contributions without losing the adaptation.

/// The number of adaptive contexts in the coder.
pub const NUM_CTXS: usize = 19;

/// The first significance context.
pub const CTXNO_ZC: usize = 0;
/// The first sign context.
pub const CTXNO_SC: usize = 9;
/// The first magnitude refinement context.
pub const CTXNO_MAG: usize = 14;
/// The run-length context of an aggregated column.
pub const CTXNO_AGG: usize = 17;
/// The uniform context.
pub const CTXNO_UNI: usize = 18;

/// The state of a context: the interval bound, the more probable symbol, and
/// the next state after an MPS or an LPS.
type State = (u32, u8, u8, u8);

/// The forty-seven probability states of the standard, one entry per
/// probability and more-probable-symbol pair.
const STATES: [State; 94] = [
    (0x5601, 0, 2, 3),
    (0x5601, 1, 3, 2),
    (0x3401, 0, 4, 12),
    (0x3401, 1, 5, 13),
    (0x1801, 0, 6, 18),
    (0x1801, 1, 7, 19),
    (0x0ac1, 0, 8, 24),
    (0x0ac1, 1, 9, 25),
    (0x0521, 0, 10, 58),
    (0x0521, 1, 11, 59),
    (0x0221, 0, 76, 66),
    (0x0221, 1, 77, 67),
    (0x5601, 0, 14, 13),
    (0x5601, 1, 15, 12),
    (0x5401, 0, 16, 28),
    (0x5401, 1, 17, 29),
    (0x4801, 0, 18, 28),
    (0x4801, 1, 19, 29),
    (0x3801, 0, 20, 28),
    (0x3801, 1, 21, 29),
    (0x3001, 0, 22, 34),
    (0x3001, 1, 23, 35),
    (0x2401, 0, 24, 36),
    (0x2401, 1, 25, 37),
    (0x1c01, 0, 26, 40),
    (0x1c01, 1, 27, 41),
    (0x1601, 0, 58, 42),
    (0x1601, 1, 59, 43),
    (0x5601, 0, 30, 29),
    (0x5601, 1, 31, 28),
    (0x5401, 0, 32, 28),
    (0x5401, 1, 33, 29),
    (0x5101, 0, 34, 30),
    (0x5101, 1, 35, 31),
    (0x4801, 0, 36, 32),
    (0x4801, 1, 37, 33),
    (0x3801, 0, 38, 34),
    (0x3801, 1, 39, 35),
    (0x3401, 0, 40, 36),
    (0x3401, 1, 41, 37),
    (0x3001, 0, 42, 38),
    (0x3001, 1, 43, 39),
    (0x2801, 0, 44, 38),
    (0x2801, 1, 45, 39),
    (0x2401, 0, 46, 40),
    (0x2401, 1, 47, 41),
    (0x2201, 0, 48, 42),
    (0x2201, 1, 49, 43),
    (0x1c01, 0, 50, 44),
    (0x1c01, 1, 51, 45),
    (0x1801, 0, 52, 46),
    (0x1801, 1, 53, 47),
    (0x1601, 0, 54, 48),
    (0x1601, 1, 55, 49),
    (0x1401, 0, 56, 50),
    (0x1401, 1, 57, 51),
    (0x1201, 0, 58, 52),
    (0x1201, 1, 59, 53),
    (0x1101, 0, 60, 54),
    (0x1101, 1, 61, 55),
    (0x0ac1, 0, 62, 56),
    (0x0ac1, 1, 63, 57),
    (0x09c1, 0, 64, 58),
    (0x09c1, 1, 65, 59),
    (0x08a1, 0, 66, 60),
    (0x08a1, 1, 67, 61),
    (0x0521, 0, 68, 62),
    (0x0521, 1, 69, 63),
    (0x0441, 0, 70, 64),
    (0x0441, 1, 71, 65),
    (0x02a1, 0, 72, 66),
    (0x02a1, 1, 73, 67),
    (0x0221, 0, 74, 68),
    (0x0221, 1, 75, 69),
    (0x0141, 0, 76, 70),
    (0x0141, 1, 77, 71),
    (0x0111, 0, 78, 72),
    (0x0111, 1, 79, 73),
    (0x0085, 0, 80, 74),
    (0x0085, 1, 81, 75),
    (0x0049, 0, 82, 76),
    (0x0049, 1, 83, 77),
    (0x0025, 0, 84, 78),
    (0x0025, 1, 85, 79),
    (0x0015, 0, 86, 80),
    (0x0015, 1, 87, 81),
    (0x0009, 0, 88, 82),
    (0x0009, 1, 89, 83),
    (0x0005, 0, 90, 84),
    (0x0005, 1, 91, 85),
    (0x0001, 0, 90, 86),
    (0x0001, 1, 91, 87),
    (0x5601, 0, 92, 92),
    (0x5601, 1, 93, 93),
];

/// Restores every context to its initial state.
fn initial_states() -> [u8; NUM_CTXS] {
    [0u8; NUM_CTXS]
}

/// Applies the initial state assignment of the standard: the uniform context
/// keeps a fixed probability, the aggregation context starts at probability
/// three and the significance contexts start at probability four.
pub fn reset_states(states: &mut [u8; NUM_CTXS]) {
    *states = initial_states();
    states[CTXNO_UNI] = 92;
    states[CTXNO_AGG] = 6;
    states[CTXNO_ZC] = 8;
}

/// The arithmetic decoder of a code-block chunk.
pub struct Decoder<'a> {
    data: &'a [u8],
    pos: usize,
    c: u32,
    a: u32,
    ct: i32,
    states: [u8; NUM_CTXS],
    markers: u32,
}

impl<'a> Decoder<'a> {
    /// Starts a decoder over a chunk with fresh context states.
    pub fn new(data: &'a [u8]) -> Self {
        let mut decoder = Decoder {
            data,
            pos: 0,
            c: 0,
            a: 0x8000,
            ct: 0,
            states: initial_states(),
            markers: 0,
        };
        reset_states(&mut decoder.states);
        decoder.start_chunk(data);
        decoder
    }

    /// Restarts the byte stream on the next chunk, keeping the context states.
    pub fn start_chunk(&mut self, data: &'a [u8]) {
        self.data = data;
        self.pos = 0;
        self.c = if data.is_empty() {
            0xff << 16
        } else {
            (data[0] as u32) << 16
        };
        self.byte_in();
        self.c <<= 7;
        self.ct -= 7;
        self.a = 0x8000;
        self.markers = 0;
    }

    /// Restarts the byte stream on a chunk that carries raw bits instead of
    /// arithmetic coded ones.
    pub fn start_raw(&mut self, data: &'a [u8]) {
        self.data = data;
        self.pos = 0;
        self.c = 0;
        self.ct = 0;
        self.markers = 0;
    }

    /// Restores the context states to their initial values.
    pub fn reset_contexts(&mut self) {
        reset_states(&mut self.states);
    }

    /// The number of end-of-stream markers the decoder ran into.
    #[allow(dead_code)]
    pub fn markers(&self) -> u32 {
        self.markers
    }

    /// The byte the stream holds at an index, past the end it holds the
    /// artificial marker the standard appends to a chunk.
    #[inline]
    fn byte_at(&self, index: usize) -> u8 {
        if index < self.data.len() {
            self.data[index]
        } else {
            0xff
        }
    }

    /// Pulls the next byte into the register.
    #[inline]
    fn byte_in(&mut self) {
        let next = self.byte_at(self.pos + 1);
        if self.byte_at(self.pos) == 0xff {
            if next > 0x8f {
                self.c += 0xff00;
                self.ct = 8;
                self.markers += 1;
            } else {
                self.pos += 1;
                self.c += (next as u32) << 9;
                self.ct = 7;
            }
        } else {
            self.pos += 1;
            self.c += (next as u32) << 8;
            self.ct = 8;
        }
    }

    /// Renormalises the interval.
    #[inline]
    fn renorm(&mut self) {
        loop {
            if self.ct == 0 {
                self.byte_in();
            }
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.a >= 0x8000 {
                break;
            }
        }
    }

    /// Decodes one symbol in the given context.
    #[inline]
    pub fn decode(&mut self, ctx: usize) -> u32 {
        let state = self.states[ctx] as usize;
        let (qeval, mps, nmps, nlps) = STATES[state];
        self.a -= qeval;
        if (self.c >> 16) < qeval {
            if self.a < qeval {
                self.a = qeval;
                self.states[ctx] = nmps;
                self.renorm();
                mps as u32
            } else {
                self.a = qeval;
                self.states[ctx] = nlps;
                self.renorm();
                1 - mps as u32
            }
        } else {
            self.c -= qeval << 16;
            if (self.a & 0x8000) == 0 {
                let bit = if self.a < qeval {
                    self.states[ctx] = nlps;
                    1 - mps as u32
                } else {
                    self.states[ctx] = nmps;
                    mps as u32
                };
                self.renorm();
                bit
            } else {
                mps as u32
            }
        }
    }

    /// Decodes one symbol without arithmetic coding, the raw mode the standard
    /// allows for the last passes of a code-block.
    #[inline]
    pub fn raw_decode(&mut self) -> u32 {
        if self.ct == 0 {
            if self.c == 0xff {
                let next = self.byte_at(self.pos);
                if next > 0x8f {
                    self.c = 0xff;
                    self.ct = 8;
                } else {
                    self.c = next as u32;
                    self.pos += 1;
                    self.ct = 7;
                }
            } else {
                self.c = self.byte_at(self.pos) as u32;
                self.pos += 1;
                self.ct = 8;
            }
        }
        self.ct -= 1;
        (self.c >> self.ct) & 1
    }
}

/// The arithmetic encoder of a code-block.
#[derive(Clone)]
pub struct Encoder {
    out: Vec<u8>,
    c: u32,
    a: u32,
    ct: i32,
    states: [u8; NUM_CTXS],
    bypass_bits: u8,
    bypass_buf: u8,
    bypass_after_ff: bool,
}

impl Default for Encoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Encoder {
    /// Starts an encoder with fresh context states.
    pub fn new() -> Self {
        let mut encoder = Encoder {
            out: Vec::new(),
            c: 0,
            a: 0x8000,
            ct: 12,
            states: initial_states(),
            bypass_bits: 0,
            bypass_buf: 0,
            bypass_after_ff: false,
        };
        reset_states(&mut encoder.states);
        encoder
    }

    /// Starts a fresh MQ segment while preserving context states.
    pub fn restart_mq(&mut self) {
        self.c = 0;
        self.a = 0x8000;
        self.ct = 12;
    }

    /// Restores every context to its initial state.
    pub fn reset_contexts(&mut self) {
        reset_states(&mut self.states);
    }

    /// The bytes written so far.
    pub fn bytes(&self) -> &[u8] {
        &self.out
    }

    /// Consumes the encoder and returns the encoded byte buffer.
    pub fn into_bytes(self) -> Vec<u8> {
        self.out
    }

    /// Computes the exact byte buffer that would result if the MQ stream were
    /// terminated right now, without mutating the active coder state.
    pub fn snapshot_flushed(&self) -> Vec<u8> {
        let mut copy = self.clone();
        copy.flush();
        copy.out
    }

    /// Writes the current register out, stuffing a zero bit after a full byte.
    #[inline]
    fn byte_out(&mut self) {
        let previous_full = self.out.last().copied() == Some(0xff);
        if previous_full {
            self.out.push((self.c >> 20) as u8);
            self.c &= 0xfffff;
            self.ct = 7;
        } else if (self.c & 0x8000000) == 0 {
            self.out.push((self.c >> 19) as u8);
            self.c &= 0x7ffff;
            self.ct = 8;
        } else {
            if let Some(byte) = self.out.last_mut() {
                *byte = byte.wrapping_add(1);
            }
            if self.out.last().copied() == Some(0xff) {
                self.c &= 0x7ffffff;
                self.out.push((self.c >> 20) as u8);
                self.c &= 0xfffff;
                self.ct = 7;
            } else {
                self.out.push((self.c >> 19) as u8);
                self.c &= 0x7ffff;
                self.ct = 8;
            }
        }
    }

    /// Renormalises the interval, writing a byte out when the register fills.
    #[inline]
    fn renorm(&mut self) {
        loop {
            self.a <<= 1;
            self.c <<= 1;
            self.ct -= 1;
            if self.ct == 0 {
                self.byte_out();
            }
            if (self.a & 0x8000) != 0 {
                break;
            }
        }
    }

    /// Encodes one symbol in the given context.
    #[inline]
    pub fn encode(&mut self, ctx: usize, bit: u32) {
        let state = self.states[ctx] as usize;
        let (qeval, mps, nmps, nlps) = STATES[state];
        if mps as u32 == bit {
            self.a -= qeval;
            if (self.a & 0x8000) == 0 {
                if self.a < qeval {
                    self.a = qeval;
                } else {
                    self.c += qeval;
                }
                self.states[ctx] = nmps;
                self.renorm();
            } else {
                self.c += qeval;
            }
        } else {
            self.a -= qeval;
            if self.a < qeval {
                self.c += qeval;
            } else {
                self.a = qeval;
            }
            self.states[ctx] = nlps;
            self.renorm();
        }
    }

    /// Starts a run of raw (bypass) bits.
    pub fn bypass_init(&mut self) {
        self.bypass_bits = 8;
        self.bypass_buf = 0;
        self.bypass_after_ff = false;
    }

    /// Writes one raw bit in bypass mode with T.800 0xFF bit-stuffing.
    pub fn bypass_encode(&mut self, bit: u32) {
        self.bypass_bits -= 1;
        self.bypass_buf |= ((bit & 1) as u8) << self.bypass_bits;
        if self.bypass_bits == 0 {
            let emitted = self.bypass_buf;
            self.out.push(emitted);
            self.bypass_after_ff = emitted == 0xff;
            self.bypass_bits = if self.bypass_after_ff { 7 } else { 8 };
            self.bypass_buf = 0;
        }
    }

    /// Terminates a raw bypass segment using alternating 0,1,0,1... padding.
    pub fn bypass_flush(&mut self) {
        let full = if self.bypass_after_ff { 7 } else { 8 };
        if self.bypass_bits < full || self.bypass_after_ff {
            let mut pad = 0u32;
            while self.bypass_bits > 0 {
                self.bypass_bits -= 1;
                self.bypass_buf |= ((pad & 1) as u8) << self.bypass_bits;
                pad ^= 1;
            }
            self.out.push(self.bypass_buf);
            self.bypass_buf = 0;
            self.bypass_bits = 8;
            self.bypass_after_ff = false;
        }
    }

    /// Ends the arithmetic stream with standard T.800 FLUSH termination.
    pub fn flush(&mut self) {
        let limit = self.c + self.a;
        self.c |= 0xffff;
        if self.c >= limit {
            self.c -= 0x8000;
        }
        self.c <<= self.ct;
        self.byte_out();
        self.c <<= self.ct;
        self.byte_out();
        if self.out.last().copied() == Some(0xff) {
            self.out.pop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_symbols() {
        let mut encoder = Encoder::new();
        let mut symbols: Vec<(usize, u32)> = Vec::new();
        for i in 0..500u32 {
            let ctx = (i % 19) as usize;
            let bit = if i % 3 == 0 { 1 } else { 0 };
            symbols.push((ctx, bit));
            encoder.encode(ctx, bit);
        }
        encoder.flush();
        let bytes = encoder.bytes().to_vec();

        let mut decoder = Decoder::new(&bytes);
        for (ctx, bit) in symbols {
            assert_eq!(decoder.decode(ctx), bit, "symbol mismatch");
        }
    }

    #[test]
    fn round_trips_alternating_contexts() {
        let mut encoder = Encoder::new();
        let mut symbols: Vec<(usize, u32)> = Vec::new();
        for i in 0..2000u32 {
            let ctx = (i % 5) as usize + 9;
            let bit = (i / 5) % 2;
            symbols.push((ctx, bit));
            encoder.encode(ctx, bit);
        }
        encoder.flush();
        let bytes = encoder.bytes().to_vec();

        let mut decoder = Decoder::new(&bytes);
        for (ctx, bit) in symbols {
            assert_eq!(decoder.decode(ctx), bit, "symbol mismatch");
        }
    }

    #[test]
    fn raw_bits_survive_the_stream() {
        let mut encoder = Encoder::new();
        let bits: Vec<u32> = (0..64).map(|i| i % 2).collect();
        encoder.bypass_init();
        for &bit in &bits {
            encoder.bypass_encode(bit);
        }
        encoder.bypass_flush();
        let bytes = encoder.bytes().to_vec();
        let mut decoder = Decoder::new(&[]);
        decoder.start_raw(&bytes);
        for bit in bits {
            assert_eq!(decoder.raw_decode(), bit, "raw bit mismatch");
        }
    }
}
