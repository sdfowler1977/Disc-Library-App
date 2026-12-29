//! CRC checksums used by the sector manifest and by the CD-DA error detection
//! code carried inside a raw 2352-byte sector.
//!
//! The archive computes two independent checksums per sector group so a
//! manifest can prove bit-exactness: a 32-bit CRC for fast field detection and
//! a SHA-256 digest for the cryptographic claim.

/// The reflected CRC-32 polynomial (0x04C11DB7) in its bit-reversed form.
const CRC32_POLY: u32 = 0xEDB8_8320;

/// A running CRC-32 (IEEE 802.3, reflected, initial and final value inverted).
#[derive(Debug, Clone)]
pub struct Crc32 {
    state: u32,
}

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    /// Start a new checksum over an empty buffer.
    pub fn new() -> Self {
        Self { state: 0xFFFF_FFFF }
    }

    /// Fold `data` into the running checksum.
    pub fn update(&mut self, data: &[u8]) {
        let mut state = self.state;
        for &byte in data {
            state ^= u32::from(byte);
            for _ in 0..8 {
                let mask = (state & 1).wrapping_neg();
                state = (state >> 1) ^ (CRC32_POLY & mask);
            }
        }
        self.state = state;
    }

    /// The checksum of everything folded in so far.
    pub fn finish(&self) -> u32 {
        self.state ^ 0xFFFF_FFFF
    }
}

/// The CRC-32 of a complete buffer.
pub fn crc32(data: &[u8]) -> u32 {
    let mut running = Crc32::new();
    running.update(data);
    running.finish()
}

/// The CRC-16/CCITT-FALSE checksum of a complete buffer, used to check the
/// error detection code a CD-DA sector carries over its audio payload.
pub fn crc16(data: &[u8]) -> u16 {
    let mut crc: u16 = 0xFFFF;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            if crc & 0x8000 != 0 {
                crc = (crc << 1) ^ 0x1021;
            } else {
                crc <<= 1;
            }
        }
    }
    crc
}

/// The CRC-32 of a buffer rendered as eight lowercase hexadecimal digits.
pub fn crc32_hex(data: &[u8]) -> String {
    format!("{:08x}", crc32(data))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_published_vectors() {
        assert_eq!(crc32(b""), 0x0000_0000);
        assert_eq!(crc32(b"a"), 0xE8B7_BE43);
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(
            crc32(b"The quick brown fox jumps over the lazy dog"),
            0x414F_A339
        );
    }

    #[test]
    fn crc32_folds_incrementally() {
        let data: Vec<u8> = (0u8..=255).collect();
        let whole = crc32(&data);
        let mut running = Crc32::new();
        for chunk in data.chunks(7) {
            running.update(chunk);
        }
        assert_eq!(running.finish(), whole);
    }

    #[test]
    fn crc16_matches_the_published_vector() {
        assert_eq!(crc16(b"123456789"), 0x29B1);
        assert_eq!(crc16(b""), 0xFFFF);
    }
}
