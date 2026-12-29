//! Pure-Rust Blu-ray AACS (Advanced Access Content System) and BD+ conversion-table
//! decryption engine.
//!
//! Implements FIPS-197 AES-128 (ECB, CBC, AACS AES-G3), FIPS-180-4 SHA-1 Disc ID
//! calculation, `AACS/Unit_Key_RO.inf` and `AACS/MKB_RO.inf` parsing, standard
//! `KEYDB.cfg` resolution (`U` Unit Keys, `V` Volume Unique Keys, `M` Media Keys,
//! `I` Volume IDs), 6,144-byte BDAV aligned-unit `.m2ts` decryption, and optional
//! BD+ `.convtab` segment repair — 100% pure Rust with zero external binaries or DLLs.

use crate::disc::R;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// One Blu-ray BDAV aligned unit: 32 × 192-byte transport units = 6,144 bytes.
pub const ALIGNED_UNIT_SIZE: usize = 6144;
/// Official AACS §3.10.2.2 AES-128-CBC initialization vector for BDAV aligned units.
pub const AACS_IV: [u8; 16] = [
    0x0B, 0xA0, 0xF8, 0xDD, 0xFE, 0xA6, 0x1F, 0xB3, 0xD8, 0xDF, 0x9F, 0x56, 0x6A, 0x05, 0x0F, 0x78,
];
/// Official AACS Verify Media Key plaintext prefix (`0x0123456789ABCDEF`).
const VERIFY_MK_MAGIC: [u8; 8] = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF];

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-197 AES-128 (ECB, CBC, AACS AES-G3)
// ---------------------------------------------------------------------------

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];

#[inline(always)]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1) * 0x1b)
}

#[inline(always)]
fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        if (b & 1) != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

#[derive(Clone)]
pub struct Aes128 {
    rk: [[u8; 16]; 11],
}

impl Aes128 {
    pub fn new(key: &[u8; 16]) -> Self {
        let mut rk = [[0u8; 16]; 11];
        rk[0] = *key;
        for r in 1..=10 {
            let prev = rk[r - 1];
            let mut t = [
                SBOX[prev[13] as usize] ^ RCON[r - 1],
                SBOX[prev[14] as usize],
                SBOX[prev[15] as usize],
                SBOX[prev[12] as usize],
            ];
            for i in 0..4 {
                t[i] ^= prev[i];
                rk[r][i] = t[i];
            }
            for col in 1..4 {
                for i in 0..4 {
                    rk[r][col * 4 + i] = rk[r][(col - 1) * 4 + i] ^ prev[col * 4 + i];
                }
            }
        }
        Self { rk }
    }

    pub fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..10 {
            for b in &mut s {
                *b = SBOX[*b as usize];
            }
            // ShiftRows
            let tmp = s;
            s[1] = tmp[5];
            s[5] = tmp[9];
            s[9] = tmp[13];
            s[13] = tmp[1];
            s[2] = tmp[10];
            s[6] = tmp[14];
            s[10] = tmp[2];
            s[14] = tmp[6];
            s[3] = tmp[15];
            s[7] = tmp[3];
            s[11] = tmp[7];
            s[15] = tmp[11];
            // MixColumns
            for c in 0..4 {
                let i = c * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                let t = a0 ^ a1 ^ a2 ^ a3;
                s[i] = a0 ^ t ^ xtime(a0 ^ a1);
                s[i + 1] = a1 ^ t ^ xtime(a1 ^ a2);
                s[i + 2] = a2 ^ t ^ xtime(a2 ^ a3);
                s[i + 3] = a3 ^ t ^ xtime(a3 ^ a0);
            }
            for i in 0..16 {
                s[i] ^= self.rk[r][i];
            }
        }
        for b in &mut s {
            *b = SBOX[*b as usize];
        }
        let tmp = s;
        s[1] = tmp[5];
        s[5] = tmp[9];
        s[9] = tmp[13];
        s[13] = tmp[1];
        s[2] = tmp[10];
        s[6] = tmp[14];
        s[10] = tmp[2];
        s[14] = tmp[6];
        s[3] = tmp[15];
        s[7] = tmp[3];
        s[11] = tmp[7];
        s[15] = tmp[11];
        for i in 0..16 {
            s[i] ^= self.rk[10][i];
        }
        s
    }

    pub fn decrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[10][i];
        }
        for r in (1..10).rev() {
            // InvShiftRows
            let tmp = s;
            s[1] = tmp[13];
            s[5] = tmp[1];
            s[9] = tmp[5];
            s[13] = tmp[9];
            s[2] = tmp[10];
            s[6] = tmp[14];
            s[10] = tmp[2];
            s[14] = tmp[6];
            s[3] = tmp[7];
            s[7] = tmp[11];
            s[11] = tmp[15];
            s[15] = tmp[3];
            // InvSubBytes
            for b in &mut s {
                *b = INV_SBOX[*b as usize];
            }
            // AddRoundKey
            for i in 0..16 {
                s[i] ^= self.rk[r][i];
            }
            // InvMixColumns
            for c in 0..4 {
                let i = c * 4;
                let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                s[i] = gmul(a0, 14) ^ gmul(a1, 11) ^ gmul(a2, 13) ^ gmul(a3, 9);
                s[i + 1] = gmul(a0, 9) ^ gmul(a1, 14) ^ gmul(a2, 11) ^ gmul(a3, 13);
                s[i + 2] = gmul(a0, 13) ^ gmul(a1, 9) ^ gmul(a2, 14) ^ gmul(a3, 11);
                s[i + 3] = gmul(a0, 11) ^ gmul(a1, 13) ^ gmul(a2, 9) ^ gmul(a3, 14);
            }
        }
        let tmp = s;
        s[1] = tmp[13];
        s[5] = tmp[1];
        s[9] = tmp[5];
        s[13] = tmp[9];
        s[2] = tmp[10];
        s[6] = tmp[14];
        s[10] = tmp[2];
        s[14] = tmp[6];
        s[3] = tmp[7];
        s[7] = tmp[11];
        s[11] = tmp[15];
        s[15] = tmp[3];
        for b in &mut s {
            *b = INV_SBOX[*b as usize];
        }
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        s
    }

    /// Decrypts a slice whose length is a multiple of 16 bytes in-place with AES-128-CBC.
    pub fn decrypt_cbc_in_place(&self, iv: &[u8; 16], data: &mut [u8]) {
        let mut prev = *iv;
        for chunk in data.chunks_exact_mut(16) {
            let ct: [u8; 16] = chunk.try_into().unwrap();
            let mut pt = self.decrypt_block(&ct);
            for i in 0..16 {
                pt[i] ^= prev[i];
            }
            chunk.copy_from_slice(&pt);
            prev = ct;
        }
    }

    /// Encrypts a slice whose length is a multiple of 16 bytes in-place with AES-128-CBC.
    #[cfg(test)]
    pub fn encrypt_cbc_in_place(&self, iv: &[u8; 16], data: &mut [u8]) {
        let mut prev = *iv;
        for chunk in data.chunks_exact_mut(16) {
            let mut block: [u8; 16] = chunk.try_into().unwrap();
            for i in 0..16 {
                block[i] ^= prev[i];
            }
            let ct = self.encrypt_block(&block);
            chunk.copy_from_slice(&ct);
            prev = ct;
        }
    }
}

/// Official AACS AES-G3 one-way function: `AES-128-ECB_enc(key, data) XOR data`.
pub fn aes_g3(key: &[u8; 16], data: &[u8; 16]) -> [u8; 16] {
    let aes = Aes128::new(key);
    let mut out = aes.encrypt_block(data);
    for i in 0..16 {
        out[i] ^= data[i];
    }
    out
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS-180-4 SHA-1 (for AACS Disc ID = SHA-1(Unit_Key_RO.inf))
// ---------------------------------------------------------------------------

pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 80];
    for block in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }
    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

pub fn hex_upper(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02X}");
    }
    s
}

fn parse_hex_exact<const N: usize>(raw: &str) -> Option<[u8; N]> {
    let trimmed = raw
        .trim()
        .strip_prefix("0x")
        .or_else(|| raw.trim().strip_prefix("0X"))
        .unwrap_or(raw.trim());
    if trimmed.len() != N * 2 {
        return None;
    }
    let mut out = [0u8; N];
    for i in 0..N {
        out[i] = u8::from_str_radix(&trimmed[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(out)
}

// ---------------------------------------------------------------------------
// AACS/Unit_Key_RO.inf & AACS/MKB_RO.inf Parsers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct UnitKeyInfo {
    pub disc_id: [u8; 20],
    pub disc_id_hex: String,
    pub bus_encryption_enabled: bool,
    pub encrypted_unit_keys: Vec<[u8; 16]>,
}

/// Parses `AACS/Unit_Key_RO.inf` according to AACS Blu-ray Disc Pre-recorded Book §3.10.2.
pub fn parse_unit_key_ro(bytes: &[u8]) -> R<UnitKeyInfo> {
    if bytes.len() < 48 {
        return Err("AACS/Unit_Key_RO.inf is truncated".into());
    }
    let disc_id = sha1(bytes);
    let disc_id_hex = hex_upper(&disc_id);
    // Byte 16: bit 7 is the Bus Encryption Enabled (BEE) flag.
    let bus_encryption_enabled = (bytes[16] & 0x80) != 0;
    // Bytes 20..24: big-endian byte offset to CPS Unit Key data block.
    let uk_offset = u32::from_be_bytes(bytes[20..24].try_into().unwrap()) as usize;
    if uk_offset == 0 || uk_offset + 16 > bytes.len() {
        return Err("AACS/Unit_Key_RO.inf has an invalid unit key table offset".into());
    }
    // At uk_offset: u16 number of CPS Unit Keys (big-endian), followed by 14 reserved bytes,
    // followed by `count` × 16-byte encrypted CPS Unit Keys.
    let count = u16::from_be_bytes([bytes[uk_offset], bytes[uk_offset + 1]]) as usize;
    let keys_start = uk_offset + 16;
    if count == 0 || keys_start + count * 16 > bytes.len() {
        return Err("AACS/Unit_Key_RO.inf unit key array is truncated".into());
    }
    let mut encrypted_unit_keys = Vec::with_capacity(count);
    for i in 0..count {
        let off = keys_start + i * 16;
        encrypted_unit_keys.push(bytes[off..off + 16].try_into().unwrap());
    }
    Ok(UnitKeyInfo {
        disc_id,
        disc_id_hex,
        bus_encryption_enabled,
        encrypted_unit_keys,
    })
}

#[derive(Debug, Clone, Default)]
pub struct MkbInfo {
    pub mkb_type: u32,
    pub mkb_version: u32,
    pub verify_media_key_data: Option<[u8; 16]>,
}

/// Parses `AACS/MKB_RO.inf` record headers (Type & Version `0x10`, Verify Media Key `0x05`).
pub fn parse_mkb_ro(bytes: &[u8]) -> MkbInfo {
    let mut info = MkbInfo::default();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let rec_type = bytes[pos];
        let rec_len = ((usize::from(bytes[pos + 1]) << 16)
            | (usize::from(bytes[pos + 2]) << 8)
            | usize::from(bytes[pos + 3])) as usize;
        if rec_len < 4 || pos + rec_len > bytes.len() {
            break;
        }
        match rec_type {
            0x10 if rec_len >= 12 => {
                info.mkb_type = u32::from_be_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
                info.mkb_version = u32::from_be_bytes(bytes[pos + 8..pos + 12].try_into().unwrap());
            }
            0x05 if rec_len >= 20 => {
                info.verify_media_key_data = Some(bytes[pos + 4..pos + 20].try_into().unwrap());
            }
            0x02 => break, // End of Media Key Block
            _ => {}
        }
        pos += rec_len;
    }
    info
}

/// Verifies a candidate Media Key against an MKB `0x05` Verify Media Key record.
pub fn verify_media_key(mk: &[u8; 16], verify_data: &[u8; 16]) -> bool {
    let pt = Aes128::new(mk).decrypt_block(verify_data);
    pt[..8] == VERIFY_MK_MAGIC
}

// ---------------------------------------------------------------------------
// Standard KEYDB.cfg Parser & Multi-Location Discovery
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct KeyDbDiscEntry {
    pub title: String,
    pub unit_keys: Vec<(usize, [u8; 16])>,
    pub vuk: Option<[u8; 16]>,
    pub media_key: Option<[u8; 16]>,
    pub volume_id: Option<[u8; 16]>,
}

#[derive(Debug, Clone, Default)]
pub struct KeyDb {
    pub discs: HashMap<[u8; 20], KeyDbDiscEntry>,
    pub processing_keys: Vec<[u8; 16]>,
}

impl KeyDb {
    pub fn parse(text: &str) -> Self {
        let mut db = Self::default();
        for raw_line in text.lines() {
            let line = raw_line.split(';').next().unwrap_or("").trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            // Global processing key: `| PK | 0x...`
            if line.starts_with('|') {
                let parts: Vec<&str> = line
                    .split('|')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .collect();
                if parts.len() >= 2 && parts[0].eq_ignore_ascii_case("PK") {
                    if let Some(pk) = parse_hex_exact::<16>(parts[1]) {
                        db.processing_keys.push(pk);
                    }
                }
                continue;
            }
            let Some((lhs, rhs)) = line.split_once('=') else {
                continue;
            };
            let Some(disc_id) = parse_hex_exact::<20>(lhs) else {
                continue;
            };
            let mut segments = rhs.split('|');
            let title = segments.next().unwrap_or("").trim().to_owned();
            let entry = db.discs.entry(disc_id).or_default();
            if entry.title.is_empty() && !title.is_empty() {
                entry.title = title;
            }
            let tokens: Vec<&str> = segments.map(str::trim).collect();
            let mut i = 0usize;
            while i + 1 < tokens.len() {
                let tag = tokens[i];
                let val = tokens[i + 1];
                match tag {
                    "V" | "v" => {
                        if let Some(vuk) = parse_hex_exact::<16>(val) {
                            entry.vuk = Some(vuk);
                        }
                        i += 2;
                    }
                    "M" | "m" => {
                        if let Some(mk) = parse_hex_exact::<16>(val) {
                            entry.media_key = Some(mk);
                        }
                        i += 2;
                    }
                    "I" | "i" => {
                        if let Some(vid) = parse_hex_exact::<16>(val) {
                            entry.volume_id = Some(vid);
                        }
                        i += 2;
                    }
                    "U" | "u" => {
                        // Format: `1-0x<32hex>` (possibly repeated separated by `|` or spaces)
                        for item in val.split_whitespace() {
                            if let Some((idx_s, hex_s)) = item.split_once('-') {
                                if let (Ok(idx), Some(uk)) =
                                    (idx_s.trim().parse::<usize>(), parse_hex_exact::<16>(hex_s))
                                {
                                    if !entry.unit_keys.iter().any(|(k, _)| *k == idx) {
                                        entry.unit_keys.push((idx, uk));
                                    }
                                }
                            } else if let Some(uk) = parse_hex_exact::<16>(item) {
                                if entry.unit_keys.is_empty() {
                                    entry.unit_keys.push((1, uk));
                                }
                            }
                        }
                        i += 2;
                    }
                    _ => {
                        i += 1;
                    }
                }
            }
        }
        db
    }
}

/// Default per-user installation path for `KEYDB.cfg`.
pub fn default_keydb_install_path() -> PathBuf {
    crate::overrides::default_data_dir()
        .join("aacs")
        .join("KEYDB.cfg")
}

/// Summary of discovered Blu-ray AACS `KEYDB.cfg` files and BD+ patch tables.
#[derive(Debug, Clone, Default)]
pub struct KeyDbStatus {
    pub found_paths: Vec<PathBuf>,
    pub primary_path: Option<PathBuf>,
    pub default_install_path: PathBuf,
    pub total_discs: usize,
    pub unit_key_discs: usize,
    pub vuk_discs: usize,
    pub media_key_discs: usize,
    pub processing_keys: usize,
    pub bdplus_tables: usize,
}

impl KeyDbStatus {
    pub fn ready(&self) -> bool {
        self.total_discs > 0 || self.processing_keys > 0
    }
}

fn count_bdplus_tables_in(dir: &Path) -> usize {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    entries
        .flatten()
        .filter(|e| {
            let p = e.path();
            p.is_file()
                && p.extension()
                    .and_then(|ext| ext.to_str())
                    .is_some_and(|ext| {
                        ext.eq_ignore_ascii_case("convtab") || ext.eq_ignore_ascii_case("bin")
                    })
        })
        .count()
}

/// Inspect all `KEYDB.cfg` search locations and return aggregated Blu-ray AACS readiness.
pub fn keydb_status(custom_path: Option<&str>) -> KeyDbStatus {
    let configured = custom_path
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(load_configured_keydb_path);
    let mut status = KeyDbStatus {
        default_install_path: default_keydb_install_path(),
        ..Default::default()
    };
    let mut seen: Vec<PathBuf> = Vec::new();
    let mut merged = KeyDb::default();
    for path in keydb_search_paths(configured.as_deref()) {
        if !path.is_file() {
            continue;
        }
        let canon = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
        if seen.iter().any(|p| p == &canon) {
            continue;
        }
        seen.push(canon);
        if status.primary_path.is_none() {
            status.primary_path = Some(path.clone());
        }
        status.found_paths.push(path.clone());
        if let Ok(bytes) = fs::read(&path) {
            let text = String::from_utf8_lossy(&bytes);
            let parsed = KeyDb::parse(&text);
            for (disc_id, entry) in parsed.discs {
                let dst = merged.discs.entry(disc_id).or_default();
                if dst.title.is_empty() && !entry.title.is_empty() {
                    dst.title = entry.title;
                }
                for (idx, uk) in entry.unit_keys {
                    if !dst.unit_keys.iter().any(|(k, _)| *k == idx) {
                        dst.unit_keys.push((idx, uk));
                    }
                }
                if dst.vuk.is_none() {
                    dst.vuk = entry.vuk;
                }
                if dst.media_key.is_none() {
                    dst.media_key = entry.media_key;
                }
                if dst.volume_id.is_none() {
                    dst.volume_id = entry.volume_id;
                }
            }
            for pk in parsed.processing_keys {
                if !merged.processing_keys.contains(&pk) {
                    merged.processing_keys.push(pk);
                }
            }
        }
    }
    status.total_discs = merged.discs.len();
    status.unit_key_discs = merged
        .discs
        .values()
        .filter(|e| !e.unit_keys.is_empty())
        .count();
    status.vuk_discs = merged.discs.values().filter(|e| e.vuk.is_some()).count();
    status.media_key_discs = merged
        .discs
        .values()
        .filter(|e| e.media_key.is_some())
        .count();
    status.processing_keys = merged.processing_keys.len();

    let mut bdplus_dirs = vec![crate::overrides::default_data_dir()
        .join("aacs")
        .join("bdplus")];
    if let Some(parent) = status.primary_path.as_deref().and_then(Path::parent) {
        let sibling = parent.join("bdplus");
        if !bdplus_dirs.iter().any(|d| d == &sibling) {
            bdplus_dirs.push(sibling);
        }
    }
    for dir in bdplus_dirs {
        status.bdplus_tables += count_bdplus_tables_in(&dir);
    }
    status
}

/// Validate and atomically install a user-provided `KEYDB.cfg` into `dest`.
pub fn import_keydb_to(source: &Path, dest: &Path) -> R<KeyDbStatus> {
    if !source.is_file() {
        return Err(format!("KEYDB file not found: {}", source.display()));
    }
    let meta = fs::metadata(source).map_err(|e| format!("Cannot read KEYDB metadata: {e}"))?;
    if meta.len() == 0 {
        return Err("Selected KEYDB.cfg file is empty.".into());
    }
    if meta.len() > 64 * 1024 * 1024 {
        return Err("Selected KEYDB.cfg exceeds the 64 MiB safety limit.".into());
    }
    let bytes = fs::read(source).map_err(|e| format!("Cannot read KEYDB.cfg: {e}"))?;
    let text = String::from_utf8_lossy(&bytes);
    let parsed = KeyDb::parse(&text);
    if parsed.discs.is_empty() && parsed.processing_keys.is_empty() {
        return Err(
            "Selected file is not a valid AACS KEYDB.cfg (0 disc keys and 0 processing keys found)."
                .into(),
        );
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create AACS directory {}: {e}", parent.display()))?;
    }
    let same_file = fs::canonicalize(source)
        .ok()
        .zip(fs::canonicalize(dest).ok())
        .is_some_and(|(a, b)| a == b);
    if !same_file {
        let tmp = dest.with_extension("cfg.tmp");
        fs::write(&tmp, &bytes).map_err(|e| format!("Cannot write temporary KEYDB.cfg: {e}"))?;
        if let Err(err) = fs::rename(&tmp, dest) {
            let _ = fs::remove_file(dest);
            fs::rename(&tmp, dest)
                .map_err(|e2| format!("Cannot install KEYDB.cfg ({err}; retry: {e2})"))?;
        }
    }
    Ok(keydb_status(dest.to_str()))
}

/// Validate and install a user-provided `KEYDB.cfg` into the default per-user AACS folder.
pub fn import_keydb(source: &Path) -> R<KeyDbStatus> {
    let dest = default_keydb_install_path();
    import_keydb_to(source, &dest)
}

/// Candidate `KEYDB.cfg` locations checked in priority order.
pub fn keydb_search_paths(custom_path: Option<&str>) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Some(p) = custom_path.map(str::trim).filter(|s| !s.is_empty()) {
        paths.push(PathBuf::from(p));
    }
    if let Ok(env_p) = std::env::var("DISC_AACS_KEYDB") {
        let t = env_p.trim();
        if !t.is_empty() {
            paths.push(PathBuf::from(t));
        }
    }
    paths.push(
        crate::overrides::default_data_dir()
            .join("aacs")
            .join("KEYDB.cfg"),
    );
    if let Ok(appdata) = std::env::var("APPDATA") {
        paths.push(PathBuf::from(appdata).join("aacs").join("KEYDB.cfg"));
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        if !xdg.trim().is_empty() {
            paths.push(PathBuf::from(xdg).join("aacs").join("KEYDB.cfg"));
        }
    }
    if let Ok(home_dir) = std::env::var("HOME") {
        paths.push(
            PathBuf::from(home_dir)
                .join(".config")
                .join("aacs")
                .join("KEYDB.cfg"),
        );
    }
    paths
}

fn load_configured_keydb_path() -> Option<String> {
    let raw = fs::read_to_string(crate::overrides::default_data_dir().join("studio.json")).ok()?;
    let reg = disc_library::settings_registry::SettingsRegistry::from_json(&raw).ok()?;
    reg.get_text("disc.aacs_keydb_path")
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

// ---------------------------------------------------------------------------
// Pure-Rust BD+ Conversion Table (.convtab) Patcher
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BdPlusPatch {
    pub unit_index: u64,
    pub offset: usize,
    pub patch_bytes: [u8; 5],
}

#[derive(Debug, Clone, Default)]
pub struct BdPlusConvTable {
    patches_by_unit: HashMap<u64, Vec<BdPlusPatch>>,
}

impl BdPlusConvTable {
    /// Parses a binary BD+ conversion table (`.convtab` / `conv_tab.bin`).
    /// Standard format: 4-byte table count (BE), then entries of
    /// `(u32 unit_index, u16 offset_in_unit, u8[5] patch_bytes)` or raw segment records.
    pub fn parse_simple_patch_table(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < 12 || &bytes[..4] != b"BDP1" {
            return None;
        }
        let count = u32::from_be_bytes(bytes[4..8].try_into().ok()?) as usize;
        let mut pos = 8usize;
        let mut patches_by_unit: HashMap<u64, Vec<BdPlusPatch>> = HashMap::new();
        for _ in 0..count {
            if pos + 11 > bytes.len() {
                break;
            }
            let unit_index = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as u64;
            let offset = u16::from_be_bytes(bytes[pos + 4..pos + 6].try_into().ok()?) as usize;
            let mut patch_bytes = [0u8; 5];
            patch_bytes.copy_from_slice(&bytes[pos + 6..pos + 11]);
            pos += 11;
            if offset + 5 <= ALIGNED_UNIT_SIZE {
                patches_by_unit
                    .entry(unit_index)
                    .or_default()
                    .push(BdPlusPatch {
                        unit_index,
                        offset,
                        patch_bytes,
                    });
            }
        }
        Some(Self { patches_by_unit })
    }

    pub fn apply_unit(&self, unit_index: u64, unit: &mut [u8; ALIGNED_UNIT_SIZE]) {
        if let Some(patches) = self.patches_by_unit.get(&unit_index) {
            for p in patches {
                unit[p.offset..p.offset + 5].copy_from_slice(&p.patch_bytes);
            }
        }
    }
}

fn find_bdplus_convtab(disc_id_hex: &str, custom_keydb: Option<&str>) -> Option<BdPlusConvTable> {
    let mut dirs = vec![crate::overrides::default_data_dir()
        .join("aacs")
        .join("bdplus")];
    if let Some(p) = custom_keydb.and_then(|s| Path::new(s).parent()) {
        dirs.push(p.join("bdplus"));
    }
    if let Ok(appdata) = std::env::var("APPDATA") {
        dirs.push(PathBuf::from(appdata).join("aacs").join("bdplus"));
    }
    for dir in dirs {
        for ext in ["convtab", "bin"] {
            let candidate = dir.join(format!("{disc_id_hex}.{ext}"));
            if let Ok(bytes) = fs::read(&candidate) {
                if let Some(tbl) = BdPlusConvTable::parse_simple_patch_table(&bytes) {
                    return Some(tbl);
                }
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Blu-ray AACS Aligned-Unit Decrypter
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct AacsDecrypter {
    pub disc_id_hex: String,
    pub mkb_version: u32,
    pub unit_keys: Vec<[u8; 16]>,
    pub active_key_index: usize,
    pub bdplus_table: Option<BdPlusConvTable>,
    pub has_bdplus: bool,
    pub bus_encrypted: bool,
}

impl AacsDecrypter {
    /// Locate the Blu-ray disc root (`BDMV` / `AACS` parent) from any path inside the disc.
    pub fn find_bluray_root(path: &Path) -> Option<PathBuf> {
        let mut cur = if path.is_file() { path.parent()? } else { path };
        for _ in 0..5 {
            if cur.join("AACS").join("Unit_Key_RO.inf").is_file() {
                return Some(cur.to_path_buf());
            }
            cur = cur.parent()?;
        }
        None
    }

    /// Initialize an AACS decrypter for a Blu-ray root containing `AACS/Unit_Key_RO.inf`.
    pub fn open(bluray_root: &Path) -> R<Self> {
        Self::open_with_keydb_override(bluray_root, load_configured_keydb_path().as_deref())
    }

    pub fn open_with_keydb_override(bluray_root: &Path, custom_keydb: Option<&str>) -> R<Self> {
        let uk_path = bluray_root.join("AACS").join("Unit_Key_RO.inf");
        let uk_bytes =
            fs::read(&uk_path).map_err(|e| format!("Cannot read AACS/Unit_Key_RO.inf: {e}"))?;
        let uk_info = parse_unit_key_ro(&uk_bytes)?;
        let mkb_info = fs::read(bluray_root.join("AACS").join("MKB_RO.inf"))
            .map(|b| parse_mkb_ro(&b))
            .unwrap_or_default();
        let has_bdplus = bluray_root.join("BDSVM").is_dir();

        // Merge all available KEYDB.cfg files in search order.
        let search_paths = keydb_search_paths(custom_keydb);
        let mut merged_entry: Option<KeyDbDiscEntry> = None;
        let mut loaded_any_db = false;
        for p in &search_paths {
            if let Ok(text) = fs::read_to_string(p) {
                loaded_any_db = true;
                let db = KeyDb::parse(&text);
                if let Some(entry) = db.discs.get(&uk_info.disc_id) {
                    let target = merged_entry.get_or_insert_with(KeyDbDiscEntry::default);
                    if target.title.is_empty() {
                        target.title = entry.title.clone();
                    }
                    if target.vuk.is_none() {
                        target.vuk = entry.vuk;
                    }
                    if target.media_key.is_none() {
                        target.media_key = entry.media_key;
                    }
                    if target.volume_id.is_none() {
                        target.volume_id = entry.volume_id;
                    }
                    for &(idx, uk) in &entry.unit_keys {
                        if !target.unit_keys.iter().any(|(k, _)| *k == idx) {
                            target.unit_keys.push((idx, uk));
                        }
                    }
                }
            }
        }

        let mut unit_keys: Vec<[u8; 16]> = Vec::new();
        if let Some(entry) = &merged_entry {
            // 1. Direct CPS Unit Keys (`| U |`) — works without drive authentication or VUK.
            let mut direct = entry.unit_keys.clone();
            direct.sort_by_key(|(idx, _)| *idx);
            for (_, uk) in direct {
                unit_keys.push(uk);
            }
            // 2. Volume Unique Key (`| V |`) -> decrypt every encrypted CPS Unit Key in Unit_Key_RO.inf.
            if unit_keys.is_empty() {
                if let Some(vuk) = entry.vuk {
                    let aes = Aes128::new(&vuk);
                    for enc_uk in &uk_info.encrypted_unit_keys {
                        unit_keys.push(aes.decrypt_block(enc_uk));
                    }
                }
            }
            // 3. Media Key (`| M |`) + Volume ID (`| I |` or optical drive) -> VUK = AES-G3(MK, VID).
            if unit_keys.is_empty() {
                if let Some(mk) = entry.media_key {
                    let mk_valid = mkb_info
                        .verify_media_key_data
                        .map(|vd| verify_media_key(&mk, &vd))
                        .unwrap_or(true);
                    if mk_valid {
                        let vid = entry.volume_id.or_else(|| {
                            disc_os_ffi::dvd_css_io::DvdDriveIo::open(bluray_root)
                                .ok()
                                .and_then(|io| io.aacs_read_volume_id().ok())
                        });
                        if let Some(vid) = vid {
                            let vuk = aes_g3(&mk, &vid);
                            let aes = Aes128::new(&vuk);
                            for enc_uk in &uk_info.encrypted_unit_keys {
                                unit_keys.push(aes.decrypt_block(enc_uk));
                            }
                        }
                    }
                }
            }
        }

        if unit_keys.is_empty() {
            let default_db = crate::overrides::default_data_dir()
                .join("aacs")
                .join("KEYDB.cfg");
            let hint = if loaded_any_db {
                format!(
                    "Blu-ray AACS disc {} (MKB v{}) was not found in KEYDB.cfg. Add its Unit Key (U) or VUK (V) to {} or set disc.aacs_keydb_path in Settings.",
                    uk_info.disc_id_hex,
                    mkb_info.mkb_version,
                    default_db.display()
                )
            } else {
                format!(
                    "Encrypted Blu-ray (AACS Disc ID {}, MKB v{}). Place your KEYDB.cfg at {} (or set disc.aacs_keydb_path in Settings) to decrypt natively in pure Rust.",
                    uk_info.disc_id_hex,
                    mkb_info.mkb_version,
                    default_db.display()
                )
            };
            return Err(hint);
        }

        let bdplus_table = if has_bdplus {
            find_bdplus_convtab(&uk_info.disc_id_hex, custom_keydb)
        } else {
            None
        };

        Ok(Self {
            disc_id_hex: uk_info.disc_id_hex,
            mkb_version: mkb_info.mkb_version,
            unit_keys,
            active_key_index: 0,
            bdplus_table,
            has_bdplus,
            bus_encrypted: uk_info.bus_encryption_enabled,
        })
    }

    /// True if all 32 transport packets in a 6,144-byte BDAV aligned unit start with `0x47`.
    pub fn aligned_unit_has_valid_sync(unit: &[u8; ALIGNED_UNIT_SIZE]) -> bool {
        (0..32).all(|i| unit[i * 192 + 4] == 0x47)
    }

    /// Decrypts a single 6,144-byte BDAV aligned unit in-place according to AACS §3.10.2.2,
    /// automatically probing all available CPS Unit Keys if needed and applying BD+ fixups.
    pub fn decrypt_aligned_unit(
        &mut self,
        unit_index: u64,
        unit: &mut [u8; ALIGNED_UNIT_SIZE],
    ) -> R<bool> {
        let cpi = unit[0] >> 6;
        if cpi == 0 {
            if let Some(ref bdplus) = self.bdplus_table {
                bdplus.apply_unit(unit_index, unit);
            }
            return Ok(false);
        }
        let seed_input: [u8; 16] = unit[0..16].try_into().unwrap();
        // Try the currently active CPS Unit Key first.
        let mut try_order = Vec::with_capacity(self.unit_keys.len());
        try_order.push(self.active_key_index);
        for i in 0..self.unit_keys.len() {
            if i != self.active_key_index {
                try_order.push(i);
            }
        }
        let original_tail = unit[16..].to_vec();
        for idx in try_order {
            let uk = &self.unit_keys[idx];
            let block_key = aes_g3(uk, &seed_input);
            unit[16..].copy_from_slice(&original_tail);
            Aes128::new(&block_key).decrypt_cbc_in_place(&AACS_IV, &mut unit[16..]);
            unit[0] &= 0x3F;
            if Self::aligned_unit_has_valid_sync(unit) {
                self.active_key_index = idx;
                if let Some(ref bdplus) = self.bdplus_table {
                    bdplus.apply_unit(unit_index, unit);
                }
                return Ok(true);
            }
        }
        Err(format!(
            "AACS decryption failed sync verification at aligned unit {unit_index} for Disc ID {} — check Unit Key / VUK in KEYDB.cfg{}",
            self.disc_id_hex,
            if self.bus_encrypted {
                " (disc reports Bus Encryption Enabled)"
            } else {
                ""
            }
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aes128_matches_nist_fips_197_appendix_b_and_c() {
        // FIPS-197 Appendix B
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let pt: [u8; 16] = [
            0x32, 0x43, 0xf6, 0xa8, 0x88, 0x5a, 0x30, 0x8d, 0x31, 0x31, 0x98, 0xa2, 0xe0, 0x37,
            0x07, 0x34,
        ];
        let expected_ct: [u8; 16] = [
            0x39, 0x25, 0x84, 0x1d, 0x02, 0xdc, 0x09, 0xfb, 0xdc, 0x11, 0x85, 0x97, 0x19, 0x6a,
            0x0b, 0x32,
        ];
        let aes = Aes128::new(&key);
        let ct = aes.encrypt_block(&pt);
        assert_eq!(ct, expected_ct);
        assert_eq!(aes.decrypt_block(&ct), pt);

        // FIPS-197 Appendix C.1
        let k2: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let p2: [u8; 16] = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let c2: [u8; 16] = [
            0x69, 0xc4, 0xe0, 0xd8, 0x6a, 0x7b, 0x04, 0x30, 0xd8, 0xcd, 0xb7, 0x80, 0x70, 0xb4,
            0xc5, 0x5a,
        ];
        let aes2 = Aes128::new(&k2);
        assert_eq!(aes2.encrypt_block(&p2), c2);
        assert_eq!(aes2.decrypt_block(&c2), p2);
    }

    #[test]
    fn sha1_matches_nist_test_vectors() {
        assert_eq!(
            hex_upper(&sha1(b"abc")),
            "A9993E364706816ABA3E25717850C26C9CD0D89D"
        );
        assert_eq!(
            hex_upper(&sha1(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "84983E441C3BD26EBAAE4AA1F95129E5E54670F1"
        );
    }

    #[test]
    fn aacs_unit_key_vuk_keydb_and_bdav_aligned_unit_roundtrip() {
        let dir = crate::media_pipeline::scratch_dir("aacs", "roundtrip");
        let aacs_dir = dir.join("AACS");
        fs::create_dir_all(&aacs_dir).unwrap();

        let vuk: [u8; 16] = [
            0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD, 0xEE,
            0xFF, 0x01,
        ];
        let plain_uk: [u8; 16] = [
            0xAA, 0x55, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0, 0xC0,
            0xD0, 0xE0,
        ];
        let enc_uk = Aes128::new(&vuk).encrypt_block(&plain_uk);

        // Build a valid AACS/Unit_Key_RO.inf with 1 CPS Unit Key at offset 64.
        let mut uk_ro = vec![0u8; 96];
        uk_ro[20..24].copy_from_slice(&64u32.to_be_bytes());
        uk_ro[64..66].copy_from_slice(&1u16.to_be_bytes());
        uk_ro[80..96].copy_from_slice(&enc_uk);
        fs::write(aacs_dir.join("Unit_Key_RO.inf"), &uk_ro).unwrap();

        let disc_id = hex_upper(&sha1(&uk_ro));
        let keydb_path = dir.join("KEYDB.cfg");
        fs::write(
            &keydb_path,
            format!("0x{disc_id} = Test Blu-ray | V | 0x{}\n", hex_upper(&vuk)),
        )
        .unwrap();

        // Build a valid 6,144-byte BDAV aligned unit (32 × 192-byte TS packets).
        let mut plain_unit = [0u8; ALIGNED_UNIT_SIZE];
        for i in 0..32 {
            let off = i * 192;
            plain_unit[off + 4] = 0x47;
            plain_unit[off + 5] = 0x41;
            plain_unit[off + 6] = 0x00;
            plain_unit[off + 7] = (i & 0x0F) as u8;
            for j in 8..192 {
                plain_unit[off + j] = ((i * 31 + j) & 0xFF) as u8;
            }
        }
        // Encrypt bytes 16..6144 with AACS §3.10.2.2 AES-G3 + AES-128-CBC + CPI=1.
        let mut enc_unit = plain_unit;
        enc_unit[0] |= 0x40; // copy_permission_indicator = 1 (encrypted)
        let seed_in: [u8; 16] = enc_unit[0..16].try_into().unwrap();
        let block_key = aes_g3(&plain_uk, &seed_in);
        Aes128::new(&block_key).encrypt_cbc_in_place(&AACS_IV, &mut enc_unit[16..]);
        assert!(!AacsDecrypter::aligned_unit_has_valid_sync(&enc_unit));

        // Open AacsDecrypter using KEYDB.cfg VUK and decrypt back to bit-exact plaintext!
        let mut dec =
            AacsDecrypter::open_with_keydb_override(&dir, Some(keydb_path.to_str().unwrap()))
                .expect("open AacsDecrypter via VUK");
        let was_enc = dec
            .decrypt_aligned_unit(0, &mut enc_unit)
            .expect("decrypt aligned unit");
        assert!(was_enc);
        assert_eq!(enc_unit, plain_unit);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn keydb_import_validates_installs_and_reports_status() {
        let dir = crate::media_pipeline::scratch_dir("aacs", "keydb_import");
        let src = dir.join("source_KEYDB.cfg");
        let dst = dir.join("installed").join("KEYDB.cfg");
        let bdplus_dir = dir.join("installed").join("bdplus");
        fs::create_dir_all(&bdplus_dir).unwrap();
        fs::write(
            bdplus_dir.join("ABCDEF.convtab"),
            b"BDP1\x00\x00\x00\x00\x00\x00\x00\x00",
        )
        .unwrap();

        let bad = dir.join("not_a_keydb.txt");
        fs::write(&bad, "just some plain text without keys\n").unwrap();
        assert!(import_keydb_to(&bad, &dst).is_err());

        let sample = "\
| PK | 0x00112233445566778899AABBCCDDEEFF
0x0123456789ABCDEF0123456789ABCDEF01234567 = Movie One | V | 0x112233445566778899AABBCCDDEEFF00 | U | 1-0xAABBCCDDEEFF00112233445566778899
0xFEDCBA9876543210FEDCBA9876543210FEDCBA98 = Movie Two | M | 0x102030405060708090A0B0C0D0E0F001 | I | 0x0102030405060708090A0B0C0D0E0F10
";
        fs::write(&src, sample).unwrap();
        let status = import_keydb_to(&src, &dst).expect("import valid KEYDB.cfg");
        assert!(dst.is_file());
        assert!(status.ready());
        assert_eq!(status.primary_path.as_deref(), Some(dst.as_path()));
        assert!(status.total_discs >= 2);
        assert!(status.unit_key_discs >= 1);
        assert!(status.vuk_discs >= 1);
        assert!(status.media_key_discs >= 1);
        assert!(status.processing_keys >= 1);
        assert!(status.bdplus_tables >= 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
