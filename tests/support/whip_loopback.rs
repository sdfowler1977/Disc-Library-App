//! Pure-Rust RFC 9725 WHIP loopback test server for E2E binary tests:
//! HTTP/1.1 `POST` (with `Transfer-Encoding: chunked` SDP answer) +
//! RFC 5389/8445 UDP ICE/STUN + NIST P-256 ECDHE/ECDSA + X.509v3 +
//! RFC 6347/5764 DTLS 1.2 `use_srtp` + RFC 3711 SRTP decrypter +
//! RFC 9725 `DELETE` teardown.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

/// Captured protocol facts from one completed RFC 9725 WHIP loopback session.
pub struct WhipCapture {
    pub offer_auth: String,
    pub offer_sdp: String,
    pub video_rtp_packets: Vec<Vec<u8>>,
    pub audio_rtp_packets: Vec<Vec<u8>>,
    pub deleted: bool,
}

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

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];

#[inline(always)]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1) * 0x1b)
}

#[derive(Clone)]
struct Aes128 {
    rk: [[u8; 16]; 11],
}

impl Aes128 {
    fn new(key: &[u8; 16]) -> Self {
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

    fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..10 {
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
}

fn sha1(data: &[u8]) -> [u8; 20] {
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

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    getrandom::fill(&mut buf).expect("CSPRNG");
    buf
}

fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..20].copy_from_slice(&sha1(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(data);
    let inner_hash = sha1(&inner);
    let mut outer = [0u8; 84];
    outer[..64].copy_from_slice(&opad);
    outer[64..].copy_from_slice(&inner_hash);
    sha1(&outer)
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut h1 = Sha256::new();
    h1.update(ipad);
    h1.update(data);
    let inner = h1.finalize();
    let mut h2 = Sha256::new();
    h2.update(opad);
    h2.update(inner);
    h2.finalize().into()
}

fn tls12_prf_sha256(secret: &[u8], label: &[u8], seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut label_seed = Vec::with_capacity(label.len() + seed.len());
    label_seed.extend_from_slice(label);
    label_seed.extend_from_slice(seed);
    let mut out = Vec::with_capacity(out_len);
    let mut a = hmac_sha256(secret, &label_seed);
    while out.len() < out_len {
        let mut msg = Vec::with_capacity(32 + label_seed.len());
        msg.extend_from_slice(&a);
        msg.extend_from_slice(&label_seed);
        let block = hmac_sha256(secret, &msg);
        let take = (out_len - out.len()).min(32);
        out.extend_from_slice(&block[..take]);
        a = hmac_sha256(secret, &a);
    }
    out
}

fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn gf128_mul(x: [u8; 16], y: [u8; 16]) -> [u8; 16] {
    let mut z = 0u128;
    let mut v = u128::from_be_bytes(y);
    let x_val = u128::from_be_bytes(x);
    for i in 0..128 {
        if (x_val >> (127 - i)) & 1 != 0 {
            z ^= v;
        }
        let lsb = v & 1;
        v >>= 1;
        if lsb != 0 {
            v ^= 0xE100_0000_0000_0000_0000_0000_0000_0000u128;
        }
    }
    z.to_be_bytes()
}

fn ghash(h: [u8; 16], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut y = [0u8; 16];
    let mut update = |bytes: &[u8]| {
        for chunk in bytes.chunks(16) {
            let mut blk = [0u8; 16];
            blk[..chunk.len()].copy_from_slice(chunk);
            for i in 0..16 {
                y[i] ^= blk[i];
            }
            y = gf128_mul(y, h);
        }
    };
    update(aad);
    update(ct);
    let mut len_blk = [0u8; 16];
    len_blk[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    len_blk[8..].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
    for i in 0..16 {
        y[i] ^= len_blk[i];
    }
    gf128_mul(y, h)
}

fn inc32(counter: &mut [u8; 16]) {
    let v =
        u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]).wrapping_add(1);
    counter[12..16].copy_from_slice(&v.to_be_bytes());
}

fn aes128_gcm_encrypt(
    key: &[u8; 16],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let mut ctr = j0;
    let mut ct = Vec::with_capacity(plaintext.len());
    for chunk in plaintext.chunks(16) {
        inc32(&mut ctr);
        let ks = aes.encrypt_block(&ctr);
        for i in 0..chunk.len() {
            ct.push(chunk[i] ^ ks[i]);
        }
    }
    let s = ghash(h, aad, &ct);
    let ej0 = aes.encrypt_block(&j0);
    let mut tag = [0u8; 16];
    for i in 0..16 {
        tag[i] = s[i] ^ ej0[i];
    }
    (ct, tag)
}

fn aes128_gcm_decrypt(
    key: &[u8; 16],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Option<Vec<u8>> {
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s = ghash(h, aad, ciphertext);
    let ej0 = aes.encrypt_block(&j0);
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= (s[i] ^ ej0[i]) ^ tag[i];
    }
    if diff != 0 {
        return None;
    }
    let mut ctr = j0;
    let mut pt = Vec::with_capacity(ciphertext.len());
    for chunk in ciphertext.chunks(16) {
        inc32(&mut ctr);
        let ks = aes.encrypt_block(&ctr);
        for i in 0..chunk.len() {
            pt.push(chunk[i] ^ ks[i]);
        }
    }
    Some(pt)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct U256([u64; 4]);

const P256_P: U256 = U256([
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
]);
const P256_N: U256 = U256([
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
]);
const P256_B: U256 = U256([
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
]);
const P256_GX: U256 = U256([
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
]);
const P256_GY: U256 = U256([
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
]);

impl U256 {
    const ZERO: Self = Self([0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0]);

    fn from_be_bytes(b: &[u8; 32]) -> Self {
        Self([
            u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
            u64::from_be_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        ])
    }

    fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.0[0].to_be_bytes());
        out
    }

    fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    fn cmp_raw(self, rhs: Self) -> std::cmp::Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&rhs.0[i]) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        }
        std::cmp::Ordering::Equal
    }

    fn bit(self, idx: usize) -> bool {
        ((self.0[idx / 64] >> (idx % 64)) & 1) != 0
    }

    fn add_raw(self, rhs: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let sum = u128::from(self.0[i]) + u128::from(rhs.0[i]) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        (Self(out), carry != 0)
    }

    fn sub_raw(self, rhs: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut borrow = 0u128;
        for i in 0..4 {
            let a = u128::from(self.0[i]);
            let b = u128::from(rhs.0[i]) + borrow;
            if a >= b {
                out[i] = (a - b) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + a - b) as u64;
                borrow = 1;
            }
        }
        (Self(out), borrow != 0)
    }

    fn add_mod(self, rhs: Self, m: Self) -> Self {
        let (sum, carry) = self.add_raw(rhs);
        if carry || sum.cmp_raw(m) != std::cmp::Ordering::Less {
            sum.sub_raw(m).0
        } else {
            sum
        }
    }

    fn sub_mod(self, rhs: Self, m: Self) -> Self {
        let (diff, borrow) = self.sub_raw(rhs);
        if borrow {
            diff.add_raw(m).0
        } else {
            diff
        }
    }

    fn mul_mod(self, rhs: Self, m: Self) -> Self {
        let mut acc = Self::ZERO;
        let mut base = if self.cmp_raw(m) != std::cmp::Ordering::Less {
            self.sub_raw(m).0
        } else {
            self
        };
        for i in 0..256 {
            if rhs.bit(i) {
                acc = acc.add_mod(base, m);
            }
            base = base.add_mod(base, m);
        }
        acc
    }

    fn pow_mod(self, exp: Self, m: Self) -> Self {
        let mut res = Self::ONE;
        let mut base = self;
        for i in 0..256 {
            if exp.bit(i) {
                res = res.mul_mod(base, m);
            }
            base = base.mul_mod(base, m);
        }
        res
    }

    fn inv_mod(self, m: Self) -> Self {
        self.pow_mod(m.sub_raw(Self([2, 0, 0, 0])).0, m)
    }
}

#[derive(Clone, Copy)]
struct P256Point {
    x: U256,
    y: U256,
    infinity: bool,
}

impl P256Point {
    const INFINITY: Self = Self {
        x: U256::ZERO,
        y: U256::ZERO,
        infinity: true,
    };
    const GENERATOR: Self = Self {
        x: P256_GX,
        y: P256_GY,
        infinity: false,
    };

    fn from_uncompressed(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 65);
        assert_eq!(bytes[0], 0x04);
        let x = U256::from_be_bytes(bytes[1..33].try_into().unwrap());
        let y = U256::from_be_bytes(bytes[33..65].try_into().unwrap());
        let lhs = y.mul_mod(y, P256_P);
        let x3 = x.mul_mod(x, P256_P).mul_mod(x, P256_P);
        let three_x = x.add_mod(x, P256_P).add_mod(x, P256_P);
        let rhs = x3.sub_mod(three_x, P256_P).add_mod(P256_B, P256_P);
        assert!(lhs == rhs, "P-256 point not on curve");
        Self {
            x,
            y,
            infinity: false,
        }
    }

    fn to_uncompressed(self) -> [u8; 65] {
        let mut out = [0u8; 65];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&self.x.to_be_bytes());
        out[33..65].copy_from_slice(&self.y.to_be_bytes());
        out
    }

    fn scalar_mul(self, k: U256) -> Self {
        if self.infinity || k.is_zero() {
            return Self::INFINITY;
        }
        #[derive(Clone, Copy)]
        struct Jac {
            x: U256,
            y: U256,
            z: U256,
            inf: bool,
        }
        let jac_double = |p: Jac| -> Jac {
            if p.inf || p.y.is_zero() {
                return Jac {
                    x: U256::ZERO,
                    y: U256::ZERO,
                    z: U256::ZERO,
                    inf: true,
                };
            }
            let delta = p.z.mul_mod(p.z, P256_P);
            let gamma = p.y.mul_mod(p.y, P256_P);
            let beta = p.x.mul_mod(gamma, P256_P);
            let prod =
                p.x.sub_mod(delta, P256_P)
                    .mul_mod(p.x.add_mod(delta, P256_P), P256_P);
            let alpha = prod.add_mod(prod, P256_P).add_mod(prod, P256_P);
            let beta2 = beta.add_mod(beta, P256_P);
            let beta4 = beta2.add_mod(beta2, P256_P);
            let beta8 = beta4.add_mod(beta4, P256_P);
            let x3 = alpha.mul_mod(alpha, P256_P).sub_mod(beta8, P256_P);
            let y_plus_z = p.y.add_mod(p.z, P256_P);
            let z3 = y_plus_z
                .mul_mod(y_plus_z, P256_P)
                .sub_mod(gamma, P256_P)
                .sub_mod(delta, P256_P);
            let gamma2 = gamma.mul_mod(gamma, P256_P);
            let g2_2 = gamma2.add_mod(gamma2, P256_P);
            let g2_4 = g2_2.add_mod(g2_2, P256_P);
            let g2_8 = g2_4.add_mod(g2_4, P256_P);
            let y3 = alpha
                .mul_mod(beta4.sub_mod(x3, P256_P), P256_P)
                .sub_mod(g2_8, P256_P);
            Jac {
                x: x3,
                y: y3,
                z: z3,
                inf: false,
            }
        };
        let jac_add_affine = |p: Jac, qx: U256, qy: U256| -> Jac {
            if p.inf {
                return Jac {
                    x: qx,
                    y: qy,
                    z: U256::ONE,
                    inf: false,
                };
            }
            let z1z1 = p.z.mul_mod(p.z, P256_P);
            let u2 = qx.mul_mod(z1z1, P256_P);
            let s2 = qy.mul_mod(p.z, P256_P).mul_mod(z1z1, P256_P);
            if p.x == u2 {
                if p.y == s2 {
                    return jac_double(p);
                }
                return Jac {
                    x: U256::ZERO,
                    y: U256::ZERO,
                    z: U256::ZERO,
                    inf: true,
                };
            }
            let h = u2.sub_mod(p.x, P256_P);
            let hh = h.mul_mod(h, P256_P);
            let i = hh
                .add_mod(hh, P256_P)
                .add_mod(hh, P256_P)
                .add_mod(hh, P256_P);
            let j = h.mul_mod(i, P256_P);
            let diff = s2.sub_mod(p.y, P256_P);
            let r = diff.add_mod(diff, P256_P);
            let v = p.x.mul_mod(i, P256_P);
            let x3 = r
                .mul_mod(r, P256_P)
                .sub_mod(j, P256_P)
                .sub_mod(v, P256_P)
                .sub_mod(v, P256_P);
            let y1j = p.y.mul_mod(j, P256_P);
            let y3 = r
                .mul_mod(v.sub_mod(x3, P256_P), P256_P)
                .sub_mod(y1j, P256_P)
                .sub_mod(y1j, P256_P);
            let z_plus_h = p.z.add_mod(h, P256_P);
            let z3 = z_plus_h
                .mul_mod(z_plus_h, P256_P)
                .sub_mod(z1z1, P256_P)
                .sub_mod(hh, P256_P);
            Jac {
                x: x3,
                y: y3,
                z: z3,
                inf: false,
            }
        };
        let mut acc = Jac {
            x: U256::ZERO,
            y: U256::ZERO,
            z: U256::ZERO,
            inf: true,
        };
        for i in (0..256).rev() {
            if !acc.inf {
                acc = jac_double(acc);
            }
            if k.bit(i) {
                acc = jac_add_affine(acc, self.x, self.y);
            }
        }
        if acc.inf || acc.z.is_zero() {
            return Self::INFINITY;
        }
        let z_inv = acc.z.inv_mod(P256_P);
        let z_inv2 = z_inv.mul_mod(z_inv, P256_P);
        let z_inv3 = z_inv2.mul_mod(z_inv, P256_P);
        Self {
            x: acc.x.mul_mod(z_inv2, P256_P),
            y: acc.y.mul_mod(z_inv3, P256_P),
            infinity: false,
        }
    }
}

struct P256KeyPair {
    priv_key: U256,
    pub_point: P256Point,
}

impl P256KeyPair {
    fn generate() -> Self {
        loop {
            let raw = random_bytes::<32>();
            let k = U256::from_be_bytes(&raw);
            if !k.is_zero() && k.cmp_raw(P256_N) == std::cmp::Ordering::Less {
                return Self {
                    priv_key: k,
                    pub_point: P256Point::GENERATOR.scalar_mul(k),
                };
            }
        }
    }

    fn ecdhe_shared_secret(&self, peer_pub_uncompressed: &[u8]) -> [u8; 32] {
        let peer = P256Point::from_uncompressed(peer_pub_uncompressed);
        let shared = peer.scalar_mul(self.priv_key);
        assert!(!shared.infinity);
        shared.x.to_be_bytes()
    }

    fn sign_ecdsa_sha256_der(&self, msg: &[u8]) -> Vec<u8> {
        let digest: [u8; 32] = Sha256::digest(msg).into();
        let mut z = U256::from_be_bytes(&digest);
        if z.cmp_raw(P256_N) != std::cmp::Ordering::Less {
            z = z.sub_raw(P256_N).0;
        }
        loop {
            let k = U256::from_be_bytes(&random_bytes::<32>());
            if k.is_zero() || k.cmp_raw(P256_N) != std::cmp::Ordering::Less {
                continue;
            }
            let mut r = P256Point::GENERATOR.scalar_mul(k).x;
            if r.cmp_raw(P256_N) != std::cmp::Ordering::Less {
                r = r.sub_raw(P256_N).0;
            }
            if r.is_zero() {
                continue;
            }
            let s = k
                .inv_mod(P256_N)
                .mul_mod(z.add_mod(r.mul_mod(self.priv_key, P256_N), P256_N), P256_N);
            if s.is_zero() {
                continue;
            }
            let mut seq = der_integer(&r.to_be_bytes());
            seq.extend_from_slice(&der_integer(&s.to_be_bytes()));
            return der_wrap(0x30, &seq);
        }
    }

    fn build_self_signed_cert_der(&self) -> Vec<u8> {
        let version = der_wrap(0xA0, &der_integer(&[2]));
        let mut serial = random_bytes::<8>();
        serial[0] = (serial[0] & 0x7F) | 0x01;
        let serial_der = der_integer(&serial);
        let sig_alg = der_wrap(
            0x30,
            &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02],
        );
        let mut atv = vec![0x06, 0x03, 0x55, 0x04, 0x03];
        atv.extend_from_slice(&der_wrap(0x0C, b"Loopback-WHIP"));
        let name = der_wrap(0x30, &der_wrap(0x31, &der_wrap(0x30, &atv)));
        let mut validity_inner = der_wrap(0x17, b"240101000000Z");
        validity_inner.extend_from_slice(&der_wrap(0x17, b"351231235959Z"));
        let validity = der_wrap(0x30, &validity_inner);
        let spki_alg = der_wrap(
            0x30,
            &[
                0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01, 0x06, 0x08, 0x2A, 0x86, 0x48,
                0xCE, 0x3D, 0x03, 0x01, 0x07,
            ],
        );
        let mut bit_str = Vec::with_capacity(66);
        bit_str.push(0x00);
        bit_str.extend_from_slice(&self.pub_point.to_uncompressed());
        let mut spki_inner = spki_alg;
        spki_inner.extend_from_slice(&der_wrap(0x03, &bit_str));
        let spki = der_wrap(0x30, &spki_inner);
        let mut tbs_inner = Vec::new();
        tbs_inner.extend_from_slice(&version);
        tbs_inner.extend_from_slice(&serial_der);
        tbs_inner.extend_from_slice(&sig_alg);
        tbs_inner.extend_from_slice(&name);
        tbs_inner.extend_from_slice(&validity);
        tbs_inner.extend_from_slice(&name);
        tbs_inner.extend_from_slice(&spki);
        let tbs = der_wrap(0x30, &tbs_inner);
        let sig = self.sign_ecdsa_sha256_der(&tbs);
        let mut sig_bits = Vec::with_capacity(sig.len() + 1);
        sig_bits.push(0x00);
        sig_bits.extend_from_slice(&sig);
        let mut cert_inner = tbs;
        cert_inner.extend_from_slice(&sig_alg);
        cert_inner.extend_from_slice(&der_wrap(0x03, &sig_bits));
        der_wrap(0x30, &cert_inner)
    }
}

fn der_wrap(tag: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 4);
    out.push(tag);
    if payload.len() < 128 {
        out.push(payload.len() as u8);
    } else if payload.len() < 256 {
        out.push(0x81);
        out.push(payload.len() as u8);
    } else {
        out.push(0x82);
        out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    }
    out.extend_from_slice(payload);
    out
}

fn der_integer(be: &[u8]) -> Vec<u8> {
    let mut start = 0;
    while start + 1 < be.len() && be[start] == 0 {
        start += 1;
    }
    let trimmed = &be[start..];
    let mut val = Vec::with_capacity(trimmed.len() + 1);
    if trimmed[0] & 0x80 != 0 {
        val.push(0x00);
    }
    val.extend_from_slice(trimmed);
    der_wrap(0x02, &val)
}

fn cert_sha256_fingerprint(cert_der: &[u8]) -> String {
    Sha256::digest(cert_der)
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(":")
}

struct SrtpReceiver {
    enc_aes: Aes128,
    auth_key: [u8; 20],
    salt: [u8; 14],
}

impl SrtpReceiver {
    fn derive(master_key: &[u8; 16], master_salt: &[u8; 14]) -> Self {
        let prf = |label: u8, out_len: usize| -> Vec<u8> {
            let aes = Aes128::new(master_key);
            let mut iv = [0u8; 16];
            iv[..14].copy_from_slice(master_salt);
            iv[7] ^= label;
            let mut out = Vec::with_capacity(out_len);
            let mut ctr: u16 = 0;
            while out.len() < out_len {
                iv[14..16].copy_from_slice(&ctr.to_be_bytes());
                let block = aes.encrypt_block(&iv);
                let take = (out_len - out.len()).min(16);
                out.extend_from_slice(&block[..take]);
                ctr = ctr.wrapping_add(1);
            }
            out
        };
        let mut enc_key = [0u8; 16];
        let mut auth_key = [0u8; 20];
        let mut salt = [0u8; 14];
        enc_key.copy_from_slice(&prf(0x00, 16));
        auth_key.copy_from_slice(&prf(0x01, 20));
        salt.copy_from_slice(&prf(0x02, 14));
        Self {
            enc_aes: Aes128::new(&enc_key),
            auth_key,
            salt,
        }
    }

    fn unprotect_rtp(&self, srtp: &[u8]) -> Option<Vec<u8>> {
        if srtp.len() < 22 {
            return None;
        }
        let body = &srtp[..srtp.len() - 10];
        let tag_in = &srtp[srtp.len() - 10..];
        let csrc = (body[0] & 0x0F) as usize;
        let mut hdr_len = 12 + csrc * 4;
        if body[0] & 0x10 != 0 {
            if hdr_len + 4 > body.len() {
                return None;
            }
            let ext_words = u16::from_be_bytes([body[hdr_len + 2], body[hdr_len + 3]]) as usize;
            hdr_len += 4 + ext_words * 4;
        }
        if hdr_len > body.len() {
            return None;
        }
        let mut auth_in = Vec::with_capacity(body.len() + 4);
        auth_in.extend_from_slice(body);
        auth_in.extend_from_slice(&0u32.to_be_bytes());
        let expected = hmac_sha1(&self.auth_key, &auth_in);
        if &expected[..10] != tag_in {
            return None;
        }
        let seq = u16::from_be_bytes([body[2], body[3]]);
        let ssrc = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
        let mut iv = [0u8; 16];
        iv[..14].copy_from_slice(&self.salt);
        let ssrc_b = ssrc.to_be_bytes();
        for i in 0..4 {
            iv[4 + i] ^= ssrc_b[i];
        }
        let idx_b = u64::from(seq).to_be_bytes();
        for i in 0..6 {
            iv[8 + i] ^= idx_b[2 + i];
        }
        let mut out = Vec::with_capacity(body.len());
        out.extend_from_slice(&body[..hdr_len]);
        let mut ctr: u16 = 0;
        for chunk in body[hdr_len..].chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }
        Some(out)
    }
}

const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const DTLS12_VERSION: [u8; 2] = [0xFE, 0xFD];

fn is_stun(pkt: &[u8]) -> bool {
    pkt.len() >= 20
        && (pkt[0] & 0xC0) == 0
        && u32::from_be_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) == STUN_MAGIC_COOKIE
}

fn is_rtcp(pkt: &[u8]) -> bool {
    pkt.len() >= 8 && (pkt[0] & 0xC0) == 0x80 && (192..=223).contains(&(pkt[1] & 0x7F))
}

fn build_stun_response(tx_id: &[u8; 12], peer: SocketAddr, pwd: &str) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(64);
    pkt.extend_from_slice(&0x0101u16.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt.extend_from_slice(tx_id);
    let xport = peer.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
    if let SocketAddr::V4(v4) = peer {
        let mut val = [0u8; 8];
        val[1] = 0x01;
        val[2..4].copy_from_slice(&xport.to_be_bytes());
        val[4..8].copy_from_slice(&(u32::from(*v4.ip()) ^ STUN_MAGIC_COOKIE).to_be_bytes());
        pkt.extend_from_slice(&0x0020u16.to_be_bytes());
        pkt.extend_from_slice(&8u16.to_be_bytes());
        pkt.extend_from_slice(&val);
    }
    let len_for_mi = (pkt.len() - 20 + 24) as u16;
    pkt[2..4].copy_from_slice(&len_for_mi.to_be_bytes());
    let mi = hmac_sha1(pwd.as_bytes(), &pkt);
    pkt.extend_from_slice(&0x0008u16.to_be_bytes());
    pkt.extend_from_slice(&20u16.to_be_bytes());
    pkt.extend_from_slice(&mi);
    let len_for_fp = (pkt.len() - 20 + 8) as u16;
    pkt[2..4].copy_from_slice(&len_for_fp.to_be_bytes());
    let fp = crc32_ieee(&pkt) ^ 0x5354_554E;
    pkt.extend_from_slice(&0x8028u16.to_be_bytes());
    pkt.extend_from_slice(&4u16.to_be_bytes());
    pkt.extend_from_slice(&fp.to_be_bytes());
    pkt
}

struct DtlsRec {
    ct: u8,
    epoch: u16,
    seq: u64,
    payload: Vec<u8>,
}

fn parse_dtls(datagram: &[u8]) -> Vec<DtlsRec> {
    let mut out = Vec::new();
    let mut off = 0usize;
    while off + 13 <= datagram.len() {
        let ct = datagram[off];
        if !matches!(ct, 20..=23) {
            break;
        }
        let epoch = u16::from_be_bytes([datagram[off + 3], datagram[off + 4]]);
        let mut seq_b = [0u8; 8];
        seq_b[2..8].copy_from_slice(&datagram[off + 5..off + 11]);
        let seq = u64::from_be_bytes(seq_b);
        let len = u16::from_be_bytes([datagram[off + 11], datagram[off + 12]]) as usize;
        off += 13;
        if off + len > datagram.len() {
            break;
        }
        out.push(DtlsRec {
            ct,
            epoch,
            seq,
            payload: datagram[off..off + len].to_vec(),
        });
        off += len;
    }
    out
}

fn encode_dtls(ct: u8, epoch: u16, seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(13 + payload.len());
    out.push(ct);
    out.extend_from_slice(&DTLS12_VERSION);
    out.extend_from_slice(&epoch.to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes()[2..8]);
    out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn make_hs(hs_type: u8, msg_seq: u16, body: &[u8]) -> Vec<u8> {
    let len = body.len() as u32;
    let mut msg = Vec::with_capacity(12 + body.len());
    msg.push(hs_type);
    msg.push(((len >> 16) & 0xFF) as u8);
    msg.push(((len >> 8) & 0xFF) as u8);
    msg.push((len & 0xFF) as u8);
    msg.extend_from_slice(&msg_seq.to_be_bytes());
    msg.extend_from_slice(&[0, 0, 0]);
    msg.push(((len >> 16) & 0xFF) as u8);
    msg.push(((len >> 8) & 0xFF) as u8);
    msg.push((len & 0xFF) as u8);
    msg.extend_from_slice(body);
    msg
}

struct SrtcpSender {
    enc_aes: Aes128,
    auth_key: [u8; 20],
    salt: [u8; 14],
    srtcp_index: u32,
}

impl SrtcpSender {
    fn derive(master_key: &[u8; 16], master_salt: &[u8; 14]) -> Self {
        let prf = |label: u8, out_len: usize| -> Vec<u8> {
            let aes = Aes128::new(master_key);
            let mut iv = [0u8; 16];
            iv[..14].copy_from_slice(master_salt);
            iv[7] ^= label;
            let mut out = Vec::with_capacity(out_len);
            let mut ctr: u16 = 0;
            while out.len() < out_len {
                iv[14..16].copy_from_slice(&ctr.to_be_bytes());
                let block = aes.encrypt_block(&iv);
                let take = (out_len - out.len()).min(16);
                out.extend_from_slice(&block[..take]);
                ctr = ctr.wrapping_add(1);
            }
            out
        };
        let mut enc_key = [0u8; 16];
        let mut auth_key = [0u8; 20];
        let mut salt = [0u8; 14];
        enc_key.copy_from_slice(&prf(0x03, 16));
        auth_key.copy_from_slice(&prf(0x04, 20));
        salt.copy_from_slice(&prf(0x05, 14));
        Self {
            enc_aes: Aes128::new(&enc_key),
            auth_key,
            salt,
            srtcp_index: 0,
        }
    }

    fn protect_rtcp(&mut self, rtcp: &[u8]) -> Vec<u8> {
        let ssrc = u32::from_be_bytes([rtcp[4], rtcp[5], rtcp[6], rtcp[7]]);
        let idx = self.srtcp_index & 0x7FFF_FFFF;
        self.srtcp_index = self.srtcp_index.wrapping_add(1) & 0x7FFF_FFFF;
        let mut iv = [0u8; 16];
        iv[..14].copy_from_slice(&self.salt);
        let ssrc_b = ssrc.to_be_bytes();
        for i in 0..4 {
            iv[4 + i] ^= ssrc_b[i];
        }
        let idx_b = u64::from(idx).to_be_bytes();
        for i in 0..6 {
            iv[8 + i] ^= idx_b[2 + i];
        }
        let mut out = Vec::with_capacity(rtcp.len() + 14);
        out.extend_from_slice(&rtcp[..8]);
        let mut ctr: u16 = 0;
        for chunk in rtcp[8..].chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }
        let e_idx = 0x8000_0000u32 | idx;
        out.extend_from_slice(&e_idx.to_be_bytes());
        let tag = hmac_sha1(&self.auth_key, &out);
        out.extend_from_slice(&tag[..10]);
        out
    }
}

fn build_rtcp_rr(media_ssrc: u32, fraction_lost: u8, jitter_ticks: u32, high_seq: u32) -> Vec<u8> {
    let mut rr = Vec::with_capacity(32);
    rr.push(0x81); // V=2, P=0, RC=1
    rr.push(201); // RTCP PT=RR
    rr.extend_from_slice(&7u16.to_be_bytes()); // length = 7 words -> 32 bytes
    rr.extend_from_slice(&0x5252_0001u32.to_be_bytes()); // sender SSRC
    rr.extend_from_slice(&media_ssrc.to_be_bytes());
    rr.push(fraction_lost);
    rr.extend_from_slice(&[0, 0, u8::from(fraction_lost > 0)]); // 24-bit cumulative lost
    rr.extend_from_slice(&high_seq.to_be_bytes());
    rr.extend_from_slice(&jitter_ticks.to_be_bytes());
    rr.extend_from_slice(&0u32.to_be_bytes()); // LSR
    rr.extend_from_slice(&0u32.to_be_bytes()); // DLSR
    rr
}

/// Spawn a full RFC 9725 WHIP loopback server:
/// - HTTP `POST /ingest` responds `201 Created` with `Transfer-Encoding: chunked`
///   and `Location: /whip/session/99` carrying a real ICE/DTLS/Opus/H.264 SDP Answer.
/// - UDP socket completes ICE/STUN + DTLS 1.2 `use_srtp` handshake and decrypts
///   every incoming video (PT 96) and audio (PT 111) SRTP packet.
/// - HTTP `DELETE /whip/session/99` cleanly terminates the session.
pub fn spawn_loopback_whip_server(
    expected_video_packets: usize,
) -> (u16, thread::JoinHandle<WhipCapture>) {
    spawn_loopback_whip_server_inner(expected_video_packets, None)
}

/// Spawn a full RFC 9725 WHIP loopback server that also transmits a real
/// RFC 3711 SRTCP Receiver Report (`fraction_lost` out of 256, `jitter_ticks`
/// in 90 kHz RTP clock units) back to the sender after each incoming video
/// SRTP packet.
#[allow(dead_code)]
pub fn spawn_loopback_whip_server_with_rr(
    expected_video_packets: usize,
    fraction_lost: u8,
    jitter_ticks: u32,
) -> (u16, thread::JoinHandle<WhipCapture>) {
    spawn_loopback_whip_server_inner(expected_video_packets, Some((fraction_lost, jitter_ticks)))
}

fn spawn_loopback_whip_server_inner(
    expected_video_packets: usize,
    rtcp_rr: Option<(u8, u32)>,
) -> (u16, thread::JoinHandle<WhipCapture>) {
    let srv_cert_key = P256KeyPair::generate();
    let srv_cert_der = srv_cert_key.build_self_signed_cert_der();
    let srv_ecdhe = P256KeyPair::generate();
    let srv_fp = cert_sha256_fingerprint(&srv_cert_der);
    let srv_ufrag = "srvufr";
    let srv_pwd = "serverpassword1234567890";

    let udp_srv = UdpSocket::bind("127.0.0.1:0").expect("bind WHIP UDP");
    let udp_port = udp_srv.local_addr().unwrap().port();
    let http_srv = TcpListener::bind("127.0.0.1:0").expect("bind WHIP HTTP");
    let http_port = http_srv.local_addr().unwrap().port();

    let handle = thread::spawn(move || {
        let offer_auth = Arc::new(Mutex::new(String::new()));
        let offer_sdp = Arc::new(Mutex::new(String::new()));
        let deleted = Arc::new(Mutex::new(false));
        let offer_auth_c = offer_auth.clone();
        let offer_sdp_c = offer_sdp.clone();
        let deleted_c = deleted.clone();

        let http_thread = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut sock, _)) = http_srv.accept() else {
                    break;
                };
                let _ = sock.set_read_timeout(Some(Duration::from_secs(10)));
                let mut raw = Vec::new();
                let mut buf = [0u8; 16_384];
                let (split, content_len) = loop {
                    let n = sock.read(&mut buf).unwrap_or(0);
                    if n == 0 {
                        break (raw.len(), 0);
                    }
                    raw.extend_from_slice(&buf[..n]);
                    if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&raw[..pos]);
                        let len = head
                            .lines()
                            .find_map(|l| {
                                let (k, v) = l.split_once(':')?;
                                k.trim()
                                    .eq_ignore_ascii_case("content-length")
                                    .then(|| v.trim().parse::<usize>().ok())
                                    .flatten()
                            })
                            .unwrap_or(0);
                        if raw.len() >= pos + 4 + len {
                            break (pos, len);
                        }
                    }
                };
                let head = String::from_utf8_lossy(&raw[..split]).to_string();
                let body = if split + 4 <= raw.len() {
                    raw[split + 4..(split + 4 + content_len).min(raw.len())].to_vec()
                } else {
                    Vec::new()
                };
                let request_line = head.lines().next().unwrap_or("");
                if request_line.starts_with("POST /ingest ") {
                    if let Some(auth) = head.lines().find_map(|l| {
                        let (k, v) = l.split_once(':')?;
                        k.trim()
                            .eq_ignore_ascii_case("authorization")
                            .then(|| v.trim().to_string())
                    }) {
                        *offer_auth_c.lock().unwrap() = auth;
                    }
                    *offer_sdp_c.lock().unwrap() = String::from_utf8_lossy(&body).to_string();
                    let answer_sdp = format!(
                        "v=0\r\n\
                         o=- 1 2 IN IP4 127.0.0.1\r\n\
                         s=WHIP-Loopback\r\n\
                         t=0 0\r\n\
                         a=group:BUNDLE 0 1\r\n\
                         m=video {udp_port} UDP/TLS/RTP/SAVPF 96\r\n\
                         c=IN IP4 127.0.0.1\r\n\
                         a=ice-ufrag:{srv_ufrag}\r\n\
                         a=ice-pwd:{srv_pwd}\r\n\
                         a=fingerprint:sha-256 {srv_fp}\r\n\
                         a=setup:passive\r\n\
                         a=mid:0\r\n\
                         a=recvonly\r\n\
                         a=rtcp-mux\r\n\
                         a=rtpmap:96 H264/90000\r\n\
                         a=candidate:1 1 udp 2122260223 127.0.0.1 {udp_port} typ host\r\n\
                         m=audio {udp_port} UDP/TLS/RTP/SAVPF 111\r\n\
                         c=IN IP4 127.0.0.1\r\n\
                         a=mid:1\r\n\
                         a=recvonly\r\n\
                         a=rtpmap:111 opus/48000/2\r\n"
                    );
                    // Deliver SDP answer using RFC 9112 Transfer-Encoding: chunked
                    // split into two chunks so E2E proves chunked decoding end-to-end.
                    let cut = answer_sdp.len() / 2;
                    let (p1, p2) = answer_sdp.split_at(cut);
                    let resp = format!(
                        "HTTP/1.1 201 Created\r\n\
                         Location: /whip/session/99\r\n\
                         Content-Type: application/sdp\r\n\
                         Transfer-Encoding: chunked\r\n\
                         Connection: close\r\n\r\n\
                         {:x}\r\n{p1}\r\n{:X}\r\n{p2}\r\n0\r\n\r\n",
                        p1.len(),
                        p2.len()
                    );
                    let _ = sock.write_all(resp.as_bytes());
                } else if request_line.starts_with("DELETE /whip/session/99 ") {
                    *deleted_c.lock().unwrap() = true;
                    let _ = sock.write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    break;
                }
            }
        });

        let _ = udp_srv.set_read_timeout(Some(Duration::from_millis(200)));
        let mut rx = [0u8; 4096];
        let mut transcript = Vec::new();
        let mut client_flight_msgs: std::collections::BTreeMap<u16, Vec<u8>> =
            std::collections::BTreeMap::new();
        let mut pending_client_fin: Option<Vec<u8>> = None;
        let mut server_fin_msg: Option<Vec<u8>> = None;
        let mut tx_seq_e0 = 0u64;
        let mut tx_seq_e1 = 0u64;
        let mut tx_mseq = 0u16;
        let mut srtp_rx: Option<SrtpReceiver> = None;
        let mut srtcp_tx: Option<SrtcpSender> = None;
        let mut c_key = [0u8; 16];
        let mut s_key = [0u8; 16];
        let mut c_iv = [0u8; 4];
        let mut s_iv = [0u8; 4];
        let mut master_secret = [0u8; 48];
        let mut server_random = [0u8; 32];
        let mut client_random = [0u8; 32];
        let cookie = b"whipcookie123456";
        let mut hvr_msg: Option<Vec<u8>> = None;
        let mut server_flight: Vec<Vec<u8>> = Vec::new();
        let mut received_handshakes = std::collections::HashSet::new();
        let mut video_rtp_packets = Vec::new();
        let mut audio_rtp_packets = Vec::new();
        // Keep the receiver alive through the other simultaneous handshakes
        // and software encoding, including unoptimized builds on busy hosts.
        let deadline = Instant::now() + Duration::from_secs(120);

        while Instant::now() < deadline {
            if *deleted.lock().unwrap() && video_rtp_packets.len() >= expected_video_packets {
                break;
            }
            let (n, peer) = match udp_srv.recv_from(&mut rx) {
                Ok(pair) => pair,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionRefused
                    ) =>
                {
                    continue;
                }
                Err(_) => {
                    if *deleted.lock().unwrap() {
                        break;
                    }
                    continue;
                }
            };
            let pkt = &rx[..n];
            if is_stun(pkt) {
                let tx_id: [u8; 12] = pkt[8..20].try_into().unwrap();
                let _ = udp_srv.send_to(&build_stun_response(&tx_id, peer, srv_pwd), peer);
                continue;
            }
            if (pkt[0] & 0xC0) == 0x80 && !is_rtcp(pkt) {
                if let Some(ref ctx) = srtp_rx {
                    if let Some(plain) = ctx.unprotect_rtp(pkt) {
                        let pt = plain[1] & 0x7F;
                        if pt == 96 {
                            if let (Some((frac_lost, jitter_ticks)), Some(ref mut tx)) =
                                (rtcp_rr, srtcp_tx.as_mut())
                            {
                                let media_ssrc =
                                    u32::from_be_bytes([plain[8], plain[9], plain[10], plain[11]]);
                                let seq = u16::from_be_bytes([plain[2], plain[3]]);
                                let rr = build_rtcp_rr(
                                    media_ssrc,
                                    frac_lost,
                                    jitter_ticks,
                                    u32::from(seq),
                                );
                                let srtcp = tx.protect_rtcp(&rr);
                                let _ = udp_srv.send_to(&srtcp, peer);
                            }
                            video_rtp_packets.push(plain);
                        } else if pt == 111 || pt == 0 {
                            audio_rtp_packets.push(plain);
                        }
                    }
                }
                continue;
            }
            for rec in parse_dtls(pkt) {
                if rec.ct == 22 && rec.epoch == 0 && rec.payload.len() >= 12 {
                    let hs_type = rec.payload[0];
                    // The client retransmits while the loopback peer is busy.
                    // Each handshake message belongs in the transcript once,
                    // even when its retransmission uses a new record number.
                    let sequence = u16::from_be_bytes([rec.payload[4], rec.payload[5]]);
                    let body = &rec.payload[12..];
                    if !received_handshakes.insert((hs_type, sequence)) {
                        if hs_type == 1 && body.len() > 35 {
                            if body[35] == 0 {
                                if let Some(ref msg) = hvr_msg {
                                    let _ =
                                        udp_srv.send_to(&encode_dtls(22, 0, tx_seq_e0, msg), peer);
                                    tx_seq_e0 += 1;
                                }
                            } else if !server_flight.is_empty() {
                                let mut datagram = Vec::new();
                                for msg in &server_flight {
                                    datagram.extend_from_slice(&encode_dtls(22, 0, tx_seq_e0, msg));
                                    tx_seq_e0 += 1;
                                }
                                let _ = udp_srv.send_to(&datagram, peer);
                            }
                        }
                        continue;
                    }
                    if hs_type == 1 {
                        client_random.copy_from_slice(&body[2..34]);
                        let cookie_len = body[35] as usize;
                        if hvr_msg.is_none() && cookie_len == 0 {
                            let mut hvr = Vec::new();
                            hvr.extend_from_slice(&DTLS12_VERSION);
                            hvr.push(cookie.len() as u8);
                            hvr.extend_from_slice(cookie);
                            let msg = make_hs(3, tx_mseq, &hvr);
                            tx_mseq += 1;
                            let _ = udp_srv.send_to(&encode_dtls(22, 0, tx_seq_e0, &msg), peer);
                            tx_seq_e0 += 1;
                            hvr_msg = Some(msg);
                            continue;
                        }
                        if !server_flight.is_empty() {
                            let mut datagram = Vec::new();
                            for msg in &server_flight {
                                datagram.extend_from_slice(&encode_dtls(22, 0, tx_seq_e0, msg));
                                tx_seq_e0 += 1;
                            }
                            let _ = udp_srv.send_to(&datagram, peer);
                            continue;
                        }
                        transcript = rec.payload.clone();
                        server_random = random_bytes::<32>();
                        let mut sh = Vec::new();
                        sh.extend_from_slice(&DTLS12_VERSION);
                        sh.extend_from_slice(&server_random);
                        sh.push(0);
                        sh.extend_from_slice(&[0xC0, 0x2B]);
                        sh.push(0);
                        let exts = [0x00, 0x0E, 0x00, 0x05, 0x00, 0x02, 0x00, 0x01, 0x00];
                        sh.extend_from_slice(&(exts.len() as u16).to_be_bytes());
                        sh.extend_from_slice(&exts);
                        let sh_msg = make_hs(2, tx_mseq, &sh);
                        tx_mseq += 1;
                        transcript.extend_from_slice(&sh_msg);

                        let mut cb = Vec::new();
                        let ll = (srv_cert_der.len() + 3) as u32;
                        cb.extend_from_slice(&[(ll >> 16) as u8, (ll >> 8) as u8, ll as u8]);
                        let cl = srv_cert_der.len() as u32;
                        cb.extend_from_slice(&[(cl >> 16) as u8, (cl >> 8) as u8, cl as u8]);
                        cb.extend_from_slice(&srv_cert_der);
                        let c_msg = make_hs(11, tx_mseq, &cb);
                        tx_mseq += 1;
                        transcript.extend_from_slice(&c_msg);

                        let mut ske = vec![3, 0x00, 0x17, 65];
                        ske.extend_from_slice(&srv_ecdhe.pub_point.to_uncompressed());
                        let mut signed = Vec::new();
                        signed.extend_from_slice(&client_random);
                        signed.extend_from_slice(&server_random);
                        signed.extend_from_slice(&ske);
                        let sig = srv_cert_key.sign_ecdsa_sha256_der(&signed);
                        ske.extend_from_slice(&[0x04, 0x03]);
                        ske.extend_from_slice(&(sig.len() as u16).to_be_bytes());
                        ske.extend_from_slice(&sig);
                        let ske_msg = make_hs(12, tx_mseq, &ske);
                        tx_mseq += 1;
                        transcript.extend_from_slice(&ske_msg);

                        let cr_msg = make_hs(13, tx_mseq, &[1, 64, 0, 2, 4, 3, 0, 0]);
                        tx_mseq += 1;
                        transcript.extend_from_slice(&cr_msg);

                        let shd_msg = make_hs(14, tx_mseq, &[]);
                        tx_mseq += 1;
                        transcript.extend_from_slice(&shd_msg);

                        server_flight = vec![sh_msg, c_msg, ske_msg, cr_msg, shd_msg];
                        let mut datagram = Vec::new();
                        for msg in &server_flight {
                            datagram.extend_from_slice(&encode_dtls(22, 0, tx_seq_e0, msg));
                            tx_seq_e0 += 1;
                        }
                        let _ = udp_srv.send_to(&datagram, peer);
                    } else if hs_type == 11 || hs_type == 15 {
                        client_flight_msgs.insert(sequence, rec.payload.clone());
                    } else if hs_type == 16 {
                        client_flight_msgs.insert(sequence, rec.payload.clone());
                        let plen = body[0] as usize;
                        let premaster = srv_ecdhe.ecdhe_shared_secret(&body[1..1 + plen]);
                        let mut seed_cs = [0u8; 64];
                        seed_cs[..32].copy_from_slice(&client_random);
                        seed_cs[32..].copy_from_slice(&server_random);
                        master_secret.copy_from_slice(&tls12_prf_sha256(
                            &premaster,
                            b"master secret",
                            &seed_cs,
                            48,
                        ));
                        let mut seed_sc = [0u8; 64];
                        seed_sc[..32].copy_from_slice(&server_random);
                        seed_sc[32..].copy_from_slice(&client_random);
                        let kb = tls12_prf_sha256(&master_secret, b"key expansion", &seed_sc, 40);
                        c_key.copy_from_slice(&kb[0..16]);
                        s_key.copy_from_slice(&kb[16..32]);
                        c_iv.copy_from_slice(&kb[32..36]);
                        s_iv.copy_from_slice(&kb[36..40]);
                        let exported =
                            tls12_prf_sha256(&master_secret, b"EXTRACTOR-dtls_srtp", &seed_cs, 60);
                        let mut ck = [0u8; 16];
                        let mut sk = [0u8; 16];
                        let mut cs = [0u8; 14];
                        let mut ss = [0u8; 14];
                        ck.copy_from_slice(&exported[0..16]);
                        sk.copy_from_slice(&exported[16..32]);
                        cs.copy_from_slice(&exported[32..46]);
                        ss.copy_from_slice(&exported[46..60]);
                        srtp_rx = Some(SrtpReceiver::derive(&ck, &cs));
                        srtcp_tx = Some(SrtcpSender::derive(&sk, &ss));
                    }
                    if server_fin_msg.is_none() && client_flight_msgs.len() >= 3 {
                        if let Some(pt) = pending_client_fin.take() {
                            let mut full_t = transcript.clone();
                            for msg in client_flight_msgs.values() {
                                full_t.extend_from_slice(msg);
                            }
                            full_t.extend_from_slice(&pt);
                            let thash: [u8; 32] = Sha256::digest(&full_t).into();
                            let sv =
                                tls12_prf_sha256(&master_secret, b"server finished", &thash, 12);
                            let fin = make_hs(20, tx_mseq, &sv);
                            tx_mseq += 1;
                            server_fin_msg = Some(fin);
                            let fin_ref = server_fin_msg.as_ref().unwrap();
                            let mut en = [0u8; 8];
                            en[..2].copy_from_slice(&1u16.to_be_bytes());
                            en[2..8].copy_from_slice(&tx_seq_e1.to_be_bytes()[2..8]);
                            let mut s_nonce = [0u8; 12];
                            s_nonce[..4].copy_from_slice(&s_iv);
                            s_nonce[4..12].copy_from_slice(&en);
                            let mut s_aad = [0u8; 13];
                            s_aad[..8].copy_from_slice(&en);
                            s_aad[8] = 22;
                            s_aad[9..11].copy_from_slice(&DTLS12_VERSION);
                            s_aad[11..13].copy_from_slice(&(fin_ref.len() as u16).to_be_bytes());
                            let (ct_b, s_tag) =
                                aes128_gcm_encrypt(&s_key, &s_nonce, &s_aad, fin_ref);
                            let mut payload = Vec::with_capacity(8 + ct_b.len() + 16);
                            payload.extend_from_slice(&en);
                            payload.extend_from_slice(&ct_b);
                            payload.extend_from_slice(&s_tag);
                            let mut datagram = encode_dtls(20, 0, tx_seq_e0, &[1u8]);
                            tx_seq_e0 += 1;
                            datagram.extend_from_slice(&encode_dtls(22, 1, tx_seq_e1, &payload));
                            tx_seq_e1 += 1;
                            let _ = udp_srv.send_to(&datagram, peer);
                        }
                    }
                } else if rec.ct == 22 && rec.epoch == 1 && rec.payload.len() >= 24 {
                    let explicit_nonce = &rec.payload[..8];
                    let ct_end = rec.payload.len() - 16;
                    let mut tag = [0u8; 16];
                    tag.copy_from_slice(&rec.payload[ct_end..]);
                    let mut nonce = [0u8; 12];
                    nonce[..4].copy_from_slice(&c_iv);
                    nonce[4..12].copy_from_slice(explicit_nonce);
                    let mut aad = [0u8; 13];
                    aad[..2].copy_from_slice(&rec.epoch.to_be_bytes());
                    aad[2..8].copy_from_slice(&rec.seq.to_be_bytes()[2..8]);
                    aad[8] = rec.ct;
                    aad[9..11].copy_from_slice(&DTLS12_VERSION);
                    aad[11..13].copy_from_slice(&((ct_end - 8) as u16).to_be_bytes());
                    if let Some(pt) =
                        aes128_gcm_decrypt(&c_key, &nonce, &aad, &rec.payload[8..ct_end], &tag)
                    {
                        if server_fin_msg.is_none() {
                            if client_flight_msgs.len() < 3 {
                                pending_client_fin = Some(pt);
                                continue;
                            }
                            let mut full_t = transcript.clone();
                            for msg in client_flight_msgs.values() {
                                full_t.extend_from_slice(msg);
                            }
                            full_t.extend_from_slice(&pt);
                            let thash: [u8; 32] = Sha256::digest(&full_t).into();
                            let sv =
                                tls12_prf_sha256(&master_secret, b"server finished", &thash, 12);
                            let fin = make_hs(20, tx_mseq, &sv);
                            tx_mseq += 1;
                            server_fin_msg = Some(fin);
                        }
                        if let Some(ref fin_ref) = server_fin_msg {
                            let mut en = [0u8; 8];
                            en[..2].copy_from_slice(&1u16.to_be_bytes());
                            en[2..8].copy_from_slice(&tx_seq_e1.to_be_bytes()[2..8]);
                            let mut s_nonce = [0u8; 12];
                            s_nonce[..4].copy_from_slice(&s_iv);
                            s_nonce[4..12].copy_from_slice(&en);
                            let mut s_aad = [0u8; 13];
                            s_aad[..8].copy_from_slice(&en);
                            s_aad[8] = 22;
                            s_aad[9..11].copy_from_slice(&DTLS12_VERSION);
                            s_aad[11..13].copy_from_slice(&(fin_ref.len() as u16).to_be_bytes());
                            let (ct_b, s_tag) =
                                aes128_gcm_encrypt(&s_key, &s_nonce, &s_aad, fin_ref);
                            let mut payload = Vec::with_capacity(8 + ct_b.len() + 16);
                            payload.extend_from_slice(&en);
                            payload.extend_from_slice(&ct_b);
                            payload.extend_from_slice(&s_tag);
                            let mut datagram = encode_dtls(20, 0, tx_seq_e0, &[1u8]);
                            tx_seq_e0 += 1;
                            datagram.extend_from_slice(&encode_dtls(22, 1, tx_seq_e1, &payload));
                            tx_seq_e1 += 1;
                            let _ = udp_srv.send_to(&datagram, peer);
                        }
                    }
                }
            }
        }
        let _ = http_thread.join();
        let auth = offer_auth.lock().unwrap().clone();
        let sdp = offer_sdp.lock().unwrap().clone();
        let was_deleted = *deleted.lock().unwrap();
        WhipCapture {
            offer_auth: auth,
            offer_sdp: sdp,
            video_rtp_packets,
            audio_rtp_packets,
            deleted: was_deleted,
        }
    });

    (http_port, handle)
}
