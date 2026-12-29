//! Pure-Rust RFC 5246 TLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256`)
//! loopback test server with generated X.509v3 CA/server certificate for
//! verifying real OS-native HTTPS (Windows Schannel & Linux OpenSSL) without
//! external binaries or host certificate store mutations.

#![allow(dead_code)]

use base64::Engine;
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::net::TcpStream;

type R<T> = Result<T, String>;

// --- Minimal FIPS 197 AES-128 block encryption ---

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

const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

struct Aes128 {
    rk: [[u8; 16]; 11],
}

impl Aes128 {
    fn new(key: &[u8; 16]) -> Self {
        let mut w = [[0u8; 4]; 44];
        for i in 0..4 {
            w[i].copy_from_slice(&key[i * 4..i * 4 + 4]);
        }
        for i in 4..44 {
            let mut t = w[i - 1];
            if i % 4 == 0 {
                t = [
                    SBOX[t[1] as usize],
                    SBOX[t[2] as usize],
                    SBOX[t[3] as usize],
                    SBOX[t[0] as usize],
                ];
                t[0] ^= RCON[i / 4 - 1];
            }
            for j in 0..4 {
                w[i][j] = w[i - 4][j] ^ t[j];
            }
        }
        let mut rk = [[0u8; 16]; 11];
        for r in 0..11 {
            for c in 0..4 {
                rk[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
            }
        }
        Self { rk }
    }

    fn xtime(x: u8) -> u8 {
        (x << 1) ^ if x & 0x80 != 0 { 0x1b } else { 0 }
    }

    fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..=10 {
            for b in &mut s {
                *b = SBOX[*b as usize];
            }
            // ShiftRows
            let t = s;
            s[1] = t[5];
            s[5] = t[9];
            s[9] = t[13];
            s[13] = t[1];
            s[2] = t[10];
            s[6] = t[14];
            s[10] = t[2];
            s[14] = t[6];
            s[3] = t[15];
            s[7] = t[3];
            s[11] = t[7];
            s[15] = t[11];
            if r < 10 {
                for c in 0..4 {
                    let i = c * 4;
                    let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                    let u = a0 ^ a1 ^ a2 ^ a3;
                    s[i] = a0 ^ u ^ Self::xtime(a0 ^ a1);
                    s[i + 1] = a1 ^ u ^ Self::xtime(a1 ^ a2);
                    s[i + 2] = a2 ^ u ^ Self::xtime(a2 ^ a3);
                    s[i + 3] = a3 ^ u ^ Self::xtime(a3 ^ a0);
                }
            }
            for i in 0..16 {
                s[i] ^= self.rk[r][i];
            }
        }
        s
    }
}

fn gf128_mul(x: [u8; 16], y: [u8; 16]) -> [u8; 16] {
    let mut z = 0u128;
    let mut v = u128::from_be_bytes(y);
    let xv = u128::from_be_bytes(x);
    for i in 0..128 {
        if (xv >> (127 - i)) & 1 != 0 {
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
    let mut feed = |bytes: &[u8]| {
        for chunk in bytes.chunks(16) {
            let mut blk = [0u8; 16];
            blk[..chunk.len()].copy_from_slice(chunk);
            for i in 0..16 {
                y[i] ^= blk[i];
            }
            y = gf128_mul(y, h);
        }
    };
    feed(aad);
    feed(ct);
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
    pt: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let mut ctr = j0;
    let mut ct = Vec::with_capacity(pt.len());
    for chunk in pt.chunks(16) {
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
    ct: &[u8],
    tag: &[u8; 16],
) -> R<Vec<u8>> {
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s = ghash(h, aad, ct);
    let ej0 = aes.encrypt_block(&j0);
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= (s[i] ^ ej0[i]) ^ tag[i];
    }
    if diff != 0 {
        return Err("TLS AES-128-GCM tag mismatch".into());
    }
    let mut ctr = j0;
    let mut pt = Vec::with_capacity(ct.len());
    for chunk in ct.chunks(16) {
        inc32(&mut ctr);
        let ks = aes.encrypt_block(&ctr);
        for i in 0..chunk.len() {
            pt.push(chunk[i] ^ ks[i]);
        }
    }
    Ok(pt)
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let h = Sha256::digest(key);
        k[..32].copy_from_slice(&h);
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
    let mut ls = Vec::with_capacity(label.len() + seed.len());
    ls.extend_from_slice(label);
    ls.extend_from_slice(seed);
    let mut out = Vec::with_capacity(out_len);
    let mut a = hmac_sha256(secret, &ls);
    while out.len() < out_len {
        let mut msg = Vec::with_capacity(32 + ls.len());
        msg.extend_from_slice(&a);
        msg.extend_from_slice(&ls);
        let blk = hmac_sha256(secret, &msg);
        let take = (out_len - out.len()).min(32);
        out.extend_from_slice(&blk[..take]);
        a = hmac_sha256(secret, &a);
    }
    out
}

fn random_bytes<const N: usize>() -> [u8; N] {
    let mut buf = [0u8; N];
    getrandom::fill(&mut buf).expect("CSPRNG");
    buf
}

// --- NIST P-256 (secp256r1) ---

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
                o => return o,
            }
        }
        std::cmp::Ordering::Equal
    }

    fn bit(self, idx: usize) -> bool {
        ((self.0[idx / 64] >> (idx % 64)) & 1) != 0
    }

    fn add_raw(self, rhs: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let s = u128::from(self.0[i]) + u128::from(rhs.0[i]) + c;
            out[i] = s as u64;
            c = s >> 64;
        }
        (Self(out), c != 0)
    }

    fn sub_raw(self, rhs: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut br = 0u128;
        for i in 0..4 {
            let a = u128::from(self.0[i]);
            let b = u128::from(rhs.0[i]) + br;
            if a >= b {
                out[i] = (a - b) as u64;
                br = 0;
            } else {
                out[i] = ((1u128 << 64) + a - b) as u64;
                br = 1;
            }
        }
        (Self(out), br != 0)
    }

    fn add_mod(self, rhs: Self, m: Self) -> Self {
        let (s, c) = self.add_raw(rhs);
        if c || s.cmp_raw(m) != std::cmp::Ordering::Less {
            s.sub_raw(m).0
        } else {
            s
        }
    }

    fn sub_mod(self, rhs: Self, m: Self) -> Self {
        let (d, br) = self.sub_raw(rhs);
        if br {
            d.add_raw(m).0
        } else {
            d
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

    fn inv_mod(self, m: Self) -> Self {
        let exp = m.sub_raw(Self([2, 0, 0, 0])).0;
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
}

#[derive(Clone, Copy)]
struct P256Point {
    x: U256,
    y: U256,
    inf: bool,
}

impl P256Point {
    const INFINITY: Self = Self {
        x: U256::ZERO,
        y: U256::ZERO,
        inf: true,
    };
    const GENERATOR: Self = Self {
        x: P256_GX,
        y: P256_GY,
        inf: false,
    };

    fn from_uncompressed(bytes: &[u8]) -> R<Self> {
        if bytes.len() != 65 || bytes[0] != 0x04 {
            return Err("Expected 65-byte uncompressed P-256 point".into());
        }
        let mut xb = [0u8; 32];
        let mut yb = [0u8; 32];
        xb.copy_from_slice(&bytes[1..33]);
        yb.copy_from_slice(&bytes[33..65]);
        let x = U256::from_be_bytes(&xb);
        let y = U256::from_be_bytes(&yb);
        let lhs = y.mul_mod(y, P256_P);
        let x2 = x.mul_mod(x, P256_P);
        let x3 = x2.mul_mod(x, P256_P);
        let three_x = x.add_mod(x, P256_P).add_mod(x, P256_P);
        let rhs = x3.sub_mod(three_x, P256_P).add_mod(P256_B, P256_P);
        if lhs != rhs {
            return Err("P-256 point not on curve".into());
        }
        Ok(Self { x, y, inf: false })
    }

    fn to_uncompressed(self) -> [u8; 65] {
        let mut out = [0u8; 65];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&self.x.to_be_bytes());
        out[33..65].copy_from_slice(&self.y.to_be_bytes());
        out
    }

    fn scalar_mul(self, k: U256) -> Self {
        if self.inf || k.is_zero() {
            return Self::INFINITY;
        }
        #[derive(Clone, Copy)]
        struct Jac {
            x: U256,
            y: U256,
            z: U256,
            inf: bool,
        }
        let dbl = |p: Jac| -> Jac {
            if p.inf || p.y.is_zero() {
                return Jac {
                    x: U256::ZERO,
                    y: U256::ZERO,
                    z: U256::ZERO,
                    inf: true,
                };
            }
            let d = p.z.mul_mod(p.z, P256_P);
            let g = p.y.mul_mod(p.y, P256_P);
            let b = p.x.mul_mod(g, P256_P);
            let prod =
                p.x.sub_mod(d, P256_P)
                    .mul_mod(p.x.add_mod(d, P256_P), P256_P);
            let a = prod.add_mod(prod, P256_P).add_mod(prod, P256_P);
            let b2 = b.add_mod(b, P256_P);
            let b4 = b2.add_mod(b2, P256_P);
            let b8 = b4.add_mod(b4, P256_P);
            let x3 = a.mul_mod(a, P256_P).sub_mod(b8, P256_P);
            let yz = p.y.add_mod(p.z, P256_P);
            let z3 = yz.mul_mod(yz, P256_P).sub_mod(g, P256_P).sub_mod(d, P256_P);
            let g2 = g.mul_mod(g, P256_P);
            let g2_2 = g2.add_mod(g2, P256_P);
            let g2_4 = g2_2.add_mod(g2_2, P256_P);
            let g2_8 = g2_4.add_mod(g2_4, P256_P);
            let y3 = a
                .mul_mod(b4.sub_mod(x3, P256_P), P256_P)
                .sub_mod(g2_8, P256_P);
            Jac {
                x: x3,
                y: y3,
                z: z3,
                inf: false,
            }
        };
        let add_aff = |p: Jac, qx: U256, qy: U256| -> Jac {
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
                return if p.y == s2 {
                    dbl(p)
                } else {
                    Jac {
                        x: U256::ZERO,
                        y: U256::ZERO,
                        z: U256::ZERO,
                        inf: true,
                    }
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
            let zh = p.z.add_mod(h, P256_P);
            let z3 = zh
                .mul_mod(zh, P256_P)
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
                acc = dbl(acc);
            }
            if k.bit(i) {
                acc = add_aff(acc, self.x, self.y);
            }
        }
        if acc.inf || acc.z.is_zero() {
            return Self::INFINITY;
        }
        let zi = acc.z.inv_mod(P256_P);
        let zi2 = zi.mul_mod(zi, P256_P);
        let zi3 = zi2.mul_mod(zi, P256_P);
        Self {
            x: acc.x.mul_mod(zi2, P256_P),
            y: acc.y.mul_mod(zi3, P256_P),
            inf: false,
        }
    }
}

#[derive(Clone)]
pub struct TlsCertIdentity {
    priv_key: U256,
    pub cert_der: Vec<u8>,
    pub cert_pem: String,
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

fn sign_ecdsa_sha256_der(priv_key: U256, msg: &[u8]) -> Vec<u8> {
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
            .mul_mod(z.add_mod(r.mul_mod(priv_key, P256_N), P256_N), P256_N);
        if s.is_zero() {
            continue;
        }
        let mut seq = der_integer(&r.to_be_bytes());
        seq.extend_from_slice(&der_integer(&s.to_be_bytes()));
        return der_wrap(0x30, &seq);
    }
}

fn gen_p256_scalar() -> U256 {
    loop {
        let k = U256::from_be_bytes(&random_bytes::<32>());
        if !k.is_zero() && k.cmp_raw(P256_N) == std::cmp::Ordering::Less {
            return k;
        }
    }
}

impl TlsCertIdentity {
    /// Generate a fresh self-signed X.509v3 CA+Server certificate valid for
    /// `localhost` and `127.0.0.1` (`2024-01-01` through `2035-12-31`).
    pub fn generate_localhost() -> Self {
        let priv_key = gen_p256_scalar();
        let pub_point = P256Point::GENERATOR.scalar_mul(priv_key);

        let version = der_wrap(0xA0, &der_integer(&[2]));
        let mut serial = random_bytes::<8>();
        serial[0] = (serial[0] & 0x7F) | 0x01;
        let serial_der = der_integer(&serial);
        let sig_alg = der_wrap(
            0x30,
            &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02],
        );

        let mut atv = vec![0x06, 0x03, 0x55, 0x04, 0x03];
        atv.extend_from_slice(&der_wrap(0x0C, b"localhost"));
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
        let mut pub_bits = vec![0x00];
        pub_bits.extend_from_slice(&pub_point.to_uncompressed());
        let mut spki_inner = spki_alg;
        spki_inner.extend_from_slice(&der_wrap(0x03, &pub_bits));
        let spki = der_wrap(0x30, &spki_inner);

        // X.509v3 extensions: BasicConstraints(CA:TRUE), KeyUsage(digitalSignature|keyCertSign),
        // ExtendedKeyUsage(serverAuth), SubjectAltName(DNS:localhost, IP:127.0.0.1).
        let bc_val = der_wrap(0x30, &[0x01, 0x01, 0xFF]);
        let mut bc_ext = vec![0x06, 0x03, 0x55, 0x1D, 0x13, 0x01, 0x01, 0xFF];
        bc_ext.extend_from_slice(&der_wrap(0x04, &bc_val));
        let bc_ext = der_wrap(0x30, &bc_ext);

        let ku_val = der_wrap(0x03, &[0x02, 0x84]); // bit 0 (digitalSignature) + bit 5 (keyCertSign)
        let mut ku_ext = vec![0x06, 0x03, 0x55, 0x1D, 0x0F, 0x01, 0x01, 0xFF];
        ku_ext.extend_from_slice(&der_wrap(0x04, &ku_val));
        let ku_ext = der_wrap(0x30, &ku_ext);

        let eku_val = der_wrap(
            0x30,
            &[0x06, 0x08, 0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01],
        );
        let mut eku_ext = vec![0x06, 0x03, 0x55, 0x1D, 0x25];
        eku_ext.extend_from_slice(&der_wrap(0x04, &eku_val));
        let eku_ext = der_wrap(0x30, &eku_ext);

        let mut san_items = der_wrap(0x82, b"localhost");
        san_items.extend_from_slice(&der_wrap(0x87, &[127, 0, 0, 1]));
        let san_val = der_wrap(0x30, &san_items);
        let mut san_ext = vec![0x06, 0x03, 0x55, 0x1D, 0x11];
        san_ext.extend_from_slice(&der_wrap(0x04, &san_val));
        let san_ext = der_wrap(0x30, &san_ext);

        let mut exts_inner = Vec::new();
        exts_inner.extend_from_slice(&bc_ext);
        exts_inner.extend_from_slice(&ku_ext);
        exts_inner.extend_from_slice(&eku_ext);
        exts_inner.extend_from_slice(&san_ext);
        let extensions = der_wrap(0xA3, &der_wrap(0x30, &exts_inner));

        let mut tbs_inner = Vec::new();
        tbs_inner.extend_from_slice(&version);
        tbs_inner.extend_from_slice(&serial_der);
        tbs_inner.extend_from_slice(&sig_alg);
        tbs_inner.extend_from_slice(&name);
        tbs_inner.extend_from_slice(&validity);
        tbs_inner.extend_from_slice(&name);
        tbs_inner.extend_from_slice(&spki);
        tbs_inner.extend_from_slice(&extensions);
        let tbs = der_wrap(0x30, &tbs_inner);

        let sig = sign_ecdsa_sha256_der(priv_key, &tbs);
        let mut sig_bits = vec![0x00];
        sig_bits.extend_from_slice(&sig);

        let mut cert_inner = tbs;
        cert_inner.extend_from_slice(&sig_alg);
        cert_inner.extend_from_slice(&der_wrap(0x03, &sig_bits));
        let cert_der = der_wrap(0x30, &cert_inner);

        let b64 = base64::engine::general_purpose::STANDARD.encode(&cert_der);
        let mut cert_pem = String::from("-----BEGIN CERTIFICATE-----\n");
        for chunk in b64.as_bytes().chunks(64) {
            cert_pem.push_str(std::str::from_utf8(chunk).unwrap());
            cert_pem.push('\n');
        }
        cert_pem.push_str("-----END CERTIFICATE-----\n");

        Self {
            priv_key,
            cert_der,
            cert_pem,
        }
    }
}

fn read_tls_record(stream: &mut TcpStream) -> R<(u8, [u8; 2], Vec<u8>)> {
    let mut hdr = [0u8; 5];
    stream
        .read_exact(&mut hdr)
        .map_err(|e| format!("TLS record header read: {e}"))?;
    let len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
    if len > 18_432 {
        return Err(format!("TLS record too large: {len}"));
    }
    let mut body = vec![0u8; len];
    stream
        .read_exact(&mut body)
        .map_err(|e| format!("TLS record body read: {e}"))?;
    Ok((hdr[0], [hdr[1], hdr[2]], body))
}

fn write_tls_record(stream: &mut TcpStream, content_type: u8, payload: &[u8]) -> R<()> {
    let mut hdr = [content_type, 0x03, 0x03, 0, 0];
    hdr[3..5].copy_from_slice(&(payload.len() as u16).to_be_bytes());
    stream
        .write_all(&hdr)
        .map_err(|e| format!("TLS record header write: {e}"))?;
    stream
        .write_all(payload)
        .map_err(|e| format!("TLS record body write: {e}"))?;
    Ok(())
}

fn wrap_handshake(msg_type: u8, body: &[u8]) -> Vec<u8> {
    let len = body.len();
    let mut out = Vec::with_capacity(4 + len);
    out.push(msg_type);
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(body);
    out
}

fn parse_client_hello(hs: &[u8]) -> R<([u8; 32], bool, bool)> {
    if hs.len() < 38 || hs[0] != 1 {
        return Err("Expected TLS ClientHello".into());
    }
    let mut client_random = [0u8; 32];
    client_random.copy_from_slice(&hs[6..38]);
    let mut pos = 38usize;
    if pos >= hs.len() {
        return Ok((client_random, false, false));
    }
    let sid_len = usize::from(hs[pos]);
    pos += 1 + sid_len;
    if pos + 2 > hs.len() {
        return Ok((client_random, false, false));
    }
    let cs_len = usize::from(u16::from_be_bytes([hs[pos], hs[pos + 1]]));
    pos += 2 + cs_len;
    if pos >= hs.len() {
        return Ok((client_random, false, false));
    }
    let comp_len = usize::from(hs[pos]);
    pos += 1 + comp_len;
    let mut has_ems = false;
    let mut has_reneg = false;
    if pos + 2 <= hs.len() {
        let ext_total = usize::from(u16::from_be_bytes([hs[pos], hs[pos + 1]]));
        pos += 2;
        let end = (pos + ext_total).min(hs.len());
        while pos + 4 <= end {
            let etype = u16::from_be_bytes([hs[pos], hs[pos + 1]]);
            let elen = usize::from(u16::from_be_bytes([hs[pos + 2], hs[pos + 3]]));
            pos += 4;
            if pos + elen > end {
                break;
            }
            if etype == 0x0017 {
                has_ems = true;
            } else if etype == 0xFF01 {
                has_reneg = true;
            }
            pos += elen;
        }
    }
    Ok((client_random, has_ems, has_reneg))
}

/// Complete a real TLS 1.2 server handshake on `stream`, read the decrypted
/// HTTP request, pass it to `handler`, write the encrypted response, and send
/// TLS `close_notify`.
pub fn serve_https_once<F>(mut stream: TcpStream, identity: &TlsCertIdentity, handler: F) -> R<()>
where
    F: FnOnce(&str) -> Vec<u8>,
{
    let (ctype, _, ch_rec) = read_tls_record(&mut stream)?;
    if ctype != 22 {
        return Err(format!("Expected handshake record (22), got {ctype}"));
    }
    let (client_random, use_ems, use_reneg) = parse_client_hello(&ch_rec)?;
    let mut transcript = Vec::new();
    transcript.extend_from_slice(&ch_rec);

    // 1. ServerHello
    let server_random = random_bytes::<32>();
    let mut sh = Vec::new();
    sh.extend_from_slice(&[0x03, 0x03]); // TLS 1.2
    sh.extend_from_slice(&server_random);
    sh.push(0); // empty session_id
    sh.extend_from_slice(&0xC02Bu16.to_be_bytes()); // TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256
    sh.push(0); // null compression
    let mut exts = Vec::new();
    if use_reneg {
        exts.extend_from_slice(&[0xFF, 0x01, 0x00, 0x01, 0x00]);
    }
    if use_ems {
        exts.extend_from_slice(&[0x00, 0x17, 0x00, 0x00]);
    }
    if !exts.is_empty() {
        sh.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        sh.extend_from_slice(&exts);
    }
    let sh_msg = wrap_handshake(2, &sh);

    // 2. Certificate
    let clen = identity.cert_der.len();
    let list_len = clen + 3;
    let mut cert_body = Vec::with_capacity(6 + clen);
    cert_body.extend_from_slice(&[
        ((list_len >> 16) & 0xFF) as u8,
        ((list_len >> 8) & 0xFF) as u8,
        (list_len & 0xFF) as u8,
    ]);
    cert_body.extend_from_slice(&[
        ((clen >> 16) & 0xFF) as u8,
        ((clen >> 8) & 0xFF) as u8,
        (clen & 0xFF) as u8,
    ]);
    cert_body.extend_from_slice(&identity.cert_der);
    let cert_msg = wrap_handshake(11, &cert_body);

    // 3. ServerKeyExchange (ephemeral P-256 ECDHE signed with ECDSA-SHA256)
    let eph_priv = gen_p256_scalar();
    let eph_pub = P256Point::GENERATOR.scalar_mul(eph_priv).to_uncompressed();
    let mut params = Vec::with_capacity(4 + 65);
    params.extend_from_slice(&[0x03, 0x00, 0x17, 65]);
    params.extend_from_slice(&eph_pub);
    let mut signed_input = Vec::with_capacity(64 + params.len());
    signed_input.extend_from_slice(&client_random);
    signed_input.extend_from_slice(&server_random);
    signed_input.extend_from_slice(&params);
    let sig = sign_ecdsa_sha256_der(identity.priv_key, &signed_input);
    let mut ske = params;
    ske.extend_from_slice(&[0x04, 0x03]); // ecdsa_secp256r1_sha256
    ske.extend_from_slice(&(sig.len() as u16).to_be_bytes());
    ske.extend_from_slice(&sig);
    let ske_msg = wrap_handshake(12, &ske);

    // 4. ServerHelloDone
    let shd_msg = wrap_handshake(14, &[]);

    transcript.extend_from_slice(&sh_msg);
    transcript.extend_from_slice(&cert_msg);
    transcript.extend_from_slice(&ske_msg);
    transcript.extend_from_slice(&shd_msg);

    let mut flight = Vec::new();
    flight.extend_from_slice(&sh_msg);
    flight.extend_from_slice(&cert_msg);
    flight.extend_from_slice(&ske_msg);
    flight.extend_from_slice(&shd_msg);
    write_tls_record(&mut stream, 22, &flight)?;
    stream
        .flush()
        .map_err(|e| format!("TLS flight flush: {e}"))?;

    // Read ClientKeyExchange, ChangeCipherSpec, ClientFinished
    let mut client_pub: Option<Vec<u8>> = None;
    let mut got_ccs = false;
    let mut client_fin_rec: Option<Vec<u8>> = None;
    while client_fin_rec.is_none() {
        let (ct, _, body) = read_tls_record(&mut stream)?;
        match ct {
            22 if !got_ccs => {
                // May contain ClientKeyExchange (type 16)
                if body.len() >= 5 && body[0] == 16 {
                    let plen = usize::from(body[4]);
                    if body.len() < 5 + plen {
                        return Err("Truncated ClientKeyExchange".into());
                    }
                    client_pub = Some(body[5..5 + plen].to_vec());
                    transcript.extend_from_slice(&body);
                }
            }
            20 => {
                got_ccs = true;
            }
            22 if got_ccs => {
                client_fin_rec = Some(body);
            }
            21 => {
                return Err(format!("Client sent TLS alert: {body:?}"));
            }
            _ => {}
        }
    }

    let peer_pub = client_pub.ok_or("Missing ClientKeyExchange")?;
    let peer_pt = P256Point::from_uncompressed(&peer_pub)?;
    let pms = peer_pt.scalar_mul(eph_priv).x.to_be_bytes();

    let master_secret = if use_ems {
        let session_hash: [u8; 32] = Sha256::digest(&transcript).into();
        tls12_prf_sha256(&pms, b"extended master secret", &session_hash, 48)
    } else {
        let mut seed = [0u8; 64];
        seed[..32].copy_from_slice(&client_random);
        seed[32..64].copy_from_slice(&server_random);
        tls12_prf_sha256(&pms, b"master secret", &seed, 48)
    };
    let mut kb_seed = [0u8; 64];
    kb_seed[..32].copy_from_slice(&server_random);
    kb_seed[32..64].copy_from_slice(&client_random);
    let key_block = tls12_prf_sha256(&master_secret, b"key expansion", &kb_seed, 40);
    let mut c_key = [0u8; 16];
    let mut s_key = [0u8; 16];
    let mut c_iv = [0u8; 4];
    let mut s_iv = [0u8; 4];
    c_key.copy_from_slice(&key_block[0..16]);
    s_key.copy_from_slice(&key_block[16..32]);
    c_iv.copy_from_slice(&key_block[32..36]);
    s_iv.copy_from_slice(&key_block[36..40]);

    let decrypt_record = |seq: u64, rtype: u8, rec: &[u8]| -> R<Vec<u8>> {
        if rec.len() < 8 + 16 {
            return Err("Encrypted TLS record too short".into());
        }
        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&c_iv);
        nonce[4..12].copy_from_slice(&rec[..8]);
        let ct = &rec[8..rec.len() - 16];
        let mut tag = [0u8; 16];
        tag.copy_from_slice(&rec[rec.len() - 16..]);
        let mut aad = [0u8; 13];
        aad[0..8].copy_from_slice(&seq.to_be_bytes());
        aad[8] = rtype;
        aad[9] = 0x03;
        aad[10] = 0x03;
        aad[11..13].copy_from_slice(&(ct.len() as u16).to_be_bytes());
        aes128_gcm_decrypt(&c_key, &nonce, &aad, ct, &tag)
    };

    let encrypt_record = |seq: u64, rtype: u8, pt: &[u8]| -> Vec<u8> {
        let exp_nonce = seq.to_be_bytes();
        let mut nonce = [0u8; 12];
        nonce[..4].copy_from_slice(&s_iv);
        nonce[4..12].copy_from_slice(&exp_nonce);
        let mut aad = [0u8; 13];
        aad[0..8].copy_from_slice(&seq.to_be_bytes());
        aad[8] = rtype;
        aad[9] = 0x03;
        aad[10] = 0x03;
        aad[11..13].copy_from_slice(&(pt.len() as u16).to_be_bytes());
        let (ct, tag) = aes128_gcm_encrypt(&s_key, &nonce, &aad, pt);
        let mut out = Vec::with_capacity(8 + ct.len() + 16);
        out.extend_from_slice(&exp_nonce);
        out.extend_from_slice(&ct);
        out.extend_from_slice(&tag);
        out
    };

    let mut c_seq = 0u64;
    let mut s_seq = 0u64;
    let c_fin_plain = decrypt_record(c_seq, 22, &client_fin_rec.unwrap())?;
    c_seq += 1;
    let expected_cfin = tls12_prf_sha256(
        &master_secret,
        b"client finished",
        &Sha256::digest(&transcript),
        12,
    );
    if c_fin_plain.len() < 16 || c_fin_plain[0] != 20 || c_fin_plain[4..16] != expected_cfin[..] {
        return Err("Client Finished verify_data mismatch".into());
    }
    transcript.extend_from_slice(&c_fin_plain);

    // Send ChangeCipherSpec + ServerFinished
    write_tls_record(&mut stream, 20, &[1])?;
    let sfin_data = tls12_prf_sha256(
        &master_secret,
        b"server finished",
        &Sha256::digest(&transcript),
        12,
    );
    let sfin_msg = wrap_handshake(20, &sfin_data);
    let sfin_enc = encrypt_record(s_seq, 22, &sfin_msg);
    s_seq += 1;
    write_tls_record(&mut stream, 22, &sfin_enc)?;
    stream
        .flush()
        .map_err(|e| format!("TLS finished flush: {e}"))?;

    // Read encrypted HTTP request
    let mut req_bytes = Vec::new();
    while !req_bytes.windows(4).any(|w| w == b"\r\n\r\n") && req_bytes.len() < 65_536 {
        let (ct, _, rec) = read_tls_record(&mut stream)?;
        if ct == 23 {
            let plain = decrypt_record(c_seq, 23, &rec)?;
            c_seq += 1;
            req_bytes.extend_from_slice(&plain);
        } else if ct == 21 {
            break;
        }
    }
    let req_text = String::from_utf8_lossy(&req_bytes);
    let response = handler(&req_text);
    for chunk in response.chunks(16_384) {
        let enc = encrypt_record(s_seq, 23, chunk);
        s_seq += 1;
        write_tls_record(&mut stream, 23, &enc)?;
    }
    // Send encrypted TLS close_notify alert (level=warning(1), desc=close_notify(0))
    let close_enc = encrypt_record(s_seq, 21, &[1, 0]);
    let _ = write_tls_record(&mut stream, 21, &close_enc);
    let _ = stream.flush();
    Ok(())
}
