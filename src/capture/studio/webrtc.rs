//! Shared pure-Rust WebRTC transport core, used by both the WHIP (RFC 9725,
//! WebRTC-HTTP Ingestion Protocol) publisher/ingest endpoints and the WHEP
//! (`draft-ietf-wish-whep`, WebRTC-HTTP Egress Protocol) viewer/egress paths.
//!
//! Everything here is self-contained and dependency-free at runtime:
//!
//! 1. NIST P-256 (`secp256r1`) ECDHE + ECDSA-SHA256 + X.509v3 certificate
//!    generation and fingerprinting.
//! 2. AES-128-GCM (NIST SP 800-38D), HMAC-SHA1 / HMAC-SHA256 and the RFC 5246
//!    TLS 1.2 PRF.
//! 3. RFC 3711 SRTP / SRTCP (`AES_128_CM_HMAC_SHA1_80`) in both directions,
//!    including receiver-side roll-over-counter estimation and replay defence.
//! 4. RFC 5389 / RFC 8445 STUN / ICE connectivity checks.
//! 5. RFC 6347 + RFC 5764 DTLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256`
//!    + `use_srtp`) record layer, key derivation, and the client and server
//!    handshake flights.
//!
//! Zero `unsafe` code, zero external binaries, zero third-party WebRTC SDKs.

use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::aacs::{sha1, Aes128};

use super::super::frame::R;

// ============================================================================
// 1. Primitives: Random, HMAC-SHA1, HMAC-SHA256, TLS 1.2 PRF, CRC-32
// ============================================================================

pub(crate) fn random_bytes<const N: usize>() -> R<[u8; N]> {
    let mut buf = [0u8; N];
    getrandom::fill(&mut buf).map_err(|e| format!("CSPRNG failed: {e}"))?;
    Ok(buf)
}

pub(crate) fn random_alnum(len: usize) -> R<String> {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut raw = vec![0u8; len];
    getrandom::fill(&mut raw).map_err(|e| format!("CSPRNG failed: {e}"))?;
    Ok(raw
        .into_iter()
        .map(|b| ALPHABET[(b as usize) % ALPHABET.len()] as char)
        .collect())
}

pub(crate) fn hmac_sha1(key: &[u8], data: &[u8]) -> [u8; 20] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        let h = sha1(key);
        k[..20].copy_from_slice(&h);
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

pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; 32] {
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

/// RFC 5246 §5 TLS 1.2 PRF using HMAC-SHA256 (`P_SHA256(secret, label + seed)`).
pub(crate) fn tls12_prf_sha256(
    secret: &[u8],
    label: &[u8],
    seed: &[u8],
    out_len: usize,
) -> Vec<u8> {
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

pub(crate) fn crc32_ieee(data: &[u8]) -> u32 {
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

// ============================================================================
// 2. Pure-Rust AES-128-GCM (NIST SP 800-38D)
// ============================================================================

pub(crate) fn gf128_mul(x: [u8; 16], y: [u8; 16]) -> [u8; 16] {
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

pub(crate) fn ghash(h: [u8; 16], aad: &[u8], ct: &[u8]) -> [u8; 16] {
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

pub(crate) fn inc32(counter: &mut [u8; 16]) {
    let v =
        u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]).wrapping_add(1);
    counter[12..16].copy_from_slice(&v.to_be_bytes());
}

pub(crate) fn aes128_gcm_encrypt(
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

pub(crate) fn aes128_gcm_decrypt(
    key: &[u8; 16],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> R<Vec<u8>> {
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
        return Err("DTLS AES-128-GCM authentication tag mismatch".into());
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
    Ok(pt)
}

// ============================================================================
// 3. Pure-Rust NIST P-256 (secp256r1) ECDHE + ECDSA-SHA256 + X.509v3 Cert
// ============================================================================

/// 256-bit unsigned integer stored in little-endian 64-bit limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct U256([u64; 4]);

// NIST P-256 prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
pub(crate) const P256_P: U256 = U256([
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
]);

// NIST P-256 curve order n
pub(crate) const P256_N: U256 = U256([
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
]);

// NIST P-256 b coefficient
pub(crate) const P256_B: U256 = U256([
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
]);

// NIST P-256 generator G = (Gx, Gy)
pub(crate) const P256_GX: U256 = U256([
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
]);
pub(crate) const P256_GY: U256 = U256([
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
]);

impl U256 {
    pub(crate) const ZERO: Self = Self([0, 0, 0, 0]);
    pub(crate) const ONE: Self = Self([1, 0, 0, 0]);

    pub(crate) fn from_be_bytes(b: &[u8; 32]) -> Self {
        Self([
            u64::from_be_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
            u64::from_be_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
            u64::from_be_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        ])
    }

    pub(crate) fn to_be_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.0[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.0[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.0[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.0[0].to_be_bytes());
        out
    }

    pub(crate) fn is_zero(self) -> bool {
        (self.0[0] | self.0[1] | self.0[2] | self.0[3]) == 0
    }

    pub(crate) fn cmp_raw(self, rhs: Self) -> std::cmp::Ordering {
        for i in (0..4).rev() {
            match self.0[i].cmp(&rhs.0[i]) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        }
        std::cmp::Ordering::Equal
    }

    pub(crate) fn bit(self, idx: usize) -> bool {
        ((self.0[idx / 64] >> (idx % 64)) & 1) != 0
    }

    pub(crate) fn add_raw(self, rhs: Self) -> (Self, bool) {
        let mut out = [0u64; 4];
        let mut carry = 0u128;
        for i in 0..4 {
            let sum = u128::from(self.0[i]) + u128::from(rhs.0[i]) + carry;
            out[i] = sum as u64;
            carry = sum >> 64;
        }
        (Self(out), carry != 0)
    }

    pub(crate) fn sub_raw(self, rhs: Self) -> (Self, bool) {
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

    pub(crate) fn add_mod(self, rhs: Self, m: Self) -> Self {
        let (sum, carry) = self.add_raw(rhs);
        if carry || sum.cmp_raw(m) != std::cmp::Ordering::Less {
            sum.sub_raw(m).0
        } else {
            sum
        }
    }

    pub(crate) fn sub_mod(self, rhs: Self, m: Self) -> Self {
        let (diff, borrow) = self.sub_raw(rhs);
        if borrow {
            diff.add_raw(m).0
        } else {
            diff
        }
    }

    /// Modular multiplication `(a * b) mod m` via double-and-add on 256-bit modulus.
    pub(crate) fn mul_mod(self, rhs: Self, m: Self) -> Self {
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

    pub(crate) fn pow_mod(self, exp: Self, m: Self) -> Self {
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

    /// Fermat modular inverse `a^(m - 2) mod m` for prime `m`.
    pub(crate) fn inv_mod(self, m: Self) -> Self {
        let two = Self([2, 0, 0, 0]);
        let exp = m.sub_raw(two).0;
        self.pow_mod(exp, m)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct P256Point {
    x: U256,
    y: U256,
    infinity: bool,
}

impl P256Point {
    pub(crate) const INFINITY: Self = Self {
        x: U256::ZERO,
        y: U256::ZERO,
        infinity: true,
    };

    /// Whether this point is the identity element of the curve group.
    pub(crate) fn is_infinity(&self) -> bool {
        self.infinity
    }

    pub(crate) const GENERATOR: Self = Self {
        x: P256_GX,
        y: P256_GY,
        infinity: false,
    };

    pub(crate) fn from_uncompressed(bytes: &[u8]) -> R<Self> {
        if bytes.len() != 65 || bytes[0] != 0x04 {
            return Err("Expected 65-byte uncompressed P-256 public key".into());
        }
        let mut xb = [0u8; 32];
        let mut yb = [0u8; 32];
        xb.copy_from_slice(&bytes[1..33]);
        yb.copy_from_slice(&bytes[33..65]);
        let x = U256::from_be_bytes(&xb);
        let y = U256::from_be_bytes(&yb);
        if x.cmp_raw(P256_P) != std::cmp::Ordering::Less
            || y.cmp_raw(P256_P) != std::cmp::Ordering::Less
        {
            return Err("P-256 point coordinates out of field".into());
        }
        // Verify y^2 == x^3 - 3x + b (mod p)
        let lhs = y.mul_mod(y, P256_P);
        let x2 = x.mul_mod(x, P256_P);
        let x3 = x2.mul_mod(x, P256_P);
        let three_x = x.add_mod(x, P256_P).add_mod(x, P256_P);
        let rhs = x3.sub_mod(three_x, P256_P).add_mod(P256_B, P256_P);
        if lhs != rhs {
            return Err("P-256 public key is not on curve".into());
        }
        Ok(Self {
            x,
            y,
            infinity: false,
        })
    }

    pub(crate) fn to_uncompressed(self) -> [u8; 65] {
        let mut out = [0u8; 65];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&self.x.to_be_bytes());
        out[33..65].copy_from_slice(&self.y.to_be_bytes());
        out
    }

    pub(crate) fn double(self) -> Self {
        if self.infinity || self.y.is_zero() {
            return Self::INFINITY;
        }
        // lambda = (3 * x^2 - 3) / (2 * y) mod p
        let x2 = self.x.mul_mod(self.x, P256_P);
        let three = U256([3, 0, 0, 0]);
        let num = x2
            .add_mod(x2, P256_P)
            .add_mod(x2, P256_P)
            .sub_mod(three, P256_P);
        let den = self.y.add_mod(self.y, P256_P);
        let lambda = num.mul_mod(den.inv_mod(P256_P), P256_P);
        let x3 = lambda
            .mul_mod(lambda, P256_P)
            .sub_mod(self.x, P256_P)
            .sub_mod(self.x, P256_P);
        let y3 = lambda
            .mul_mod(self.x.sub_mod(x3, P256_P), P256_P)
            .sub_mod(self.y, P256_P);
        Self {
            x: x3,
            y: y3,
            infinity: false,
        }
    }

    pub(crate) fn add(self, rhs: Self) -> Self {
        if self.infinity {
            return rhs;
        }
        if rhs.infinity {
            return self;
        }
        if self.x == rhs.x {
            if self.y == rhs.y {
                return self.double();
            }
            return Self::INFINITY;
        }
        let num = rhs.y.sub_mod(self.y, P256_P);
        let den = rhs.x.sub_mod(self.x, P256_P);
        let lambda = num.mul_mod(den.inv_mod(P256_P), P256_P);
        let x3 = lambda
            .mul_mod(lambda, P256_P)
            .sub_mod(self.x, P256_P)
            .sub_mod(rhs.x, P256_P);
        let y3 = lambda
            .mul_mod(self.x.sub_mod(x3, P256_P), P256_P)
            .sub_mod(self.y, P256_P);
        Self {
            x: x3,
            y: y3,
            infinity: false,
        }
    }

    pub(crate) fn scalar_mul(self, k: U256) -> Self {
        if self.infinity || k.is_zero() {
            return Self::INFINITY;
        }
        // Jacobian projective coordinates (X, Y, Z) representing (X/Z^2, Y/Z^3)
        // eliminate modular inversions from the 256-bit double-and-add loop.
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
            let x_minus_d = p.x.sub_mod(delta, P256_P);
            let x_plus_d = p.x.add_mod(delta, P256_P);
            let prod = x_minus_d.mul_mod(x_plus_d, P256_P);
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

        // MSB-first double-and-add using mixed affine addition (11 mul_mod vs 16).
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

#[derive(Clone)]
pub(crate) struct P256KeyPair {
    priv_key: U256,
    pub(crate) pub_point: P256Point,
}

impl P256KeyPair {
    pub(crate) fn generate() -> R<Self> {
        for _ in 0..16 {
            let raw = random_bytes::<32>()?;
            let k = U256::from_be_bytes(&raw);
            if !k.is_zero() && k.cmp_raw(P256_N) == std::cmp::Ordering::Less {
                let pub_point = P256Point::GENERATOR.scalar_mul(k);
                return Ok(Self {
                    priv_key: k,
                    pub_point,
                });
            }
        }
        Err("Failed to generate P-256 private scalar".into())
    }

    pub(crate) fn ecdhe_shared_secret(&self, peer_pub_uncompressed: &[u8]) -> R<[u8; 32]> {
        let peer = P256Point::from_uncompressed(peer_pub_uncompressed)?;
        let shared = peer.scalar_mul(self.priv_key);
        if shared.infinity {
            return Err("P-256 ECDHE yielded point at infinity".into());
        }
        Ok(shared.x.to_be_bytes())
    }

    /// Sign `msg` with ECDSA-SHA256, returning ASN.1 DER `SEQUENCE { INTEGER r, INTEGER s }`.
    pub(crate) fn sign_ecdsa_sha256_der(&self, msg: &[u8]) -> R<Vec<u8>> {
        let digest: [u8; 32] = Sha256::digest(msg).into();
        let mut z = U256::from_be_bytes(&digest);
        if z.cmp_raw(P256_N) != std::cmp::Ordering::Less {
            z = z.sub_raw(P256_N).0;
        }
        for _ in 0..16 {
            let k_bytes = random_bytes::<32>()?;
            let k = U256::from_be_bytes(&k_bytes);
            if k.is_zero() || k.cmp_raw(P256_N) != std::cmp::Ordering::Less {
                continue;
            }
            let r_pt = P256Point::GENERATOR.scalar_mul(k);
            let mut r = r_pt.x;
            if r.cmp_raw(P256_N) != std::cmp::Ordering::Less {
                r = r.sub_raw(P256_N).0;
            }
            if r.is_zero() {
                continue;
            }
            let k_inv = k.inv_mod(P256_N);
            let rd = r.mul_mod(self.priv_key, P256_N);
            let s = k_inv.mul_mod(z.add_mod(rd, P256_N), P256_N);
            if s.is_zero() {
                continue;
            }
            let mut seq = der_integer(&r.to_be_bytes());
            seq.extend_from_slice(&der_integer(&s.to_be_bytes()));
            return Ok(der_wrap(0x30, &seq));
        }
        Err("Failed to generate ECDSA-SHA256 signature".into())
    }

    /// Build a minimal valid self-signed DER X.509v3 certificate for WebRTC DTLS.
    pub(crate) fn build_self_signed_cert_der(&self) -> R<Vec<u8>> {
        // Version [0] EXPLICIT INTEGER 2 (v3)
        let version = der_wrap(0xA0, &der_integer(&[2]));
        let serial_raw = random_bytes::<8>()?;
        let mut serial = serial_raw;
        serial[0] = (serial[0] & 0x7F) | 0x01;
        let serial_der = der_integer(&serial);
        // AlgorithmIdentifier: ecdsa-with-SHA256 (1.2.840.10045.4.3.2)
        let sig_alg = der_wrap(
            0x30,
            &[0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02],
        );
        // Neutral CN=WebRTC (zero product digital trail in DTLS certificate)
        let cn_oid = [0x06, 0x03, 0x55, 0x04, 0x03];
        let mut atv = Vec::new();
        atv.extend_from_slice(&cn_oid);
        atv.extend_from_slice(&der_wrap(0x0C, b"WebRTC"));
        let rdn = der_wrap(0x31, &der_wrap(0x30, &atv));
        let name = der_wrap(0x30, &rdn);
        // Validity: 2024-01-01 to 2035-12-31 (UTCTime)
        let mut validity_inner = der_wrap(0x17, b"240101000000Z");
        validity_inner.extend_from_slice(&der_wrap(0x17, b"351231235959Z"));
        let validity = der_wrap(0x30, &validity_inner);
        // SubjectPublicKeyInfo: id-ecPublicKey (1.2.840.10045.2.1) + secp256r1 (1.2.840.10045.3.1.7)
        let spki_alg = der_wrap(
            0x30,
            &[
                0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01, 0x06, 0x08, 0x2A, 0x86, 0x48,
                0xCE, 0x3D, 0x03, 0x01, 0x07,
            ],
        );
        let pub_bytes = self.pub_point.to_uncompressed();
        let mut bit_str = Vec::with_capacity(66);
        bit_str.push(0x00);
        bit_str.extend_from_slice(&pub_bytes);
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

        let sig = self.sign_ecdsa_sha256_der(&tbs)?;
        let mut sig_bits = Vec::with_capacity(sig.len() + 1);
        sig_bits.push(0x00);
        sig_bits.extend_from_slice(&sig);

        let mut cert_inner = tbs;
        cert_inner.extend_from_slice(&sig_alg);
        cert_inner.extend_from_slice(&der_wrap(0x03, &sig_bits));
        Ok(der_wrap(0x30, &cert_inner))
    }
}

pub(crate) fn der_wrap(tag: u8, payload: &[u8]) -> Vec<u8> {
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

pub(crate) fn der_integer(be: &[u8]) -> Vec<u8> {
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

pub(crate) fn cert_sha256_fingerprint(cert_der: &[u8]) -> String {
    let digest = Sha256::digest(cert_der);
    digest
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(":")
}

/// The SHA-256 fingerprint of a certificate as upper-case hex without
/// separators, the form a WebRTC fingerprint attribute is compared in.
pub(crate) fn cert_sha256_fingerprint_hex(cert_der: &[u8]) -> String {
    cert_sha256_fingerprint(cert_der).replace(':', "")
}

// ============================================================================
// 4. Pure-Rust RFC 3711 SRTP (AES_128_CM_HMAC_SHA1_80)
// ============================================================================

/// RFC 3711 §4.3.1 SRTP & SRTCP session keys derived from a 16-byte master key
/// and 14-byte master salt (`SRTP_AES128_CM_HMAC_SHA1_80`).
///
/// Tracks roll-over counters per SSRC (RFC 3711 §3.2.1) so bundled audio and
/// video streams sharing one transport never corrupt each other's ROC.
#[derive(Clone)]
pub(crate) struct SrtpContext {
    enc_aes: Aes128,
    pub(crate) enc_key: [u8; 16],
    pub(crate) auth_key: [u8; 20],
    pub(crate) salt: [u8; 14],
    srtcp_enc_aes: Aes128,
    pub(crate) srtcp_enc_key: [u8; 16],
    pub(crate) srtcp_auth_key: [u8; 20],
    pub(crate) srtcp_salt: [u8; 14],
    ssrc_roc: std::collections::HashMap<u32, (u32, u16)>,
    srtcp_index: u32,
}

impl SrtpContext {
    pub(crate) fn derive(master_key: &[u8; 16], master_salt: &[u8; 14]) -> Self {
        let prf = |label: u8, out_len: usize| -> Vec<u8> {
            let aes = Aes128::new(master_key);
            let mut iv = [0u8; 16];
            iv[..14].copy_from_slice(master_salt);
            // key_id = (label << 48) XOR'd into bytes 7..14 of master_salt (index = 0 for kdr = 0).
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
        let mut srtcp_enc_key = [0u8; 16];
        let mut srtcp_auth_key = [0u8; 20];
        let mut srtcp_salt = [0u8; 14];
        srtcp_enc_key.copy_from_slice(&prf(0x03, 16));
        srtcp_auth_key.copy_from_slice(&prf(0x04, 20));
        srtcp_salt.copy_from_slice(&prf(0x05, 14));
        Self {
            enc_aes: Aes128::new(&enc_key),
            enc_key,
            auth_key,
            salt,
            srtcp_enc_aes: Aes128::new(&srtcp_enc_key),
            srtcp_enc_key,
            srtcp_auth_key,
            srtcp_salt,
            ssrc_roc: std::collections::HashMap::new(),
            srtcp_index: 0,
        }
    }

    pub(crate) fn compute_iv(&self, ssrc: u32, packet_index: u64) -> [u8; 16] {
        // RFC 3711 §4.1.1: IV = (k_s * 2^16) XOR (SSRC * 2^64) XOR (i * 2^16)
        let mut iv = [0u8; 16];
        iv[..14].copy_from_slice(&self.salt);
        let ssrc_b = ssrc.to_be_bytes();
        for i in 0..4 {
            iv[4 + i] ^= ssrc_b[i];
        }
        let idx_b = packet_index.to_be_bytes(); // low 6 bytes = 48-bit index
        for i in 0..6 {
            iv[8 + i] ^= idx_b[2 + i];
        }
        iv
    }

    pub(crate) fn compute_srtcp_iv(&self, ssrc: u32, srtcp_index: u32) -> [u8; 16] {
        let mut iv = [0u8; 16];
        iv[..14].copy_from_slice(&self.srtcp_salt);
        let ssrc_b = ssrc.to_be_bytes();
        for i in 0..4 {
            iv[4 + i] ^= ssrc_b[i];
        }
        let idx_b = (u64::from(srtcp_index & 0x7FFF_FFFF)).to_be_bytes();
        for i in 0..6 {
            iv[8 + i] ^= idx_b[2 + i];
        }
        iv
    }

    /// Protect an RTCP packet into an RFC 3711 §3.4 SRTCP packet (clear 8-byte
    /// header + encrypted payload + E|index(32b) + 10-byte HMAC-SHA1-80 tag).
    pub(crate) fn protect_rtcp(&mut self, rtcp: &[u8]) -> R<Vec<u8>> {
        if rtcp.len() < 8 {
            return Err("RTCP packet shorter than 8 bytes".into());
        }
        let ssrc = u32::from_be_bytes([rtcp[4], rtcp[5], rtcp[6], rtcp[7]]);
        let idx = self.srtcp_index & 0x7FFF_FFFF;
        self.srtcp_index = self.srtcp_index.wrapping_add(1) & 0x7FFF_FFFF;
        let mut iv = self.compute_srtcp_iv(ssrc, idx);

        let mut out = Vec::with_capacity(rtcp.len() + 14);
        out.extend_from_slice(&rtcp[..8]);
        let mut ctr: u16 = 0;
        for chunk in rtcp[8..].chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.srtcp_enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }
        let e_idx = 0x8000_0000u32 | idx;
        out.extend_from_slice(&e_idx.to_be_bytes());
        let tag = hmac_sha1(&self.srtcp_auth_key, &out);
        out.extend_from_slice(&tag[..10]);
        Ok(out)
    }

    /// Authenticate and decrypt an RFC 3711 §3.4 SRTCP packet back to plaintext RTCP.
    pub(crate) fn unprotect_rtcp(&self, srtcp: &[u8]) -> R<Vec<u8>> {
        if srtcp.len() < 22 {
            return Err("SRTCP packet too short".into());
        }
        let auth_len = srtcp.len() - 10;
        let auth_body = &srtcp[..auth_len];
        let tag_in = &srtcp[auth_len..];
        let expected = hmac_sha1(&self.srtcp_auth_key, auth_body);
        if &expected[..10] != tag_in {
            return Err("SRTCP HMAC-SHA1-80 tag mismatch".into());
        }
        let e_idx = u32::from_be_bytes([
            auth_body[auth_len - 4],
            auth_body[auth_len - 3],
            auth_body[auth_len - 2],
            auth_body[auth_len - 1],
        ]);
        let encrypted = (e_idx & 0x8000_0000) != 0;
        let idx = e_idx & 0x7FFF_FFFF;
        let raw = &auth_body[..auth_len - 4];
        if !encrypted {
            return Ok(raw.to_vec());
        }
        let ssrc = u32::from_be_bytes([raw[4], raw[5], raw[6], raw[7]]);
        let mut iv = self.compute_srtcp_iv(ssrc, idx);
        let mut out = Vec::with_capacity(raw.len());
        out.extend_from_slice(&raw[..8]);
        let mut ctr: u16 = 0;
        for chunk in raw[8..].chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.srtcp_enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }
        Ok(out)
    }

    pub(crate) fn rtp_header_len(pkt: &[u8]) -> R<usize> {
        if pkt.len() < 12 {
            return Err("RTP packet shorter than 12 bytes".into());
        }
        let csrc = (pkt[0] & 0x0F) as usize;
        let mut off = 12 + csrc * 4;
        if pkt[0] & 0x10 != 0 {
            if off + 4 > pkt.len() {
                return Err("Truncated RTP header extension".into());
            }
            let ext_words = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]) as usize;
            off += 4 + ext_words * 4;
        }
        if off > pkt.len() {
            return Err("RTP header exceeds packet length".into());
        }
        Ok(off)
    }

    /// Protect an RTP packet in-place into an RFC 3711 SRTP packet (encrypted
    /// payload + 10-byte HMAC-SHA1-80 tag).
    pub(crate) fn protect_rtp(&mut self, rtp: &[u8]) -> R<Vec<u8>> {
        let hdr_len = Self::rtp_header_len(rtp)?;
        let seq = u16::from_be_bytes([rtp[2], rtp[3]]);
        let ssrc = u32::from_be_bytes([rtp[8], rtp[9], rtp[10], rtp[11]]);
        let entry = self.ssrc_roc.entry(ssrc).or_insert((0, seq));
        let (roc, highest_seq) = *entry;
        let next_roc = if seq < highest_seq && highest_seq.wrapping_sub(seq) > 0x8000 {
            roc.wrapping_add(1)
        } else {
            roc
        };
        *entry = (next_roc, seq);
        let pkt_idx = (u64::from(next_roc) << 16) | u64::from(seq);
        let mut iv = self.compute_iv(ssrc, pkt_idx);

        let mut out = Vec::with_capacity(rtp.len() + 10);
        out.extend_from_slice(&rtp[..hdr_len]);
        let payload = &rtp[hdr_len..];
        let mut ctr: u16 = 0;
        for chunk in payload.chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }

        // Auth covers entire encrypted SRTP packet || ROC (4 bytes BE), truncated to 80 bits.
        let mut auth_in = Vec::with_capacity(out.len() + 4);
        auth_in.extend_from_slice(&out);
        auth_in.extend_from_slice(&next_roc.to_be_bytes());
        let tag = hmac_sha1(&self.auth_key, &auth_in);
        out.extend_from_slice(&tag[..10]);
        Ok(out)
    }

    /// Authenticate and decrypt an RFC 3711 SRTP packet back to plaintext RTP.
    #[cfg(test)]
    pub(crate) fn unprotect_rtp(&mut self, srtp: &[u8]) -> R<Vec<u8>> {
        if srtp.len() < 22 {
            return Err("SRTP packet too short".into());
        }
        let body = &srtp[..srtp.len() - 10];
        let tag_in = &srtp[srtp.len() - 10..];
        let hdr_len = Self::rtp_header_len(body)?;
        let seq = u16::from_be_bytes([body[2], body[3]]);
        let ssrc = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
        let roc = self.ssrc_roc.get(&ssrc).map(|(r, _)| *r).unwrap_or(0);
        let mut auth_in = Vec::with_capacity(body.len() + 4);
        auth_in.extend_from_slice(body);
        auth_in.extend_from_slice(&roc.to_be_bytes());
        let expected = hmac_sha1(&self.auth_key, &auth_in);
        if &expected[..10] != tag_in {
            return Err("SRTP HMAC-SHA1-80 tag mismatch".into());
        }
        let pkt_idx = (u64::from(roc) << 16) | u64::from(seq);
        let mut iv = self.compute_iv(ssrc, pkt_idx);
        let mut out = Vec::with_capacity(body.len());
        out.extend_from_slice(&body[..hdr_len]);
        let payload = &body[hdr_len..];
        let mut ctr: u16 = 0;
        for chunk in payload.chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }
        Ok(out)
    }
}

// ============================================================================
// 5. Pure-Rust RFC 5389 / RFC 8445 STUN / ICE Connectivity Checks
// ============================================================================

pub(crate) const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
pub(crate) const STUN_BINDING_REQUEST: u16 = 0x0001;
pub(crate) const STUN_BINDING_RESPONSE: u16 = 0x0101;
pub(crate) const STUN_ATTR_USERNAME: u16 = 0x0006;
pub(crate) const STUN_ATTR_MESSAGE_INTEGRITY: u16 = 0x0008;
pub(crate) const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;
pub(crate) const STUN_ATTR_PRIORITY: u16 = 0x0024;
pub(crate) const STUN_ATTR_USE_CANDIDATE: u16 = 0x0025;
pub(crate) const STUN_ATTR_FINGERPRINT: u16 = 0x8028;
pub(crate) const STUN_ATTR_ICE_CONTROLLING: u16 = 0x802A;

pub(crate) fn stun_push_attr(buf: &mut Vec<u8>, kind: u16, val: &[u8]) {
    buf.extend_from_slice(&kind.to_be_bytes());
    buf.extend_from_slice(&(val.len() as u16).to_be_bytes());
    buf.extend_from_slice(val);
    let pad = (4 - (val.len() % 4)) % 4;
    buf.resize(buf.len() + pad, 0);
}

pub(crate) fn stun_finalize_with_integrity_and_fingerprint(pkt: &mut Vec<u8>, key: &[u8]) {
    // Length for MESSAGE-INTEGRITY includes the 24-byte MESSAGE-INTEGRITY attribute itself.
    let len_for_mi = (pkt.len() - 20 + 24) as u16;
    pkt[2..4].copy_from_slice(&len_for_mi.to_be_bytes());
    let mi = hmac_sha1(key, pkt);
    stun_push_attr(pkt, STUN_ATTR_MESSAGE_INTEGRITY, &mi);

    // Length for FINGERPRINT includes the 8-byte FINGERPRINT attribute.
    let len_for_fp = (pkt.len() - 20 + 8) as u16;
    pkt[2..4].copy_from_slice(&len_for_fp.to_be_bytes());
    let fp = crc32_ieee(pkt) ^ 0x5354_554E;
    stun_push_attr(pkt, STUN_ATTR_FINGERPRINT, &fp.to_be_bytes());
}

pub(crate) fn build_stun_binding_request(
    remote_ufrag: &str,
    local_ufrag: &str,
    remote_pwd: &str,
    tx_id: &[u8; 12],
) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(96);
    pkt.extend_from_slice(&STUN_BINDING_REQUEST.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt.extend_from_slice(tx_id);

    let username = format!("{remote_ufrag}:{local_ufrag}");
    stun_push_attr(&mut pkt, STUN_ATTR_USERNAME, username.as_bytes());
    stun_push_attr(
        &mut pkt,
        STUN_ATTR_PRIORITY,
        &1_862_270_975u32.to_be_bytes(),
    );
    let tie: u64 = 0x4449_5343_5748_4950;
    stun_push_attr(&mut pkt, STUN_ATTR_ICE_CONTROLLING, &tie.to_be_bytes());
    stun_push_attr(&mut pkt, STUN_ATTR_USE_CANDIDATE, &[]);
    stun_finalize_with_integrity_and_fingerprint(&mut pkt, remote_pwd.as_bytes());
    pkt
}

pub(crate) fn build_stun_binding_response(
    tx_id: &[u8; 12],
    peer: SocketAddr,
    pwd: &str,
) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(64);
    pkt.extend_from_slice(&STUN_BINDING_RESPONSE.to_be_bytes());
    pkt.extend_from_slice(&0u16.to_be_bytes());
    pkt.extend_from_slice(&STUN_MAGIC_COOKIE.to_be_bytes());
    pkt.extend_from_slice(tx_id);

    let xport = peer.port() ^ ((STUN_MAGIC_COOKIE >> 16) as u16);
    match peer {
        SocketAddr::V4(v4) => {
            let mut val = [0u8; 8];
            val[1] = 0x01; // IPv4
            val[2..4].copy_from_slice(&xport.to_be_bytes());
            let ip_u32 = u32::from(*v4.ip()) ^ STUN_MAGIC_COOKIE;
            val[4..8].copy_from_slice(&ip_u32.to_be_bytes());
            stun_push_attr(&mut pkt, STUN_ATTR_XOR_MAPPED_ADDRESS, &val);
        }
        SocketAddr::V6(v6) => {
            let mut val = [0u8; 20];
            val[1] = 0x02; // IPv6
            val[2..4].copy_from_slice(&xport.to_be_bytes());
            let ip_b = v6.ip().octets();
            let cookie_b = STUN_MAGIC_COOKIE.to_be_bytes();
            for i in 0..4 {
                val[4 + i] = ip_b[i] ^ cookie_b[i];
            }
            for i in 0..12 {
                val[8 + i] = ip_b[4 + i] ^ tx_id[i];
            }
            stun_push_attr(&mut pkt, STUN_ATTR_XOR_MAPPED_ADDRESS, &val);
        }
    }
    stun_finalize_with_integrity_and_fingerprint(&mut pkt, pwd.as_bytes());
    pkt
}

pub(crate) fn is_stun_packet(pkt: &[u8]) -> bool {
    pkt.len() >= 20
        && (pkt[0] & 0xC0) == 0
        && u32::from_be_bytes([pkt[4], pkt[5], pkt[6], pkt[7]]) == STUN_MAGIC_COOKIE
}

/// Validate an incoming RFC 5389 / RFC 8445 STUN Binding Request, verifying its
/// `FINGERPRINT` CRC-32 and HMAC-SHA1 `MESSAGE-INTEGRITY` against `local_pwd`.
/// Returns the 12-byte transaction ID if authentic.
pub(crate) fn verify_stun_binding_request(pkt: &[u8], local_pwd: &str) -> R<[u8; 12]> {
    if !is_stun_packet(pkt) {
        return Err("Not a STUN packet".into());
    }
    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
    if msg_type != STUN_BINDING_REQUEST {
        return Err("Not a STUN Binding Request".into());
    }
    let msg_len = u16::from_be_bytes([pkt[2], pkt[3]]) as usize;
    if msg_len % 4 != 0 || 20 + msg_len > pkt.len() {
        return Err("Invalid STUN Binding Request length".into());
    }
    let end = 20 + msg_len;
    let mut off = 20usize;
    let mut saw_integrity = false;
    while off + 4 <= end {
        let attr_start = off;
        let kind = u16::from_be_bytes([pkt[off], pkt[off + 1]]);
        let len = u16::from_be_bytes([pkt[off + 2], pkt[off + 3]]) as usize;
        off += 4;
        if off + len > end {
            return Err("Truncated STUN attribute".into());
        }
        let val = &pkt[off..off + len];
        let pad = (4 - (len % 4)) % 4;
        off += len + pad;

        if kind == STUN_ATTR_MESSAGE_INTEGRITY {
            if len != 20 {
                return Err("Invalid STUN MESSAGE-INTEGRITY length".into());
            }
            if !local_pwd.is_empty() {
                let mut check = pkt[..attr_start].to_vec();
                let mi_len = (attr_start - 20 + 24) as u16;
                check[2..4].copy_from_slice(&mi_len.to_be_bytes());
                let expected = hmac_sha1(local_pwd.as_bytes(), &check);
                let mut diff = 0u8;
                for i in 0..20 {
                    diff |= expected[i] ^ val[i];
                }
                if diff != 0 {
                    return Err("STUN MESSAGE-INTEGRITY mismatch".into());
                }
            }
            saw_integrity = true;
        } else if kind == STUN_ATTR_FINGERPRINT {
            if len != 4 {
                return Err("Invalid STUN FINGERPRINT length".into());
            }
            let declared = u32::from_be_bytes([val[0], val[1], val[2], val[3]]);
            let expected = crc32_ieee(&pkt[..attr_start]) ^ 0x5354_554E;
            if declared != expected {
                return Err("STUN FINGERPRINT mismatch".into());
            }
        }
    }
    if !local_pwd.is_empty() && !saw_integrity {
        return Err("STUN Binding Request missing MESSAGE-INTEGRITY".into());
    }
    let mut tx_id = [0u8; 12];
    tx_id.copy_from_slice(&pkt[8..20]);
    Ok(tx_id)
}

// ============================================================================
// 6. Pure-Rust DTLS 1.2 (RFC 6347) + use_srtp (RFC 5764) Client & Test Server
// ============================================================================

pub(crate) const DTLS12_VERSION: [u8; 2] = [0xFE, 0xFD]; // DTLS 1.2 wire version
pub(crate) const CT_CHANGE_CIPHER_SPEC: u8 = 20;
pub(crate) const CT_ALERT: u8 = 21;
pub(crate) const CT_HANDSHAKE: u8 = 22;
pub(crate) const HS_CLIENT_HELLO: u8 = 1;
pub(crate) const HS_SERVER_HELLO: u8 = 2;
pub(crate) const HS_HELLO_VERIFY_REQUEST: u8 = 3;
pub(crate) const HS_CERTIFICATE: u8 = 11;
pub(crate) const HS_SERVER_KEY_EXCHANGE: u8 = 12;
pub(crate) const HS_CERTIFICATE_REQUEST: u8 = 13;
pub(crate) const HS_SERVER_HELLO_DONE: u8 = 14;
pub(crate) const HS_CERTIFICATE_VERIFY: u8 = 15;
pub(crate) const HS_CLIENT_KEY_EXCHANGE: u8 = 16;
pub(crate) const HS_FINISHED: u8 = 20;
pub(crate) const TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256: [u8; 2] = [0xC0, 0x2B];

#[derive(Clone, Debug)]
pub(crate) struct DtlsSrtpKeys {
    pub(crate) client_write_key: [u8; 16],
    pub(crate) server_write_key: [u8; 16],
    pub(crate) client_write_salt: [u8; 14],
    pub(crate) server_write_salt: [u8; 14],
}

#[derive(Clone)]
pub(crate) struct DtlsRecord {
    pub(crate) content_type: u8,
    pub(crate) epoch: u16,
    seq: u64,
    pub(crate) payload: Vec<u8>,
}

pub(crate) fn parse_dtls_records(datagram: &[u8]) -> Vec<DtlsRecord> {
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
        out.push(DtlsRecord {
            content_type: ct,
            epoch,
            seq,
            payload: datagram[off..off + len].to_vec(),
        });
        off += len;
    }
    out
}

pub(crate) fn encode_dtls_record(ct: u8, epoch: u16, seq: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(13 + payload.len());
    out.push(ct);
    out.extend_from_slice(&DTLS12_VERSION);
    out.extend_from_slice(&epoch.to_be_bytes());
    out.extend_from_slice(&seq.to_be_bytes()[2..8]);
    out.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Build an unfragmented DTLS handshake message (12-byte DTLS header + body)
/// and return `(wire_dtls_msg, tls_transcript_msg)` where transcript uses the
/// DTLS 1.2 wire message format (RFC 6347 §4.2.6: transcript hashes the full
/// DTLS handshake header with `fragment_offset = 0, fragment_length = length`).
pub(crate) fn make_dtls_hs(hs_type: u8, msg_seq: u16, body: &[u8]) -> Vec<u8> {
    let len = body.len() as u32;
    let mut msg = Vec::with_capacity(12 + body.len());
    msg.push(hs_type);
    msg.push(((len >> 16) & 0xFF) as u8);
    msg.push(((len >> 8) & 0xFF) as u8);
    msg.push((len & 0xFF) as u8);
    msg.extend_from_slice(&msg_seq.to_be_bytes());
    msg.extend_from_slice(&[0, 0, 0]); // fragment_offset = 0
    msg.push(((len >> 16) & 0xFF) as u8);
    msg.push(((len >> 8) & 0xFF) as u8);
    msg.push((len & 0xFF) as u8);
    msg.extend_from_slice(body);
    msg
}

pub(crate) fn build_client_hello_body(client_random: &[u8; 32], cookie: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(160);
    body.extend_from_slice(&DTLS12_VERSION);
    body.extend_from_slice(client_random);
    body.push(0); // session_id len = 0
    body.push(cookie.len() as u8);
    body.extend_from_slice(cookie);
    // Cipher suites: TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 (0xC02B)
    body.extend_from_slice(&2u16.to_be_bytes());
    body.extend_from_slice(&TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
    // Compression methods: null (0)
    body.push(1);
    body.push(0);

    let mut exts = Vec::new();
    // supported_groups (0x000A): secp256r1 (0x0017)
    exts.extend_from_slice(&0x000Au16.to_be_bytes());
    exts.extend_from_slice(&4u16.to_be_bytes());
    exts.extend_from_slice(&2u16.to_be_bytes());
    exts.extend_from_slice(&0x0017u16.to_be_bytes());
    // ec_point_formats (0x000B): uncompressed (0)
    exts.extend_from_slice(&0x000Bu16.to_be_bytes());
    exts.extend_from_slice(&2u16.to_be_bytes());
    exts.push(1);
    exts.push(0);
    // signature_algorithms (0x000D): ecdsa_secp256r1_sha256 (0x0403)
    exts.extend_from_slice(&0x000Du16.to_be_bytes());
    exts.extend_from_slice(&4u16.to_be_bytes());
    exts.extend_from_slice(&2u16.to_be_bytes());
    exts.extend_from_slice(&0x0403u16.to_be_bytes());
    // use_srtp (0x000E): SRTP_AES128_CM_HMAC_SHA1_80 (0x0001), empty mki
    exts.extend_from_slice(&0x000Eu16.to_be_bytes());
    exts.extend_from_slice(&5u16.to_be_bytes());
    exts.extend_from_slice(&2u16.to_be_bytes());
    exts.extend_from_slice(&0x0001u16.to_be_bytes());
    exts.push(0);
    // extended_master_secret (0x0017): omitted so standard RFC 5246 master_secret works universally
    // renegotiation_info (0xFF01): empty
    exts.extend_from_slice(&0xFF01u16.to_be_bytes());
    exts.extend_from_slice(&1u16.to_be_bytes());
    exts.push(0);

    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);
    body
}

pub(crate) struct DtlsHandshakeReassembler {
    expected_len: usize,
    hs_type: u8,
    msg_seq: u16,
    buf: Vec<u8>,
    received: Vec<bool>,
}

impl DtlsHandshakeReassembler {
    pub(crate) fn new(hs_type: u8, msg_seq: u16, expected_len: usize) -> Self {
        Self {
            expected_len,
            hs_type,
            msg_seq,
            buf: vec![0u8; expected_len],
            received: vec![false; expected_len],
        }
    }

    pub(crate) fn insert(&mut self, offset: usize, data: &[u8]) {
        let end = (offset + data.len()).min(self.expected_len);
        if offset < end {
            self.buf[offset..end].copy_from_slice(&data[..end - offset]);
            for slot in &mut self.received[offset..end] {
                *slot = true;
            }
        }
    }

    pub(crate) fn is_complete(&self) -> bool {
        self.received.iter().all(|&b| b)
    }

    pub(crate) fn take_full_dtls_msg(&self) -> Vec<u8> {
        make_dtls_hs(self.hs_type, self.msg_seq, &self.buf)
    }
}

pub(crate) fn dtls_gcm_encrypt_record(
    ct: u8,
    epoch: u16,
    seq: u64,
    key: &[u8; 16],
    implicit_iv: &[u8; 4],
    plaintext: &[u8],
) -> Vec<u8> {
    let mut explicit_nonce = [0u8; 8];
    explicit_nonce[..2].copy_from_slice(&epoch.to_be_bytes());
    explicit_nonce[2..8].copy_from_slice(&seq.to_be_bytes()[2..8]);
    let mut nonce = [0u8; 12];
    nonce[..4].copy_from_slice(implicit_iv);
    nonce[4..12].copy_from_slice(&explicit_nonce);

    // RFC 6347 §4.1.2.1 + RFC 5246 §6.2.3.3 AAD: epoch(2) || seq(6) || type(1) || ver(2) || pt_len(2)
    let mut aad = [0u8; 13];
    aad[..8].copy_from_slice(&explicit_nonce);
    aad[8] = ct;
    aad[9..11].copy_from_slice(&DTLS12_VERSION);
    aad[11..13].copy_from_slice(&(plaintext.len() as u16).to_be_bytes());

    let (ct_bytes, tag) = aes128_gcm_encrypt(key, &nonce, &aad, plaintext);
    let mut payload = Vec::with_capacity(8 + ct_bytes.len() + 16);
    payload.extend_from_slice(&explicit_nonce);
    payload.extend_from_slice(&ct_bytes);
    payload.extend_from_slice(&tag);
    encode_dtls_record(ct, epoch, seq, &payload)
}

pub(crate) fn dtls_gcm_decrypt_record(
    rec: &DtlsRecord,
    key: &[u8; 16],
    implicit_iv: &[u8; 4],
) -> R<Vec<u8>> {
    if rec.payload.len() < 24 {
        return Err("Encrypted DTLS record shorter than nonce + tag".into());
    }
    let explicit_nonce = &rec.payload[..8];
    let ct_end = rec.payload.len() - 16;
    let ciphertext = &rec.payload[8..ct_end];
    let mut tag = [0u8; 16];
    tag.copy_from_slice(&rec.payload[ct_end..]);

    let mut nonce = [0u8; 12];
    nonce[..4].copy_from_slice(implicit_iv);
    nonce[4..12].copy_from_slice(explicit_nonce);

    let mut aad = [0u8; 13];
    aad[..2].copy_from_slice(&rec.epoch.to_be_bytes());
    aad[2..8].copy_from_slice(&rec.seq.to_be_bytes()[2..8]);
    aad[8] = rec.content_type;
    aad[9..11].copy_from_slice(&DTLS12_VERSION);
    aad[11..13].copy_from_slice(&(ciphertext.len() as u16).to_be_bytes());

    aes128_gcm_decrypt(key, &nonce, &aad, ciphertext, &tag)
}

pub(crate) fn derive_dtls_and_srtp_keys(
    premaster: &[u8; 32],
    client_random: &[u8; 32],
    server_random: &[u8; 32],
) -> ([u8; 48], [u8; 16], [u8; 16], [u8; 4], [u8; 4], DtlsSrtpKeys) {
    let mut seed_cs = [0u8; 64];
    seed_cs[..32].copy_from_slice(client_random);
    seed_cs[32..].copy_from_slice(server_random);
    let ms_vec = tls12_prf_sha256(premaster, b"master secret", &seed_cs, 48);
    let mut master_secret = [0u8; 48];
    master_secret.copy_from_slice(&ms_vec);

    let mut seed_sc = [0u8; 64];
    seed_sc[..32].copy_from_slice(server_random);
    seed_sc[32..].copy_from_slice(client_random);
    // AES-128-GCM key block: client_write_key(16) || server_write_key(16) || client_iv(4) || server_iv(4)
    let kb = tls12_prf_sha256(&master_secret, b"key expansion", &seed_sc, 40);
    let (mut c_key, mut s_key, mut c_iv, mut s_iv) = ([0u8; 16], [0u8; 16], [0u8; 4], [0u8; 4]);
    c_key.copy_from_slice(&kb[0..16]);
    s_key.copy_from_slice(&kb[16..32]);
    c_iv.copy_from_slice(&kb[32..36]);
    s_iv.copy_from_slice(&kb[36..40]);

    // RFC 5764 §4.2: EXTRACTOR-dtls_srtp -> 2*16 + 2*14 = 60 bytes
    let exported = tls12_prf_sha256(&master_secret, b"EXTRACTOR-dtls_srtp", &seed_cs, 60);
    let (mut ck, mut sk, mut cs, mut ss) = ([0u8; 16], [0u8; 16], [0u8; 14], [0u8; 14]);
    ck.copy_from_slice(&exported[0..16]);
    sk.copy_from_slice(&exported[16..32]);
    cs.copy_from_slice(&exported[32..46]);
    ss.copy_from_slice(&exported[46..60]);
    (
        master_secret,
        c_key,
        s_key,
        c_iv,
        s_iv,
        DtlsSrtpKeys {
            client_write_key: ck,
            server_write_key: sk,
            client_write_salt: cs,
            server_write_salt: ss,
        },
    )
}

/// Validate a DTLS 1.2 `ServerHello` body per RFC 5246 §7.4.1.3 & RFC 5764 §4.1.1,
/// returning `(server_random, has_use_srtp)`.
pub(crate) fn parse_dtls_server_hello(body: &[u8]) -> R<([u8; 32], bool)> {
    if body.len() < 38 {
        return Err("Truncated DTLS ServerHello".into());
    }
    if body[0..2] != DTLS12_VERSION {
        return Err(format!(
            "Unsupported DTLS ServerHello version {:02x}{:02x}",
            body[0], body[1]
        ));
    }
    let mut sr = [0u8; 32];
    sr.copy_from_slice(&body[2..34]);
    let sid_len = usize::from(body[34]);
    let mut off = 35 + sid_len;
    if off + 3 > body.len() {
        return Err("Truncated DTLS ServerHello cipher/compression".into());
    }
    if body[off..off + 2] != TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 {
        return Err(format!(
            "Unsupported DTLS cipher suite {:02x}{:02x}",
            body[off],
            body[off + 1]
        ));
    }
    if body[off + 2] != 0 {
        return Err("Unsupported DTLS compression method".into());
    }
    off += 3;
    let mut has_use_srtp = false;
    if off < body.len() {
        if off + 2 > body.len() {
            return Err("Truncated DTLS ServerHello extensions length".into());
        }
        let exts_len = u16::from_be_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        if off + exts_len != body.len() {
            return Err("DTLS ServerHello extensions length does not match message size".into());
        }
        let end = off + exts_len;
        while off < end {
            if off + 4 > end {
                return Err("Truncated DTLS ServerHello extension header".into());
            }
            let ext_type = u16::from_be_bytes([body[off], body[off + 1]]);
            let ext_len = u16::from_be_bytes([body[off + 2], body[off + 3]]) as usize;
            off += 4;
            if off + ext_len > end {
                return Err(format!(
                    "DTLS ServerHello extension 0x{ext_type:04x} overflows message"
                ));
            }
            let ext_data = &body[off..off + ext_len];
            off += ext_len;
            if ext_type == 0x000E {
                // RFC 5764 §4.1.1: SRTPProtectionProfiles<2..2^16-1> + srtp_mki<0..255>
                if ext_data.len() < 5 {
                    return Err("Malformed DTLS use_srtp extension".into());
                }
                let profiles_len = u16::from_be_bytes([ext_data[0], ext_data[1]]) as usize;
                if profiles_len != 2 || 2 + profiles_len >= ext_data.len() {
                    return Err("Invalid DTLS use_srtp protection profiles vector".into());
                }
                let profile = u16::from_be_bytes([ext_data[2], ext_data[3]]);
                if profile != 0x0001 {
                    return Err(format!(
                        "Unsupported SRTP protection profile 0x{profile:04x}"
                    ));
                }
                let mki_len = usize::from(ext_data[4]);
                if 5 + mki_len != ext_data.len() {
                    return Err("Malformed DTLS use_srtp MKI length".into());
                }
                has_use_srtp = true;
            }
        }
    }
    Ok((sr, has_use_srtp))
}

/// Validate a TLS 1.2 / DTLS 1.2 `CertificateRequest` body per RFC 5246 §7.4.4.
pub(crate) fn validate_dtls_certificate_request(body: &[u8]) -> R<()> {
    if body.is_empty() {
        return Err("Truncated DTLS CertificateRequest".into());
    }
    let ct_len = usize::from(body[0]);
    if ct_len == 0 || 1 + ct_len + 2 > body.len() {
        return Err("Malformed DTLS CertificateRequest certificate_types".into());
    }
    let mut off = 1 + ct_len;
    let sig_algs_len = u16::from_be_bytes([body[off], body[off + 1]]) as usize;
    off += 2;
    if sig_algs_len < 2 || sig_algs_len % 2 != 0 || off + sig_algs_len + 2 > body.len() {
        return Err(
            "Missing or malformed TLS 1.2 supported_signature_algorithms in CertificateRequest"
                .into(),
        );
    }
    let mut supports_ecdsa_sha256 = false;
    for pair in body[off..off + sig_algs_len].chunks_exact(2) {
        if pair == [0x04, 0x03] {
            supports_ecdsa_sha256 = true;
        }
    }
    if !supports_ecdsa_sha256 {
        return Err("DTLS CertificateRequest does not offer ecdsa_secp256r1_sha256".into());
    }
    off += sig_algs_len;
    let ca_len = u16::from_be_bytes([body[off], body[off + 1]]) as usize;
    off += 2;
    if off + ca_len != body.len() {
        return Err("Malformed DTLS CertificateRequest certificate_authorities".into());
    }
    Ok(())
}

/// Complete a DTLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256` + `use_srtp`)
/// client handshake over `socket` to `remote`, handling STUN keepalives,
/// `HelloVerifyRequest` cookies, and handshake retransmits cleanly.
pub(crate) fn run_dtls12_srtp_client_handshake(
    socket: &UdpSocket,
    remote: SocketAddr,
    local_cert_key: &P256KeyPair,
    local_cert_der: &[u8],
    local_pwd: &str,
    expected_remote_fingerprint: Option<&str>,
    timeout: Duration,
) -> R<DtlsSrtpKeys> {
    let deadline = Instant::now() + timeout;
    let client_random = random_bytes::<32>()?;
    let mut cookie: Vec<u8> = Vec::new();
    let mut tx_seq_e0: u64 = 0;
    let mut tx_seq_e1: u64 = 0;
    let mut tx_msg_seq: u16 = 0;

    let mut ch_msg = make_dtls_hs(
        HS_CLIENT_HELLO,
        tx_msg_seq,
        &build_client_hello_body(&client_random, &cookie),
    );
    let ch_rec = encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ch_msg);
    tx_seq_e0 += 1;
    tx_msg_seq += 1;
    socket
        .send_to(&ch_rec, remote)
        .map_err(|e| format!("DTLS ClientHello send failed: {e}"))?;

    let mut transcript: Vec<u8> = ch_msg.clone();
    let mut server_random: Option<[u8; 32]> = None;
    let mut server_use_srtp = false;
    let mut server_pub_ecdhe: Option<Vec<u8>> = None;
    let mut server_ske_params: Option<Vec<u8>> = None;
    let mut server_ske_sig: Option<Vec<u8>> = None;
    let mut server_cert_der: Option<Vec<u8>> = None;
    let mut server_requested_cert = false;
    let mut got_server_hello_done = false;
    let mut shd_grace_deadline: Option<Instant> = None;
    // The handshake message sequence number restarts at 0 after a
    // HelloVerifyRequest, so received messages are keyed by type and
    // sequence together (RFC 6347 §4.2.1).
    let mut reassemblers: std::collections::BTreeMap<(u8, u16), DtlsHandshakeReassembler> =
        std::collections::BTreeMap::new();
    let mut processed_seqs: std::collections::BTreeSet<(u8, u16)> =
        std::collections::BTreeSet::new();
    let mut server_flight_msgs: std::collections::BTreeMap<u16, Vec<u8>> =
        std::collections::BTreeMap::new();
    let mut last_retransmit = Instant::now();
    let mut retransmit_interval = Duration::from_millis(500);
    let mut rx_buf = [0u8; 4096];

    while !(got_server_hello_done
        && ((server_random.is_some() && server_cert_der.is_some() && server_pub_ecdhe.is_some())
            || shd_grace_deadline.is_some_and(|g| Instant::now() >= g)))
    {
        if Instant::now() >= deadline {
            return Err(
                "Timed out waiting for DTLS 1.2 ServerHelloDone from the DTLS server".into(),
            );
        }
        let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
        match socket.recv_from(&mut rx_buf) {
            Ok((n, from)) => {
                let pkt = &rx_buf[..n];
                if is_stun_packet(pkt) {
                    if let Ok(tx_id) = verify_stun_binding_request(pkt, local_pwd) {
                        let resp = build_stun_binding_response(&tx_id, from, local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_ALERT && rec.payload.len() >= 2 {
                        return Err(format!(
                            "DTLS server sent alert level={} desc={}",
                            rec.payload[0], rec.payload[1]
                        ));
                    }
                    if rec.content_type != CT_HANDSHAKE || rec.epoch != 0 || rec.payload.len() < 12
                    {
                        continue;
                    }
                    let hs_type = rec.payload[0];
                    let total_len = ((rec.payload[1] as usize) << 16)
                        | ((rec.payload[2] as usize) << 8)
                        | (rec.payload[3] as usize);
                    let mseq = u16::from_be_bytes([rec.payload[4], rec.payload[5]]);
                    let frag_off = ((rec.payload[6] as usize) << 16)
                        | ((rec.payload[7] as usize) << 8)
                        | (rec.payload[8] as usize);
                    let frag_len = ((rec.payload[9] as usize) << 16)
                        | ((rec.payload[10] as usize) << 8)
                        | (rec.payload[11] as usize);
                    if 12 + frag_len > rec.payload.len() {
                        continue;
                    }
                    if processed_seqs.contains(&(hs_type, mseq)) {
                        continue;
                    }
                    let entry = reassemblers
                        .entry((hs_type, mseq))
                        .or_insert_with(|| DtlsHandshakeReassembler::new(hs_type, mseq, total_len));
                    entry.insert(frag_off, &rec.payload[12..12 + frag_len]);
                    if !entry.is_complete() {
                        continue;
                    }
                    let full_msg = entry.take_full_dtls_msg();
                    let body = entry.buf.clone();
                    processed_seqs.insert((hs_type, mseq));

                    match hs_type {
                        HS_HELLO_VERIFY_REQUEST => {
                            if body.len() >= 3 {
                                let clen = body[2] as usize;
                                if 3 + clen <= body.len() {
                                    cookie = body[3..3 + clen].to_vec();
                                    ch_msg = make_dtls_hs(
                                        HS_CLIENT_HELLO,
                                        tx_msg_seq,
                                        &build_client_hello_body(&client_random, &cookie),
                                    );
                                    let rec_out =
                                        encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ch_msg);
                                    tx_seq_e0 += 1;
                                    tx_msg_seq += 1;
                                    // RFC 6347 §4.2.1: transcript restarts with cookie ClientHello.
                                    transcript = ch_msg.clone();
                                    server_flight_msgs.clear();
                                    socket.send_to(&rec_out, remote).map_err(|e| {
                                        format!("DTLS cookie ClientHello send failed: {e}")
                                    })?;
                                    last_retransmit = Instant::now();
                                    retransmit_interval = Duration::from_millis(500);
                                }
                            }
                        }
                        HS_SERVER_HELLO => {
                            let (sr, has_srtp) = parse_dtls_server_hello(&body)?;
                            server_random = Some(sr);
                            server_use_srtp = has_srtp;
                            server_flight_msgs.insert(mseq, full_msg);
                        }
                        HS_CERTIFICATE => {
                            if body.len() < 6 {
                                return Err("Truncated DTLS server Certificate".into());
                            }
                            let list_len = ((body[0] as usize) << 16)
                                | ((body[1] as usize) << 8)
                                | (body[2] as usize);
                            if list_len < 3 || 3 + list_len > body.len() {
                                return Err(
                                    "Empty or truncated DTLS server Certificate list".into()
                                );
                            }
                            let first_len = ((body[3] as usize) << 16)
                                | ((body[4] as usize) << 8)
                                | (body[5] as usize);
                            if first_len == 0 || 6 + first_len > 3 + list_len {
                                return Err("Truncated DTLS server Certificate entry".into());
                            }
                            server_cert_der = Some(body[6..6 + first_len].to_vec());
                            server_flight_msgs.insert(mseq, full_msg);
                        }
                        HS_SERVER_KEY_EXCHANGE => {
                            // ServerECDHParams: curve_type(1)=3, named_curve(2)=0x0017, pub_len(1)=65, pub(65)
                            if body.len() < 4 {
                                return Err("Truncated DTLS ServerKeyExchange".into());
                            }
                            if body[0] != 3 || u16::from_be_bytes([body[1], body[2]]) != 0x0017 {
                                return Err("DTLS server selected unsupported ECDHE curve (expected secp256r1)".into());
                            }
                            let plen = body[3] as usize;
                            let params_end = 4 + plen;
                            if params_end + 4 > body.len() {
                                return Err("Truncated DTLS ServerKeyExchange signature".into());
                            }
                            let sig_alg = [body[params_end], body[params_end + 1]];
                            if sig_alg != [0x04, 0x03] {
                                return Err(format!(
                                    "Unsupported ServerKeyExchange signature algorithm {:02x}{:02x}",
                                    sig_alg[0], sig_alg[1]
                                ));
                            }
                            let sig_len =
                                u16::from_be_bytes([body[params_end + 2], body[params_end + 3]])
                                    as usize;
                            if params_end + 4 + sig_len != body.len() {
                                return Err(
                                    "Truncated DTLS ServerKeyExchange signature bytes".into()
                                );
                            }
                            server_pub_ecdhe = Some(body[4..params_end].to_vec());
                            server_ske_params = Some(body[..params_end].to_vec());
                            server_ske_sig =
                                Some(body[params_end + 4..params_end + 4 + sig_len].to_vec());
                            server_flight_msgs.insert(mseq, full_msg);
                        }
                        HS_CERTIFICATE_REQUEST => {
                            validate_dtls_certificate_request(&body)?;
                            server_requested_cert = true;
                            server_flight_msgs.insert(mseq, full_msg);
                        }
                        HS_SERVER_HELLO_DONE => {
                            if !body.is_empty() {
                                return Err("Non-empty DTLS ServerHelloDone body".into());
                            }
                            server_flight_msgs.insert(mseq, full_msg);
                            got_server_hello_done = true;
                            if server_random.is_none()
                                || server_cert_der.is_none()
                                || server_pub_ecdhe.is_none()
                            {
                                shd_grace_deadline =
                                    Some(Instant::now() + timeout.min(Duration::from_secs(2)));
                                retransmit_interval = Duration::from_millis(250);
                            }
                        }
                        _ => {
                            server_flight_msgs.insert(mseq, full_msg);
                        }
                    }
                }
            }
            Err(_) => {
                if last_retransmit.elapsed() >= retransmit_interval {
                    let rec_out = encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ch_msg);
                    tx_seq_e0 += 1;
                    let _ = socket.send_to(&rec_out, remote);
                    last_retransmit = Instant::now();
                    retransmit_interval = (retransmit_interval * 2).min(Duration::from_secs(4));
                }
            }
        }
    }

    for msg in server_flight_msgs.values() {
        transcript.extend_from_slice(msg);
    }

    if !server_use_srtp {
        return Err("DTLS server did not negotiate use_srtp".into());
    }

    let server_random = server_random.ok_or("Missing DTLS ServerHello random")?;
    let server_pub = server_pub_ecdhe.ok_or_else(|| {
        format!("Missing DTLS ServerKeyExchange ECDHE key (received={processed_seqs:?})")
    })?;

    if let Some(expected_fp) = expected_remote_fingerprint {
        let cert = server_cert_der
            .as_ref()
            .ok_or("DTLS server sent no certificate to match the expected SDP fingerprint")?;
        let expected_hex: String = expected_fp
            .chars()
            .filter(|c| c.is_ascii_hexdigit())
            .collect::<String>()
            .to_ascii_uppercase();
        let actual_hex = cert_sha256_fingerprint_hex(cert);
        if actual_hex != expected_hex {
            let actual_fp = cert_sha256_fingerprint(cert);
            return Err(format!(
                "DTLS server certificate fingerprint mismatch: expected {expected_fp}, got {actual_fp}"
            ));
        }
    }

    if let (Some(cert), Some(params), Some(sig)) = (
        server_cert_der.as_ref(),
        server_ske_params.as_ref(),
        server_ske_sig.as_ref(),
    ) {
        let server_pub_key = cert_ecdsa_p256_public(cert)?;
        let mut signed = Vec::with_capacity(64 + params.len());
        signed.extend_from_slice(&client_random);
        signed.extend_from_slice(&server_random);
        signed.extend_from_slice(params);
        if !server_pub_key.verify_ecdsa_sha256(&signed, sig) {
            return Err("DTLS ServerKeyExchange ECDSA signature verification failed".into());
        }
    }

    // Ephemeral P-256 ECDHE keypair for this handshake.
    let ecdhe_key = P256KeyPair::generate()?;
    let premaster = ecdhe_key.ecdhe_shared_secret(&server_pub)?;
    let (master_secret, c_key, s_key, c_iv, s_iv, srtp_keys) =
        derive_dtls_and_srtp_keys(&premaster, &client_random, &server_random);

    let mut flight_items: Vec<ServerFlightItem> = Vec::new();
    // 1. Optional Certificate (always send when requested by WebRTC server!)
    if server_requested_cert {
        let mut cert_body = Vec::with_capacity(local_cert_der.len() + 6);
        let list_len = (local_cert_der.len() + 3) as u32;
        cert_body.extend_from_slice(&[
            ((list_len >> 16) & 0xFF) as u8,
            ((list_len >> 8) & 0xFF) as u8,
            (list_len & 0xFF) as u8,
        ]);
        let clen = local_cert_der.len() as u32;
        cert_body.extend_from_slice(&[
            ((clen >> 16) & 0xFF) as u8,
            ((clen >> 8) & 0xFF) as u8,
            (clen & 0xFF) as u8,
        ]);
        cert_body.extend_from_slice(local_cert_der);
        let cert_msg = make_dtls_hs(HS_CERTIFICATE, tx_msg_seq, &cert_body);
        tx_msg_seq += 1;
        transcript.extend_from_slice(&cert_msg);
        flight_items.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: cert_msg,
        });
    }

    // 2. ClientKeyExchange (65-byte uncompressed P-256 point)
    let pub_u = ecdhe_key.pub_point.to_uncompressed();
    let mut cke_body = Vec::with_capacity(66);
    cke_body.push(65);
    cke_body.extend_from_slice(&pub_u);
    let cke_msg = make_dtls_hs(HS_CLIENT_KEY_EXCHANGE, tx_msg_seq, &cke_body);
    tx_msg_seq += 1;
    transcript.extend_from_slice(&cke_msg);
    flight_items.push(ServerFlightItem::Handshake {
        epoch: 0,
        msg: cke_msg,
    });

    // 3. CertificateVerify (ECDSA-SHA256 over transcript)
    if server_requested_cert {
        let sig = local_cert_key.sign_ecdsa_sha256_der(&transcript)?;
        let mut cv_body = Vec::with_capacity(4 + sig.len());
        cv_body.extend_from_slice(&[0x04, 0x03]); // sha256 + ecdsa
        cv_body.extend_from_slice(&(sig.len() as u16).to_be_bytes());
        cv_body.extend_from_slice(&sig);
        let cv_msg = make_dtls_hs(HS_CERTIFICATE_VERIFY, tx_msg_seq, &cv_body);
        tx_msg_seq += 1;
        transcript.extend_from_slice(&cv_msg);
        flight_items.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: cv_msg,
        });
    }

    // 4. ChangeCipherSpec (epoch 0)
    flight_items.push(ServerFlightItem::ChangeCipherSpec);

    // 5. Encrypted Finished (epoch 1)
    let thash: [u8; 32] = Sha256::digest(&transcript).into();
    let verify_data = tls12_prf_sha256(&master_secret, b"client finished", &thash, 12);
    let fin_msg = make_dtls_hs(HS_FINISHED, tx_msg_seq, &verify_data);
    transcript.extend_from_slice(&fin_msg);
    flight_items.push(ServerFlightItem::Handshake {
        epoch: 1,
        msg: fin_msg,
    });

    let encode_client_flight = |items: &[ServerFlightItem], seq_e0: &mut u64, seq_e1: &mut u64| {
        let mut recs = Vec::with_capacity(items.len());
        for item in items {
            match item {
                ServerFlightItem::Handshake { epoch: 0, msg } => {
                    recs.push(encode_dtls_record(CT_HANDSHAKE, 0, *seq_e0, msg));
                    *seq_e0 += 1;
                }
                ServerFlightItem::ChangeCipherSpec => {
                    recs.push(encode_dtls_record(
                        CT_CHANGE_CIPHER_SPEC,
                        0,
                        *seq_e0,
                        &[1u8],
                    ));
                    *seq_e0 += 1;
                }
                ServerFlightItem::Handshake { epoch: 1, msg } => {
                    recs.push(dtls_gcm_encrypt_record(
                        CT_HANDSHAKE,
                        1,
                        *seq_e1,
                        &c_key,
                        &c_iv,
                        msg,
                    ));
                    *seq_e1 += 1;
                }
                ServerFlightItem::Handshake { .. } => {}
            }
        }
        recs
    };

    for rec in &encode_client_flight(&flight_items, &mut tx_seq_e0, &mut tx_seq_e1) {
        socket
            .send_to(rec, remote)
            .map_err(|e| format!("DTLS client flight send failed: {e}"))?;
    }

    // Wait for Server ChangeCipherSpec + Server Finished (epoch 1).
    let expected_server_hash: [u8; 32] = Sha256::digest(&transcript).into();
    let expected_server_verify = tls12_prf_sha256(
        &master_secret,
        b"server finished",
        &expected_server_hash,
        12,
    );
    let mut got_server_ccs = false;
    let mut got_server_fin = false;
    last_retransmit = Instant::now();
    // Start the response timeout after sending this flight. Preparing the
    // client's reply can consume the entire first flight's wait on a busy
    // host. Retransmissions and keepalives must not extend this deadline.
    let finished_deadline = last_retransmit + timeout;
    retransmit_interval = Duration::from_millis(500);

    while !got_server_fin {
        if Instant::now() >= finished_deadline {
            return Err("Timed out waiting for DTLS 1.2 Server Finished".into());
        }
        let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
        match socket.recv_from(&mut rx_buf) {
            Ok((n, from)) => {
                let pkt = &rx_buf[..n];
                if is_stun_packet(pkt) {
                    if let Ok(tx_id) = verify_stun_binding_request(pkt, local_pwd) {
                        let resp = build_stun_binding_response(&tx_id, from, local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_ALERT && rec.epoch == 0 && rec.payload.len() >= 2 {
                        return Err(format!(
                            "DTLS server rejected the client flight (alert {}:{})",
                            rec.payload[0], rec.payload[1]
                        ));
                    }
                    if rec.content_type == CT_CHANGE_CIPHER_SPEC
                        && rec.epoch == 0
                        && rec.payload == [1u8]
                    {
                        got_server_ccs = true;
                        continue;
                    }
                    if rec.content_type == CT_HANDSHAKE && rec.epoch == 1 {
                        if !got_server_ccs {
                            // UDP may reorder CCS and Finished; allow decrypting Finished
                            // while still verifying GCM auth and verify_data.
                        }
                        let pt = dtls_gcm_decrypt_record(&rec, &s_key, &s_iv)?;
                        if pt.len() >= 24 && pt[0] == HS_FINISHED {
                            let server_verify = &pt[12..24];
                            if server_verify != expected_server_verify.as_slice() {
                                return Err("DTLS 1.2 server Finished verify_data mismatch".into());
                            }
                            got_server_fin = true;
                        }
                    }
                }
            }
            Err(_) => {
                if last_retransmit.elapsed() >= retransmit_interval {
                    for rec in &encode_client_flight(&flight_items, &mut tx_seq_e0, &mut tx_seq_e1)
                    {
                        let _ = socket.send_to(rec, remote);
                    }
                    last_retransmit = Instant::now();
                    retransmit_interval = (retransmit_interval * 2).min(Duration::from_secs(4));
                }
            }
        }
    }

    Ok(srtp_keys)
}

// ============================================================================
// 7. DER helpers, ECDSA verification and X.509 SPKI fingerprinting
// ============================================================================

/// Decode one DER TLV, returning `(tag, value, total_encoded_length)`.
fn der_tlv(b: &[u8]) -> Option<(u8, &[u8], usize)> {
    if b.len() < 2 {
        return None;
    }
    let tag = b[0];
    let first = b[1];
    let (len, hdr) = if first & 0x80 == 0 {
        (usize::from(first), 2usize)
    } else {
        let n = usize::from(first & 0x7F);
        if n == 0 || n > 4 || b.len() < 2 + n {
            return None;
        }
        let mut l = 0usize;
        for i in 0..n {
            l = (l << 8) | usize::from(b[2 + i]);
        }
        (l, 2 + n)
    };
    if b.len() < hdr + len {
        return None;
    }
    Some((tag, &b[hdr..hdr + len], hdr + len))
}

/// Decode a DER INTEGER into a 256-bit unsigned integer.
fn der_int_to_u256(b: &[u8]) -> Option<U256> {
    let b = if b.first() == Some(&0) { &b[1..] } else { b };
    if b.is_empty() || b.len() > 32 {
        return None;
    }
    let mut buf = [0u8; 32];
    buf[32 - b.len()..].copy_from_slice(b);
    Some(U256::from_be_bytes(&buf))
}

/// Split an ASN.1 DER `SEQUENCE { INTEGER r, INTEGER s }` ECDSA signature.
fn parse_ecdsa_der(sig: &[u8]) -> Option<(U256, U256)> {
    let (tag, seq, _) = der_tlv(sig)?;
    if tag != 0x30 {
        return None;
    }
    let (t1, r_bytes, used) = der_tlv(seq)?;
    if t1 != 0x02 {
        return None;
    }
    let (t2, s_bytes, _) = der_tlv(&seq[used..])?;
    if t2 != 0x02 {
        return None;
    }
    Some((der_int_to_u256(r_bytes)?, der_int_to_u256(s_bytes)?))
}

/// Extract the ECDSA P-256 public key from a certificate's
/// `SubjectPublicKeyInfo` (`id-ecPublicKey` + `secp256r1` + uncompressed point).
pub(crate) fn cert_ecdsa_p256_public(cert_der: &[u8]) -> R<P256Point> {
    let (tag, outer, _) = der_tlv(cert_der).ok_or("Certificate is not valid DER")?;
    if tag != 0x30 {
        return Err("Certificate is not a SEQUENCE".into());
    }
    let (_, tbs, _) = der_tlv(outer).ok_or("Certificate has no tbsCertificate")?;
    let mut rest = tbs;
    if let Some((tag, _, used)) = der_tlv(rest) {
        if tag == 0xA0 {
            rest = &rest[used..];
        }
    }
    for _ in 0..5 {
        let (_, _, used) = der_tlv(rest).ok_or("Truncated certificate")?;
        rest = &rest[used..];
    }
    let (_, spki, _) = der_tlv(rest).ok_or("Certificate has no subjectPublicKeyInfo")?;
    // SubjectPublicKeyInfo ::= SEQUENCE { algorithm AlgorithmIdentifier, subjectPublicKey BIT STRING }
    let (_, _, used) = der_tlv(spki).ok_or("Truncated subjectPublicKeyInfo")?;
    let (_, bits, _) = der_tlv(&spki[used..]).ok_or("Truncated subjectPublicKey")?;
    if bits.is_empty() {
        return Err("subjectPublicKey BIT STRING is empty".into());
    }
    // BIT STRING: first byte is the number of unused trailing bits.
    let point = &bits[1..];
    P256Point::from_uncompressed(point)
}

impl P256Point {
    /// Verify an ASN.1 DER ECDSA-SHA256 signature over `msg` against this point.
    pub(crate) fn verify_ecdsa_sha256(&self, msg: &[u8], sig_der: &[u8]) -> bool {
        let Some((r, s)) = parse_ecdsa_der(sig_der) else {
            return false;
        };
        if r.is_zero() || s.is_zero() {
            return false;
        }
        if r.cmp_raw(P256_N) != std::cmp::Ordering::Less
            || s.cmp_raw(P256_N) != std::cmp::Ordering::Less
        {
            return false;
        }
        let digest: [u8; 32] = Sha256::digest(msg).into();
        let mut z = U256::from_be_bytes(&digest);
        if z.cmp_raw(P256_N) != std::cmp::Ordering::Less {
            z = z.sub_raw(P256_N).0;
        }
        let w = s.inv_mod(P256_N);
        let u1 = z.mul_mod(w, P256_N);
        let u2 = r.mul_mod(w, P256_N);
        let sum = P256Point::GENERATOR.scalar_mul(u1).add(self.scalar_mul(u2));
        if sum.is_infinity() {
            return false;
        }
        let mut v = sum.x;
        if v.cmp_raw(P256_N) != std::cmp::Ordering::Less {
            v = v.sub_raw(P256_N).0;
        }
        v.cmp_raw(r) == std::cmp::Ordering::Equal
    }
}

// ============================================================================
// 8. Pure-Rust RFC 3711 SRTP receiver (per-SSRC ROC + sliding bitmask replay)
// ============================================================================

/// Per-SSRC RFC 3711 §3.2.1 cryptographic context state: roll-over counter
/// estimation (`roc`, `s_l`) and a 128-packet sliding bitmask replay window.
#[derive(Clone, Default)]
struct SrtpSsrcState {
    roc: u32,
    s_l: u16,
    have: bool,
    highest_index: u64,
    replay_mask: u128,
}

impl SrtpSsrcState {
    /// RFC 3711 §3.3.1: estimate the 48-bit packet index for `seq`.
    /// Rejects `roc == 0` underflow cleanly instead of wrapping ROC to `u32::MAX`.
    fn estimate_index(&self, seq: u16) -> Option<u64> {
        if !self.have {
            return Some(u64::from(seq));
        }
        let s_l = self.s_l;
        let roc = self.roc;
        if s_l < 32768 {
            if seq.wrapping_sub(s_l) > 32768 {
                if roc == 0 {
                    return None;
                }
                Some((u64::from(roc - 1) << 16) | u64::from(seq))
            } else {
                Some((u64::from(roc) << 16) | u64::from(seq))
            }
        } else if s_l.wrapping_sub(32768) > seq {
            let next_roc = roc.checked_add(1)?;
            Some((u64::from(next_roc) << 16) | u64::from(seq))
        } else {
            Some((u64::from(roc) << 16) | u64::from(seq))
        }
    }

    /// RFC 3711 §3.3.2: check `index` against the 128-packet sliding bitmask window
    /// without mutating state (call `record_replay` only after HMAC passes).
    fn check_replay(&self, index: u64) -> R<()> {
        if !self.have {
            return Ok(());
        }
        if index + 128 <= self.highest_index {
            return Err("SRTP packet index behind replay window".into());
        }
        if index <= self.highest_index {
            let delta = self.highest_index - index;
            if (self.replay_mask & (1u128 << delta)) != 0 {
                return Err("Duplicate SRTP packet index".into());
            }
        }
        Ok(())
    }

    /// Commit an authenticated packet index into the sliding replay window and ROC state.
    fn record_authenticated(&mut self, index: u64, seq: u16) {
        if !self.have {
            self.have = true;
            self.highest_index = index;
            self.replay_mask = 1u128;
            self.roc = (index >> 16) as u32;
            self.s_l = seq;
        } else if index > self.highest_index {
            let shift = index - self.highest_index;
            self.replay_mask = if shift >= 128 {
                1u128
            } else {
                (self.replay_mask << shift) | 1u128
            };
            self.highest_index = index;
            self.roc = (index >> 16) as u32;
            self.s_l = seq;
        } else {
            let delta = self.highest_index - index;
            if delta < 128 {
                self.replay_mask |= 1u128 << delta;
            }
        }
    }
}

/// Receiver-side SRTP state: per-SSRC RFC 3711 §3.3.1 packet-index estimation
/// plus a 128-packet sliding bitmask replay window (RFC 3711 §3.3.2), so
/// bundled audio and video streams never interfere with one another.
#[derive(Clone)]
pub(crate) struct SrtpReceiver {
    ctx: SrtpContext,
    ssrcs: std::collections::HashMap<u32, SrtpSsrcState>,
}

impl SrtpReceiver {
    pub(crate) fn derive(master_key: &[u8; 16], master_salt: &[u8; 14]) -> Self {
        Self {
            ctx: SrtpContext::derive(master_key, master_salt),
            ssrcs: std::collections::HashMap::new(),
        }
    }

    /// Authenticate and decrypt one SRTP packet, returning `(plaintext_rtp, ext_index)`.
    pub(crate) fn unprotect_rtp_with_index(&mut self, srtp: &[u8]) -> R<(Vec<u8>, u64)> {
        if srtp.len() < 22 {
            return Err("SRTP packet too short".into());
        }
        let body = &srtp[..srtp.len() - 10];
        let tag_in = &srtp[srtp.len() - 10..];
        let hdr_len = SrtpContext::rtp_header_len(body)?;
        let seq = u16::from_be_bytes([body[2], body[3]]);
        let ssrc = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);

        let index = {
            let state = self.ssrcs.entry(ssrc).or_default();
            let idx = state
                .estimate_index(seq)
                .ok_or("SRTP packet index underflowed ROC 0")?;
            state.check_replay(idx)?;
            idx
        };

        let roc = (index >> 16) as u32;
        let mut auth_in = Vec::with_capacity(body.len() + 4);
        auth_in.extend_from_slice(body);
        auth_in.extend_from_slice(&roc.to_be_bytes());
        let expected = hmac_sha1(&self.ctx.auth_key, &auth_in);
        let mut diff = 0u8;
        for i in 0..10 {
            diff |= expected[i] ^ tag_in[i];
        }
        if diff != 0 {
            return Err("SRTP HMAC-SHA1-80 tag mismatch".into());
        }

        let mut iv = self.ctx.compute_iv(ssrc, index);
        let mut out = Vec::with_capacity(body.len());
        out.extend_from_slice(&body[..hdr_len]);
        let payload = &body[hdr_len..];
        let mut ctr: u16 = 0;
        for chunk in payload.chunks(16) {
            iv[14..16].copy_from_slice(&ctr.to_be_bytes());
            let ks = self.ctx.enc_aes.encrypt_block(&iv);
            for i in 0..chunk.len() {
                out.push(chunk[i] ^ ks[i]);
            }
            ctr = ctr.wrapping_add(1);
        }

        if let Some(state) = self.ssrcs.get_mut(&ssrc) {
            state.record_authenticated(index, seq);
        }
        Ok((out, index))
    }

    /// Authenticate and decrypt one SRTP packet, advancing the estimated
    /// roll-over counter for its SSRC.
    #[cfg(test)]
    pub(crate) fn unprotect_rtp(&mut self, srtp: &[u8]) -> R<Vec<u8>> {
        self.unprotect_rtp_with_index(srtp).map(|(pkt, _)| pkt)
    }

    /// Authenticate and decrypt an incoming SRTCP packet (e.g. RTCP SR/RR/FB).
    pub(crate) fn unprotect_rtcp(&self, srtcp: &[u8]) -> R<Vec<u8>> {
        self.ctx.unprotect_rtcp(srtcp)
    }
}

// ============================================================================
// 9. Pure-Rust DTLS 1.2 server handshake (RFC 6347 §4.2 + RFC 5764)
// ============================================================================

/// Which flight of the server handshake a [`DtlsServerHandshake`] awaits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum DtlsServerState {
    /// Waiting for the peer's `ClientHello` (with cookie after HVR).
    AwaitClientHello,
    /// Waiting for the peer's `Certificate`, `ClientKeyExchange`, `CertificateVerify`, and `ChangeCipherSpec`.
    AwaitClientFlight,
    /// Waiting for the peer's encrypted `Finished` after verified client auth + CCS.
    AwaitClientFinished,
    /// The handshake completed; SRTP keys are available and the final flight is retained for retransmit.
    Complete,
}

/// Logical unencoded DTLS flight element so every retransmission receives a
/// fresh record sequence number per RFC 6347 §4.1.2.1.
#[derive(Clone)]
enum ServerFlightItem {
    Handshake { epoch: u16, msg: Vec<u8> },
    ChangeCipherSpec,
}

/// A DTLS 1.2 server-side handshake driver.
///
/// The state machine consumes whole datagrams and returns whole datagrams, so
/// the owner of the UDP socket also owns the retransmit schedule. Enforces
/// RFC 5246 / RFC 6347 / RFC 5764 wire framing, mandatory client certificate
/// authentication matching the SDP fingerprint, `CertificateVerify` proof of
/// key possession, `ChangeCipherSpec` sequencing, and fresh record sequence
/// numbers with exponential backoff on retransmission.
pub(crate) struct DtlsServerHandshake {
    cert_der: Vec<u8>,
    cert_key: P256KeyPair,
    cookie: Vec<u8>,
    local_pwd: String,
    state: DtlsServerState,
    transcript: Vec<u8>,
    client_random: [u8; 32],
    server_random: [u8; 32],
    ecdhe: P256KeyPair,
    master_secret: [u8; 48],
    c_key: [u8; 16],
    s_key: [u8; 16],
    c_iv: [u8; 4],
    s_iv: [u8; 4],
    srtp_keys: Option<DtlsSrtpKeys>,
    client_cert_der: Option<Vec<u8>>,
    client_pub: Option<P256Point>,
    client_cert_verified: bool,
    client_key_exchange_done: bool,
    client_cert_verify_ok: bool,
    client_ccs_received: bool,
    client_offered_reneg_info: bool,
    expected_client_verify: Option<[u8; 12]>,
    tx_seq_e0: u64,
    tx_msg_seq: u16,
    tx_seq_e1: u64,
    reassemblers: std::collections::BTreeMap<(u8, u16), DtlsHandshakeReassembler>,
    processed_seqs: std::collections::BTreeSet<(u8, u16)>,
    flight: Vec<ServerFlightItem>,
    flight_sent_at: Instant,
    retransmit_interval: Duration,
    expected_client_fingerprint: Option<String>,
}

impl DtlsServerHandshake {
    /// Start a server handshake with our own certificate and ICE password.
    pub(crate) fn new(cert_der: Vec<u8>, cert_key: P256KeyPair, local_pwd: &str) -> R<Self> {
        let cookie = random_bytes::<20>()?.to_vec();
        let server_random = random_bytes::<32>()?;
        let ecdhe = P256KeyPair::generate()?;
        Ok(Self {
            cert_der,
            cert_key,
            cookie,
            local_pwd: local_pwd.to_string(),
            state: DtlsServerState::AwaitClientHello,
            transcript: Vec::new(),
            client_random: [0u8; 32],
            server_random,
            ecdhe,
            master_secret: [0u8; 48],
            c_key: [0u8; 16],
            s_key: [0u8; 16],
            c_iv: [0u8; 4],
            s_iv: [0u8; 4],
            srtp_keys: None,
            client_cert_der: None,
            client_pub: None,
            client_cert_verified: false,
            client_key_exchange_done: false,
            client_cert_verify_ok: false,
            client_ccs_received: false,
            client_offered_reneg_info: false,
            expected_client_verify: None,
            tx_seq_e0: 0,
            tx_msg_seq: 0,
            tx_seq_e1: 0,
            reassemblers: std::collections::BTreeMap::new(),
            processed_seqs: std::collections::BTreeSet::new(),
            flight: Vec::new(),
            flight_sent_at: Instant::now(),
            retransmit_interval: Duration::from_millis(500),
            expected_client_fingerprint: None,
        })
    }

    /// Require the peer's certificate to match the fingerprint announced in SDP.
    pub(crate) fn expect_client_fingerprint(&mut self, fingerprint: String) {
        self.expected_client_fingerprint = Some(
            fingerprint
                .chars()
                .filter(|c| c.is_ascii_hexdigit())
                .collect::<String>()
                .to_ascii_uppercase(),
        );
    }

    /// The ICE password this handshake authenticates STUN checks with.
    pub(crate) fn local_pwd(&self) -> &str {
        &self.local_pwd
    }

    /// Whether the handshake completed and SRTP keys may be used.
    pub(crate) fn is_complete(&self) -> bool {
        self.state == DtlsServerState::Complete
    }

    /// The SRTP/SRTCP keys agreed by the completed handshake.
    pub(crate) fn srtp_keys(&self) -> R<DtlsSrtpKeys> {
        self.srtp_keys
            .clone()
            .ok_or_else(|| "DTLS handshake has not completed".to_string())
    }

    /// Whether the active non-terminal flight should be retransmitted (RFC 6347 §4.2.4.1).
    pub(crate) fn needs_retransmit(&self, now: Instant) -> bool {
        self.state != DtlsServerState::Complete
            && !self.flight.is_empty()
            && now.duration_since(self.flight_sent_at) >= self.retransmit_interval
    }

    /// Encode the retained flight with fresh record sequence numbers (RFC 6347 §4.1.2.1),
    /// update the timestamp, and apply exponential backoff (RFC 6347 §4.2.4.1).
    pub(crate) fn retransmit_flight(&mut self, now: Instant) -> Vec<Vec<u8>> {
        if self.flight.is_empty() {
            return Vec::new();
        }
        self.flight_sent_at = now;
        self.retransmit_interval = (self.retransmit_interval * 2).min(Duration::from_secs(8));
        self.encode_current_flight()
    }

    fn encode_current_flight(&mut self) -> Vec<Vec<u8>> {
        let mut out = Vec::with_capacity(self.flight.len());
        let items = self.flight.clone();
        for item in &items {
            match item {
                ServerFlightItem::Handshake { epoch: 0, msg } => {
                    out.push(encode_dtls_record(CT_HANDSHAKE, 0, self.tx_seq_e0, msg));
                    self.tx_seq_e0 += 1;
                }
                ServerFlightItem::ChangeCipherSpec => {
                    out.push(encode_dtls_record(
                        CT_CHANGE_CIPHER_SPEC,
                        0,
                        self.tx_seq_e0,
                        &[1u8],
                    ));
                    self.tx_seq_e0 += 1;
                }
                ServerFlightItem::Handshake { epoch: 1, msg } => {
                    out.push(dtls_gcm_encrypt_record(
                        CT_HANDSHAKE,
                        1,
                        self.tx_seq_e1,
                        &self.s_key,
                        &self.s_iv,
                        msg,
                    ));
                    self.tx_seq_e1 += 1;
                }
                ServerFlightItem::Handshake { .. } => {}
            }
        }
        out
    }

    /// Consume one received datagram and return the datagrams to transmit.
    pub(crate) fn on_datagram(&mut self, datagram: &[u8], now: Instant) -> R<Vec<Vec<u8>>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        for rec in parse_dtls_records(datagram) {
            match rec.content_type {
                CT_ALERT => {
                    let desc = rec.payload.get(1).copied().unwrap_or(0);
                    return Err(format!("DTLS peer sent alert {desc}"));
                }
                CT_CHANGE_CIPHER_SPEC if rec.epoch == 0 => {
                    self.on_change_cipher_spec(&rec)?;
                }
                CT_HANDSHAKE if rec.epoch == 0 => self.on_handshake_epoch0(&rec, &mut out, now)?,
                CT_HANDSHAKE if rec.epoch == 1 => self.on_handshake_epoch1(&rec, &mut out)?,
                _ => {}
            }
        }
        Ok(out)
    }

    fn note_flight(&mut self, flight: Vec<ServerFlightItem>, now: Instant) -> Vec<Vec<u8>> {
        self.flight = flight;
        self.flight_sent_at = now;
        self.retransmit_interval = Duration::from_millis(500);
        self.encode_current_flight()
    }

    fn on_change_cipher_spec(&mut self, rec: &DtlsRecord) -> R<()> {
        if rec.payload != [1u8] {
            return Err("Invalid DTLS ChangeCipherSpec payload".into());
        }
        if self.state == DtlsServerState::Complete || self.client_ccs_received {
            // Duplicate CCS from a client retransmission of its final flight.
            return Ok(());
        }
        if self.state != DtlsServerState::AwaitClientFlight
            || !self.client_cert_verified
            || !self.client_key_exchange_done
            || !self.client_cert_verify_ok
        {
            return Err(
                "DTLS client sent ChangeCipherSpec without completing Certificate, ClientKeyExchange, and CertificateVerify"
                    .into(),
            );
        }
        self.client_ccs_received = true;
        self.state = DtlsServerState::AwaitClientFinished;
        Ok(())
    }

    fn on_handshake_epoch0(
        &mut self,
        rec: &DtlsRecord,
        out: &mut Vec<Vec<u8>>,
        now: Instant,
    ) -> R<()> {
        if rec.payload.len() < 12 {
            return Ok(());
        }
        let hs_type = rec.payload[0];
        let total_len = ((rec.payload[1] as usize) << 16)
            | ((rec.payload[2] as usize) << 8)
            | (rec.payload[3] as usize);
        let mseq = u16::from_be_bytes([rec.payload[4], rec.payload[5]]);
        let frag_off = ((rec.payload[6] as usize) << 16)
            | ((rec.payload[7] as usize) << 8)
            | (rec.payload[8] as usize);
        let frag_len = ((rec.payload[9] as usize) << 16)
            | ((rec.payload[10] as usize) << 8)
            | (rec.payload[11] as usize);
        if 12 + frag_len > rec.payload.len() {
            return Ok(());
        }
        // The cookie exchange sends two ClientHello messages that a peer may
        // number with the same message sequence, so ClientHello is never
        // deduplicated by sequence number.
        let is_hello = hs_type == HS_CLIENT_HELLO;
        let key = (hs_type, mseq);
        if !is_hello && self.processed_seqs.contains(&key) {
            return Ok(());
        }
        let entry = self
            .reassemblers
            .entry(key)
            .or_insert_with(|| DtlsHandshakeReassembler::new(hs_type, mseq, total_len));
        entry.insert(frag_off, &rec.payload[12..12 + frag_len]);
        if !entry.is_complete() {
            return Ok(());
        }
        let full_msg = entry.take_full_dtls_msg();
        let body = entry.buf.clone();
        if is_hello {
            self.reassemblers.remove(&key);
        } else {
            self.processed_seqs.insert(key);
        }

        match hs_type {
            HS_CLIENT_HELLO => self.on_client_hello(&body, &full_msg, out, now)?,
            HS_CERTIFICATE => self.on_client_certificate(&body, &full_msg)?,
            HS_CLIENT_KEY_EXCHANGE => self.on_client_key_exchange(&body, &full_msg)?,
            HS_CERTIFICATE_VERIFY => self.on_client_certificate_verify(&body, &full_msg)?,
            _ => {}
        }
        Ok(())
    }

    fn client_hello_has_reneg_info(body: &[u8], after_cookie_off: usize) -> bool {
        let mut off = after_cookie_off;
        if off + 2 > body.len() {
            return false;
        }
        let cs_len = u16::from_be_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        if off + cs_len > body.len() {
            return false;
        }
        // RFC 5746 §3.3: TLS_EMPTY_RENEGOTIATION_INFO_SCSV (0x00FF) in cipher_suites.
        if body[off..off + cs_len]
            .chunks_exact(2)
            .any(|cs| cs == [0x00, 0xFF])
        {
            return true;
        }
        off += cs_len;
        if off + 1 > body.len() {
            return false;
        }
        let comp_len = usize::from(body[off]);
        off += 1 + comp_len;
        if off + 2 > body.len() {
            return false;
        }
        let exts_len = u16::from_be_bytes([body[off], body[off + 1]]) as usize;
        off += 2;
        let end = (off + exts_len).min(body.len());
        while off + 4 <= end {
            let ext_type = u16::from_be_bytes([body[off], body[off + 1]]);
            let ext_len = u16::from_be_bytes([body[off + 2], body[off + 3]]) as usize;
            off += 4;
            if off + ext_len > end {
                break;
            }
            if ext_type == 0xFF01 {
                return true;
            }
            off += ext_len;
        }
        false
    }

    fn on_client_hello(
        &mut self,
        body: &[u8],
        full_msg: &[u8],
        out: &mut Vec<Vec<u8>>,
        now: Instant,
    ) -> R<()> {
        if body.len() < 35 {
            return Err("Truncated DTLS ClientHello".into());
        }
        let mut cr = [0u8; 32];
        cr.copy_from_slice(&body[2..34]);
        let sid_len = usize::from(body[34]);
        let mut off = 35 + sid_len;
        if body.len() < off + 1 {
            return Err("Truncated DTLS ClientHello cookie".into());
        }
        let cookie_len = usize::from(body[off]);
        off += 1;
        if body.len() < off + cookie_len {
            return Err("Truncated DTLS ClientHello cookie".into());
        }
        let cookie = body[off..off + cookie_len].to_vec();
        let after_cookie_off = off + cookie_len;

        if cookie.is_empty() {
            if self.state != DtlsServerState::AwaitClientHello {
                return Ok(());
            }
            // RFC 6347 §4.2.1: answer the first ClientHello with a
            // HelloVerifyRequest carrying a cookie.
            let mut hvr_body = Vec::with_capacity(3 + self.cookie.len());
            hvr_body.extend_from_slice(&DTLS12_VERSION);
            hvr_body.push(self.cookie.len() as u8);
            hvr_body.extend_from_slice(&self.cookie);
            let hvr_msg = make_dtls_hs(HS_HELLO_VERIFY_REQUEST, 0, &hvr_body);
            // RFC 6347 §4.2.2: HelloVerifyRequest uses message_seq = 0, so
            // ServerHello MUST follow with message_seq = 1.
            self.tx_msg_seq = 1;
            let sent = self.note_flight(
                vec![ServerFlightItem::Handshake {
                    epoch: 0,
                    msg: hvr_msg,
                }],
                now,
            );
            out.extend(sent);
            return Ok(());
        }
        if cookie != self.cookie {
            return Err("DTLS ClientHello carried an unknown cookie".into());
        }
        if self.state == DtlsServerState::AwaitClientFlight && !self.flight.is_empty() {
            // Peer retransmitted its cookie ClientHello because it missed our ServerHello flight.
            let resent = self.encode_current_flight();
            self.flight_sent_at = now;
            out.extend(resent);
            return Ok(());
        }
        if self.state != DtlsServerState::AwaitClientHello {
            return Ok(());
        }

        self.client_random = cr;
        self.client_offered_reneg_info = Self::client_hello_has_reneg_info(body, after_cookie_off);
        // RFC 6347 §4.2.1: the transcript restarts with the cookie ClientHello.
        self.transcript.clear();
        self.transcript.extend_from_slice(full_msg);
        self.state = DtlsServerState::AwaitClientFlight;

        let flight_items = self.build_server_flight()?;
        let sent = self.note_flight(flight_items, now);
        out.extend(sent);
        Ok(())
    }

    fn build_server_flight(&mut self) -> R<Vec<ServerFlightItem>> {
        let mut flight: Vec<ServerFlightItem> = Vec::new();

        // ServerHello (RFC 5246 §7.4.1.3 + RFC 6347 §4.2.2 + RFC 5764 §4.1.1).
        let mut sh_body = Vec::with_capacity(96);
        sh_body.extend_from_slice(&DTLS12_VERSION);
        sh_body.extend_from_slice(&self.server_random);
        sh_body.push(0); // session id
        sh_body.extend_from_slice(&TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
        sh_body.push(0); // compression: null
        let mut exts = Vec::new();
        // use_srtp (0x000E): SRTPProtectionProfiles length = 2, profile 0x0001
        // (SRTP_AES128_CM_HMAC_SHA1_80), empty MKI length = 0 => exact 5 bytes.
        exts.extend_from_slice(&0x000Eu16.to_be_bytes());
        exts.extend_from_slice(&5u16.to_be_bytes());
        exts.extend_from_slice(&2u16.to_be_bytes());
        exts.extend_from_slice(&0x0001u16.to_be_bytes());
        exts.push(0);
        // ec_point_formats (0x000B): uncompressed (0).
        exts.extend_from_slice(&0x000Bu16.to_be_bytes());
        exts.extend_from_slice(&2u16.to_be_bytes());
        exts.push(1);
        exts.push(0);
        // renegotiation_info (0xFF01): empty renegotiated_connection when offered (RFC 5746 §3.6).
        if self.client_offered_reneg_info {
            exts.extend_from_slice(&0xFF01u16.to_be_bytes());
            exts.extend_from_slice(&1u16.to_be_bytes());
            exts.push(0);
        }
        sh_body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
        sh_body.extend_from_slice(&exts);
        let sh_msg = make_dtls_hs(HS_SERVER_HELLO, self.tx_msg_seq, &sh_body);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&sh_msg);
        flight.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: sh_msg,
        });

        // Certificate (RFC 5246 §7.4.2).
        let mut cert_body = Vec::with_capacity(self.cert_der.len() + 6);
        let list_len = self.cert_der.len() + 3;
        cert_body.extend_from_slice(&[
            ((list_len >> 16) & 0xFF) as u8,
            ((list_len >> 8) & 0xFF) as u8,
            (list_len & 0xFF) as u8,
        ]);
        let clen = self.cert_der.len();
        cert_body.extend_from_slice(&[
            ((clen >> 16) & 0xFF) as u8,
            ((clen >> 8) & 0xFF) as u8,
            (clen & 0xFF) as u8,
        ]);
        cert_body.extend_from_slice(&self.cert_der);
        let cert_msg = make_dtls_hs(HS_CERTIFICATE, self.tx_msg_seq, &cert_body);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&cert_msg);
        flight.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: cert_msg,
        });

        // ServerKeyExchange (RFC 5246 §7.4.3): ECDHE params signed with our key.
        let pub_u = self.ecdhe.pub_point.to_uncompressed();
        let mut params = Vec::with_capacity(69);
        params.push(3); // named_curve
        params.extend_from_slice(&0x0017u16.to_be_bytes()); // secp256r1
        params.push(65);
        params.extend_from_slice(&pub_u);
        let mut signed = Vec::with_capacity(64 + params.len());
        signed.extend_from_slice(&self.client_random);
        signed.extend_from_slice(&self.server_random);
        signed.extend_from_slice(&params);
        let sig = self.cert_key.sign_ecdsa_sha256_der(&signed)?;
        let mut ske_body = Vec::with_capacity(params.len() + sig.len() + 4);
        ske_body.extend_from_slice(&params);
        ske_body.extend_from_slice(&[0x04, 0x03]); // ecdsa_secp256r1_sha256
        ske_body.extend_from_slice(&(sig.len() as u16).to_be_bytes());
        ske_body.extend_from_slice(&sig);
        let ske_msg = make_dtls_hs(HS_SERVER_KEY_EXCHANGE, self.tx_msg_seq, &ske_body);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&ske_msg);
        flight.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: ske_msg,
        });

        // CertificateRequest (RFC 5246 §7.4.4): certificate_types + mandatory
        // TLS 1.2 supported_signature_algorithms + certificate_authorities.
        let mut cr_body = Vec::with_capacity(8);
        cr_body.push(1); // certificate_types length
        cr_body.push(64); // ecdsa_sign
        cr_body.extend_from_slice(&2u16.to_be_bytes()); // supported_signature_algorithms length
        cr_body.extend_from_slice(&[0x04, 0x03]); // ecdsa_secp256r1_sha256
        cr_body.extend_from_slice(&0u16.to_be_bytes()); // certificate_authorities length
        let cr_msg = make_dtls_hs(HS_CERTIFICATE_REQUEST, self.tx_msg_seq, &cr_body);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&cr_msg);
        flight.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: cr_msg,
        });

        // ServerHelloDone.
        let done_msg = make_dtls_hs(HS_SERVER_HELLO_DONE, self.tx_msg_seq, &[]);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&done_msg);
        flight.push(ServerFlightItem::Handshake {
            epoch: 0,
            msg: done_msg,
        });

        Ok(flight)
    }

    fn on_client_certificate(&mut self, body: &[u8], full_msg: &[u8]) -> R<()> {
        if self.state != DtlsServerState::AwaitClientFlight
            || self.client_cert_verified
            || self.client_key_exchange_done
        {
            return Err("Unexpected DTLS client Certificate message order".into());
        }
        if body.len() < 3 {
            return Err("Truncated DTLS client Certificate".into());
        }
        let list_len = ((body[0] as usize) << 16) | ((body[1] as usize) << 8) | (body[2] as usize);
        if list_len == 0 {
            return Err("DTLS client sent an empty Certificate list".into());
        }
        if 3 + list_len > body.len() {
            return Err("Truncated DTLS client Certificate list".into());
        }
        let mut off = 3usize;
        let mut first: Option<Vec<u8>> = None;
        while off < 3 + list_len {
            if off + 3 > 3 + list_len {
                return Err("Truncated DTLS client certificate length".into());
            }
            let clen = ((body[off] as usize) << 16)
                | ((body[off + 1] as usize) << 8)
                | (body[off + 2] as usize);
            off += 3;
            if clen == 0 || off + clen > 3 + list_len {
                return Err("Truncated DTLS client certificate entry".into());
            }
            if first.is_none() {
                first = Some(body[off..off + clen].to_vec());
            }
            off += clen;
        }
        let der = first.ok_or("DTLS client Certificate list contained no certificate")?;
        if let Some(expected) = self.expected_client_fingerprint.as_deref() {
            let actual = cert_sha256_fingerprint_hex(&der);
            if !actual.eq_ignore_ascii_case(expected) {
                return Err("DTLS client certificate does not match the fingerprint in SDP".into());
            }
        }
        let pub_key = cert_ecdsa_p256_public(&der)
            .map_err(|e| format!("DTLS client certificate has no usable ECDSA P-256 key: {e}"))?;
        self.client_pub = Some(pub_key);
        self.client_cert_der = Some(der);
        self.client_cert_verified = true;
        self.transcript.extend_from_slice(full_msg);
        Ok(())
    }

    fn on_client_key_exchange(&mut self, body: &[u8], full_msg: &[u8]) -> R<()> {
        if self.state != DtlsServerState::AwaitClientFlight
            || !self.client_cert_verified
            || self.client_key_exchange_done
        {
            return Err(
                "DTLS ClientKeyExchange arrived before a verified client Certificate".into(),
            );
        }
        if body.is_empty() {
            return Err("Truncated DTLS ClientKeyExchange".into());
        }
        let plen = usize::from(body[0]);
        if 1 + plen != body.len() {
            return Err("Truncated DTLS ClientKeyExchange public key".into());
        }
        let peer = &body[1..1 + plen];
        let premaster = self.ecdhe.ecdhe_shared_secret(peer)?;
        let (master_secret, c_key, s_key, c_iv, s_iv, srtp_keys) =
            derive_dtls_and_srtp_keys(&premaster, &self.client_random, &self.server_random);
        self.master_secret = master_secret;
        self.c_key = c_key;
        self.s_key = s_key;
        self.c_iv = c_iv;
        self.s_iv = s_iv;
        self.srtp_keys = Some(srtp_keys);
        self.client_key_exchange_done = true;
        self.transcript.extend_from_slice(full_msg);
        Ok(())
    }

    fn on_client_certificate_verify(&mut self, body: &[u8], full_msg: &[u8]) -> R<()> {
        if self.state != DtlsServerState::AwaitClientFlight
            || !self.client_cert_verified
            || !self.client_key_exchange_done
            || self.client_cert_verify_ok
        {
            return Err("DTLS CertificateVerify arrived out of sequence".into());
        }
        if body.len() < 4 {
            return Err("Truncated DTLS CertificateVerify".into());
        }
        if body[0..2] != [0x04, 0x03] {
            return Err(format!(
                "Unsupported DTLS CertificateVerify signature algorithm {:02x}{:02x}",
                body[0], body[1]
            ));
        }
        let sig_len = usize::from(u16::from_be_bytes([body[2], body[3]]));
        if 4 + sig_len != body.len() {
            return Err("Truncated DTLS CertificateVerify signature".into());
        }
        let sig = &body[4..4 + sig_len];
        let Some(pub_key) = self.client_pub.as_ref() else {
            return Err("DTLS CertificateVerify arrived without a client certificate".into());
        };
        if !pub_key.verify_ecdsa_sha256(&self.transcript, sig) {
            return Err("DTLS CertificateVerify signature is invalid".into());
        }
        self.client_cert_verify_ok = true;
        self.transcript.extend_from_slice(full_msg);
        Ok(())
    }

    fn on_handshake_epoch1(&mut self, rec: &DtlsRecord, out: &mut Vec<Vec<u8>>) -> R<()> {
        if self.state == DtlsServerState::Complete {
            // Peer may retransmit ClientFinished if our final flight was lost on UDP.
            if let Ok(pt) = dtls_gcm_decrypt_record(rec, &self.c_key, &self.c_iv) {
                if pt.len() >= 24
                    && pt[0] == HS_FINISHED
                    && self
                        .expected_client_verify
                        .is_some_and(|exp| pt[12..24] == exp[..])
                {
                    let resent = self.encode_current_flight();
                    out.extend(resent);
                }
            }
            return Ok(());
        }
        if self.srtp_keys.is_none()
            || self.state != DtlsServerState::AwaitClientFinished
            || !self.client_cert_verified
            || !self.client_key_exchange_done
            || !self.client_cert_verify_ok
            || !self.client_ccs_received
        {
            return Err(
                "DTLS Finished rejected before verified Certificate, CertificateVerify, and ChangeCipherSpec"
                    .into(),
            );
        }
        let pt = dtls_gcm_decrypt_record(rec, &self.c_key, &self.c_iv)?;
        if pt.len() < 24 || pt[0] != HS_FINISHED {
            return Err("Expected DTLS 1.2 Finished in epoch 1".into());
        }
        let thash: [u8; 32] = Sha256::digest(&self.transcript).into();
        let expected = tls12_prf_sha256(&self.master_secret, b"client finished", &thash, 12);
        if pt[12..24] != expected[..] {
            return Err("DTLS 1.2 client Finished verify_data mismatch".into());
        }
        let mut expected_arr = [0u8; 12];
        expected_arr.copy_from_slice(&expected[..12]);
        self.expected_client_verify = Some(expected_arr);
        self.transcript.extend_from_slice(&pt);

        let thash: [u8; 32] = Sha256::digest(&self.transcript).into();
        let verify_data = tls12_prf_sha256(&self.master_secret, b"server finished", &thash, 12);
        let fin_msg = make_dtls_hs(HS_FINISHED, self.tx_msg_seq, &verify_data);
        self.tx_msg_seq += 1;
        self.transcript.extend_from_slice(&fin_msg);

        // Retain the final flight (CCS + ServerFinished) so a duplicate
        // ClientFinished receives a freshly sequenced retransmission.
        self.flight = vec![
            ServerFlightItem::ChangeCipherSpec,
            ServerFlightItem::Handshake {
                epoch: 1,
                msg: fin_msg,
            },
        ];
        self.state = DtlsServerState::Complete;
        let sent = self.encode_current_flight();
        out.extend(sent);
        Ok(())
    }
}

// ============================================================================
// 10. RTCP feedback (RFC 3550 RR/SR, RFC 4585 PLI/NACK, RFC 5104 FIR)
// ============================================================================

/// Build an RFC 4585 Picture Loss Indication asking for a new keyframe.
pub(crate) fn build_rtcp_pli(sender_ssrc: u32, media_ssrc: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    out.push(0x81); // version 2, padding 0, FMT = 1 (PLI)
    out.push(206); // PSFB
    out.extend_from_slice(&2u16.to_be_bytes()); // (12 / 4) - 1 = 2 32-bit words
    out.extend_from_slice(&sender_ssrc.to_be_bytes());
    out.extend_from_slice(&media_ssrc.to_be_bytes());
    out
}

/// Build an RFC 5104 §4.3.1 Full Intra Request (FIR) asking for a keyframe.
pub(crate) fn build_rtcp_fir(sender_ssrc: u32, media_ssrc: u32, seq_nr: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.push(0x84); // version 2, padding 0, FMT = 4 (FIR)
    out.push(206); // PSFB
    out.extend_from_slice(&4u16.to_be_bytes()); // (20 / 4) - 1 = 4 32-bit words
    out.extend_from_slice(&sender_ssrc.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // media source SSRC = 0 per RFC 5104 §4.3.1.1
    out.extend_from_slice(&media_ssrc.to_be_bytes());
    out.push(seq_nr);
    out.extend_from_slice(&[0u8; 3]);
    out
}

/// Build an RFC 4585 §6.2.1 Generic NACK asking for the packets in `seqs` again.
///
/// Packs consecutive missing sequence numbers within `+1..=+16` into the
/// 16-bit BLP bitmask and caps FCI entries so the RTCP packet fits one MTU.
pub(crate) fn build_rtcp_nack(sender_ssrc: u32, media_ssrc: u32, seqs: &[u16]) -> Vec<u8> {
    if seqs.is_empty() {
        return Vec::new();
    }
    let mut fcis: Vec<(u16, u16)> = Vec::new();
    let mut idx = 0usize;
    while idx < seqs.len() && fcis.len() < 256 {
        let pid = seqs[idx];
        let mut blp: u16 = 0;
        idx += 1;
        while idx < seqs.len() {
            let delta = seqs[idx].wrapping_sub(pid);
            if (1..=16).contains(&delta) {
                blp |= 1u16 << (delta - 1);
                idx += 1;
            } else if delta == 0 {
                idx += 1;
            } else {
                break;
            }
        }
        fcis.push((pid, blp));
    }
    // RFC 3550 §6.4.1 & RFC 4585 §6.1: length = (total_bytes / 4) - 1 = 2 + FCI count.
    let length_words = (2 + fcis.len()) as u16;
    let mut out = Vec::with_capacity(12 + fcis.len() * 4);
    out.push(0x81); // version 2, padding 0, FMT = 1 (Generic NACK)
    out.push(205); // RTPFB
    out.extend_from_slice(&length_words.to_be_bytes());
    out.extend_from_slice(&sender_ssrc.to_be_bytes());
    out.extend_from_slice(&media_ssrc.to_be_bytes());
    for (pid, blp) in fcis {
        out.extend_from_slice(&pid.to_be_bytes());
        out.extend_from_slice(&blp.to_be_bytes());
    }
    out
}

/// Build an RFC 3550 §6.4.2 Receiver Report with one reception report block (`RC = 1`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_rtcp_receiver_report(
    sender_ssrc: u32,
    media_ssrc: u32,
    fraction_lost: u8,
    cumulative_lost: i32,
    ext_highest_seq: u32,
    jitter: u32,
    lsr: u32,
    dlsr: u32,
) -> Vec<u8> {
    let cumulative = cumulative_lost.clamp(-0x80_0000, 0x7F_FFFF);
    let mut out = Vec::with_capacity(32);
    out.push(0x81); // version 2, padding 0, report count RC = 1
    out.push(201); // RR
    out.extend_from_slice(&7u16.to_be_bytes()); // (32 / 4) - 1 = 7 32-bit words
    out.extend_from_slice(&sender_ssrc.to_be_bytes());
    out.extend_from_slice(&media_ssrc.to_be_bytes());
    out.push(fraction_lost);
    out.extend_from_slice(&cumulative.to_be_bytes()[1..4]);
    out.extend_from_slice(&ext_highest_seq.to_be_bytes());
    out.extend_from_slice(&jitter.to_be_bytes());
    out.extend_from_slice(&lsr.to_be_bytes());
    out.extend_from_slice(&dlsr.to_be_bytes());
    out
}

/// Extract `(sender_ssrc, lsr_mid32)` from an RFC 3550 §6.4.1 Sender Report
/// inside a compound RTCP packet, for LSR/DLSR reporting in Receiver Reports.
pub(crate) fn parse_rtcp_sender_report_lsr(compound: &[u8]) -> Option<(u32, u32)> {
    let mut off = 0usize;
    while off + 4 <= compound.len() {
        if (compound[off] >> 6) != 2 {
            break;
        }
        let pt = compound[off + 1];
        let words = u16::from_be_bytes([compound[off + 2], compound[off + 3]]) as usize;
        let pkt_len = (words + 1) * 4;
        if off + pkt_len > compound.len() || pkt_len < 8 {
            break;
        }
        if pt == 200 && pkt_len >= 16 {
            let ssrc = u32::from_be_bytes([
                compound[off + 4],
                compound[off + 5],
                compound[off + 6],
                compound[off + 7],
            ]);
            // Middle 32 bits of the 64-bit NTP timestamp (bytes 10..14 of SR).
            let lsr = u32::from_be_bytes([
                compound[off + 10],
                compound[off + 11],
                compound[off + 12],
                compound[off + 13],
            ]);
            return Some((ssrc, lsr));
        }
        off += pkt_len;
    }
    None
}
