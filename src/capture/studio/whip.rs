//! Pure-Rust WHIP (RFC 9725 WebRTC-HTTP Ingestion Protocol) sub-second live
//! streaming client.
//!
//! Zero `unsafe` code, zero external binaries, zero third-party WebRTC SDKs:
//!
//! 1. **RFC 9725 HTTP/HTTPS Signaling**: `POST` SDP Offer (`Content-Type:
//!    application/sdp`, optional `Authorization: Bearer <token>`) -> `201 Created`
//!    SDP Answer + `Location` resource URL + `DELETE <Location>` clean teardown.
//! 2. **RFC 5389 / RFC 8445 ICE/STUN**: Binding Request with `USERNAME`,
//!    `PRIORITY`, `ICE-CONTROLLING`, `USE-CANDIDATE`, HMAC-SHA1 `MESSAGE-INTEGRITY`,
//!    and IEEE CRC-32 `FINGERPRINT`, plus server Binding Request responder.
//! 3. **Pure-Rust NIST P-256 (`secp256r1`) ECDHE + ECDSA-SHA256 + X.509v3**:
//!    Generates an ephemeral self-signed DER certificate per session and exports
//!    its exact `a=fingerprint:sha-256` digest in the SDP Offer.
//! 4. **RFC 6347 + RFC 5764 DTLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256`
//!    + `use_srtp` `SRTP_AES128_CM_HMAC_SHA1_80`)**: Completes the UDP DTLS 1.2
//!    handshake (including `HelloVerifyRequest` cookies and retransmits) and
//!    derives client/server SRTP master keys & salts via TLS 1.2 PRF
//!    (`"EXTRACTOR-dtls_srtp"`).
//! 5. **RFC 3711 SRTP (`AES_128_CM_HMAC_SHA1_80`)**: Encrypts RTP payloads via
//!    AES-128-ICM and appends 80-bit HMAC-SHA1 authentication tags.
//! 6. **RFC 6184 H.264 RTP, RFC 7587 Opus (48 kHz Stereo CELT) RTP & RFC 3550
//!    G.711 μ-law (PCMU) Fallback**: Single NALU, STAP-A parameter sets, FU-A
//!    fragmentation at 1,200-byte MTU, pure-Rust RFC 6716 48 kHz stereo Opus CELT
//!    (preferred), and automatic 8 kHz μ-law fallback if the server only accepts PCMU.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs, UdpSocket};
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::aacs::{sha1, Aes128};
use crate::media_pipeline::opus_celt::{OpusCeltEncoder, OPUS_FRAME_SAMPLES};

use super::super::frame::R;
use super::encoder::{Packet, PacketKind, PacketSink};
use super::stream::{Endpoint, StreamTracks};

// ============================================================================
// 1. Primitives: Random, HMAC-SHA1, HMAC-SHA256, TLS 1.2 PRF, CRC-32
// ============================================================================

fn random_bytes<const N: usize>() -> R<[u8; N]> {
    let mut buf = [0u8; N];
    getrandom::fill(&mut buf).map_err(|e| format!("CSPRNG failed: {e}"))?;
    Ok(buf)
}

fn random_alnum(len: usize) -> R<String> {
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
pub(crate) fn tls12_prf_sha256(secret: &[u8], label: &[u8], seed: &[u8], out_len: usize) -> Vec<u8> {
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

// ============================================================================
// 2. Pure-Rust AES-128-GCM (NIST SP 800-38D)
// ============================================================================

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
    let v = u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]).wrapping_add(1);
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
struct U256([u64; 4]);

// NIST P-256 prime p = 2^256 - 2^224 + 2^192 + 2^96 - 1
const P256_P: U256 = U256([
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
]);

// NIST P-256 curve order n
const P256_N: U256 = U256([
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
]);

// NIST P-256 b coefficient
const P256_B: U256 = U256([
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
]);

// NIST P-256 generator G = (Gx, Gy)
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

    /// Modular multiplication `(a * b) mod m` via double-and-add on 256-bit modulus.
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

    /// Fermat modular inverse `a^(m - 2) mod m` for prime `m`.
    fn inv_mod(self, m: Self) -> Self {
        let two = Self([2, 0, 0, 0]);
        let exp = m.sub_raw(two).0;
        self.pow_mod(exp, m)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    fn from_uncompressed(bytes: &[u8]) -> R<Self> {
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

    fn to_uncompressed(self) -> [u8; 65] {
        let mut out = [0u8; 65];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&self.x.to_be_bytes());
        out[33..65].copy_from_slice(&self.y.to_be_bytes());
        out
    }

    fn double(self) -> Self {
        if self.infinity || self.y.is_zero() {
            return Self::INFINITY;
        }
        // lambda = (3 * x^2 - 3) / (2 * y) mod p
        let x2 = self.x.mul_mod(self.x, P256_P);
        let three = U256([3, 0, 0, 0]);
        let num = x2.add_mod(x2, P256_P).add_mod(x2, P256_P).sub_mod(three, P256_P);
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

    fn add(self, rhs: Self) -> Self {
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

    fn scalar_mul(self, k: U256) -> Self {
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
                return Jac { x: U256::ZERO, y: U256::ZERO, z: U256::ZERO, inf: true };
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
            Jac { x: x3, y: y3, z: z3, inf: false }
        };
        let jac_add_affine = |p: Jac, qx: U256, qy: U256| -> Jac {
            if p.inf {
                return Jac { x: qx, y: qy, z: U256::ONE, inf: false };
            }
            let z1z1 = p.z.mul_mod(p.z, P256_P);
            let u2 = qx.mul_mod(z1z1, P256_P);
            let s2 = qy.mul_mod(p.z, P256_P).mul_mod(z1z1, P256_P);
            if p.x == u2 {
                if p.y == s2 {
                    return jac_double(p);
                }
                return Jac { x: U256::ZERO, y: U256::ZERO, z: U256::ZERO, inf: true };
            }
            let h = u2.sub_mod(p.x, P256_P);
            let hh = h.mul_mod(h, P256_P);
            let i = hh.add_mod(hh, P256_P).add_mod(hh, P256_P).add_mod(hh, P256_P);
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
            Jac { x: x3, y: y3, z: z3, inf: false }
        };

        // MSB-first double-and-add using mixed affine addition (11 mul_mod vs 16).
        let mut acc = Jac { x: U256::ZERO, y: U256::ZERO, z: U256::ZERO, inf: true };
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
struct P256KeyPair {
    priv_key: U256,
    pub_point: P256Point,
}

impl P256KeyPair {
    fn generate() -> R<Self> {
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

    fn ecdhe_shared_secret(&self, peer_pub_uncompressed: &[u8]) -> R<[u8; 32]> {
        let peer = P256Point::from_uncompressed(peer_pub_uncompressed)?;
        let shared = peer.scalar_mul(self.priv_key);
        if shared.infinity {
            return Err("P-256 ECDHE yielded point at infinity".into());
        }
        Ok(shared.x.to_be_bytes())
    }

    /// Sign `msg` with ECDSA-SHA256, returning ASN.1 DER `SEQUENCE { INTEGER r, INTEGER s }`.
    fn sign_ecdsa_sha256_der(&self, msg: &[u8]) -> R<Vec<u8>> {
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
    fn build_self_signed_cert_der(&self) -> R<Vec<u8>> {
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
        // CN=DiscLibrary-WHIP
        let cn_oid = [0x06, 0x03, 0x55, 0x04, 0x03];
        let mut atv = Vec::new();
        atv.extend_from_slice(&cn_oid);
        atv.extend_from_slice(&der_wrap(0x0C, b"DiscLibrary-WHIP"));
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
                0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
                0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07,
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

pub(crate) fn cert_sha256_fingerprint(cert_der: &[u8]) -> String {
    let digest = Sha256::digest(cert_der);
    digest
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(":")
}

// ============================================================================
// 4. Pure-Rust RFC 3711 SRTP (AES_128_CM_HMAC_SHA1_80)
// ============================================================================

/// RFC 3711 §4.3.1 SRTP session keys derived from a 16-byte master key and
/// 14-byte master salt (`SRTP_AES128_CM_HMAC_SHA1_80`).
#[derive(Clone)]
pub(crate) struct SrtpContext {
    enc_aes: Aes128,
    pub(crate) enc_key: [u8; 16],
    pub(crate) auth_key: [u8; 20],
    pub(crate) salt: [u8; 14],
    roc: u32,
    highest_seq: u16,
    initialized: bool,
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
        Self {
            enc_aes: Aes128::new(&enc_key),
            enc_key,
            auth_key,
            salt,
            roc: 0,
            highest_seq: 0,
            initialized: false,
        }
    }

    fn compute_iv(&self, ssrc: u32, packet_index: u64) -> [u8; 16] {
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

    fn rtp_header_len(pkt: &[u8]) -> R<usize> {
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
        if !self.initialized {
            self.initialized = true;
            self.highest_seq = seq;
        } else {
            if seq < self.highest_seq && self.highest_seq.wrapping_sub(seq) > 0x8000 {
                self.roc = self.roc.wrapping_add(1);
            }
            self.highest_seq = seq;
        }
        let pkt_idx = (u64::from(self.roc) << 16) | u64::from(seq);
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
        auth_in.extend_from_slice(&self.roc.to_be_bytes());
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
        let roc = self.roc;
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

const STUN_MAGIC_COOKIE: u32 = 0x2112_A442;
const STUN_BINDING_REQUEST: u16 = 0x0001;
const STUN_BINDING_RESPONSE: u16 = 0x0101;
const STUN_ATTR_USERNAME: u16 = 0x0006;
const STUN_ATTR_MESSAGE_INTEGRITY: u16 = 0x0008;
const STUN_ATTR_XOR_MAPPED_ADDRESS: u16 = 0x0020;
const STUN_ATTR_PRIORITY: u16 = 0x0024;
const STUN_ATTR_USE_CANDIDATE: u16 = 0x0025;
const STUN_ATTR_FINGERPRINT: u16 = 0x8028;
const STUN_ATTR_ICE_CONTROLLING: u16 = 0x802A;

fn stun_push_attr(buf: &mut Vec<u8>, kind: u16, val: &[u8]) {
    buf.extend_from_slice(&kind.to_be_bytes());
    buf.extend_from_slice(&(val.len() as u16).to_be_bytes());
    buf.extend_from_slice(val);
    let pad = (4 - (val.len() % 4)) % 4;
    buf.resize(buf.len() + pad, 0);
}

fn stun_finalize_with_integrity_and_fingerprint(pkt: &mut Vec<u8>, key: &[u8]) {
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
    stun_push_attr(&mut pkt, STUN_ATTR_PRIORITY, &1_862_270_975u32.to_be_bytes());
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

// ============================================================================
// 6. Pure-Rust DTLS 1.2 (RFC 6347) + use_srtp (RFC 5764) Client & Test Server
// ============================================================================

const DTLS12_VERSION: [u8; 2] = [0xFE, 0xFD]; // DTLS 1.2 wire version
const CT_CHANGE_CIPHER_SPEC: u8 = 20;
const CT_ALERT: u8 = 21;
const CT_HANDSHAKE: u8 = 22;
const HS_CLIENT_HELLO: u8 = 1;
const HS_SERVER_HELLO: u8 = 2;
const HS_HELLO_VERIFY_REQUEST: u8 = 3;
const HS_CERTIFICATE: u8 = 11;
const HS_SERVER_KEY_EXCHANGE: u8 = 12;
const HS_CERTIFICATE_REQUEST: u8 = 13;
const HS_SERVER_HELLO_DONE: u8 = 14;
const HS_CERTIFICATE_VERIFY: u8 = 15;
const HS_CLIENT_KEY_EXCHANGE: u8 = 16;
const HS_FINISHED: u8 = 20;
const TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256: [u8; 2] = [0xC0, 0x2B];

#[derive(Clone, Debug)]
struct DtlsSrtpKeys {
    client_write_key: [u8; 16],
    server_write_key: [u8; 16],
    client_write_salt: [u8; 14],
    server_write_salt: [u8; 14],
}

#[derive(Clone)]
struct DtlsRecord {
    content_type: u8,
    epoch: u16,
    seq: u64,
    payload: Vec<u8>,
}

fn parse_dtls_records(datagram: &[u8]) -> Vec<DtlsRecord> {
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

fn encode_dtls_record(ct: u8, epoch: u16, seq: u64, payload: &[u8]) -> Vec<u8> {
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
fn make_dtls_hs(hs_type: u8, msg_seq: u16, body: &[u8]) -> Vec<u8> {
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

fn build_client_hello_body(client_random: &[u8; 32], cookie: &[u8]) -> Vec<u8> {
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

struct DtlsHandshakeReassembler {
    expected_len: usize,
    hs_type: u8,
    msg_seq: u16,
    buf: Vec<u8>,
    received: Vec<bool>,
}

impl DtlsHandshakeReassembler {
    fn new(hs_type: u8, msg_seq: u16, expected_len: usize) -> Self {
        Self {
            expected_len,
            hs_type,
            msg_seq,
            buf: vec![0u8; expected_len],
            received: vec![false; expected_len],
        }
    }

    fn insert(&mut self, offset: usize, data: &[u8]) {
        let end = (offset + data.len()).min(self.expected_len);
        if offset < end {
            self.buf[offset..end].copy_from_slice(&data[..end - offset]);
            for slot in &mut self.received[offset..end] {
                *slot = true;
            }
        }
    }

    fn is_complete(&self) -> bool {
        self.received.iter().all(|&b| b)
    }

    fn take_full_dtls_msg(&self) -> Vec<u8> {
        make_dtls_hs(self.hs_type, self.msg_seq, &self.buf)
    }
}

fn dtls_gcm_encrypt_record(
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

fn dtls_gcm_decrypt_record(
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

fn derive_dtls_and_srtp_keys(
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

/// Complete a DTLS 1.2 (`TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256` + `use_srtp`)
/// client handshake over `socket` to `remote`, handling STUN keepalives,
/// `HelloVerifyRequest` cookies, and handshake retransmits cleanly.
fn run_dtls12_srtp_client_handshake(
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
    let mut tx_msg_seq: u16 = 0;

    let mut ch_msg = make_dtls_hs(
        HS_CLIENT_HELLO,
        tx_msg_seq,
        &build_client_hello_body(&client_random, &cookie),
    );
    let mut ch_rec = encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ch_msg);
    tx_seq_e0 += 1;
    tx_msg_seq += 1;
    socket
        .send_to(&ch_rec, remote)
        .map_err(|e| format!("DTLS ClientHello send failed: {e}"))?;

    let mut transcript: Vec<u8> = ch_msg.clone();
    let mut server_random: Option<[u8; 32]> = None;
    let mut server_pub_ecdhe: Option<Vec<u8>> = None;
    let mut server_cert_der: Option<Vec<u8>> = None;
    let mut server_requested_cert = false;
    let mut got_server_hello_done = false;
    let mut reassemblers: std::collections::BTreeMap<u16, DtlsHandshakeReassembler> =
        std::collections::BTreeMap::new();
    let mut processed_seqs: std::collections::BTreeSet<u16> = std::collections::BTreeSet::new();
    let mut last_retransmit = Instant::now();
    let mut rx_buf = [0u8; 4096];

    while !got_server_hello_done {
        if Instant::now() >= deadline {
            return Err("Timed out waiting for DTLS 1.2 ServerHelloDone from WHIP server".into());
        }
        let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
        match socket.recv_from(&mut rx_buf) {
            Ok((n, from)) => {
                let pkt = &rx_buf[..n];
                if is_stun_packet(pkt) {
                    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
                    if msg_type == STUN_BINDING_REQUEST {
                        let mut tx_id = [0u8; 12];
                        tx_id.copy_from_slice(&pkt[8..20]);
                        let resp = build_stun_binding_response(&tx_id, from, local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_ALERT && rec.payload.len() >= 2 {
                        return Err(format!(
                            "WHIP DTLS server sent alert level={} desc={}",
                            rec.payload[0], rec.payload[1]
                        ));
                    }
                    if rec.content_type != CT_HANDSHAKE || rec.epoch != 0 || rec.payload.len() < 12 {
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
                    if processed_seqs.contains(&mseq) {
                        continue;
                    }
                    let entry = reassemblers
                        .entry(mseq)
                        .or_insert_with(|| DtlsHandshakeReassembler::new(hs_type, mseq, total_len));
                    entry.insert(frag_off, &rec.payload[12..12 + frag_len]);
                    if !entry.is_complete() {
                        continue;
                    }
                    let full_msg = entry.take_full_dtls_msg();
                    let body = entry.buf.clone();
                    processed_seqs.insert(mseq);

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
                                    ch_rec = encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ch_msg);
                                    tx_seq_e0 += 1;
                                    tx_msg_seq += 1;
                                    // RFC 6347 §4.2.1: transcript restarts with cookie ClientHello.
                                    transcript = ch_msg.clone();
                                    socket
                                        .send_to(&ch_rec, remote)
                                        .map_err(|e| format!("DTLS cookie ClientHello send failed: {e}"))?;
                                    last_retransmit = Instant::now();
                                }
                            }
                        }
                        HS_SERVER_HELLO => {
                            if body.len() < 38 {
                                return Err("Truncated DTLS ServerHello".into());
                            }
                            let mut sr = [0u8; 32];
                            sr.copy_from_slice(&body[2..34]);
                            server_random = Some(sr);
                            transcript.extend_from_slice(&full_msg);
                        }
                        HS_CERTIFICATE => {
                            if body.len() >= 6 {
                                let first_len = ((body[3] as usize) << 16)
                                    | ((body[4] as usize) << 8)
                                    | (body[5] as usize);
                                if 6 + first_len <= body.len() {
                                    server_cert_der = Some(body[6..6 + first_len].to_vec());
                                }
                            }
                            transcript.extend_from_slice(&full_msg);
                        }
                        HS_SERVER_KEY_EXCHANGE => {
                            // ServerECDHParams: curve_type(1)=3, named_curve(2)=0x0017, pub_len(1)=65, pub(65)
                            if body.len() < 4 {
                                return Err("Truncated DTLS ServerKeyExchange".into());
                            }
                            if body[0] != 3 || u16::from_be_bytes([body[1], body[2]]) != 0x0017 {
                                return Err("WHIP server selected unsupported ECDHE curve (expected secp256r1)".into());
                            }
                            let plen = body[3] as usize;
                            if 4 + plen > body.len() {
                                return Err("Truncated server ECDHE public key".into());
                            }
                            server_pub_ecdhe = Some(body[4..4 + plen].to_vec());
                            transcript.extend_from_slice(&full_msg);
                        }
                        HS_CERTIFICATE_REQUEST => {
                            server_requested_cert = true;
                            transcript.extend_from_slice(&full_msg);
                        }
                        HS_SERVER_HELLO_DONE => {
                            transcript.extend_from_slice(&full_msg);
                            got_server_hello_done = true;
                        }
                        _ => {
                            transcript.extend_from_slice(&full_msg);
                        }
                    }
                }
            }
            Err(_) => {
                if last_retransmit.elapsed() >= Duration::from_millis(500) {
                    let _ = socket.send_to(&ch_rec, remote);
                    last_retransmit = Instant::now();
                }
            }
        }
    }

    if let (Some(expected_fp), Some(ref cert)) = (expected_remote_fingerprint, &server_cert_der) {
        let actual_fp = cert_sha256_fingerprint(cert);
        if !actual_fp.eq_ignore_ascii_case(expected_fp) {
            return Err(format!(
                "WHIP server DTLS certificate fingerprint mismatch: expected {expected_fp}, got {actual_fp}"
            ));
        }
    }

    let server_random = server_random.ok_or("Missing DTLS ServerHello random")?;
    let server_pub = server_pub_ecdhe.ok_or("Missing DTLS ServerKeyExchange ECDHE key")?;

    // Ephemeral P-256 ECDHE keypair for this handshake.
    let ecdhe_key = P256KeyPair::generate()?;
    let premaster = ecdhe_key.ecdhe_shared_secret(&server_pub)?;
    let (master_secret, c_key, s_key, c_iv, s_iv, srtp_keys) =
        derive_dtls_and_srtp_keys(&premaster, &client_random, &server_random);

    let mut flight = Vec::new();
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
        flight.push(encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &cert_msg));
        tx_seq_e0 += 1;
    }

    // 2. ClientKeyExchange (65-byte uncompressed P-256 point)
    let pub_u = ecdhe_key.pub_point.to_uncompressed();
    let mut cke_body = Vec::with_capacity(66);
    cke_body.push(65);
    cke_body.extend_from_slice(&pub_u);
    let cke_msg = make_dtls_hs(HS_CLIENT_KEY_EXCHANGE, tx_msg_seq, &cke_body);
    tx_msg_seq += 1;
    transcript.extend_from_slice(&cke_msg);
    flight.push(encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &cke_msg));
    tx_seq_e0 += 1;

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
        flight.push(encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &cv_msg));
        tx_seq_e0 += 1;
    }

    // 4. ChangeCipherSpec (epoch 0)
    flight.push(encode_dtls_record(CT_CHANGE_CIPHER_SPEC, 0, tx_seq_e0, &[1u8]));

    // 5. Encrypted Finished (epoch 1, seq 0)
    let thash: [u8; 32] = Sha256::digest(&transcript).into();
    let verify_data = tls12_prf_sha256(&master_secret, b"client finished", &thash, 12);
    let fin_msg = make_dtls_hs(HS_FINISHED, tx_msg_seq, &verify_data);
    transcript.extend_from_slice(&fin_msg);
    let enc_fin = dtls_gcm_encrypt_record(CT_HANDSHAKE, 1, 0, &c_key, &c_iv, &fin_msg);
    flight.push(enc_fin);

    for rec in &flight {
        socket
            .send_to(rec, remote)
            .map_err(|e| format!("DTLS client flight send failed: {e}"))?;
    }

    // Wait for Server ChangeCipherSpec + Server Finished (epoch 1).
    let expected_server_hash: [u8; 32] = Sha256::digest(&transcript).into();
    let expected_server_verify =
        tls12_prf_sha256(&master_secret, b"server finished", &expected_server_hash, 12);
    let mut got_server_fin = false;
    last_retransmit = Instant::now();

    while !got_server_fin {
        if Instant::now() >= deadline {
            return Err("Timed out waiting for DTLS 1.2 Server Finished".into());
        }
        let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
        match socket.recv_from(&mut rx_buf) {
            Ok((n, from)) => {
                let pkt = &rx_buf[..n];
                if is_stun_packet(pkt) {
                    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
                    if msg_type == STUN_BINDING_REQUEST {
                        let mut tx_id = [0u8; 12];
                        tx_id.copy_from_slice(&pkt[8..20]);
                        let resp = build_stun_binding_response(&tx_id, from, local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_ALERT && rec.epoch == 0 && rec.payload.len() >= 2 {
                        return Err(format!(
                            "WHIP DTLS server rejected client flight (alert {}:{})",
                            rec.payload[0], rec.payload[1]
                        ));
                    }
                    if rec.content_type == CT_HANDSHAKE && rec.epoch == 1 {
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
                if last_retransmit.elapsed() >= Duration::from_millis(500) {
                    for rec in &flight {
                        let _ = socket.send_to(rec, remote);
                    }
                    last_retransmit = Instant::now();
                }
            }
        }
    }

    Ok(srtp_keys)
}

// ============================================================================
// 7. WebRTC SDP Offer Builder & Answer Parser
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhipAudioCodec {
    /// Studio-grade 48 kHz stereo RFC 6716 Opus CELT (RFC 7587 RTP, 48 kHz clock).
    Opus,
    /// Universal 8 kHz G.711 μ-law fallback (RFC 3550 RTP, 8 kHz clock).
    Pcmu,
}

#[derive(Clone, Debug)]
pub(crate) struct WhipSdpAnswer {
    pub(crate) remote_ufrag: String,
    pub(crate) remote_pwd: String,
    pub(crate) remote_fingerprint: Option<String>,
    pub(crate) remote_addr: SocketAddr,
    pub(crate) video_pt: u8,
    pub(crate) audio_pt: u8,
    pub(crate) audio_codec: WhipAudioCodec,
}

fn build_whip_sdp_offer(
    ufrag: &str,
    pwd: &str,
    fingerprint: &str,
    vid_ssrc: u32,
    aud_ssrc: u32,
    tracks: StreamTracks,
    audio_bitrate_kbps: u32,
) -> String {
    let mut sdp = String::with_capacity(1280);
    let session_id = u64::from(vid_ssrc) * 1_000_003 + u64::from(aud_ssrc);
    sdp.push_str("v=0\r\n");
    sdp.push_str(&format!("o=- {session_id} 2 IN IP4 127.0.0.1\r\n"));
    sdp.push_str("s=Disc Library WHIP\r\n");
    sdp.push_str("t=0 0\r\n");
    match (tracks.video, tracks.audio) {
        (true, true) => sdp.push_str("a=group:BUNDLE 0 1\r\n"),
        (true, false) => sdp.push_str("a=group:BUNDLE 0\r\n"),
        (false, true) => sdp.push_str("a=group:BUNDLE 1\r\n"),
        (false, false) => {}
    }
    sdp.push_str("a=msid-semantic: WMS disclib\r\n");

    if tracks.video {
        sdp.push_str("m=video 9 UDP/TLS/RTP/SAVPF 96\r\n");
        sdp.push_str("c=IN IP4 0.0.0.0\r\n");
        sdp.push_str("a=rtcp:9 IN IP4 0.0.0.0\r\n");
        sdp.push_str(&format!("a=ice-ufrag:{ufrag}\r\n"));
        sdp.push_str(&format!("a=ice-pwd:{pwd}\r\n"));
        sdp.push_str("a=ice-options:trickle\r\n");
        sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
        sdp.push_str("a=setup:actpass\r\n");
        sdp.push_str("a=mid:0\r\n");
        sdp.push_str("a=sendonly\r\n");
        sdp.push_str("a=rtcp-mux\r\n");
        sdp.push_str("a=rtpmap:96 H264/90000\r\n");
        sdp.push_str("a=fmtp:96 level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f\r\n");
        sdp.push_str(&format!("a=ssrc:{vid_ssrc} cname:disclib\r\n"));
        sdp.push_str(&format!("a=ssrc:{vid_ssrc} msid:disclib video0\r\n"));
    }
    if tracks.audio {
        let max_bps = audio_bitrate_kbps.clamp(32, 256).saturating_mul(1_000);
        sdp.push_str("m=audio 9 UDP/TLS/RTP/SAVPF 111 0\r\n");
        sdp.push_str("c=IN IP4 0.0.0.0\r\n");
        sdp.push_str("a=rtcp:9 IN IP4 0.0.0.0\r\n");
        sdp.push_str(&format!("a=ice-ufrag:{ufrag}\r\n"));
        sdp.push_str(&format!("a=ice-pwd:{pwd}\r\n"));
        sdp.push_str("a=ice-options:trickle\r\n");
        sdp.push_str(&format!("a=fingerprint:sha-256 {fingerprint}\r\n"));
        sdp.push_str("a=setup:actpass\r\n");
        sdp.push_str("a=mid:1\r\n");
        sdp.push_str("a=sendonly\r\n");
        sdp.push_str("a=rtcp-mux\r\n");
        sdp.push_str("a=rtpmap:111 opus/48000/2\r\n");
        sdp.push_str(&format!(
            "a=fmtp:111 minptime=10;useinbandfec=1;stereo=1;sprop-stereo=1;maxaveragebitrate={max_bps}\r\n"
        ));
        sdp.push_str("a=rtpmap:0 PCMU/8000\r\n");
        sdp.push_str(&format!("a=ssrc:{aud_ssrc} cname:disclib\r\n"));
        sdp.push_str(&format!("a=ssrc:{aud_ssrc} msid:disclib audio0\r\n"));
    }
    sdp
}

pub(crate) fn parse_whip_sdp_answer(sdp: &str, fallback_host: &str) -> R<WhipSdpAnswer> {
    let mut remote_ufrag = String::new();
    let mut remote_pwd = String::new();
    let mut remote_fingerprint: Option<String> = None;
    let mut video_pt = 96u8;
    let mut opus_pt: Option<u8> = None;
    let mut pcmu_pt: Option<u8> = None;
    let mut c_ip: Option<String> = None;
    let mut m_port: Option<u16> = None;
    let mut candidate_addrs: Vec<SocketAddr> = Vec::new();
    let mut current_media = "";

    for raw_line in sdp.lines() {
        let line = raw_line.trim();
        if let Some(rest) = line.strip_prefix("m=") {
            let mut parts = rest.split_whitespace();
            current_media = parts.next().unwrap_or("");
            if let Some(port_s) = parts.next() {
                if let Ok(port) = port_s.parse::<u16>() {
                    if port > 0 && port != 9 && m_port.is_none() {
                        m_port = Some(port);
                    }
                }
            }
        } else if let Some(rest) = line.strip_prefix("c=IN IP4 ") {
            let ip = rest.split('/').next().unwrap_or("").trim();
            if !ip.is_empty() && ip != "0.0.0.0" && c_ip.is_none() {
                c_ip = Some(ip.to_owned());
            }
        } else if let Some(val) = line.strip_prefix("a=ice-ufrag:") {
            if remote_ufrag.is_empty() {
                remote_ufrag = val.trim().to_owned();
            }
        } else if let Some(val) = line.strip_prefix("a=ice-pwd:") {
            if remote_pwd.is_empty() {
                remote_pwd = val.trim().to_owned();
            }
        } else if let Some(val) = line.strip_prefix("a=fingerprint:sha-256 ") {
            if remote_fingerprint.is_none() {
                remote_fingerprint = Some(val.trim().to_owned());
            }
        } else if let Some(val) = line.strip_prefix("a=rtpmap:") {
            if let Some((pt_str, codec)) = val.split_once(' ') {
                if let Ok(pt) = pt_str.trim().parse::<u8>() {
                    let lc = codec.to_ascii_lowercase();
                    if current_media == "video" && lc.starts_with("h264/") {
                        video_pt = pt;
                    } else if current_media == "audio" && lc.starts_with("opus/48000") {
                        opus_pt = Some(pt);
                    } else if current_media == "audio" && lc.starts_with("pcmu/") {
                        pcmu_pt = Some(pt);
                    }
                }
            }
        } else if let Some(val) = line.strip_prefix("a=candidate:") {
            // a=candidate:<foundation> <component> <proto> <priority> <ip> <port> typ <type> ...
            let tokens: Vec<&str> = val.split_whitespace().collect();
            if tokens.len() >= 6 && tokens[2].eq_ignore_ascii_case("udp") {
                if let Ok(port) = tokens[5].parse::<u16>() {
                    if let Ok(ip) = tokens[4].parse::<std::net::IpAddr>() {
                        candidate_addrs.push(SocketAddr::new(ip, port));
                    } else if let Ok(mut resolved) = (tokens[4], port).to_socket_addrs() {
                        if let Some(sa) = resolved.next() {
                            candidate_addrs.push(sa);
                        }
                    }
                }
            }
        }
    }

    if remote_ufrag.is_empty() || remote_pwd.is_empty() {
        return Err("WHIP SDP answer missing ice-ufrag or ice-pwd".into());
    }
    let remote_addr = if let Some(sa) = candidate_addrs.iter().find(|a| a.is_ipv4()).copied() {
        sa
    } else if let Some(sa) = candidate_addrs.first().copied() {
        sa
    } else if let Some(port) = m_port {
        let host = c_ip.as_deref().unwrap_or(fallback_host);
        (host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Could not resolve WHIP media address {host}:{port}: {e}"))?
            .next()
            .ok_or("WHIP SDP answer resolved to no UDP media address")?
    } else {
        return Err("WHIP SDP answer contained no UDP ICE candidate".into());
    };

    let (audio_codec, audio_pt) = if let Some(pt) = opus_pt {
        (WhipAudioCodec::Opus, pt)
    } else {
        (WhipAudioCodec::Pcmu, pcmu_pt.unwrap_or(0))
    };

    Ok(WhipSdpAnswer {
        remote_ufrag,
        remote_pwd,
        remote_fingerprint,
        remote_addr,
        video_pt,
        audio_pt,
        audio_codec,
    })
}

// ============================================================================
// 8. RFC 6184 H.264 RTP Packetizer + RFC 3550 G.711 μ-law Audio Packetizer
// ============================================================================

const RTP_MAX_PAYLOAD: usize = 1_200;

fn build_rtp_packet(
    pt: u8,
    marker: bool,
    seq: u16,
    timestamp: u32,
    ssrc: u32,
    payload: &[u8],
) -> Vec<u8> {
    let mut pkt = Vec::with_capacity(12 + payload.len());
    pkt.push(0x80); // V=2, P=0, X=0, CC=0
    pkt.push((pt & 0x7F) | if marker { 0x80 } else { 0x00 });
    pkt.extend_from_slice(&seq.to_be_bytes());
    pkt.extend_from_slice(&timestamp.to_be_bytes());
    pkt.extend_from_slice(&ssrc.to_be_bytes());
    pkt.extend_from_slice(payload);
    pkt
}

/// Extract SPS and PPS NALUs from an ISO/IEC 14496-15 `avcC` record.
fn parse_avcc_sps_pps(avcc: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    if avcc.len() < 11 || avcc[0] != 1 {
        return None;
    }
    let num_sps = (avcc[5] & 0x1F) as usize;
    if num_sps == 0 {
        return None;
    }
    let mut off = 6usize;
    let sps_len = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
    off += 2;
    if off + sps_len >= avcc.len() {
        return None;
    }
    let sps = avcc[off..off + sps_len].to_vec();
    off += sps_len;
    // Skip any extra SPS entries
    for _ in 1..num_sps {
        if off + 2 > avcc.len() {
            return None;
        }
        let l = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
        off += 2 + l;
    }
    if off + 3 > avcc.len() {
        return None;
    }
    let num_pps = avcc[off] as usize;
    off += 1;
    if num_pps == 0 || off + 2 > avcc.len() {
        return None;
    }
    let pps_len = u16::from_be_bytes([avcc[off], avcc[off + 1]]) as usize;
    off += 2;
    if off + pps_len > avcc.len() {
        return None;
    }
    let pps = avcc[off..off + pps_len].to_vec();
    Some((sps, pps))
}

/// Split 4-byte length-prefixed AVCC sample into raw H.264 NAL units.
fn split_avcc_nalus(sample: &[u8]) -> Vec<&[u8]> {
    let mut nalus = Vec::new();
    let mut off = 0usize;
    while off + 4 <= sample.len() {
        let len = u32::from_be_bytes([sample[off], sample[off + 1], sample[off + 2], sample[off + 3]])
            as usize;
        off += 4;
        if len == 0 || off + len > sample.len() {
            break;
        }
        nalus.push(&sample[off..off + len]);
        off += len;
    }
    nalus
}

/// Packetize one AVCC H.264 frame into RFC 6184 RTP packets (STAP-A for
/// SPS/PPS on keyframes + Single NALU or FU-A fragmentation at 1,200 B MTU).
pub(crate) fn packetize_h264_rtp(
    avcc_sample: &[u8],
    sps_pps: Option<(&[u8], &[u8])>,
    keyframe: bool,
    pt: u8,
    ts_90khz: u32,
    ssrc: u32,
    seq: &mut u16,
) -> Vec<Vec<u8>> {
    let mut pkts = Vec::new();
    if keyframe {
        if let Some((sps, pps)) = sps_pps {
            let stap_len = 1 + 2 + sps.len() + 2 + pps.len();
            if stap_len <= RTP_MAX_PAYLOAD {
                let mut stap = Vec::with_capacity(stap_len);
                // STAP-A header: NRI=3 (0x60) | type=24 (0x18) = 0x78
                stap.push(0x78);
                stap.extend_from_slice(&(sps.len() as u16).to_be_bytes());
                stap.extend_from_slice(sps);
                stap.extend_from_slice(&(pps.len() as u16).to_be_bytes());
                stap.extend_from_slice(pps);
                pkts.push(build_rtp_packet(pt, false, *seq, ts_90khz, ssrc, &stap));
                *seq = seq.wrapping_add(1);
            } else {
                for ps in [sps, pps] {
                    pkts.push(build_rtp_packet(pt, false, *seq, ts_90khz, ssrc, ps));
                    *seq = seq.wrapping_add(1);
                }
            }
        }
    }

    let nalus = split_avcc_nalus(avcc_sample);
    for (idx, nalu) in nalus.iter().enumerate() {
        let is_last_nalu = idx + 1 == nalus.len();
        if nalu.len() <= RTP_MAX_PAYLOAD {
            pkts.push(build_rtp_packet(pt, is_last_nalu, *seq, ts_90khz, ssrc, nalu));
            *seq = seq.wrapping_add(1);
        } else {
            // RFC 6184 §5.8 FU-A fragmentation
            let nri = nalu[0] & 0x60;
            let nal_type = nalu[0] & 0x1F;
            let fu_indicator = nri | 28; // FU-A = 28
            let body = &nalu[1..];
            let max_frag = RTP_MAX_PAYLOAD - 2;
            let mut off = 0usize;
            while off < body.len() {
                let end = (off + max_frag).min(body.len());
                let is_start = off == 0;
                let is_end = end == body.len();
                let mut fu_hdr = nal_type;
                if is_start {
                    fu_hdr |= 0x80; // S bit
                }
                if is_end {
                    fu_hdr |= 0x40; // E bit
                }
                let mut payload = Vec::with_capacity(2 + (end - off));
                payload.push(fu_indicator);
                payload.push(fu_hdr);
                payload.extend_from_slice(&body[off..end]);
                pkts.push(build_rtp_packet(
                    pt,
                    is_last_nalu && is_end,
                    *seq,
                    ts_90khz,
                    ssrc,
                    &payload,
                ));
                *seq = seq.wrapping_add(1);
                off = end;
            }
        }
    }
    pkts
}

/// ITU-T G.711 μ-law encoder (linear 16-bit PCM -> 8-bit μ-law sample).
fn linear16_to_ulaw(sample: i16) -> u8 {
    const BIAS: i32 = 0x84;
    const CLIP: i32 = 32_635;
    let mut s = i32::from(sample);
    let sign = if s < 0 {
        s = -s;
        0x80u8
    } else {
        0x00u8
    };
    if s > CLIP {
        s = CLIP;
    }
    s += BIAS;
    let mut exp = 7u8;
    let mut mask = 0x4000i32;
    while exp > 0 && (s & mask) == 0 {
        exp -= 1;
        mask >>= 1;
    }
    let mantissa = ((s >> (exp + 3)) & 0x0F) as u8;
    !(sign | (exp << 4) | mantissa)
}

// ============================================================================
// 9. RFC 9725 WHIP HTTP/HTTPS Signaling & Live WhipStreamSink
// ============================================================================

struct HttpAnswer {
    code: u16,
    location: Option<String>,
    body: String,
}

fn whip_http_request(
    secure: bool,
    host: &str,
    port: u16,
    verb: &str,
    path: &str,
    bearer_token: Option<&str>,
    content_type: Option<&str>,
    body: &[u8],
    timeout: Duration,
) -> R<HttpAnswer> {
    let auth_hdr = bearer_token
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(|t| format!("Bearer {t}"));

    if secure {
        let mut hdrs: Vec<(&str, &str)> = Vec::new();
        if let Some(ct) = content_type {
            hdrs.push(("Content-Type", ct));
        }
        if let Some(ref auth) = auth_hdr {
            hdrs.push(("Authorization", auth.as_str()));
        }
        let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
            verb,
            host,
            port,
            path,
            headers: &hdrs,
            body,
            connect_timeout: timeout,
            timeout,
            max_reply: 256 * 1024,
        })?;
        let location = reply.header("location").map(str::to_owned);
        let text = String::from_utf8_lossy(&reply.body).into_owned();
        return Ok(HttpAnswer {
            code: reply.code,
            location,
            body: text,
        });
    }

    // Plain HTTP/1.1 for local/LAN/loopback `whip://` servers (e.g. MediaMTX / LiveKit).
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    let addr = (clean_host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve WHIP host {host}:{port}: {e}"))?
        .next()
        .ok_or_else(|| format!("WHIP host {host}:{port} resolved to nothing"))?;
    let mut tcp = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|e| format!("Connect WHIP server {host}:{port}: {e}"))?;
    let _ = tcp.set_read_timeout(Some(timeout));
    let _ = tcp.set_write_timeout(Some(timeout));

    let mut req = format!(
        "{verb} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nContent-Length: {}\r\n",
        body.len()
    );
    if let Some(ct) = content_type {
        req.push_str(&format!("Content-Type: {ct}\r\n"));
    }
    if let Some(ref auth) = auth_hdr {
        req.push_str(&format!("Authorization: {auth}\r\n"));
    }
    req.push_str("\r\n");
    tcp.write_all(req.as_bytes())
        .and_then(|_| tcp.write_all(body))
        .and_then(|_| tcp.flush())
        .map_err(|e| format!("Send WHIP HTTP request: {e}"))?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut expected_total: Option<usize> = None;
    while raw.len() < 256 * 1024 {
        if let Some(total) = expected_total {
            if raw.len() >= total {
                break;
            }
        }
        match tcp.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&chunk[..n]);
                if expected_total.is_none() {
                    if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                        if let Ok(head_s) = std::str::from_utf8(&raw[..sep]) {
                            for line in head_s.split("\r\n").skip(1) {
                                if let Some((k, v)) = line.split_once(':') {
                                    if k.trim().eq_ignore_ascii_case("content-length") {
                                        if let Ok(cl) = v.trim().parse::<usize>() {
                                            expected_total = Some(sep + 4 + cl);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut
                    || (e.kind() == std::io::ErrorKind::ConnectionReset
                        && raw.windows(4).any(|w| w == b"\r\n\r\n")) =>
            {
                break;
            }
            Err(e) => return Err(format!("Read WHIP HTTP reply: {e}")),
        }
    }
    let sep = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .ok_or("Incomplete WHIP HTTP response")?;
    let head = std::str::from_utf8(&raw[..sep]).map_err(|_| "Invalid WHIP HTTP headers")?;
    let mut lines = head.split("\r\n");
    let status_line = lines.next().ok_or("Missing WHIP HTTP status line")?;
    let code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or("Invalid WHIP HTTP status code")?;
    let mut location = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("location") {
                location = Some(v.trim().to_owned());
            }
        }
    }
    let text = String::from_utf8_lossy(&raw[sep + 4..]).into_owned();
    Ok(HttpAnswer {
        code,
        location,
        body: text,
    })
}

fn resolve_whip_delete_target(
    base_secure: bool,
    base_host: &str,
    base_port: u16,
    location: &str,
) -> (bool, String, u16, String) {
    let trimmed = location.trim();
    if let Some(rest) = trimmed.strip_prefix("https://") {
        let (auth, path) = rest.split_once('/').map_or((rest, "/"), |(a, p)| (a, p));
        let (h, p) = auth
            .rsplit_once(':')
            .and_then(|(h, ps)| ps.parse::<u16>().ok().map(|p| (h.to_owned(), p)))
            .unwrap_or_else(|| (auth.to_owned(), 443));
        return (true, h, p, format!("/{path}"));
    }
    if let Some(rest) = trimmed.strip_prefix("http://") {
        let (auth, path) = rest.split_once('/').map_or((rest, "/"), |(a, p)| (a, p));
        let (h, p) = auth
            .rsplit_once(':')
            .and_then(|(h, ps)| ps.parse::<u16>().ok().map(|p| (h.to_owned(), p)))
            .unwrap_or_else(|| (auth.to_owned(), 80));
        return (false, h, p, format!("/{path}"));
    }
    let path = if trimmed.starts_with('/') {
        trimmed.to_owned()
    } else {
        format!("/{trimmed}")
    };
    (base_secure, base_host.to_owned(), base_port, path)
}

/// Live WHIP (RFC 9725) WebRTC streaming sink carrying SRTP-encrypted H.264
/// video + studio-grade 48 kHz stereo Opus CELT (with automatic G.711 μ-law
/// fallback) at sub-second glass-to-glass latency.
pub struct WhipStreamSink {
    socket: UdpSocket,
    remote: SocketAddr,
    tracks: StreamTracks,
    srtp: SrtpContext,
    video_pt: u8,
    audio_pt: u8,
    audio_codec: WhipAudioCodec,
    video_ssrc: u32,
    audio_ssrc: u32,
    video_seq: u16,
    audio_seq: u16,
    audio_ts: u32,
    opus_encoder: OpusCeltEncoder,
    audio_ulaw_buf: Vec<u8>,
    sps_pps: Option<(Vec<u8>, Vec<u8>)>,
    // RFC 9725 teardown info (`DELETE <Location>` on `finish()`).
    delete_target: Option<(bool, String, u16, String)>,
    bearer_token: Option<String>,
    finished: bool,
}

fn configured_whip_audio_bitrate_kbps() -> u32 {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|reg| reg.get_int("audio.track1_bitrate_kbps").ok())
        .map(|v| (v as u32).clamp(32, 256))
        .unwrap_or(128)
}

impl WhipStreamSink {
    /// Negotiate a live WHIP session (RFC 9725 POST -> STUN ICE -> DTLS 1.2
    /// `use_srtp` -> SRTP ready) against a real WHIP server.
    pub fn connect(
        endpoint: &Endpoint,
        tracks: StreamTracks,
        fallback_bearer: Option<&str>,
        timeout: Duration,
    ) -> R<Self> {
        let Endpoint::Whip {
            secure,
            host,
            port,
            path,
            bearer_token,
        } = endpoint
        else {
            return Err("WhipStreamSink requires a whip://, whips://, or https:// WHIP endpoint".into());
        };
        let token = bearer_token
            .as_deref()
            .filter(|t| !t.is_empty())
            .or_else(|| fallback_bearer.filter(|t| !t.is_empty()))
            .map(str::to_owned);

        let cert_key = P256KeyPair::generate()?;
        let cert_der = cert_key.build_self_signed_cert_der()?;
        let fingerprint = cert_sha256_fingerprint(&cert_der);
        let local_ufrag = random_alnum(6)?;
        let local_pwd = random_alnum(24)?;
        let ssrc_bytes = random_bytes::<8>()?;
        let video_ssrc = u32::from_be_bytes([ssrc_bytes[0], ssrc_bytes[1], ssrc_bytes[2], ssrc_bytes[3]]).max(1);
        let audio_ssrc = u32::from_be_bytes([ssrc_bytes[4], ssrc_bytes[5], ssrc_bytes[6], ssrc_bytes[7]]).max(2);
        let audio_bitrate_kbps = configured_whip_audio_bitrate_kbps();

        let offer = build_whip_sdp_offer(
            &local_ufrag,
            &local_pwd,
            &fingerprint,
            video_ssrc,
            audio_ssrc,
            tracks,
            audio_bitrate_kbps,
        );
        let answer_http = whip_http_request(
            *secure,
            host,
            *port,
            "POST",
            path,
            token.as_deref(),
            Some("application/sdp"),
            offer.as_bytes(),
            timeout,
        )?;
        if answer_http.code != 201 && answer_http.code != 200 {
            return Err(format!(
                "WHIP server rejected SDP offer with HTTP {}",
                answer_http.code
            ));
        }
        let delete_target = answer_http
            .location
            .as_deref()
            .map(|loc| resolve_whip_delete_target(*secure, host, *port, loc));
        let sdp_ans = parse_whip_sdp_answer(&answer_http.body, host)?;

        let bind_addr = if sdp_ans.remote_addr.is_ipv6() {
            "[::]:0"
        } else {
            "0.0.0.0:0"
        };
        let socket = UdpSocket::bind(bind_addr)
            .map_err(|e| format!("Bind WHIP UDP media socket: {e}"))?;

        // 1. STUN ICE connectivity check & controlling nomination.
        let tx_id = random_bytes::<12>()?;
        let stun_req = build_stun_binding_request(
            &sdp_ans.remote_ufrag,
            &local_ufrag,
            &sdp_ans.remote_pwd,
            &tx_id,
        );
        let stun_deadline = Instant::now() + timeout.min(Duration::from_secs(6));
        let mut ice_connected = false;
        let mut rx = [0u8; 2048];
        let mut last_send = Instant::now() - Duration::from_secs(1);
        while !ice_connected {
            if Instant::now() >= stun_deadline {
                return Err("WHIP ICE/STUN connectivity check timed out".into());
            }
            if last_send.elapsed() >= Duration::from_millis(250) {
                socket
                    .send_to(&stun_req, sdp_ans.remote_addr)
                    .map_err(|e| format!("Send WHIP STUN Binding Request: {e}"))?;
                last_send = Instant::now();
            }
            let _ = socket.set_read_timeout(Some(Duration::from_millis(200)));
            if let Ok((n, from)) = socket.recv_from(&mut rx) {
                let pkt = &rx[..n];
                if is_stun_packet(pkt) {
                    let msg_type = u16::from_be_bytes([pkt[0], pkt[1]]);
                    if msg_type == STUN_BINDING_RESPONSE && &pkt[8..20] == tx_id.as_slice() {
                        ice_connected = true;
                    } else if msg_type == STUN_BINDING_REQUEST {
                        let mut peer_tx = [0u8; 12];
                        peer_tx.copy_from_slice(&pkt[8..20]);
                        let resp = build_stun_binding_response(&peer_tx, from, &local_pwd);
                        let _ = socket.send_to(&resp, from);
                    }
                }
            }
        }

        // 2. DTLS 1.2 + use_srtp handshake over the nominated UDP path.
        let srtp_keys = run_dtls12_srtp_client_handshake(
            &socket,
            sdp_ans.remote_addr,
            &cert_key,
            &cert_der,
            &local_pwd,
            sdp_ans.remote_fingerprint.as_deref(),
            timeout,
        )?;
        let srtp = SrtpContext::derive(&srtp_keys.client_write_key, &srtp_keys.client_write_salt);

        Ok(Self {
            socket,
            remote: sdp_ans.remote_addr,
            tracks,
            srtp,
            video_pt: sdp_ans.video_pt,
            audio_pt: sdp_ans.audio_pt,
            audio_codec: sdp_ans.audio_codec,
            video_ssrc,
            audio_ssrc,
            video_seq: 1,
            audio_seq: 1,
            audio_ts: 0,
            opus_encoder: OpusCeltEncoder::new(audio_bitrate_kbps),
            audio_ulaw_buf: Vec::with_capacity(320),
            sps_pps: None,
            delete_target,
            bearer_token: token,
            finished: false,
        })
    }

    /// Negotiated audio codec for this WHIP session (`Opus` preferred, `Pcmu` fallback).
    pub(crate) fn audio_codec(&self) -> WhipAudioCodec {
        self.audio_codec
    }

    fn send_rtp(&mut self, rtp: &[u8]) -> R<()> {
        let protected = self.srtp.protect_rtp(rtp)?;
        self.socket
            .send_to(&protected, self.remote)
            .map_err(|e| format!("WHIP SRTP send failed: {e}"))?;
        Ok(())
    }
}

impl PacketSink for WhipStreamSink {
    fn write_packet(&mut self, packet: &Packet) -> R<()> {
        if !self.tracks.carries(packet.kind) {
            return Ok(());
        }
        match packet.kind {
            PacketKind::Config => {
                if let Some((sps, pps)) = parse_avcc_sps_pps(&packet.bytes) {
                    self.sps_pps = Some((sps, pps));
                }
                Ok(())
            }
            PacketKind::KeyFrame | PacketKind::DeltaFrame => {
                let ts_90khz = ((u128::from(packet.pts_ms) * 90) & 0xFFFF_FFFF) as u32;
                let sps_pps_ref = self
                    .sps_pps
                    .as_ref()
                    .map(|(s, p)| (s.as_slice(), p.as_slice()));
                let rtp_pkts = packetize_h264_rtp(
                    &packet.bytes,
                    sps_pps_ref,
                    packet.kind == PacketKind::KeyFrame,
                    self.video_pt,
                    ts_90khz,
                    self.video_ssrc,
                    &mut self.video_seq,
                );
                for rtp in rtp_pkts {
                    self.send_rtp(&rtp)?;
                }
                Ok(())
            }
            PacketKind::Audio => match self.audio_codec {
                WhipAudioCodec::Opus => {
                    // RFC 7587: 48 kHz RTP clock, 20 ms (960 stereo samples) per Opus packet.
                    let packets = self.opus_encoder.push_i16_le(&packet.bytes)?;
                    for opus_pkt in packets {
                        let rtp = build_rtp_packet(
                            self.audio_pt,
                            false,
                            self.audio_seq,
                            self.audio_ts,
                            self.audio_ssrc,
                            &opus_pkt,
                        );
                        self.audio_seq = self.audio_seq.wrapping_add(1);
                        self.audio_ts = self.audio_ts.wrapping_add(OPUS_FRAME_SAMPLES as u32);
                        self.send_rtp(&rtp)?;
                    }
                    Ok(())
                }
                WhipAudioCodec::Pcmu => {
                    // Decimate 48 kHz stereo S16LE (6 stereo frames = 24 bytes -> 1 8 kHz mono μ-law byte).
                    for block in packet.bytes.chunks_exact(24) {
                        let mut sum = 0i32;
                        for pair in block.chunks_exact(4) {
                            let l = i16::from_le_bytes([pair[0], pair[1]]);
                            let r = i16::from_le_bytes([pair[2], pair[3]]);
                            sum += i32::from(l) + i32::from(r);
                        }
                        let avg = (sum / 12).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
                        self.audio_ulaw_buf.push(linear16_to_ulaw(avg));
                    }
                    // Emit standard 20 ms G.711 μ-law RTP packets (160 samples @ 8 kHz).
                    while self.audio_ulaw_buf.len() >= 160 {
                        let payload: Vec<u8> = self.audio_ulaw_buf.drain(..160).collect();
                        let rtp = build_rtp_packet(
                            self.audio_pt,
                            false,
                            self.audio_seq,
                            self.audio_ts,
                            self.audio_ssrc,
                            &payload,
                        );
                        self.audio_seq = self.audio_seq.wrapping_add(1);
                        self.audio_ts = self.audio_ts.wrapping_add(160);
                        self.send_rtp(&rtp)?;
                    }
                    Ok(())
                }
            },
        }
    }

    fn finish(&mut self) -> R<()> {
        if self.finished {
            return Ok(());
        }
        self.finished = true;
        if let Some((secure, ref host, port, ref path)) = self.delete_target {
            let _ = whip_http_request(
                secure,
                host,
                port,
                "DELETE",
                path,
                self.bearer_token.as_deref(),
                None,
                &[],
                Duration::from_secs(3),
            );
        }
        Ok(())
    }
}

impl Drop for WhipStreamSink {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    fn hex(s: &str) -> Vec<u8> {
        let clean: String = s.chars().filter(|c| !c.is_whitespace()).collect();
        (0..clean.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&clean[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn aes128_gcm_matches_nist_sp800_38d_test_vectors() {
        // NIST SP 800-38D Test Case 2 (empty AAD, 16-byte zero PT, zero key & nonce)
        let key = [0u8; 16];
        let nonce = [0u8; 12];
        let pt = [0u8; 16];
        let (ct, tag) = aes128_gcm_encrypt(&key, &nonce, &[], &pt);
        assert_eq!(ct, hex("0388dace60b6a392f328c2b971b2fe78"));
        assert_eq!(tag, hex("ab6e47d42cec13bdf53a67b21257bddf").as_slice());
        let dec = aes128_gcm_decrypt(&key, &nonce, &[], &ct, &tag).unwrap();
        assert_eq!(dec, pt);

        // Tampered tag must fail authentication.
        let mut bad_tag = tag;
        bad_tag[0] ^= 0x01;
        assert!(aes128_gcm_decrypt(&key, &nonce, &[], &ct, &bad_tag).is_err());
    }

    #[test]
    fn srtp_key_derivation_matches_rfc3711_appendix_b3_vectors() {
        // RFC 3711 Appendix B.3 official test vector:
        let mk: [u8; 16] = hex("E1F97A0D3E018BE0D64FA32C06DE4139").try_into().unwrap();
        let ms: [u8; 14] = hex("0EC675AD498AFEEBB6960B3AABE6").try_into().unwrap();
        let mut tx = SrtpContext::derive(&mk, &ms);
        assert_eq!(tx.enc_key.as_slice(), hex("C61E7A93744F39EE10734AFE3FF7A087"));
        assert_eq!(tx.salt.as_slice(), hex("30CBBC08863D8C85D49DB34A9AE1"));
        assert_eq!(
            tx.auth_key.as_slice(),
            hex("CEBE321F6FF7716B6FD4AB49AF256A156D38BAA4")
        );

        let rtp = build_rtp_packet(96, true, 42, 90_000, 0x1234_5678, b"hello-srtp-whip");
        let srtp = tx.protect_rtp(&rtp).unwrap();
        assert_eq!(srtp.len(), rtp.len() + 10);
        assert_ne!(&srtp[12..rtp.len()], b"hello-srtp-whip");

        let mut rx = SrtpContext::derive(&mk, &ms);
        let recovered = rx.unprotect_rtp(&srtp).unwrap();
        assert_eq!(recovered, rtp);

        let mut tampered = srtp.clone();
        tampered[15] ^= 0xFF;
        assert!(rx.unprotect_rtp(&tampered).is_err());
    }

    #[test]
    fn p256_ecdhe_and_x509_cert_fingerprint_work() {
        let a = P256KeyPair::generate().unwrap();
        let b = P256KeyPair::generate().unwrap();
        let s_ab = a.ecdhe_shared_secret(&b.pub_point.to_uncompressed()).unwrap();
        let s_ba = b.ecdhe_shared_secret(&a.pub_point.to_uncompressed()).unwrap();
        assert_eq!(s_ab, s_ba);
        let cert = a.build_self_signed_cert_der().unwrap();
        let fp = cert_sha256_fingerprint(&cert);
        assert_eq!(fp.split(':').count(), 32);
    }

    #[test]
    fn rfc6184_h264_rtp_packetizer_handles_stap_a_and_fu_a_fragmentation() {
        let sps = vec![0x67, 0x42, 0xE0, 0x1F, 0xAA];
        let pps = vec![0x68, 0xCE, 0x3C, 0x80];
        let mut big_idr = vec![0x65u8];
        big_idr.extend((0..2_600u32).map(|i| (i & 0xFF) as u8));
        let mut avcc = Vec::new();
        avcc.extend_from_slice(&(big_idr.len() as u32).to_be_bytes());
        avcc.extend_from_slice(&big_idr);

        let mut seq = 10u16;
        let pkts = packetize_h264_rtp(&avcc, Some((&sps, &pps)), true, 96, 90_000, 777, &mut seq);
        assert!(pkts.len() >= 4, "expected STAP-A + >=3 FU-A fragments");
        assert_eq!(pkts[0][12], 0x78, "first packet must be STAP-A for SPS/PPS");
        // Verify FU-A reassembly reconstructs exact IDR NALU.
        let mut reassembled = Vec::new();
        for (idx, p) in pkts[1..].iter().enumerate() {
            assert_eq!(p[12] & 0x1F, 28, "FU-A type 28");
            let fu_hdr = p[13];
            if idx == 0 {
                assert_ne!(fu_hdr & 0x80, 0, "S bit set on first fragment");
                reassembled.push((p[12] & 0x60) | (fu_hdr & 0x1F));
            }
            if idx + 1 == pkts[1..].len() {
                assert_ne!(fu_hdr & 0x40, 0, "E bit set on final fragment");
                assert_ne!(p[1] & 0x80, 0, "RTP marker set on final fragment");
            }
            reassembled.extend_from_slice(&p[14..]);
        }
        assert_eq!(reassembled, big_idr);
    }

    #[test]
    fn whip_end_to_end_http_stun_dtls12_srtp_and_delete_teardown_succeed() {
        let srv_cert_key = P256KeyPair::generate().unwrap();
        let srv_cert_der = srv_cert_key.build_self_signed_cert_der().unwrap();
        let srv_fp = cert_sha256_fingerprint(&srv_cert_der);
        let srv_ufrag = "srvufr";
        let srv_pwd = "serverpassword1234567890";

        let udp_srv = UdpSocket::bind("127.0.0.1:0").unwrap();
        let udp_port = udp_srv.local_addr().unwrap().port();
        let http_srv = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_port = http_srv.local_addr().unwrap().port();

        let saw_delete = Arc::new(Mutex::new(false));
        let saw_delete_c = saw_delete.clone();
        let saw_auth = Arc::new(Mutex::new(String::new()));
        let saw_auth_c = saw_auth.clone();
        let received_rtp = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let received_rtp_c = received_rtp.clone();

        // Loopback RFC 9725 WHIP HTTP server (handles POST Offer + DELETE teardown).
        let srv_fp_http = srv_fp.clone();
        let http_thread = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut conn, _)) = http_srv.accept() else {
                    break;
                };
                let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut need_total: Option<usize> = None;
                while raw.len() < 64 * 1024 {
                    if let Some(tot) = need_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                    match conn.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if need_total.is_none() {
                                if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let head = String::from_utf8_lossy(&raw[..sep]);
                                    let cl = head
                                        .split("\r\n")
                                        .skip(1)
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            k.trim()
                                                .eq_ignore_ascii_case("content-length")
                                                .then(|| v.trim().parse::<usize>().ok())
                                                .flatten()
                                        })
                                        .unwrap_or(0);
                                    need_total = Some(sep + 4 + cl);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let text = String::from_utf8_lossy(&raw).into_owned();
                if text.starts_with("POST /whip") {
                    for line in text.lines() {
                        if let Some(v) = line.strip_prefix("Authorization: ") {
                            *saw_auth_c.lock().unwrap() = v.trim().to_owned();
                        }
                    }
                    let answer_sdp = format!(
                        "v=0\r\n\
                         o=- 1 2 IN IP4 127.0.0.1\r\n\
                         s=WHIP-Test\r\n\
                         t=0 0\r\n\
                         a=group:BUNDLE 0 1\r\n\
                         m=video {udp_port} UDP/TLS/RTP/SAVPF 96\r\n\
                         c=IN IP4 127.0.0.1\r\n\
                         a=ice-ufrag:{srv_ufrag}\r\n\
                         a=ice-pwd:{srv_pwd}\r\n\
                         a=fingerprint:sha-256 {srv_fp_http}\r\n\
                         a=setup:passive\r\n\
                         a=mid:0\r\n\
                         a=recvonly\r\n\
                         a=rtcp-mux\r\n\
                         a=rtpmap:96 H264/90000\r\n\
                         a=candidate:1 1 udp 2122260223 127.0.0.1 {udp_port} typ host\r\n\
                         m=audio {udp_port} UDP/TLS/RTP/SAVPF 0\r\n\
                         c=IN IP4 127.0.0.1\r\n\
                         a=mid:1\r\n\
                         a=recvonly\r\n\
                         a=rtpmap:0 PCMU/8000\r\n"
                    );
                    let resp = format!(
                        "HTTP/1.1 201 Created\r\n\
                         Location: /whip/session-42\r\n\
                         Content-Type: application/sdp\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n{answer_sdp}",
                        answer_sdp.len()
                    );
                    let _ = conn.write_all(resp.as_bytes());
                } else if text.starts_with("DELETE /whip/session-42") {
                    *saw_delete_c.lock().unwrap() = true;
                    let _ = conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });

        // Loopback UDP ICE/STUN + DTLS 1.2 `use_srtp` + SRTP receiver server.
        let udp_thread = thread::spawn(move || {
            let _ = udp_srv.set_read_timeout(Some(Duration::from_secs(5)));
            let mut rx = [0u8; 4096];
            let mut transcript = Vec::new();
            let mut tx_seq_e0 = 0u64;
            let mut tx_mseq = 0u16;
            let mut srtp_rx: Option<SrtpContext> = None;
            let mut c_key = [0u8; 16];
            let mut s_key = [0u8; 16];
            let mut c_iv = [0u8; 4];
            let mut s_iv = [0u8; 4];
            let mut master_secret = [0u8; 48];
            let mut server_random = [0u8; 32];
            let mut client_random = [0u8; 32];
            let srv_ecdhe = P256KeyPair::generate().unwrap();
            let cookie = b"whipcookie123456";
            let mut sent_hvr = false;
            let deadline = Instant::now() + Duration::from_secs(15);

            while Instant::now() < deadline {
                let Ok((n, peer)) = udp_srv.recv_from(&mut rx) else {
                    break;
                };
                let pkt = &rx[..n];
                if is_stun_packet(pkt) {
                    let mut tx_id = [0u8; 12];
                    tx_id.copy_from_slice(&pkt[8..20]);
                    let resp = build_stun_binding_response(&tx_id, peer, srv_pwd);
                    let _ = udp_srv.send_to(&resp, peer);
                    continue;
                }
                if (pkt[0] & 0xC0) == 0x80 {
                    // SRTP packet! Decrypt & authenticate with derived client key/salt.
                    if let Some(ref mut ctx) = srtp_rx {
                        if let Ok(plain_rtp) = ctx.unprotect_rtp(pkt) {
                            let mut guard = received_rtp_c.lock().unwrap();
                            guard.push(plain_rtp);
                            if guard.len() >= 3 {
                                break;
                            }
                        }
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_HANDSHAKE && rec.epoch == 0 && rec.payload.len() >= 12 {
                        let hs_type = rec.payload[0];
                        let body = &rec.payload[12..];
                        if hs_type == HS_CLIENT_HELLO {
                            client_random.copy_from_slice(&body[2..34]);
                            let cookie_len = body[35] as usize;
                            if !sent_hvr && cookie_len == 0 {
                                sent_hvr = true;
                                let mut hvr = Vec::new();
                                hvr.extend_from_slice(&DTLS12_VERSION);
                                hvr.push(cookie.len() as u8);
                                hvr.extend_from_slice(cookie);
                                let msg = make_dtls_hs(HS_HELLO_VERIFY_REQUEST, tx_mseq, &hvr);
                                tx_mseq += 1;
                                let _ = udp_srv.send_to(
                                    &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &msg),
                                    peer,
                                );
                                tx_seq_e0 += 1;
                                continue;
                            }
                            transcript = rec.payload.clone();
                            server_random = random_bytes::<32>().unwrap();
                            // ServerHello with use_srtp extension
                            let mut sh = Vec::new();
                            sh.extend_from_slice(&DTLS12_VERSION);
                            sh.extend_from_slice(&server_random);
                            sh.push(0); // session id len
                            sh.extend_from_slice(&TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
                            sh.push(0); // compression
                            let exts = [0x00, 0x0E, 0x00, 0x05, 0x00, 0x02, 0x00, 0x01, 0x00];
                            sh.extend_from_slice(&(exts.len() as u16).to_be_bytes());
                            sh.extend_from_slice(&exts);
                            let sh_msg = make_dtls_hs(HS_SERVER_HELLO, tx_mseq, &sh);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&sh_msg);
                            let _ = udp_srv.send_to(
                                &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &sh_msg),
                                peer,
                            );
                            tx_seq_e0 += 1;

                            // Certificate
                            let mut cb = Vec::new();
                            let ll = (srv_cert_der.len() + 3) as u32;
                            cb.extend_from_slice(&[(ll >> 16) as u8, (ll >> 8) as u8, ll as u8]);
                            let cl = srv_cert_der.len() as u32;
                            cb.extend_from_slice(&[(cl >> 16) as u8, (cl >> 8) as u8, cl as u8]);
                            cb.extend_from_slice(&srv_cert_der);
                            let c_msg = make_dtls_hs(HS_CERTIFICATE, tx_mseq, &cb);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&c_msg);
                            let _ = udp_srv.send_to(
                                &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &c_msg),
                                peer,
                            );
                            tx_seq_e0 += 1;

                            // ServerKeyExchange (secp256r1 uncompressed + signature)
                            let mut ske = vec![3, 0x00, 0x17, 65];
                            ske.extend_from_slice(&srv_ecdhe.pub_point.to_uncompressed());
                            let mut signed_data = Vec::new();
                            signed_data.extend_from_slice(&client_random);
                            signed_data.extend_from_slice(&server_random);
                            signed_data.extend_from_slice(&ske);
                            let sig = srv_cert_key.sign_ecdsa_sha256_der(&signed_data).unwrap();
                            ske.extend_from_slice(&[0x04, 0x03]);
                            ske.extend_from_slice(&(sig.len() as u16).to_be_bytes());
                            ske.extend_from_slice(&sig);
                            let ske_msg = make_dtls_hs(HS_SERVER_KEY_EXCHANGE, tx_mseq, &ske);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&ske_msg);
                            let _ = udp_srv.send_to(
                                &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ske_msg),
                                peer,
                            );
                            tx_seq_e0 += 1;

                            // CertificateRequest + ServerHelloDone
                            let cr_msg = make_dtls_hs(HS_CERTIFICATE_REQUEST, tx_mseq, &[1, 64, 0, 2, 4, 3, 0, 0]);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&cr_msg);
                            let _ = udp_srv.send_to(
                                &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &cr_msg),
                                peer,
                            );
                            tx_seq_e0 += 1;

                            let shd_msg = make_dtls_hs(HS_SERVER_HELLO_DONE, tx_mseq, &[]);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&shd_msg);
                            let _ = udp_srv.send_to(
                                &encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &shd_msg),
                                peer,
                            );
                            tx_seq_e0 += 1;
                        } else if hs_type == HS_CERTIFICATE || hs_type == HS_CERTIFICATE_VERIFY {
                            transcript.extend_from_slice(&rec.payload);
                        } else if hs_type == HS_CLIENT_KEY_EXCHANGE {
                            transcript.extend_from_slice(&rec.payload);
                            let plen = body[0] as usize;
                            let premaster = srv_ecdhe.ecdhe_shared_secret(&body[1..1 + plen]).unwrap();
                            let (ms, ck, sk, civ, siv, skeys) =
                                derive_dtls_and_srtp_keys(&premaster, &client_random, &server_random);
                            master_secret = ms;
                            c_key = ck;
                            s_key = sk;
                            c_iv = civ;
                            s_iv = siv;
                            srtp_rx = Some(SrtpContext::derive(
                                &skeys.client_write_key,
                                &skeys.client_write_salt,
                            ));
                        }
                    } else if rec.content_type == CT_HANDSHAKE && rec.epoch == 1 {
                        let pt = dtls_gcm_decrypt_record(&rec, &c_key, &c_iv).unwrap();
                        transcript.extend_from_slice(&pt);
                        // Send Server CCS + Server Finished
                        let _ = udp_srv.send_to(
                            &encode_dtls_record(CT_CHANGE_CIPHER_SPEC, 0, tx_seq_e0, &[1u8]),
                            peer,
                        );
                        let thash: [u8; 32] = Sha256::digest(&transcript).into();
                        let sv = tls12_prf_sha256(&master_secret, b"server finished", &thash, 12);
                        let fin = make_dtls_hs(HS_FINISHED, tx_mseq, &sv);
                        let enc = dtls_gcm_encrypt_record(CT_HANDSHAKE, 1, 0, &s_key, &s_iv, &fin);
                        let _ = udp_srv.send_to(&enc, peer);
                    }
                }
            }
        });

        let ep = Endpoint::parse(&format!(
            "whip://127.0.0.1:{http_port}/whip?token=secret-whip-tok"
        ))
        .unwrap();
        let mut sink =
            WhipStreamSink::connect(&ep, StreamTracks::BOTH, None, Duration::from_secs(10))
                .expect("WHIP client should complete POST + STUN + DTLS 1.2 + SRTP");

        // Feed avcC + IDR keyframe + 20ms stereo 48kHz audio.
        let avcc = vec![
            0x01, 0x42, 0xE0, 0x1F, 0xFF, 0xE1, 0x00, 0x05, 0x67, 0x42, 0xE0, 0x1F, 0xAA, 0x01,
            0x00, 0x04, 0x68, 0xCE, 0x3C, 0x80,
        ];
        sink.write_packet(&Packet {
            kind: PacketKind::Config,
            pts_ms: 0,
            bytes: avcc,
        })
        .unwrap();
        sink.write_packet(&Packet {
            kind: PacketKind::KeyFrame,
            pts_ms: 0,
            bytes: vec![0, 0, 0, 5, 0x65, 0x88, 0x84, 0x21, 0x10],
        })
        .unwrap();
        // 960 stereo frames @ 48 kHz (20 ms) -> 160 μ-law samples -> 1 PCMU RTP packet.
        let mut pcm = Vec::with_capacity(960 * 4);
        for i in 0..960usize {
            let s = ((i as f64 * 0.1).sin() * 12_000.0) as i16;
            pcm.extend_from_slice(&s.to_le_bytes());
            pcm.extend_from_slice(&s.to_le_bytes());
        }
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 20,
            bytes: pcm,
        })
        .unwrap();
        sink.finish().unwrap();

        udp_thread.join().unwrap();
        http_thread.join().unwrap();

        assert_eq!(*saw_auth.lock().unwrap(), "Bearer secret-whip-tok");
        assert!(*saw_delete.lock().unwrap(), "WHIP finish() must send RFC 9725 DELETE");
        let rtps = received_rtp.lock().unwrap();
        assert!(rtps.len() >= 3, "server must decrypt STAP-A + IDR + PCMU SRTP packets, got {}", rtps.len());
        assert_eq!(rtps[0][1] & 0x7F, 96, "first packet is H.264 STAP-A");
        assert_eq!(rtps[0][12], 0x78, "STAP-A header intact after SRTP decrypt");
        assert_eq!(rtps[1][1] & 0x7F, 96, "second packet is H.264 IDR");
        assert_eq!(&rtps[1][12..], &[0x65, 0x88, 0x84, 0x21, 0x10]);
        assert_eq!(rtps[2][1] & 0x7F, 0, "third packet is PCMU audio PT 0");
        assert_eq!(rtps[2].len(), 12 + 160, "20 ms G.711 μ-law RTP payload");
    }

    #[test]
    fn whip_end_to_end_negotiates_48khz_stereo_opus_celt_over_srtp() {
        let srv_cert_key = P256KeyPair::generate().unwrap();
        let srv_cert_der = srv_cert_key.build_self_signed_cert_der().unwrap();
        let srv_fp = cert_sha256_fingerprint(&srv_cert_der);
        let srv_ufrag = "opsufr";
        let srv_pwd = "opusserverpassword123456";

        let udp_srv = UdpSocket::bind("127.0.0.1:0").unwrap();
        let udp_port = udp_srv.local_addr().unwrap().port();
        let http_srv = TcpListener::bind("127.0.0.1:0").unwrap();
        let http_port = http_srv.local_addr().unwrap().port();

        let saw_opus_offer = Arc::new(Mutex::new(false));
        let saw_opus_offer_c = saw_opus_offer.clone();
        let received_rtp = Arc::new(Mutex::new(Vec::<Vec<u8>>::new()));
        let received_rtp_c = received_rtp.clone();

        let srv_fp_http = srv_fp.clone();
        let http_thread = thread::spawn(move || {
            for _ in 0..2 {
                let Ok((mut conn, _)) = http_srv.accept() else {
                    break;
                };
                let _ = conn.set_read_timeout(Some(Duration::from_secs(5)));
                let mut raw = Vec::new();
                let mut buf = [0u8; 4096];
                let mut need_total: Option<usize> = None;
                while raw.len() < 64 * 1024 {
                    if let Some(tot) = need_total {
                        if raw.len() >= tot {
                            break;
                        }
                    }
                    match conn.read(&mut buf) {
                        Ok(0) => break,
                        Ok(n) => {
                            raw.extend_from_slice(&buf[..n]);
                            if need_total.is_none() {
                                if let Some(sep) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                    let head = String::from_utf8_lossy(&raw[..sep]);
                                    let cl = head
                                        .split("\r\n")
                                        .skip(1)
                                        .find_map(|l| {
                                            let (k, v) = l.split_once(':')?;
                                            k.trim()
                                                .eq_ignore_ascii_case("content-length")
                                                .then(|| v.trim().parse::<usize>().ok())
                                                .flatten()
                                        })
                                        .unwrap_or(0);
                                    need_total = Some(sep + 4 + cl);
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
                let text = String::from_utf8_lossy(&raw).into_owned();
                if text.starts_with("POST /whip") {
                    if text.contains("a=rtpmap:111 opus/48000/2") {
                        *saw_opus_offer_c.lock().unwrap() = true;
                    }
                    let answer_sdp = format!(
                        "v=0\r\n\
                         o=- 1 2 IN IP4 127.0.0.1\r\n\
                         s=WHIP-Opus-Test\r\n\
                         t=0 0\r\n\
                         a=group:BUNDLE 0 1\r\n\
                         m=video {udp_port} UDP/TLS/RTP/SAVPF 96\r\n\
                         c=IN IP4 127.0.0.1\r\n\
                         a=ice-ufrag:{srv_ufrag}\r\n\
                         a=ice-pwd:{srv_pwd}\r\n\
                         a=fingerprint:sha-256 {srv_fp_http}\r\n\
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
                    let resp = format!(
                        "HTTP/1.1 201 Created\r\n\
                         Location: /whip/opus-session\r\n\
                         Content-Type: application/sdp\r\n\
                         Content-Length: {}\r\n\
                         Connection: close\r\n\r\n{answer_sdp}",
                        answer_sdp.len()
                    );
                    let _ = conn.write_all(resp.as_bytes());
                } else {
                    let _ = conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
            }
        });

        let udp_thread = thread::spawn(move || {
            let _ = udp_srv.set_read_timeout(Some(Duration::from_secs(5)));
            let mut rx = [0u8; 4096];
            let mut transcript = Vec::new();
            let mut tx_seq_e0 = 0u64;
            let mut tx_mseq = 0u16;
            let mut srtp_rx: Option<SrtpContext> = None;
            let (mut c_key, mut s_key, mut c_iv, mut s_iv) =
                ([0u8; 16], [0u8; 16], [0u8; 4], [0u8; 4]);
            let mut master_secret = [0u8; 48];
            let (mut server_random, mut client_random) = ([0u8; 32], [0u8; 32]);
            let srv_ecdhe = P256KeyPair::generate().unwrap();
            let deadline = Instant::now() + Duration::from_secs(15);

            while Instant::now() < deadline {
                let Ok((n, peer)) = udp_srv.recv_from(&mut rx) else {
                    break;
                };
                let pkt = &rx[..n];
                if is_stun_packet(pkt) {
                    let mut tx_id = [0u8; 12];
                    tx_id.copy_from_slice(&pkt[8..20]);
                    let resp = build_stun_binding_response(&tx_id, peer, srv_pwd);
                    let _ = udp_srv.send_to(&resp, peer);
                    continue;
                }
                if (pkt[0] & 0xC0) == 0x80 {
                    if let Some(ref mut ctx) = srtp_rx {
                        if let Ok(plain_rtp) = ctx.unprotect_rtp(pkt) {
                            let mut guard = received_rtp_c.lock().unwrap();
                            guard.push(plain_rtp);
                            if guard.len() >= 2 {
                                break;
                            }
                        }
                    }
                    continue;
                }
                for rec in parse_dtls_records(pkt) {
                    if rec.content_type == CT_HANDSHAKE && rec.epoch == 0 && rec.payload.len() >= 12 {
                        let hs_type = rec.payload[0];
                        let body = &rec.payload[12..];
                        if hs_type == HS_CLIENT_HELLO {
                            client_random.copy_from_slice(&body[2..34]);
                            transcript = rec.payload.clone();
                            server_random = random_bytes::<32>().unwrap();
                            let mut sh = Vec::new();
                            sh.extend_from_slice(&DTLS12_VERSION);
                            sh.extend_from_slice(&server_random);
                            sh.push(0);
                            sh.extend_from_slice(&TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256);
                            sh.push(0);
                            let exts = [0x00, 0x0E, 0x00, 0x05, 0x00, 0x02, 0x00, 0x01, 0x00];
                            sh.extend_from_slice(&(exts.len() as u16).to_be_bytes());
                            sh.extend_from_slice(&exts);
                            let sh_msg = make_dtls_hs(HS_SERVER_HELLO, tx_mseq, &sh);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&sh_msg);
                            let _ = udp_srv.send_to(&encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &sh_msg), peer);
                            tx_seq_e0 += 1;

                            let mut cb = Vec::new();
                            let ll = (srv_cert_der.len() + 3) as u32;
                            cb.extend_from_slice(&[(ll >> 16) as u8, (ll >> 8) as u8, ll as u8]);
                            let cl = srv_cert_der.len() as u32;
                            cb.extend_from_slice(&[(cl >> 16) as u8, (cl >> 8) as u8, cl as u8]);
                            cb.extend_from_slice(&srv_cert_der);
                            let c_msg = make_dtls_hs(HS_CERTIFICATE, tx_mseq, &cb);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&c_msg);
                            let _ = udp_srv.send_to(&encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &c_msg), peer);
                            tx_seq_e0 += 1;

                            let mut ske = vec![3, 0x00, 0x17, 65];
                            ske.extend_from_slice(&srv_ecdhe.pub_point.to_uncompressed());
                            let mut signed_data = Vec::new();
                            signed_data.extend_from_slice(&client_random);
                            signed_data.extend_from_slice(&server_random);
                            signed_data.extend_from_slice(&ske);
                            let sig = srv_cert_key.sign_ecdsa_sha256_der(&signed_data).unwrap();
                            ske.extend_from_slice(&[0x04, 0x03]);
                            ske.extend_from_slice(&(sig.len() as u16).to_be_bytes());
                            ske.extend_from_slice(&sig);
                            let ske_msg = make_dtls_hs(HS_SERVER_KEY_EXCHANGE, tx_mseq, &ske);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&ske_msg);
                            let _ = udp_srv.send_to(&encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &ske_msg), peer);
                            tx_seq_e0 += 1;

                            let shd_msg = make_dtls_hs(HS_SERVER_HELLO_DONE, tx_mseq, &[]);
                            tx_mseq += 1;
                            transcript.extend_from_slice(&shd_msg);
                            let _ = udp_srv.send_to(&encode_dtls_record(CT_HANDSHAKE, 0, tx_seq_e0, &shd_msg), peer);
                            tx_seq_e0 += 1;
                        } else if hs_type == HS_CLIENT_KEY_EXCHANGE {
                            transcript.extend_from_slice(&rec.payload);
                            let plen = body[0] as usize;
                            let premaster = srv_ecdhe.ecdhe_shared_secret(&body[1..1 + plen]).unwrap();
                            let (ms, ck, sk, civ, siv, skeys) =
                                derive_dtls_and_srtp_keys(&premaster, &client_random, &server_random);
                            master_secret = ms;
                            c_key = ck;
                            s_key = sk;
                            c_iv = civ;
                            s_iv = siv;
                            srtp_rx = Some(SrtpContext::derive(
                                &skeys.client_write_key,
                                &skeys.client_write_salt,
                            ));
                        }
                    } else if rec.content_type == CT_HANDSHAKE && rec.epoch == 1 {
                        let pt = dtls_gcm_decrypt_record(&rec, &c_key, &c_iv).unwrap();
                        transcript.extend_from_slice(&pt);
                        let _ = udp_srv.send_to(&encode_dtls_record(CT_CHANGE_CIPHER_SPEC, 0, tx_seq_e0, &[1u8]), peer);
                        let thash: [u8; 32] = Sha256::digest(&transcript).into();
                        let sv = tls12_prf_sha256(&master_secret, b"server finished", &thash, 12);
                        let fin = make_dtls_hs(HS_FINISHED, tx_mseq, &sv);
                        let enc = dtls_gcm_encrypt_record(CT_HANDSHAKE, 1, 0, &s_key, &s_iv, &fin);
                        let _ = udp_srv.send_to(&enc, peer);
                    }
                }
            }
        });

        let ep = Endpoint::parse(&format!("whip://127.0.0.1:{http_port}/whip")).unwrap();
        let mut sink =
            WhipStreamSink::connect(&ep, StreamTracks::AUDIO_ONLY, None, Duration::from_secs(10))
                .expect("WHIP Opus session should connect");
        assert_eq!(sink.audio_codec(), WhipAudioCodec::Opus);

        // Send 2 × 20 ms 48 kHz stereo frames (1,920 stereo samples).
        let mut pcm = Vec::with_capacity(1_920 * 4);
        for i in 0..1_920usize {
            let t = i as f32 / 48_000.0;
            let l = (14_000.0 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()) as i16;
            let r = (12_000.0 * (2.0 * std::f32::consts::PI * 660.0 * t).sin()) as i16;
            pcm.extend_from_slice(&l.to_le_bytes());
            pcm.extend_from_slice(&r.to_le_bytes());
        }
        sink.write_packet(&Packet {
            kind: PacketKind::Audio,
            pts_ms: 0,
            bytes: pcm,
        })
        .unwrap();
        sink.finish().unwrap();

        udp_thread.join().unwrap();
        http_thread.join().unwrap();

        assert!(*saw_opus_offer.lock().unwrap(), "SDP Offer must advertise opus/48000/2");
        let rtps = received_rtp.lock().unwrap();
        assert_eq!(rtps.len(), 2, "must receive two 20ms Opus SRTP packets");
        assert_eq!(rtps[0][1] & 0x7F, 111, "Opus RTP payload type 111");
        assert_eq!(rtps[1][1] & 0x7F, 111);
        let ts0 = u32::from_be_bytes([rtps[0][4], rtps[0][5], rtps[0][6], rtps[0][7]]);
        let ts1 = u32::from_be_bytes([rtps[1][4], rtps[1][5], rtps[1][6], rtps[1][7]]);
        assert_eq!(ts1.wrapping_sub(ts0), 960, "RFC 7587 48 kHz Opus timestamp step must be 960");
        assert_eq!(rtps[0][12], crate::media_pipeline::opus_celt::OPUS_TOC_CELT_FB_20MS_STEREO);

        // Decode both decrypted SRTP Opus payloads with pure-Rust OpusCeltDecoder!
        let mut dec = crate::media_pipeline::opus_celt::OpusCeltDecoder::new();
        let d0 = dec.decode_frame(&rtps[0][12..]).expect("Opus packet 0 must decode");
        let d1 = dec.decode_frame(&rtps[1][12..]).expect("Opus packet 1 must decode");
        assert_eq!((d0.len(), d1.len()), (1_920, 1_920));
        let rms: f64 = (d1.iter().map(|&s| f64::from(s) * f64::from(s)).sum::<f64>()
            / d1.len() as f64)
            .sqrt();
        assert!(rms > 3_000.0, "Decoded Opus stereo audio must carry strong tone energy, got RMS {rms:.1}");
    }
}
