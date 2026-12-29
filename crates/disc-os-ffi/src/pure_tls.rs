//! Self-contained pure-Rust TLS 1.2 (RFC 5246) and TLS 1.3 (RFC 8446) client
//! transport with X.509v3 certificate chain and hostname verification.
//!
//! Zero external libraries (`libssl`/`libcrypto`) and zero external crates:
//! implements SHA-256/384/512, HMAC, HKDF, TLS 1.2 PRF, AES-128/256-GCM,
//! ChaCha20-Poly1305, X25519, NIST P-256/P-384, RSA PKCS#1 v1.5 & RSA-PSS,
//! ASN.1 DER X.509 certificate verification, and OS trust store loading.

use std::fs;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{IpAddr, Shutdown, TcpStream, ToSocketAddrs};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// OS CSPRNG (zero external libraries)
// ---------------------------------------------------------------------------

#[cfg(unix)]
fn fill_random(out: &mut [u8]) -> R<()> {
    let mut f =
        fs::File::open("/dev/urandom").map_err(|e| format!("Could not open /dev/urandom: {e}"))?;
    f.read_exact(out)
        .map_err(|e| format!("Could not read entropy from /dev/urandom: {e}"))
}

#[cfg(windows)]
fn fill_random(out: &mut [u8]) -> R<()> {
    #[link(name = "advapi32")]
    extern "system" {
        fn SystemFunction036(buf: *mut u8, len: u32) -> u8;
    }
    let mut off = 0usize;
    while off < out.len() {
        let chunk = (out.len() - off).min(u32::MAX as usize) as u32;
        // SAFETY: `out[off..]` has at least `chunk` writable bytes.
        let ok = unsafe { SystemFunction036(out[off..].as_mut_ptr(), chunk) };
        if ok == 0 {
            return Err("OS random number generator failed".into());
        }
        off += chunk as usize;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn fill_random(_out: &mut [u8]) -> R<()> {
    Err("No OS CSPRNG available on this platform".into())
}

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.state[i] = self.state[i].wrapping_add(add[i]);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bits = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            let rem = 64 - self.buf_len;
            self.update(&pad[..rem]);
        }
        let zeros = 56 - self.buf_len;
        if zeros > 0 {
            let pad = [0u8; 56];
            self.update(&pad[..zeros]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }
}

fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

// ---------------------------------------------------------------------------
// SHA-384 & SHA-512 (FIPS 180-4)
// ---------------------------------------------------------------------------

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

#[derive(Clone)]
struct Sha512Core {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Sha512Core {
    fn new_384() -> Self {
        Self {
            state: [
                0xcbbb9d5dc1059ed8,
                0x629a292a367cd507,
                0x9159015a3070dd17,
                0x152fecd8f70e5939,
                0x67332667ffc00b31,
                0x8eb44a8768581511,
                0xdb0c2e0d64f98fa7,
                0x47b5481dbefa4fa4,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn new_512() -> Self {
        Self {
            state: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                block[i * 8],
                block[i * 8 + 1],
                block[i * 8 + 2],
                block[i * 8 + 3],
                block[i * 8 + 4],
                block[i * 8 + 5],
                block[i * 8 + 6],
                block[i * 8 + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let add = [a, b, c, d, e, f, g, h];
        for i in 0..8 {
            self.state[i] = self.state[i].wrapping_add(add[i]);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u128);
        if self.buf_len > 0 {
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 128 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 128 {
            let mut blk = [0u8; 128];
            blk.copy_from_slice(&data[..128]);
            self.compress(&blk);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_64(mut self) -> [u8; 64] {
        let bits = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 112 {
            let pad = [0u8; 128];
            let rem = 128 - self.buf_len;
            self.update(&pad[..rem]);
        }
        let zeros = 112 - self.buf_len;
        if zeros > 0 {
            let pad = [0u8; 112];
            self.update(&pad[..zeros]);
        }
        self.update(&bits.to_be_bytes());
        let mut out = [0u8; 64];
        for i in 0..8 {
            out[i * 8..i * 8 + 8].copy_from_slice(&self.state[i].to_be_bytes());
        }
        out
    }
}

fn sha384(data: &[u8]) -> [u8; 48] {
    let mut h = Sha512Core::new_384();
    h.update(data);
    let full = h.finalize_64();
    let mut out = [0u8; 48];
    out.copy_from_slice(&full[..48]);
    out
}

fn sha512(data: &[u8]) -> [u8; 64] {
    let mut h = Sha512Core::new_512();
    h.update(data);
    h.finalize_64()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HashAlg {
    Sha256,
    Sha384,
    Sha512,
}

impl HashAlg {
    fn len(self) -> usize {
        match self {
            HashAlg::Sha256 => 32,
            HashAlg::Sha384 => 48,
            HashAlg::Sha512 => 64,
        }
    }

    fn block_len(self) -> usize {
        match self {
            HashAlg::Sha256 => 64,
            HashAlg::Sha384 | HashAlg::Sha512 => 128,
        }
    }

    fn digest(self, data: &[u8]) -> Vec<u8> {
        match self {
            HashAlg::Sha256 => sha256(data).to_vec(),
            HashAlg::Sha384 => sha384(data).to_vec(),
            HashAlg::Sha512 => sha512(data).to_vec(),
        }
    }

    fn hmac(self, key: &[u8], data: &[u8]) -> Vec<u8> {
        let bl = self.block_len();
        let mut k = vec![0u8; bl];
        if key.len() > bl {
            let d = self.digest(key);
            k[..d.len()].copy_from_slice(&d);
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut ipad = Vec::with_capacity(bl + data.len());
        for &b in &k {
            ipad.push(b ^ 0x36);
        }
        ipad.extend_from_slice(data);
        let inner = self.digest(&ipad);
        let mut opad = Vec::with_capacity(bl + inner.len());
        for &b in &k {
            opad.push(b ^ 0x5c);
        }
        opad.extend_from_slice(&inner);
        self.digest(&opad)
    }
}

fn tls12_prf(alg: HashAlg, secret: &[u8], label: &[u8], seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut combined = Vec::with_capacity(label.len() + seed.len());
    combined.extend_from_slice(label);
    combined.extend_from_slice(seed);
    let mut a = alg.hmac(secret, &combined);
    let mut out = Vec::with_capacity(out_len);
    while out.len() < out_len {
        let mut inp = Vec::with_capacity(a.len() + combined.len());
        inp.extend_from_slice(&a);
        inp.extend_from_slice(&combined);
        out.extend_from_slice(&alg.hmac(secret, &inp));
        a = alg.hmac(secret, &a);
    }
    out.truncate(out_len);
    out
}

fn hkdf_extract(alg: HashAlg, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    let zero_salt = vec![0u8; alg.len()];
    let s = if salt.is_empty() { &zero_salt } else { salt };
    alg.hmac(s, ikm)
}

fn hkdf_expand_label(
    alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    len: usize,
) -> Vec<u8> {
    let full_label_len = 6 + label.len();
    let mut info = Vec::with_capacity(2 + 1 + full_label_len + 1 + context.len() + 1);
    info.extend_from_slice(&(len as u16).to_be_bytes());
    info.push(full_label_len as u8);
    info.extend_from_slice(b"tls13 ");
    info.extend_from_slice(label);
    info.push(context.len() as u8);
    info.extend_from_slice(context);
    let mut out = Vec::with_capacity(len);
    let mut prev: Vec<u8> = Vec::new();
    let mut counter = 1u8;
    while out.len() < len {
        let mut msg = Vec::with_capacity(prev.len() + info.len() + 1);
        msg.extend_from_slice(&prev);
        msg.extend_from_slice(&info);
        msg.push(counter);
        prev = alg.hmac(secret, &msg);
        out.extend_from_slice(&prev);
        counter = counter.wrapping_add(1);
    }
    out.truncate(len);
    out
}

fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// AES-128 / AES-256 + GCM (FIPS 197 + NIST SP 800-38D)
// ---------------------------------------------------------------------------

const AES_SBOX: [u8; 256] = [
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

const AES_RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

struct AesKey {
    rounds: usize,
    rk: [[u8; 16]; 15],
}

impl AesKey {
    fn new(key: &[u8]) -> R<Self> {
        let (nk, nr) = match key.len() {
            16 => (4usize, 10usize),
            32 => (8usize, 14usize),
            _ => return Err("AES key must be 16 or 32 bytes".into()),
        };
        let total_words = 4 * (nr + 1);
        let mut w = [[0u8; 4]; 60];
        for i in 0..nk {
            w[i].copy_from_slice(&key[i * 4..i * 4 + 4]);
        }
        for i in nk..total_words {
            let mut t = w[i - 1];
            if i % nk == 0 {
                t = [
                    AES_SBOX[t[1] as usize],
                    AES_SBOX[t[2] as usize],
                    AES_SBOX[t[3] as usize],
                    AES_SBOX[t[0] as usize],
                ];
                t[0] ^= AES_RCON[i / nk - 1];
            } else if nk == 8 && i % nk == 4 {
                t = [
                    AES_SBOX[t[0] as usize],
                    AES_SBOX[t[1] as usize],
                    AES_SBOX[t[2] as usize],
                    AES_SBOX[t[3] as usize],
                ];
            }
            for j in 0..4 {
                w[i][j] = w[i - nk][j] ^ t[j];
            }
        }
        let mut rk = [[0u8; 16]; 15];
        for r in 0..=nr {
            for c in 0..4 {
                rk[r][c * 4..c * 4 + 4].copy_from_slice(&w[r * 4 + c]);
            }
        }
        Ok(Self { rounds: nr, rk })
    }

    fn xtime(x: u8) -> u8 {
        (x << 1) ^ if x & 0x80 != 0 { 0x1b } else { 0 }
    }

    fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..=self.rounds {
            for b in &mut s {
                *b = AES_SBOX[*b as usize];
            }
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
            if r < self.rounds {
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
    for data in [aad, ct] {
        for chunk in data.chunks(16) {
            let mut blk = [0u8; 16];
            blk[..chunk.len()].copy_from_slice(chunk);
            for i in 0..16 {
                y[i] ^= blk[i];
            }
            y = gf128_mul(y, h);
        }
    }
    let mut len_blk = [0u8; 16];
    len_blk[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    len_blk[8..].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
    for i in 0..16 {
        y[i] ^= len_blk[i];
    }
    gf128_mul(y, h)
}

fn aes_gcm_encrypt(key: &[u8], nonce: &[u8; 12], aad: &[u8], pt: &[u8]) -> R<Vec<u8>> {
    let aes = AesKey::new(key)?;
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s0 = aes.encrypt_block(&j0);
    let mut ct = Vec::with_capacity(pt.len() + 16);
    let mut ctr = 2u32;
    for chunk in pt.chunks(16) {
        let mut cb = j0;
        cb[12..16].copy_from_slice(&ctr.to_be_bytes());
        ctr = ctr.wrapping_add(1);
        let ks = aes.encrypt_block(&cb);
        for (i, &b) in chunk.iter().enumerate() {
            ct.push(b ^ ks[i]);
        }
    }
    let tag_ghash = ghash(h, aad, &ct);
    for i in 0..16 {
        ct.push(tag_ghash[i] ^ s0[i]);
    }
    Ok(ct)
}

fn aes_gcm_decrypt(key: &[u8], nonce: &[u8; 12], aad: &[u8], ct_and_tag: &[u8]) -> R<Vec<u8>> {
    if ct_and_tag.len() < 16 {
        return Err("AES-GCM ciphertext shorter than tag".into());
    }
    let (ct, tag) = ct_and_tag.split_at(ct_and_tag.len() - 16);
    let aes = AesKey::new(key)?;
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s0 = aes.encrypt_block(&j0);
    let tag_ghash = ghash(h, aad, ct);
    let mut expected = [0u8; 16];
    for i in 0..16 {
        expected[i] = tag_ghash[i] ^ s0[i];
    }
    if !ct_eq(&expected, tag) {
        return Err("AES-GCM authentication tag mismatch".into());
    }
    let mut pt = Vec::with_capacity(ct.len());
    let mut ctr = 2u32;
    for chunk in ct.chunks(16) {
        let mut cb = j0;
        cb[12..16].copy_from_slice(&ctr.to_be_bytes());
        ctr = ctr.wrapping_add(1);
        let ks = aes.encrypt_block(&cb);
        for (i, &b) in chunk.iter().enumerate() {
            pt.push(b ^ ks[i]);
        }
    }
    Ok(pt)
}

// ---------------------------------------------------------------------------
// ChaCha20-Poly1305 (RFC 8439)
// ---------------------------------------------------------------------------

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut st = [0u32; 16];
    st[0] = 0x61707865;
    st[1] = 0x3320646e;
    st[2] = 0x79622d32;
    st[3] = 0x6b206574;
    for i in 0..8 {
        st[4 + i] =
            u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    st[12] = counter;
    for i in 0..3 {
        st[13 + i] = u32::from_le_bytes([
            nonce[i * 4],
            nonce[i * 4 + 1],
            nonce[i * 4 + 2],
            nonce[i * 4 + 3],
        ]);
    }
    let mut w = st;
    #[inline]
    fn qr(w: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        w[a] = w[a].wrapping_add(w[b]);
        w[d] ^= w[a];
        w[d] = w[d].rotate_left(16);
        w[c] = w[c].wrapping_add(w[d]);
        w[b] ^= w[c];
        w[b] = w[b].rotate_left(12);
        w[a] = w[a].wrapping_add(w[b]);
        w[d] ^= w[a];
        w[d] = w[d].rotate_left(8);
        w[c] = w[c].wrapping_add(w[d]);
        w[b] ^= w[c];
        w[b] = w[b].rotate_left(7);
    }
    for _ in 0..10 {
        qr(&mut w, 0, 4, 8, 12);
        qr(&mut w, 1, 5, 9, 13);
        qr(&mut w, 2, 6, 10, 14);
        qr(&mut w, 3, 7, 11, 15);
        qr(&mut w, 0, 5, 10, 15);
        qr(&mut w, 1, 6, 11, 12);
        qr(&mut w, 2, 7, 8, 13);
        qr(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[i * 4..i * 4 + 4].copy_from_slice(&w[i].wrapping_add(st[i]).to_le_bytes());
    }
    out
}

fn poly1305_mac(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    // 26-bit limb Poly1305 modulo 2^130 - 5.
    let mut r_bytes = [0u8; 16];
    r_bytes.copy_from_slice(&key[..16]);
    r_bytes[3] &= 15;
    r_bytes[7] &= 15;
    r_bytes[11] &= 15;
    r_bytes[15] &= 15;
    r_bytes[4] &= 252;
    r_bytes[8] &= 252;
    r_bytes[12] &= 252;

    let r0 = (u32::from_le_bytes([r_bytes[0], r_bytes[1], r_bytes[2], r_bytes[3]])) & 0x3ffffff;
    let r1 =
        (u32::from_le_bytes([r_bytes[3], r_bytes[4], r_bytes[5], r_bytes[6]]) >> 2) & 0x3ffff03;
    let r2 =
        (u32::from_le_bytes([r_bytes[6], r_bytes[7], r_bytes[8], r_bytes[9]]) >> 4) & 0x3ffc0ff;
    let r3 =
        (u32::from_le_bytes([r_bytes[9], r_bytes[10], r_bytes[11], r_bytes[12]]) >> 6) & 0x3f03fff;
    let r4 =
        (u32::from_le_bytes([r_bytes[12], r_bytes[13], r_bytes[14], r_bytes[15]]) >> 8) & 0x00fffff;

    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u32, 0u32, 0u32, 0u32, 0u32);
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        h0 += u32::from_le_bytes([blk[0], blk[1], blk[2], blk[3]]) & 0x3ffffff;
        h1 += (u32::from_le_bytes([blk[3], blk[4], blk[5], blk[6]]) >> 2) & 0x3ffffff;
        h2 += (u32::from_le_bytes([blk[6], blk[7], blk[8], blk[9]]) >> 4) & 0x3ffffff;
        h3 += (u32::from_le_bytes([blk[9], blk[10], blk[11], blk[12]]) >> 6) & 0x3ffffff;
        h4 += (u32::from_le_bytes([blk[12], blk[13], blk[14], blk[15]]) >> 8)
            | (u32::from(blk[16]) << 24);

        let d0 = u64::from(h0) * u64::from(r0)
            + u64::from(h1) * u64::from(s4)
            + u64::from(h2) * u64::from(s3)
            + u64::from(h3) * u64::from(s2)
            + u64::from(h4) * u64::from(s1);
        let mut d1 = u64::from(h0) * u64::from(r1)
            + u64::from(h1) * u64::from(r0)
            + u64::from(h2) * u64::from(s4)
            + u64::from(h3) * u64::from(s3)
            + u64::from(h4) * u64::from(s2);
        let mut d2 = u64::from(h0) * u64::from(r2)
            + u64::from(h1) * u64::from(r1)
            + u64::from(h2) * u64::from(r0)
            + u64::from(h3) * u64::from(s4)
            + u64::from(h4) * u64::from(s3);
        let mut d3 = u64::from(h0) * u64::from(r3)
            + u64::from(h1) * u64::from(r2)
            + u64::from(h2) * u64::from(r1)
            + u64::from(h3) * u64::from(r0)
            + u64::from(h4) * u64::from(s4);
        let mut d4 = u64::from(h0) * u64::from(r4)
            + u64::from(h1) * u64::from(r3)
            + u64::from(h2) * u64::from(r2)
            + u64::from(h3) * u64::from(r1)
            + u64::from(h4) * u64::from(r0);

        let mut c = (d0 >> 26) as u32;
        h0 = (d0 as u32) & 0x3ffffff;
        d1 += u64::from(c);
        c = (d1 >> 26) as u32;
        h1 = (d1 as u32) & 0x3ffffff;
        d2 += u64::from(c);
        c = (d2 >> 26) as u32;
        h2 = (d2 as u32) & 0x3ffffff;
        d3 += u64::from(c);
        c = (d3 >> 26) as u32;
        h3 = (d3 as u32) & 0x3ffffff;
        d4 += u64::from(c);
        c = (d4 >> 26) as u32;
        h4 = (d4 as u32) & 0x3ffffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x3ffffff;
        h1 += c;
    }

    let mut c = h1 >> 26;
    h1 &= 0x3ffffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x3ffffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x3ffffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x3ffffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x3ffffff;
    h1 += c;

    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= 0x3ffffff;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= 0x3ffffff;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= 0x3ffffff;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= 0x3ffffff;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);

    let mask = (g4 >> 31).wrapping_sub(1);
    g0 &= mask;
    g1 &= mask;
    g2 &= mask;
    g3 &= mask;
    let g4m = g4 & mask;
    let nmask = !mask;
    h0 = (h0 & nmask) | g0;
    h1 = (h1 & nmask) | g1;
    h2 = (h2 & nmask) | g2;
    h3 = (h3 & nmask) | g3;
    h4 = (h4 & nmask) | g4m;

    let f0 = ((h0 | (h1 << 26)) as u64)
        + u64::from(u32::from_le_bytes([key[16], key[17], key[18], key[19]]));
    let f1 = (((h1 >> 6) | (h2 << 20)) as u64)
        + u64::from(u32::from_le_bytes([key[20], key[21], key[22], key[23]]))
        + (f0 >> 32);
    let f2 = (((h2 >> 12) | (h3 << 14)) as u64)
        + u64::from(u32::from_le_bytes([key[24], key[25], key[26], key[27]]))
        + (f1 >> 32);
    let f3 = (((h3 >> 18) | (h4 << 8)) as u64)
        + u64::from(u32::from_le_bytes([key[28], key[29], key[30], key[31]]))
        + (f2 >> 32);

    let mut tag = [0u8; 16];
    tag[0..4].copy_from_slice(&(f0 as u32).to_le_bytes());
    tag[4..8].copy_from_slice(&(f1 as u32).to_le_bytes());
    tag[8..12].copy_from_slice(&(f2 as u32).to_le_bytes());
    tag[12..16].copy_from_slice(&(f3 as u32).to_le_bytes());
    tag
}

fn poly1305_aead_input(aad: &[u8], ct: &[u8]) -> Vec<u8> {
    let aad_pad = (16 - (aad.len() % 16)) % 16;
    let ct_pad = (16 - (ct.len() % 16)) % 16;
    let mut mac_data = Vec::with_capacity(aad.len() + aad_pad + ct.len() + ct_pad + 16);
    mac_data.extend_from_slice(aad);
    mac_data.resize(mac_data.len() + aad_pad, 0);
    mac_data.extend_from_slice(ct);
    mac_data.resize(mac_data.len() + ct_pad, 0);
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    mac_data
}

fn chacha20_poly1305_encrypt(key: &[u8], nonce: &[u8; 12], aad: &[u8], pt: &[u8]) -> R<Vec<u8>> {
    let k: [u8; 32] = key
        .try_into()
        .map_err(|_| "ChaCha20 key must be 32 bytes".to_owned())?;
    let blk0 = chacha20_block(&k, 0, nonce);
    let mut poly_key = [0u8; 32];
    poly_key.copy_from_slice(&blk0[..32]);
    let mut ct = Vec::with_capacity(pt.len() + 16);
    let mut ctr = 1u32;
    for chunk in pt.chunks(64) {
        let ks = chacha20_block(&k, ctr, nonce);
        ctr = ctr.wrapping_add(1);
        for (i, &b) in chunk.iter().enumerate() {
            ct.push(b ^ ks[i]);
        }
    }
    let tag = poly1305_mac(&poly_key, &poly1305_aead_input(aad, &ct));
    ct.extend_from_slice(&tag);
    Ok(ct)
}

fn chacha20_poly1305_decrypt(
    key: &[u8],
    nonce: &[u8; 12],
    aad: &[u8],
    ct_and_tag: &[u8],
) -> R<Vec<u8>> {
    if ct_and_tag.len() < 16 {
        return Err("ChaCha20-Poly1305 ciphertext shorter than tag".into());
    }
    let k: [u8; 32] = key
        .try_into()
        .map_err(|_| "ChaCha20 key must be 32 bytes".to_owned())?;
    let (ct, tag) = ct_and_tag.split_at(ct_and_tag.len() - 16);
    let blk0 = chacha20_block(&k, 0, nonce);
    let mut poly_key = [0u8; 32];
    poly_key.copy_from_slice(&blk0[..32]);
    let expected = poly1305_mac(&poly_key, &poly1305_aead_input(aad, ct));
    if !ct_eq(&expected, tag) {
        return Err("ChaCha20-Poly1305 authentication tag mismatch".into());
    }
    let mut pt = Vec::with_capacity(ct.len());
    let mut ctr = 1u32;
    for chunk in ct.chunks(64) {
        let ks = chacha20_block(&k, ctr, nonce);
        ctr = ctr.wrapping_add(1);
        for (i, &b) in chunk.iter().enumerate() {
            pt.push(b ^ ks[i]);
        }
    }
    Ok(pt)
}

// ---------------------------------------------------------------------------
// Arbitrary-precision BigUint (little-endian base 2^32) for RSA, P-256, P-384
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct BigUint {
    limbs: Vec<u32>,
}

impl BigUint {
    fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    fn one() -> Self {
        Self { limbs: vec![1] }
    }

    fn from_u32(v: u32) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self { limbs: vec![v] }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    fn from_be_bytes(bytes: &[u8]) -> Self {
        let mut start = 0usize;
        while start < bytes.len() && bytes[start] == 0 {
            start += 1;
        }
        let sig = &bytes[start..];
        if sig.is_empty() {
            return Self::zero();
        }
        let mut limbs = Vec::with_capacity(sig.len().div_ceil(4));
        let mut idx = sig.len();
        while idx > 0 {
            let lo = idx.saturating_sub(4);
            let mut word = 0u32;
            for &b in &sig[lo..idx] {
                word = (word << 8) | u32::from(b);
            }
            limbs.push(word);
            idx = lo;
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    fn to_be_bytes_padded(&self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for (i, &w) in self.limbs.iter().enumerate() {
            let b = w.to_be_bytes();
            for j in 0..4 {
                let pos_from_end = i * 4 + (3 - j);
                if pos_from_end < len {
                    out[len - 1 - pos_from_end] = b[j];
                }
            }
        }
        out
    }

    fn bit_len(&self) -> usize {
        if self.limbs.is_empty() {
            return 0;
        }
        let top = *self.limbs.last().unwrap();
        (self.limbs.len() - 1) * 32 + (32 - top.leading_zeros() as usize)
    }

    fn bit(&self, idx: usize) -> bool {
        let limb = idx / 32;
        if limb >= self.limbs.len() {
            return false;
        }
        ((self.limbs[limb] >> (idx % 32)) & 1) != 0
    }

    fn cmp_val(&self, other: &Self) -> std::cmp::Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for (&a, &b) in self.limbs.iter().rev().zip(other.limbs.iter().rev()) {
            if a != b {
                return a.cmp(&b);
            }
        }
        std::cmp::Ordering::Equal
    }

    fn add(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u64;
        for i in 0..n {
            let a = u64::from(*self.limbs.get(i).unwrap_or(&0));
            let b = u64::from(*other.limbs.get(i).unwrap_or(&0));
            let sum = a + b + carry;
            out.push(sum as u32);
            carry = sum >> 32;
        }
        if carry != 0 {
            out.push(carry as u32);
        }
        let mut r = Self { limbs: out };
        r.trim();
        r
    }

    fn sub(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0i64;
        for i in 0..self.limbs.len() {
            let a = i64::from(self.limbs[i]);
            let b = i64::from(*other.limbs.get(i).unwrap_or(&0));
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u32);
        }
        let mut r = Self { limbs: out };
        r.trim();
        r
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u32; self.limbs.len() + other.limbs.len()];
        for i in 0..self.limbs.len() {
            let a = u64::from(self.limbs[i]);
            let mut carry = 0u64;
            for j in 0..other.limbs.len() {
                let prod = a * u64::from(other.limbs[j]) + u64::from(out[i + j]) + carry;
                out[i + j] = prod as u32;
                carry = prod >> 32;
            }
            out[i + other.limbs.len()] = out[i + other.limbs.len()].wrapping_add(carry as u32);
        }
        let mut r = Self { limbs: out };
        r.trim();
        r
    }

    #[allow(dead_code)]
    fn shl1(&mut self) {
        let mut carry = 0u32;
        for l in &mut self.limbs {
            let next = *l >> 31;
            *l = (*l << 1) | carry;
            carry = next;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    fn shifted_limb(&self, k: usize, word_shift: usize, bit_shift: usize) -> u32 {
        if k < word_shift {
            return 0;
        }
        let idx = k - word_shift;
        let lo = self.limbs.get(idx).copied().unwrap_or(0);
        if bit_shift == 0 {
            lo
        } else {
            let prev = if idx > 0 {
                self.limbs.get(idx - 1).copied().unwrap_or(0)
            } else {
                0
            };
            (lo << bit_shift) | (prev >> (32 - bit_shift))
        }
    }

    fn ge_shifted(&self, modulus: &Self, shift: usize) -> bool {
        let ws = shift / 32;
        let bs = shift % 32;
        let mod_top = ws + modulus.limbs.len() + usize::from(bs > 0);
        let top = self.limbs.len().max(mod_top);
        for k in (0..top).rev() {
            let a = self.limbs.get(k).copied().unwrap_or(0);
            let b = modulus.shifted_limb(k, ws, bs);
            if a != b {
                return a > b;
            }
        }
        true
    }

    fn sub_shifted_in_place(&mut self, modulus: &Self, shift: usize) {
        let ws = shift / 32;
        let bs = shift % 32;
        let mut borrow = 0i64;
        for k in ws..self.limbs.len() {
            let a = i64::from(self.limbs[k]);
            let b = i64::from(modulus.shifted_limb(k, ws, bs));
            let mut diff = a - b - borrow;
            if diff < 0 {
                diff += 1i64 << 32;
                borrow = 1;
            } else {
                borrow = 0;
            }
            self.limbs[k] = diff as u32;
        }
        self.trim();
    }

    fn rem(&self, modulus: &Self) -> Self {
        if modulus.is_zero() || self.cmp_val(modulus) == std::cmp::Ordering::Less {
            return self.clone();
        }
        let m_bits = modulus.bit_len();
        let mut r = self.clone();
        while r.cmp_val(modulus) != std::cmp::Ordering::Less {
            let r_bits = r.bit_len();
            let mut shift = r_bits.saturating_sub(m_bits);
            if !r.ge_shifted(modulus, shift) {
                if shift == 0 {
                    break;
                }
                shift -= 1;
            }
            r.sub_shifted_in_place(modulus, shift);
        }
        r
    }

    fn mod_add(&self, other: &Self, m: &Self) -> Self {
        let s = self.add(other);
        if s.cmp_val(m) != std::cmp::Ordering::Less {
            s.sub(m)
        } else {
            s
        }
    }

    fn mod_sub(&self, other: &Self, m: &Self) -> Self {
        if self.cmp_val(other) != std::cmp::Ordering::Less {
            self.sub(other)
        } else {
            self.add(m).sub(other)
        }
    }

    fn mod_mul(&self, other: &Self, m: &Self) -> Self {
        self.mul(other).rem(m)
    }

    fn mod_pow(&self, exp: &Self, m: &Self) -> Self {
        if m.limbs == [1] {
            return Self::zero();
        }
        let mut base = self.rem(m);
        let mut res = Self::one();
        let bits = exp.bit_len();
        for i in 0..bits {
            if exp.bit(i) {
                res = res.mod_mul(&base, m);
            }
            if i + 1 < bits {
                base = base.mod_mul(&base, m);
            }
        }
        res
    }

    /// Modular inverse for prime modulus `p` via Fermat's Little Theorem: a^(p-2) mod p.
    fn mod_inv_prime(&self, p: &Self) -> Self {
        let exp = p.sub(&Self::from_u32(2));
        self.mod_pow(&exp, p)
    }

    fn from_hex(hex: &str) -> Self {
        let clean: Vec<u8> = hex.bytes().filter(|b| b.is_ascii_hexdigit()).collect();
        let mut bytes = Vec::with_capacity(clean.len().div_ceil(2));
        let mut idx = 0usize;
        if clean.len() % 2 == 1 {
            bytes.push(hex_val(clean[0]));
            idx = 1;
        }
        while idx + 1 < clean.len() {
            bytes.push((hex_val(clean[idx]) << 4) | hex_val(clean[idx + 1]));
            idx += 2;
        }
        Self::from_be_bytes(&bytes)
    }
}

fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// X25519 (RFC 7748)
// ---------------------------------------------------------------------------

const MASK51: u64 = (1u64 << 51) - 1;

#[derive(Clone, Copy)]
struct Fe25519([u64; 5]);

impl Fe25519 {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    fn from_bytes(b: &[u8; 32]) -> Self {
        let load8 = |off: usize| -> u64 {
            u64::from_le_bytes([
                b[off],
                b[off + 1],
                b[off + 2],
                b[off + 3],
                b[off + 4],
                b[off + 5],
                b[off + 6],
                b[off + 7],
            ])
        };
        let l0 = load8(0) & MASK51;
        let l1 = (load8(6) >> 3) & MASK51;
        let l2 = (load8(12) >> 6) & MASK51;
        let l3 = (load8(19) >> 1) & MASK51;
        let l4 = (load8(24) >> 12) & MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    fn reduce_weak(mut l: [u64; 5]) -> Self {
        let mut c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        c = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c;
        c = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c;
        c = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c;
        c = l[4] >> 51;
        l[4] &= MASK51;
        l[0] += c * 19;
        c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        Self(l)
    }

    fn add(self, rhs: Self) -> Self {
        Self::reduce_weak([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        const TWO_P0: u64 = 2 * ((1u64 << 51) - 19);
        const TWO_P: u64 = 2 * ((1u64 << 51) - 1);
        Self::reduce_weak([
            self.0[0] + TWO_P0 - rhs.0[0],
            self.0[1] + TWO_P - rhs.0[1],
            self.0[2] + TWO_P - rhs.0[2],
            self.0[3] + TWO_P - rhs.0[3],
            self.0[4] + TWO_P - rhs.0[4],
        ])
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let a0 = u128::from(a[0]);
        let a1 = u128::from(a[1]);
        let a2 = u128::from(a[2]);
        let a3 = u128::from(a[3]);
        let a4 = u128::from(a[4]);
        let b0 = u128::from(b[0]);
        let b1 = u128::from(b[1]);
        let b2 = u128::from(b[2]);
        let b3 = u128::from(b[3]);
        let b4 = u128::from(b[4]);
        let b1_19 = b1 * 19;
        let b2_19 = b2 * 19;
        let b3_19 = b3 * 19;
        let b4_19 = b4 * 19;

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let m = u128::from(MASK51);
        t1 += t0 >> 51;
        t0 &= m;
        t2 += t1 >> 51;
        t1 &= m;
        t3 += t2 >> 51;
        t2 &= m;
        t4 += t3 >> 51;
        t3 &= m;
        t0 += (t4 >> 51) * 19;
        t4 &= m;
        t1 += t0 >> 51;
        t0 &= m;
        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn inv(self) -> Self {
        // a^(p-2) where p-2 = 2^255 - 21
        let mut res = Self::ONE;
        let mut base = self;
        // bits 0..255 of 2^255 - 21: all 1s except bits 1, 2, 4 (since 21 = 16+4+1 -> 2^255 - 21 = ...111111101011)
        for bit in 0..255usize {
            let set = !matches!(bit, 2 | 4);
            if set {
                res = res.mul(base);
            }
            if bit + 1 < 255 {
                base = base.sq();
            }
        }
        res
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut l = Self::reduce_weak(self.0).0;
        let mut c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        c = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c;
        c = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c;
        c = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c;
        c = l[4] >> 51;
        l[4] &= MASK51;
        l[0] += c * 19;
        c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        // Canonical subtraction if >= 2^255 - 19
        let mut q = (l[0] + 19) >> 51;
        q = (l[1] + q) >> 51;
        q = (l[2] + q) >> 51;
        q = (l[3] + q) >> 51;
        q = (l[4] + q) >> 51;
        l[0] += 19 * q;
        let mut c = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c;
        c = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c;
        c = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c;
        c = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c;
        l[4] &= MASK51;

        let mut out = [0u8; 32];
        let mut acc: u128 = 0;
        let mut bits = 0u32;
        let mut pos = 0usize;
        for &limb in &l {
            acc |= u128::from(limb) << bits;
            bits += 51;
            while bits >= 8 && pos < 32 {
                out[pos] = (acc & 0xff) as u8;
                acc >>= 8;
                bits -= 8;
                pos += 1;
            }
        }
        if pos < 32 {
            out[pos] = (acc & 0xff) as u8;
        }
        out
    }
}

fn x25519(scalar: &[u8; 32], u_in: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let mut u = *u_in;
    u[31] &= 127;
    let x_1 = Fe25519::from_bytes(&u);

    let mut x_2 = Fe25519::ONE;
    let mut z_2 = Fe25519::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe25519::ONE;
    let a24 = Fe25519([121665, 0, 0, 0, 0]);

    let mut swap = false;
    for t in (0..255).rev() {
        let k_t = ((k[t / 8] >> (t % 8)) & 1) != 0;
        if swap ^ k_t {
            std::mem::swap(&mut x_2, &mut x_3);
            std::mem::swap(&mut z_2, &mut z_3);
        }
        swap = k_t;
        let a = x_2.add(z_2);
        let aa = a.sq();
        let b = x_2.sub(z_2);
        let bb = b.sq();
        let e = aa.sub(bb);
        let c = x_3.add(z_3);
        let d = x_3.sub(z_3);
        let da = d.mul(a);
        let cb = c.mul(b);
        let da_plus_cb = da.add(cb);
        let da_minus_cb = da.sub(cb);
        x_3 = da_plus_cb.sq();
        z_3 = x_1.mul(da_minus_cb.sq());
        x_2 = aa.mul(bb);
        z_2 = e.mul(aa.add(a24.mul(e)));
    }
    if swap {
        std::mem::swap(&mut x_2, &mut x_3);
        std::mem::swap(&mut z_2, &mut z_3);
    }
    x_2.mul(z_2.inv()).to_bytes()
}

// Fast zero-allocation NIST P-256 field & Jacobian point arithmetic
#[derive(Clone, Copy, PartialEq, Eq)]
struct Fp256([u32; 8]); // little-endian 32-bit limbs

impl Fp256 {
    const P: [u32; 8] = [
        0xffff_ffff,
        0xffff_ffff,
        0xffff_ffff,
        0x0000_0000,
        0x0000_0000,
        0x0000_0000,
        0x0000_0001,
        0xffff_ffff,
    ];
    const ZERO: Self = Self([0; 8]);
    const ONE: Self = Self([1, 0, 0, 0, 0, 0, 0, 0]);

    fn from_biguint(b: &BigUint) -> Self {
        let mut out = [0u32; 8];
        for i in 0..8 {
            out[i] = b.limbs.get(i).copied().unwrap_or(0);
        }
        Self(out)
    }

    fn to_biguint(self) -> BigUint {
        let mut r = BigUint {
            limbs: self.0.to_vec(),
        };
        r.trim();
        r
    }

    fn is_zero(self) -> bool {
        self.0 == [0; 8]
    }

    fn ge_p(l: &[u32; 8]) -> bool {
        for i in (0..8).rev() {
            if l[i] != Self::P[i] {
                return l[i] > Self::P[i];
            }
        }
        true
    }

    fn sub_p(l: &mut [u32; 8]) {
        let mut borrow = 0i64;
        for i in 0..8 {
            let d = i64::from(l[i]) - i64::from(Self::P[i]) - borrow;
            if d < 0 {
                l[i] = (d + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                l[i] = d as u32;
                borrow = 0;
            }
        }
    }

    fn add_p(l: &mut [u32; 8]) {
        let mut carry = 0u64;
        for i in 0..8 {
            let s = u64::from(l[i]) + u64::from(Self::P[i]) + carry;
            l[i] = s as u32;
            carry = s >> 32;
        }
    }

    fn add(self, rhs: Self) -> Self {
        let mut out = [0u32; 8];
        let mut carry = 0u64;
        for i in 0..8 {
            let s = u64::from(self.0[i]) + u64::from(rhs.0[i]) + carry;
            out[i] = s as u32;
            carry = s >> 32;
        }
        if carry != 0 || Self::ge_p(&out) {
            Self::sub_p(&mut out);
        }
        Self(out)
    }

    fn sub(self, rhs: Self) -> Self {
        let mut out = [0u32; 8];
        let mut borrow = 0i64;
        for i in 0..8 {
            let d = i64::from(self.0[i]) - i64::from(rhs.0[i]) - borrow;
            if d < 0 {
                out[i] = (d + (1i64 << 32)) as u32;
                borrow = 1;
            } else {
                out[i] = d as u32;
                borrow = 0;
            }
        }
        if borrow != 0 {
            Self::add_p(&mut out);
        }
        Self(out)
    }

    fn mul(self, rhs: Self) -> Self {
        let mut prod = [0u64; 16];
        for i in 0..8 {
            let a = u64::from(self.0[i]);
            let mut carry = 0u64;
            for j in 0..8 {
                let v = a * u64::from(rhs.0[j]) + prod[i + j] + carry;
                prod[i + j] = v & 0xffff_ffff;
                carry = v >> 32;
            }
            prod[i + 8] += carry;
        }
        let mut c = [0i64; 16];
        let mut carry = 0u64;
        for i in 0..16 {
            let v = prod[i] + carry;
            c[i] = (v & 0xffff_ffff) as i64;
            carry = v >> 32;
        }
        // Exact Solinas reduction mod p = 2^256 - 2^224 + 2^192 + 2^96 - 1
        let mut acc = [
            c[0] + c[8] + c[9] - c[11] - c[12] - c[13] - c[14],
            c[1] + c[9] + c[10] - c[12] - c[13] - c[14] - c[15],
            c[2] + c[10] + c[11] - c[13] - c[14] - c[15],
            c[3] - c[8] - c[9] + 2 * c[11] + 2 * c[12] + c[13] - c[15],
            c[4] - c[9] - c[10] + 2 * c[12] + 2 * c[13] + c[14],
            c[5] - c[10] - c[11] + 2 * c[13] + 2 * c[14] + c[15],
            c[6] - c[8] - c[9] + c[13] + 3 * c[14] + 2 * c[15],
            c[7] + c[8] - c[10] - c[11] - c[12] - c[13] + 3 * c[15],
        ];
        let mut out = [0u32; 8];
        for _ in 0..2 {
            let mut cy = 0i64;
            for i in 0..8 {
                let v = acc[i] + cy;
                out[i] = (v & 0xffff_ffff) as u32;
                cy = v >> 32;
                acc[i] = i64::from(out[i]);
            }
            if cy == 0 {
                break;
            }
            // cy * 2^256 ≡ cy * (2^224 - 2^192 - 2^96 + 1) mod p
            acc[0] += cy;
            acc[3] -= cy;
            acc[6] -= cy;
            acc[7] += cy;
        }
        // Final carry normalize
        let mut cy = 0i64;
        for i in 0..8 {
            let v = acc[i] + cy;
            out[i] = (v & 0xffff_ffff) as u32;
            cy = v >> 32;
        }
        while cy < 0 {
            Self::add_p(&mut out);
            cy += 1;
        }
        while cy > 0 {
            Self::sub_p(&mut out);
            cy -= 1;
        }
        if Self::ge_p(&out) {
            Self::sub_p(&mut out);
        }
        Self(out)
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn inv(self) -> Self {
        // p - 2 = ffffffff00000001000000000000000000000000fffffffffffffffffffffffd
        const EXP: [u32; 8] = [
            0xffff_fffd,
            0xffff_ffff,
            0xffff_ffff,
            0x0000_0000,
            0x0000_0000,
            0x0000_0000,
            0x0000_0001,
            0xffff_ffff,
        ];
        let mut res = Self::ONE;
        let mut base = self;
        for w in 0..8 {
            for b in 0..32 {
                if ((EXP[w] >> b) & 1) != 0 {
                    res = res.mul(base);
                }
                if !(w == 7 && b == 31) {
                    base = base.sq();
                }
            }
        }
        res
    }
}

fn p256_jac_double(p1: (Fp256, Fp256, Fp256)) -> (Fp256, Fp256, Fp256) {
    let (x1, y1, z1) = p1;
    if z1.is_zero() || y1.is_zero() {
        return (Fp256::ZERO, Fp256::ONE, Fp256::ZERO);
    }
    let delta = z1.sq();
    let gamma = y1.sq();
    let beta = x1.mul(gamma);
    let t = x1.sub(delta).mul(x1.add(delta));
    let alpha = t.add(t).add(t);
    let two_beta = beta.add(beta);
    let four_beta = two_beta.add(two_beta);
    let eight_beta = four_beta.add(four_beta);
    let x3 = alpha.sq().sub(eight_beta);
    let z3 = y1.add(z1).sq().sub(gamma).sub(delta);
    let gamma2 = gamma.sq();
    let g2 = gamma2.add(gamma2);
    let g4 = g2.add(g2);
    let g8 = g4.add(g4);
    let y3 = alpha.mul(four_beta.sub(x3)).sub(g8);
    (x3, y3, z3)
}

fn p256_jac_add(p1: (Fp256, Fp256, Fp256), p2: (Fp256, Fp256, Fp256)) -> (Fp256, Fp256, Fp256) {
    if p1.2.is_zero() {
        return p2;
    }
    if p2.2.is_zero() {
        return p1;
    }
    let z1z1 = p1.2.sq();
    let z2z2 = p2.2.sq();
    let u1 = p1.0.mul(z2z2);
    let u2 = p2.0.mul(z1z1);
    let s1 = p1.1.mul(p2.2).mul(z2z2);
    let s2 = p2.1.mul(p1.2).mul(z1z1);
    if u1 == u2 {
        if s1 == s2 {
            return p256_jac_double(p1);
        }
        return (Fp256::ZERO, Fp256::ONE, Fp256::ZERO);
    }
    let h = u2.sub(u1);
    let two_h = h.add(h);
    let i_val = two_h.sq();
    let j = h.mul(i_val);
    let s_diff = s2.sub(s1);
    let r = s_diff.add(s_diff);
    let v = u1.mul(i_val);
    let x3 = r.sq().sub(j).sub(v.add(v));
    let s1j = s1.mul(j);
    let y3 = r.mul(v.sub(x3)).sub(s1j.add(s1j));
    let z3 = p1.2.add(p2.2).sq().sub(z1z1).sub(z2z2).mul(h);
    (x3, y3, z3)
}

fn p256_fast_scalar_mul(k: &BigUint, pt: &EcPoint) -> EcPoint {
    if pt.inf || k.is_zero() {
        return EcPoint {
            x: BigUint::zero(),
            y: BigUint::zero(),
            inf: true,
        };
    }
    let mut res = (Fp256::ZERO, Fp256::ONE, Fp256::ZERO);
    let mut cur = (
        Fp256::from_biguint(&pt.x),
        Fp256::from_biguint(&pt.y),
        Fp256::ONE,
    );
    let bits = k.bit_len();
    for i in 0..bits {
        if k.bit(i) {
            res = p256_jac_add(res, cur);
        }
        if i + 1 < bits {
            cur = p256_jac_double(cur);
        }
    }
    if res.2.is_zero() {
        return EcPoint {
            x: BigUint::zero(),
            y: BigUint::zero(),
            inf: true,
        };
    }
    let zi = res.2.inv();
    let zi2 = zi.sq();
    let zi3 = zi2.mul(zi);
    EcPoint {
        x: res.0.mul(zi2).to_biguint(),
        y: res.1.mul(zi3).to_biguint(),
        inf: false,
    }
}

fn x25519_public(scalar: &[u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519(scalar, &base)
}

// ---------------------------------------------------------------------------
// Short Weierstrass Prime Curves (NIST P-256 & NIST P-384) — ECDHE & ECDSA
// ---------------------------------------------------------------------------

struct EcCurve {
    p: BigUint,
    n: BigUint,
    b: BigUint,
    gx: BigUint,
    gy: BigUint,
    coord_len: usize,
}

#[derive(Clone, Debug)]
struct EcPoint {
    x: BigUint,
    y: BigUint,
    inf: bool,
}

impl EcCurve {
    fn p256() -> Self {
        Self {
            p: BigUint::from_hex(
                "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",
            ),
            n: BigUint::from_hex(
                "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
            ),
            b: BigUint::from_hex(
                "5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
            ),
            gx: BigUint::from_hex(
                "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296",
            ),
            gy: BigUint::from_hex(
                "4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5",
            ),
            coord_len: 32,
        }
    }

    fn p384() -> Self {
        Self {
            p: BigUint::from_hex(
                "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff",
            ),
            n: BigUint::from_hex(
                "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
            ),
            b: BigUint::from_hex(
                "b3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef",
            ),
            gx: BigUint::from_hex(
                "aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7",
            ),
            gy: BigUint::from_hex(
                "3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f",
            ),
            coord_len: 48,
        }
    }

    fn inf() -> EcPoint {
        EcPoint {
            x: BigUint::zero(),
            y: BigUint::zero(),
            inf: true,
        }
    }

    fn generator(&self) -> EcPoint {
        EcPoint {
            x: self.gx.clone(),
            y: self.gy.clone(),
            inf: false,
        }
    }

    fn parse_uncompressed(&self, bytes: &[u8]) -> R<EcPoint> {
        if bytes.len() != 1 + 2 * self.coord_len || bytes[0] != 0x04 {
            return Err("Invalid uncompressed EC point".into());
        }
        let x = BigUint::from_be_bytes(&bytes[1..1 + self.coord_len]);
        let y = BigUint::from_be_bytes(&bytes[1 + self.coord_len..]);
        if x.cmp_val(&self.p) != std::cmp::Ordering::Less
            || y.cmp_val(&self.p) != std::cmp::Ordering::Less
        {
            return Err("EC point coordinates out of field range".into());
        }
        // Verify y^2 == x^3 - 3x + b (mod p)
        let lhs = y.mod_mul(&y, &self.p);
        let x2 = x.mod_mul(&x, &self.p);
        let x3 = x2.mod_mul(&x, &self.p);
        let three_x = x.mod_mul(&BigUint::from_u32(3), &self.p);
        let rhs = x3.mod_sub(&three_x, &self.p).mod_add(&self.b, &self.p);
        if lhs != rhs {
            return Err("EC point is not on curve".into());
        }
        Ok(EcPoint { x, y, inf: false })
    }

    fn encode_uncompressed(&self, pt: &EcPoint) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 2 * self.coord_len);
        out.push(0x04);
        out.extend_from_slice(&pt.x.to_be_bytes_padded(self.coord_len));
        out.extend_from_slice(&pt.y.to_be_bytes_padded(self.coord_len));
        out
    }

    fn double(&self, pt: &EcPoint) -> EcPoint {
        if pt.inf || pt.y.is_zero() {
            return Self::inf();
        }
        let p = &self.p;
        let x2 = pt.x.mod_mul(&pt.x, p);
        let num = x2
            .mod_mul(&BigUint::from_u32(3), p)
            .mod_sub(&BigUint::from_u32(3), p);
        let den = pt.y.mod_add(&pt.y, p);
        let lam = num.mod_mul(&den.mod_inv_prime(p), p);
        let x3 = lam.mod_mul(&lam, p).mod_sub(&pt.x, p).mod_sub(&pt.x, p);
        let y3 = lam.mod_mul(&pt.x.mod_sub(&x3, p), p).mod_sub(&pt.y, p);
        EcPoint {
            x: x3,
            y: y3,
            inf: false,
        }
    }

    fn add(&self, a: &EcPoint, b: &EcPoint) -> EcPoint {
        if a.inf {
            return b.clone();
        }
        if b.inf {
            return a.clone();
        }
        let p = &self.p;
        if a.x == b.x {
            if a.y == b.y {
                return self.double(a);
            }
            return Self::inf();
        }
        let num = b.y.mod_sub(&a.y, p);
        let den = b.x.mod_sub(&a.x, p);
        let lam = num.mod_mul(&den.mod_inv_prime(p), p);
        let x3 = lam.mod_mul(&lam, p).mod_sub(&a.x, p).mod_sub(&b.x, p);
        let y3 = lam.mod_mul(&a.x.mod_sub(&x3, p), p).mod_sub(&a.y, p);
        EcPoint {
            x: x3,
            y: y3,
            inf: false,
        }
    }

    fn jac_double(&self, x1: &BigUint, y1: &BigUint, z1: &BigUint) -> (BigUint, BigUint, BigUint) {
        if z1.is_zero() || y1.is_zero() {
            return (BigUint::zero(), BigUint::one(), BigUint::zero());
        }
        let p = &self.p;
        // dbl-2001-b for short Weierstrass curves with a = -3 (P-256, P-384)
        let delta = z1.mod_mul(z1, p);
        let gamma = y1.mod_mul(y1, p);
        let beta = x1.mod_mul(&gamma, p);
        let x_minus_d = x1.mod_sub(&delta, p);
        let x_plus_d = x1.mod_add(&delta, p);
        let t = x_minus_d.mod_mul(&x_plus_d, p);
        let alpha = t.mod_add(&t, p).mod_add(&t, p);
        let two_beta = beta.mod_add(&beta, p);
        let four_beta = two_beta.mod_add(&two_beta, p);
        let eight_beta = four_beta.mod_add(&four_beta, p);
        let x3 = alpha.mod_mul(&alpha, p).mod_sub(&eight_beta, p);
        let y_plus_z = y1.mod_add(z1, p);
        let z3 = y_plus_z
            .mod_mul(&y_plus_z, p)
            .mod_sub(&gamma, p)
            .mod_sub(&delta, p);
        let gamma2 = gamma.mod_mul(&gamma, p);
        let g2 = gamma2.mod_add(&gamma2, p);
        let g4 = g2.mod_add(&g2, p);
        let g8 = g4.mod_add(&g4, p);
        let y3 = alpha.mod_mul(&four_beta.mod_sub(&x3, p), p).mod_sub(&g8, p);
        (x3, y3, z3)
    }

    fn jac_add(
        &self,
        p1: &(BigUint, BigUint, BigUint),
        p2: &(BigUint, BigUint, BigUint),
    ) -> (BigUint, BigUint, BigUint) {
        if p1.2.is_zero() {
            return p2.clone();
        }
        if p2.2.is_zero() {
            return p1.clone();
        }
        let p = &self.p;
        let z1z1 = p1.2.mod_mul(&p1.2, p);
        let z2z2 = p2.2.mod_mul(&p2.2, p);
        let u1 = p1.0.mod_mul(&z2z2, p);
        let u2 = p2.0.mod_mul(&z1z1, p);
        let s1 = p1.1.mod_mul(&p2.2, p).mod_mul(&z2z2, p);
        let s2 = p2.1.mod_mul(&p1.2, p).mod_mul(&z1z1, p);
        if u1 == u2 {
            if s1 == s2 {
                return self.jac_double(&p1.0, &p1.1, &p1.2);
            }
            return (BigUint::zero(), BigUint::one(), BigUint::zero());
        }
        let h = u2.mod_sub(&u1, p);
        let two_h = h.mod_add(&h, p);
        let i_val = two_h.mod_mul(&two_h, p);
        let j = h.mod_mul(&i_val, p);
        let s_diff = s2.mod_sub(&s1, p);
        let r = s_diff.mod_add(&s_diff, p);
        let v = u1.mod_mul(&i_val, p);
        let two_v = v.mod_add(&v, p);
        let x3 = r.mod_mul(&r, p).mod_sub(&j, p).mod_sub(&two_v, p);
        let s1j = s1.mod_mul(&j, p);
        let two_s1j = s1j.mod_add(&s1j, p);
        let y3 = r.mod_mul(&v.mod_sub(&x3, p), p).mod_sub(&two_s1j, p);
        let z1_plus_z2 = p1.2.mod_add(&p2.2, p);
        let z3 = z1_plus_z2
            .mod_mul(&z1_plus_z2, p)
            .mod_sub(&z1z1, p)
            .mod_sub(&z2z2, p)
            .mod_mul(&h, p);
        (x3, y3, z3)
    }

    fn jac_to_affine(&self, jac: &(BigUint, BigUint, BigUint)) -> EcPoint {
        if jac.2.is_zero() {
            return Self::inf();
        }
        let p = &self.p;
        let z_inv = jac.2.mod_inv_prime(p);
        let z_inv2 = z_inv.mod_mul(&z_inv, p);
        let z_inv3 = z_inv2.mod_mul(&z_inv, p);
        EcPoint {
            x: jac.0.mod_mul(&z_inv2, p),
            y: jac.1.mod_mul(&z_inv3, p),
            inf: false,
        }
    }

    fn scalar_mul(&self, k: &BigUint, pt: &EcPoint) -> EcPoint {
        if self.coord_len == 32 {
            return p256_fast_scalar_mul(k, pt);
        }
        if pt.inf || k.is_zero() {
            return Self::inf();
        }
        let mut res = (BigUint::zero(), BigUint::one(), BigUint::zero());
        let mut cur = (pt.x.clone(), pt.y.clone(), BigUint::one());
        let bits = k.bit_len();
        for i in 0..bits {
            if k.bit(i) {
                res = self.jac_add(&res, &cur);
            }
            if i + 1 < bits {
                cur = self.jac_double(&cur.0, &cur.1, &cur.2);
            }
        }
        self.jac_to_affine(&res)
    }

    fn verify_ecdsa_der(&self, pubkey_uncompressed: &[u8], hash: &[u8], sig_der: &[u8]) -> R<()> {
        let q = self.parse_uncompressed(pubkey_uncompressed)?;
        let (r_bytes, s_bytes) = parse_ecdsa_sig_der(sig_der)?;
        let r = BigUint::from_be_bytes(&r_bytes);
        let s = BigUint::from_be_bytes(&s_bytes);
        if r.is_zero()
            || s.is_zero()
            || r.cmp_val(&self.n) != std::cmp::Ordering::Less
            || s.cmp_val(&self.n) != std::cmp::Ordering::Less
        {
            return Err("ECDSA signature scalars out of range".into());
        }
        let z_slice = &hash[..hash.len().min(self.coord_len)];
        let z = BigUint::from_be_bytes(z_slice);
        let w = s.mod_inv_prime(&self.n);
        let u1 = z.mod_mul(&w, &self.n);
        let u2 = r.mod_mul(&w, &self.n);
        let p1 = self.scalar_mul(&u1, &self.generator());
        let p2 = self.scalar_mul(&u2, &q);
        let pt = self.add(&p1, &p2);
        if pt.inf {
            return Err("ECDSA verification reached point at infinity".into());
        }
        if pt.x.rem(&self.n) != r {
            return Err("ECDSA signature verification failed".into());
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// RSA PKCS#1 v1.5 and RSA-PSS Verification (RFC 8017)
// ---------------------------------------------------------------------------

fn verify_rsa_pkcs1_v15(
    n_bytes: &[u8],
    e_bytes: &[u8],
    hash_alg: HashAlg,
    digest: &[u8],
    sig: &[u8],
) -> R<()> {
    let n = BigUint::from_be_bytes(n_bytes);
    let e = BigUint::from_be_bytes(e_bytes);
    let k = (n.bit_len() + 7) / 8;
    if k < 64 || sig.len() != k {
        return Err("RSA signature length mismatch".into());
    }
    let s = BigUint::from_be_bytes(sig);
    if s.cmp_val(&n) != std::cmp::Ordering::Less {
        return Err("RSA signature integer out of range".into());
    }
    let em = s.mod_pow(&e, &n).to_be_bytes_padded(k);
    // DigestInfo prefixes per RFC 8017 §9.2
    let prefix: &[u8] = match hash_alg {
        HashAlg::Sha256 => &[
            0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
            0x01, 0x05, 0x00, 0x04, 0x20,
        ],
        HashAlg::Sha384 => &[
            0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
            0x02, 0x05, 0x00, 0x04, 0x30,
        ],
        HashAlg::Sha512 => &[
            0x30, 0x51, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02,
            0x03, 0x05, 0x00, 0x04, 0x40,
        ],
    };
    let t_len = prefix.len() + digest.len();
    if k < t_len + 11 {
        return Err("RSA modulus too small".into());
    }
    let mut expected = Vec::with_capacity(k);
    expected.push(0x00);
    expected.push(0x01);
    expected.resize(k - t_len - 1, 0xff);
    expected.push(0x00);
    expected.extend_from_slice(prefix);
    expected.extend_from_slice(digest);
    if !ct_eq(&em, &expected) {
        return Err("RSA PKCS#1 v1.5 signature verification failed".into());
    }
    Ok(())
}

fn mgf1(alg: HashAlg, seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut counter = 0u32;
    while out.len() < out_len {
        let mut inp = Vec::with_capacity(seed.len() + 4);
        inp.extend_from_slice(seed);
        inp.extend_from_slice(&counter.to_be_bytes());
        out.extend_from_slice(&alg.digest(&inp));
        counter = counter.wrapping_add(1);
    }
    out.truncate(out_len);
    out
}

fn verify_rsa_pss(
    n_bytes: &[u8],
    e_bytes: &[u8],
    hash_alg: HashAlg,
    digest: &[u8],
    sig: &[u8],
) -> R<()> {
    let n = BigUint::from_be_bytes(n_bytes);
    let e = BigUint::from_be_bytes(e_bytes);
    let mod_bits = n.bit_len();
    let k = (mod_bits + 7) / 8;
    if k < 64 || sig.len() != k {
        return Err("RSA-PSS signature length mismatch".into());
    }
    let s = BigUint::from_be_bytes(sig);
    if s.cmp_val(&n) != std::cmp::Ordering::Less {
        return Err("RSA-PSS signature integer out of range".into());
    }
    let em_bits = mod_bits.saturating_sub(1);
    let em_len = (em_bits + 7) / 8;
    let m_bytes = s.mod_pow(&e, &n).to_be_bytes_padded(k);
    let em = if em_len < k {
        if m_bytes[0] != 0 {
            return Err("RSA-PSS leading byte non-zero".into());
        }
        &m_bytes[k - em_len..]
    } else {
        &m_bytes[..]
    };
    let h_len = hash_alg.len();
    if em.len() < h_len + 2 || *em.last().unwrap() != 0xbc {
        return Err("RSA-PSS trailer mismatch".into());
    }
    let masked_db = &em[..em.len() - h_len - 1];
    let h = &em[em.len() - h_len - 1..em.len() - 1];
    let unused_bits = 8 * em_len - em_bits;
    if unused_bits > 0 && (masked_db[0] >> (8 - unused_bits)) != 0 {
        return Err("RSA-PSS unused top bits non-zero".into());
    }
    let mask = mgf1(hash_alg, h, masked_db.len());
    let mut db: Vec<u8> = masked_db
        .iter()
        .zip(mask.iter())
        .map(|(&a, &b)| a ^ b)
        .collect();
    if unused_bits > 0 {
        db[0] &= 0xffu8 >> unused_bits;
    }
    let mut sep_idx = 0usize;
    while sep_idx < db.len() && db[sep_idx] == 0 {
        sep_idx += 1;
    }
    if sep_idx >= db.len() || db[sep_idx] != 0x01 {
        return Err("RSA-PSS padding separator missing".into());
    }
    let salt = &db[sep_idx + 1..];
    let mut m_prime = Vec::with_capacity(8 + h_len + salt.len());
    m_prime.extend_from_slice(&[0u8; 8]);
    m_prime.extend_from_slice(digest);
    m_prime.extend_from_slice(salt);
    let h_prime = hash_alg.digest(&m_prime);
    if !ct_eq(&h_prime, h) {
        return Err("RSA-PSS signature verification failed".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ASN.1 DER Parser & X.509v3 Certificate Verification
// ---------------------------------------------------------------------------

struct DerElement<'a> {
    tag: u8,
    content: &'a [u8],
    raw: &'a [u8],
}

fn read_der(input: &[u8]) -> R<(DerElement<'_>, &[u8])> {
    if input.len() < 2 {
        return Err("Truncated DER element".into());
    }
    let tag = input[0];
    let (len, hdr_len) = if input[1] & 0x80 == 0 {
        (usize::from(input[1]), 2usize)
    } else {
        let n = usize::from(input[1] & 0x7f);
        if n == 0 || n > 4 || 2 + n > input.len() {
            return Err("Invalid DER length".into());
        }
        let mut l = 0usize;
        for i in 0..n {
            l = (l << 8) | usize::from(input[2 + i]);
        }
        (l, 2 + n)
    };
    if hdr_len + len > input.len() {
        return Err("DER element exceeds buffer".into());
    }
    Ok((
        DerElement {
            tag,
            content: &input[hdr_len..hdr_len + len],
            raw: &input[..hdr_len + len],
        },
        &input[hdr_len + len..],
    ))
}

fn parse_ecdsa_sig_der(sig: &[u8]) -> R<(Vec<u8>, Vec<u8>)> {
    let (seq, rest) = read_der(sig)?;
    if seq.tag != 0x30 || !rest.is_empty() {
        return Err("ECDSA signature is not a DER SEQUENCE".into());
    }
    let (r_el, rem) = read_der(seq.content)?;
    let (s_el, rem2) = read_der(rem)?;
    if r_el.tag != 0x02 || s_el.tag != 0x02 || !rem2.is_empty() {
        return Err("ECDSA signature does not hold two INTEGERs".into());
    }
    Ok((
        r_el.content
            .iter()
            .skip_while(|&&b| b == 0)
            .copied()
            .collect(),
        s_el.content
            .iter()
            .skip_while(|&&b| b == 0)
            .copied()
            .collect(),
    ))
}

#[derive(Clone, Debug)]
enum PublicKey {
    Rsa { n: Vec<u8>, e: Vec<u8> },
    EcP256(Vec<u8>),
    EcP384(Vec<u8>),
}

#[derive(Clone, Copy, Debug)]
enum CertSigAlg {
    RsaPkcs1(HashAlg),
    RsaPss(HashAlg),
    Ecdsa(HashAlg),
}

#[derive(Clone, Debug)]
struct X509Cert {
    tbs_raw: Vec<u8>,
    sig_alg: CertSigAlg,
    signature: Vec<u8>,
    issuer_raw: Vec<u8>,
    subject_raw: Vec<u8>,
    subject_cn: Option<String>,
    not_before_epoch: i64,
    not_after_epoch: i64,
    pubkey: PublicKey,
    san_dns: Vec<String>,
    san_ips: Vec<IpAddr>,
    is_ca: bool,
    der: Vec<u8>,
}

// Common OIDs (DER value bytes)
const OID_RSA_ENCRYPTION: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01];
const OID_RSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0b];
const OID_RSA_SHA384: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0c];
const OID_RSA_SHA512: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0d];
const OID_RSA_PSS: &[u8] = &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x0a];
const OID_EC_PUBLIC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const OID_PRIME256V1: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const OID_SECP384R1: &[u8] = &[0x2b, 0x81, 0x04, 0x00, 0x22];
const OID_ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const OID_ECDSA_SHA384: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x03];
const OID_SHA256: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01];
const OID_SHA384: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02];
const OID_SHA512: &[u8] = &[0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03];
const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
const OID_EXT_SAN: &[u8] = &[0x55, 0x1d, 0x11];
const OID_EXT_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1d, 0x13];

fn parse_sig_alg(seq_content: &[u8]) -> R<CertSigAlg> {
    let (oid_el, params) = read_der(seq_content)?;
    if oid_el.tag != 0x06 {
        return Err("Expected OID in AlgorithmIdentifier".into());
    }
    match oid_el.content {
        OID_RSA_SHA256 => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha256)),
        OID_RSA_SHA384 => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha384)),
        OID_RSA_SHA512 => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha512)),
        OID_ECDSA_SHA256 => Ok(CertSigAlg::Ecdsa(HashAlg::Sha256)),
        OID_ECDSA_SHA384 => Ok(CertSigAlg::Ecdsa(HashAlg::Sha384)),
        OID_RSA_PSS => {
            let mut hash = HashAlg::Sha256;
            if let Ok((pseq, _)) = read_der(params) {
                if pseq.tag == 0x30 {
                    let mut cur = pseq.content;
                    while !cur.is_empty() {
                        if let Ok((field, next)) = read_der(cur) {
                            if field.tag == 0xa0 {
                                if let Ok((hseq, _)) = read_der(field.content) {
                                    if let Ok((hoid, _)) = read_der(hseq.content) {
                                        if hoid.content == OID_SHA384 {
                                            hash = HashAlg::Sha384;
                                        } else if hoid.content == OID_SHA512 {
                                            hash = HashAlg::Sha512;
                                        } else if hoid.content == OID_SHA256 {
                                            hash = HashAlg::Sha256;
                                        }
                                    }
                                }
                            }
                            cur = next;
                        } else {
                            break;
                        }
                    }
                }
            }
            Ok(CertSigAlg::RsaPss(hash))
        }
        _ => Err("Unsupported X.509 signature algorithm".into()),
    }
}

fn parse_spki(spki_content: &[u8]) -> R<PublicKey> {
    let (alg_seq, rest) = read_der(spki_content)?;
    let (bitstr, _) = read_der(rest)?;
    if alg_seq.tag != 0x30 || bitstr.tag != 0x03 || bitstr.content.is_empty() {
        return Err("Invalid SubjectPublicKeyInfo".into());
    }
    let key_bytes = &bitstr.content[1..];
    let (oid_el, params) = read_der(alg_seq.content)?;
    if oid_el.content == OID_RSA_ENCRYPTION {
        let (rseq, _) = read_der(key_bytes)?;
        let (n_el, rem) = read_der(rseq.content)?;
        let (e_el, _) = read_der(rem)?;
        let n = n_el
            .content
            .iter()
            .skip_while(|&&b| b == 0)
            .copied()
            .collect();
        let e = e_el
            .content
            .iter()
            .skip_while(|&&b| b == 0)
            .copied()
            .collect();
        Ok(PublicKey::Rsa { n, e })
    } else if oid_el.content == OID_EC_PUBLIC_KEY {
        let (curve_oid, _) = read_der(params)?;
        if curve_oid.content == OID_PRIME256V1 {
            Ok(PublicKey::EcP256(key_bytes.to_vec()))
        } else if curve_oid.content == OID_SECP384R1 {
            Ok(PublicKey::EcP384(key_bytes.to_vec()))
        } else {
            Err("Unsupported EC curve in certificate".into())
        }
    } else {
        Err("Unsupported public key algorithm in certificate".into())
    }
}

fn extract_cn(name_content: &[u8]) -> Option<String> {
    let mut cur = name_content;
    while !cur.is_empty() {
        let (set_el, next) = read_der(cur).ok()?;
        cur = next;
        let mut set_cur = set_el.content;
        while !set_cur.is_empty() {
            let (atv, snext) = read_der(set_cur).ok()?;
            set_cur = snext;
            if atv.tag == 0x30 {
                if let Ok((oid, vrest)) = read_der(atv.content) {
                    if oid.content == OID_COMMON_NAME {
                        if let Ok((val, _)) = read_der(vrest) {
                            if let Ok(s) = std::str::from_utf8(val.content) {
                                return Some(s.to_owned());
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn parse_asn1_time(el: &DerElement<'_>) -> R<i64> {
    let s = std::str::from_utf8(el.content).map_err(|_| "Invalid ASN.1 time string")?;
    let (year, rest) = if el.tag == 0x17 {
        // UTCTime: YYMMDDHHMMSSZ
        if s.len() < 13 {
            return Err("Truncated UTCTime".into());
        }
        let yy: i64 = s[0..2].parse().map_err(|_| "Bad UTCTime year")?;
        let y = if yy >= 50 { 1900 + yy } else { 2000 + yy };
        (y, &s[2..])
    } else if el.tag == 0x18 {
        // GeneralizedTime: YYYYMMDDHHMMSSZ
        if s.len() < 15 {
            return Err("Truncated GeneralizedTime".into());
        }
        let y: i64 = s[0..4].parse().map_err(|_| "Bad GeneralizedTime year")?;
        (y, &s[4..])
    } else {
        return Err("Unexpected ASN.1 time tag".into());
    };
    let month: i64 = rest[0..2].parse().map_err(|_| "Bad cert month")?;
    let day: i64 = rest[2..4].parse().map_err(|_| "Bad cert day")?;
    let hour: i64 = rest[4..6].parse().map_err(|_| "Bad cert hour")?;
    let min: i64 = rest[6..8].parse().map_err(|_| "Bad cert minute")?;
    let sec: i64 = rest[8..10].parse().map_err(|_| "Bad cert second")?;
    let days = days_from_civil(year, month, day);
    Ok(days * 86_400 + hour * 3_600 + min * 60 + sec)
}

fn parse_x509(der: &[u8]) -> R<X509Cert> {
    let (cert_seq, _) = read_der(der)?;
    if cert_seq.tag != 0x30 {
        return Err("Certificate is not a DER SEQUENCE".into());
    }
    let (tbs, rem) = read_der(cert_seq.content)?;
    let (sig_alg_el, rem) = read_der(rem)?;
    let (sig_bits, _) = read_der(rem)?;
    if tbs.tag != 0x30
        || sig_alg_el.tag != 0x30
        || sig_bits.tag != 0x03
        || sig_bits.content.is_empty()
    {
        return Err("Malformed X.509 outer structure".into());
    }
    let sig_alg = parse_sig_alg(sig_alg_el.content)?;
    let signature = sig_bits.content[1..].to_vec();

    let mut cur = tbs.content;
    // Optional explicit [0] version
    if !cur.is_empty() && cur[0] == 0xa0 {
        let (_, next) = read_der(cur)?;
        cur = next;
    }
    let (_serial, cur) = read_der(cur)?;
    let (_tbs_sig_alg, cur) = read_der(cur)?;
    let (issuer, cur) = read_der(cur)?;
    let (validity, cur) = read_der(cur)?;
    let (subject, cur) = read_der(cur)?;
    let (spki, mut cur) = read_der(cur)?;

    let (nb_el, v_rem) = read_der(validity.content)?;
    let (na_el, _) = read_der(v_rem)?;
    let not_before_epoch = parse_asn1_time(&nb_el)?;
    let not_after_epoch = parse_asn1_time(&na_el)?;
    let pubkey = parse_spki(spki.content)?;
    let subject_cn = extract_cn(subject.content);

    let mut san_dns = Vec::new();
    let mut san_ips = Vec::new();
    let mut is_ca = false;

    while !cur.is_empty() {
        let (el, next) = read_der(cur)?;
        cur = next;
        if el.tag == 0xa3 {
            // Extensions SEQUENCE
            if let Ok((ext_seq, _)) = read_der(el.content) {
                let mut ecur = ext_seq.content;
                while !ecur.is_empty() {
                    let (ext, enext) = read_der(ecur)?;
                    ecur = enext;
                    if ext.tag != 0x30 {
                        continue;
                    }
                    let (eoid, mut erem) = read_der(ext.content)?;
                    // Optional critical BOOLEAN
                    if !erem.is_empty() && erem[0] == 0x01 {
                        let (_, r2) = read_der(erem)?;
                        erem = r2;
                    }
                    let (eval, _) = read_der(erem)?;
                    if eval.tag != 0x04 {
                        continue;
                    }
                    if eoid.content == OID_EXT_SAN {
                        if let Ok((san_seq, _)) = read_der(eval.content) {
                            let mut scur = san_seq.content;
                            while !scur.is_empty() {
                                if let Ok((gn, snext)) = read_der(scur) {
                                    scur = snext;
                                    if gn.tag == 0x82 {
                                        if let Ok(name) = std::str::from_utf8(gn.content) {
                                            san_dns.push(name.to_ascii_lowercase());
                                        }
                                    } else if gn.tag == 0x87 {
                                        if gn.content.len() == 4 {
                                            san_ips.push(IpAddr::from([
                                                gn.content[0],
                                                gn.content[1],
                                                gn.content[2],
                                                gn.content[3],
                                            ]));
                                        } else if gn.content.len() == 16 {
                                            let mut b = [0u8; 16];
                                            b.copy_from_slice(gn.content);
                                            san_ips.push(IpAddr::from(b));
                                        }
                                    }
                                } else {
                                    break;
                                }
                            }
                        }
                    } else if eoid.content == OID_EXT_BASIC_CONSTRAINTS {
                        if let Ok((bc_seq, _)) = read_der(eval.content) {
                            if !bc_seq.content.is_empty() {
                                if let Ok((bool_el, _)) = read_der(bc_seq.content) {
                                    if bool_el.tag == 0x01 && !bool_el.content.is_empty() {
                                        is_ca = bool_el.content[0] != 0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok(X509Cert {
        tbs_raw: tbs.raw.to_vec(),
        sig_alg,
        signature,
        issuer_raw: issuer.raw.to_vec(),
        subject_raw: subject.raw.to_vec(),
        subject_cn,
        not_before_epoch,
        not_after_epoch,
        pubkey,
        san_dns,
        san_ips,
        is_ca,
        der: der.to_vec(),
    })
}

fn verify_cert_signature(child: &X509Cert, issuer: &X509Cert) -> R<()> {
    match (&issuer.pubkey, child.sig_alg) {
        (PublicKey::Rsa { n, e }, CertSigAlg::RsaPkcs1(h)) => {
            let digest = h.digest(&child.tbs_raw);
            verify_rsa_pkcs1_v15(n, e, h, &digest, &child.signature)
        }
        (PublicKey::Rsa { n, e }, CertSigAlg::RsaPss(h)) => {
            let digest = h.digest(&child.tbs_raw);
            verify_rsa_pss(n, e, h, &digest, &child.signature)
        }
        (PublicKey::EcP256(pub_bytes), CertSigAlg::Ecdsa(h)) => {
            let digest = h.digest(&child.tbs_raw);
            EcCurve::p256().verify_ecdsa_der(pub_bytes, &digest, &child.signature)
        }
        (PublicKey::EcP384(pub_bytes), CertSigAlg::Ecdsa(h)) => {
            let digest = h.digest(&child.tbs_raw);
            EcCurve::p384().verify_ecdsa_der(pub_bytes, &digest, &child.signature)
        }
        _ => Err("Issuer key type does not match certificate signature algorithm".into()),
    }
}

fn verify_tls_signature(pubkey: &PublicKey, sig_scheme: u16, msg: &[u8], sig: &[u8]) -> R<()> {
    match (pubkey, sig_scheme) {
        // ecdsa_secp256r1_sha256
        (PublicKey::EcP256(pk), 0x0403) => {
            let d = sha256(msg);
            EcCurve::p256().verify_ecdsa_der(pk, &d, sig)
        }
        // ecdsa_secp384r1_sha384
        (PublicKey::EcP384(pk), 0x0503) => {
            let d = sha384(msg);
            EcCurve::p384().verify_ecdsa_der(pk, &d, sig)
        }
        // rsa_pkcs1_sha256 / 384 / 512
        (PublicKey::Rsa { n, e }, 0x0401) => {
            let d = sha256(msg);
            verify_rsa_pkcs1_v15(n, e, HashAlg::Sha256, &d, sig)
        }
        (PublicKey::Rsa { n, e }, 0x0501) => {
            let d = sha384(msg);
            verify_rsa_pkcs1_v15(n, e, HashAlg::Sha384, &d, sig)
        }
        (PublicKey::Rsa { n, e }, 0x0601) => {
            let d = sha512(msg);
            verify_rsa_pkcs1_v15(n, e, HashAlg::Sha512, &d, sig)
        }
        // rsa_pss_rsae_sha256 / 384 / 512 (and rsa_pss_pss_*)
        (PublicKey::Rsa { n, e }, 0x0804 | 0x0809) => {
            let d = sha256(msg);
            verify_rsa_pss(n, e, HashAlg::Sha256, &d, sig)
        }
        (PublicKey::Rsa { n, e }, 0x0805 | 0x080a) => {
            let d = sha384(msg);
            verify_rsa_pss(n, e, HashAlg::Sha384, &d, sig)
        }
        (PublicKey::Rsa { n, e }, 0x0806 | 0x080b) => {
            let d = sha512(msg);
            verify_rsa_pss(n, e, HashAlg::Sha512, &d, sig)
        }
        _ => Err(format!(
            "Unsupported TLS signature scheme 0x{sig_scheme:04x}"
        )),
    }
}

fn dns_pattern_matches(pattern: &str, host: &str) -> bool {
    let p = pattern.trim().trim_end_matches('.').to_ascii_lowercase();
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if p == h {
        return true;
    }
    if let Some(rest) = p.strip_prefix("*.") {
        if rest.contains('.') && !rest.contains('*') {
            if let Some(dot) = h.find('.') {
                return dot > 0 && &h[dot + 1..] == rest;
            }
        }
    }
    false
}

fn verify_cert_hostname(cert: &X509Cert, host: &str) -> R<()> {
    let clean = host.trim().trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = clean.parse::<IpAddr>() {
        if cert.san_ips.contains(&ip) {
            return Ok(());
        }
        return Err(format!("Certificate does not match IP address {clean}"));
    }
    if !cert.san_dns.is_empty() || !cert.san_ips.is_empty() {
        if cert.san_dns.iter().any(|p| dns_pattern_matches(p, clean)) {
            return Ok(());
        }
        return Err(format!("Certificate SAN does not match hostname {clean}"));
    }
    if let Some(ref cn) = cert.subject_cn {
        if dns_pattern_matches(cn, clean) {
            return Ok(());
        }
    }
    Err(format!("Certificate does not match hostname {clean}"))
}

fn decode_base64(input: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u8;
    for b in input.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            _ => continue,
        };
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

fn parse_pem_certs(pem: &str) -> Vec<X509Cert> {
    let mut out = Vec::new();
    let mut rest = pem;
    const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
    const END: &str = "-----END CERTIFICATE-----";
    while let Some(s) = rest.find(BEGIN) {
        let after = &rest[s + BEGIN.len()..];
        let Some(e) = after.find(END) else { break };
        let der = decode_base64(&after[..e]);
        if let Ok(cert) = parse_x509(&der) {
            out.push(cert);
        }
        rest = &after[e + END.len()..];
    }
    out
}

fn load_trust_roots() -> R<Vec<X509Cert>> {
    if let Ok(path) = std::env::var("SSL_CERT_FILE") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            let text = fs::read_to_string(trimmed)
                .map_err(|e| format!("Could not read SSL_CERT_FILE {trimmed}: {e}"))?;
            let roots = parse_pem_certs(&text);
            if roots.is_empty() {
                return Err(format!(
                    "SSL_CERT_FILE {trimmed} contained no readable X.509 certificates"
                ));
            }
            return Ok(roots);
        }
    }
    let mut roots = Vec::new();
    if let Ok(dir) = std::env::var("SSL_CERT_DIR") {
        let trimmed = dir.trim();
        if !trimmed.is_empty() {
            if let Ok(entries) = fs::read_dir(trimmed) {
                for entry in entries.flatten() {
                    if entry.path().is_file() {
                        if let Ok(text) = fs::read_to_string(entry.path()) {
                            roots.extend(parse_pem_certs(&text));
                        }
                    }
                }
            }
        }
    }
    if roots.is_empty() {
        for candidate in [
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/ca-bundle.pem",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
            "/etc/ssl/cert.pem",
        ] {
            if Path::new(candidate).is_file() {
                if let Ok(text) = fs::read_to_string(candidate) {
                    roots.extend(parse_pem_certs(&text));
                    if !roots.is_empty() {
                        break;
                    }
                }
            }
        }
    }
    if roots.is_empty() && Path::new("/etc/ssl/certs").is_dir() {
        if let Ok(entries) = fs::read_dir("/etc/ssl/certs") {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file()
                    && p.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                        e.eq_ignore_ascii_case("pem") || e.eq_ignore_ascii_case("crt")
                    })
                {
                    if let Ok(text) = fs::read_to_string(&p) {
                        roots.extend(parse_pem_certs(&text));
                    }
                }
            }
        }
    }
    if roots.is_empty() {
        return Err("No trusted root CA certificates found".into());
    }
    Ok(roots)
}

fn verify_cert_chain(der_chain: &[Vec<u8>], host: &str) -> R<X509Cert> {
    if der_chain.is_empty() {
        return Err("Server presented no certificate".into());
    }
    let mut chain = Vec::with_capacity(der_chain.len());
    for der in der_chain {
        chain.push(parse_x509(der)?);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let leaf = &chain[0];
    if now < leaf.not_before_epoch || now > leaf.not_after_epoch {
        return Err("The peer certificate is not valid at the current time".into());
    }
    verify_cert_hostname(leaf, host)?;

    let roots = load_trust_roots()?;

    // Direct pinned match against a trusted root (e.g. self-signed localhost test cert in SSL_CERT_FILE).
    if roots.iter().any(|r| r.der == leaf.der) {
        return Ok(leaf.clone());
    }

    // Walk leaf -> intermediates -> trusted root CA.
    let mut current = leaf;
    let mut depth = 0usize;
    loop {
        if depth > 10 {
            return Err("Certificate chain exceeds maximum depth".into());
        }
        // Check if any trusted root directly signed `current`.
        for root in &roots {
            if root.subject_raw == current.issuer_raw
                && now >= root.not_before_epoch
                && now <= root.not_after_epoch
                && (root.is_ca || root.der == current.der)
            {
                if verify_cert_signature(current, root).is_ok() {
                    return Ok(leaf.clone());
                }
            }
        }
        // Otherwise locate next intermediate in the presented chain.
        let mut advanced = None;
        for cand in &chain[1..] {
            if cand.der != current.der
                && cand.subject_raw == current.issuer_raw
                && cand.is_ca
                && now >= cand.not_before_epoch
                && now <= cand.not_after_epoch
                && verify_cert_signature(current, cand).is_ok()
            {
                advanced = Some(cand);
                break;
            }
        }
        match advanced {
            Some(next) => {
                current = next;
                depth += 1;
            }
            None => return Err("The peer certificate is not trusted".into()),
        }
    }
}

// ---------------------------------------------------------------------------
// TLS 1.2 & TLS 1.3 Client State Machine & Record Layer
// ---------------------------------------------------------------------------

const CONTENT_CHANGE_CIPHER_SPEC: u8 = 20;
const CONTENT_ALERT: u8 = 21;
const CONTENT_HANDSHAKE: u8 = 22;
const CONTENT_APPLICATION_DATA: u8 = 23;

const CS_TLS13_AES_128_GCM_SHA256: u16 = 0x1301;
const CS_TLS13_AES_256_GCM_SHA384: u16 = 0x1302;
const CS_TLS13_CHACHA20_POLY1305_SHA256: u16 = 0x1303;
const CS_TLS12_ECDHE_ECDSA_AES_128_GCM_SHA256: u16 = 0xc02b;
const CS_TLS12_ECDHE_RSA_AES_128_GCM_SHA256: u16 = 0xc02f;
const CS_TLS12_ECDHE_ECDSA_AES_256_GCM_SHA384: u16 = 0xc02c;
const CS_TLS12_ECDHE_RSA_AES_256_GCM_SHA384: u16 = 0xc030;
const CS_TLS12_ECDHE_ECDSA_CHACHA20_POLY1305: u16 = 0xcca9;
const CS_TLS12_ECDHE_RSA_CHACHA20_POLY1305: u16 = 0xcca8;

const GROUP_SECP256R1: u16 = 0x0017;
const GROUP_X25519: u16 = 0x001d;

#[derive(Clone, Copy, PartialEq, Eq)]
enum AeadKind {
    Aes128Gcm,
    Aes256Gcm,
    ChaCha20Poly1305,
}

impl AeadKind {
    fn key_len(self) -> usize {
        match self {
            AeadKind::Aes128Gcm => 16,
            AeadKind::Aes256Gcm | AeadKind::ChaCha20Poly1305 => 32,
        }
    }

    fn encrypt(self, key: &[u8], nonce: &[u8; 12], aad: &[u8], pt: &[u8]) -> R<Vec<u8>> {
        match self {
            AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => aes_gcm_encrypt(key, nonce, aad, pt),
            AeadKind::ChaCha20Poly1305 => chacha20_poly1305_encrypt(key, nonce, aad, pt),
        }
    }

    fn decrypt(self, key: &[u8], nonce: &[u8; 12], aad: &[u8], ct: &[u8]) -> R<Vec<u8>> {
        match self {
            AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => aes_gcm_decrypt(key, nonce, aad, ct),
            AeadKind::ChaCha20Poly1305 => chacha20_poly1305_decrypt(key, nonce, aad, ct),
        }
    }
}

struct TrafficKey {
    aead: AeadKind,
    key: Vec<u8>,
    iv: Vec<u8>,
    seq: u64,
    is_tls13: bool,
}

impl TrafficKey {
    fn tls13_nonce(&self) -> [u8; 12] {
        let mut n = [0u8; 12];
        n.copy_from_slice(&self.iv[..12]);
        let seq_be = self.seq.to_be_bytes();
        for i in 0..8 {
            n[4 + i] ^= seq_be[i];
        }
        n
    }

    fn tls12_nonce(&self, explicit: &[u8; 8]) -> [u8; 12] {
        let mut n = [0u8; 12];
        if self.aead == AeadKind::ChaCha20Poly1305 {
            n.copy_from_slice(&self.iv[..12]);
            let seq_be = self.seq.to_be_bytes();
            for i in 0..8 {
                n[4 + i] ^= seq_be[i];
            }
        } else {
            n[..4].copy_from_slice(&self.iv[..4]);
            n[4..12].copy_from_slice(explicit);
        }
        n
    }
}

fn cipher_suite_params(cs: u16) -> Option<(AeadKind, HashAlg, bool)> {
    match cs {
        CS_TLS13_AES_128_GCM_SHA256 => Some((AeadKind::Aes128Gcm, HashAlg::Sha256, true)),
        CS_TLS13_AES_256_GCM_SHA384 => Some((AeadKind::Aes256Gcm, HashAlg::Sha384, true)),
        CS_TLS13_CHACHA20_POLY1305_SHA256 => {
            Some((AeadKind::ChaCha20Poly1305, HashAlg::Sha256, true))
        }
        CS_TLS12_ECDHE_ECDSA_AES_128_GCM_SHA256 | CS_TLS12_ECDHE_RSA_AES_128_GCM_SHA256 => {
            Some((AeadKind::Aes128Gcm, HashAlg::Sha256, false))
        }
        CS_TLS12_ECDHE_ECDSA_AES_256_GCM_SHA384 | CS_TLS12_ECDHE_RSA_AES_256_GCM_SHA384 => {
            Some((AeadKind::Aes256Gcm, HashAlg::Sha384, false))
        }
        CS_TLS12_ECDHE_ECDSA_CHACHA20_POLY1305 | CS_TLS12_ECDHE_RSA_CHACHA20_POLY1305 => {
            Some((AeadKind::ChaCha20Poly1305, HashAlg::Sha256, false))
        }
        _ => None,
    }
}

/// Self-contained pure-Rust TLS 1.2/1.3 client stream over TCP.
pub struct PureTlsStream {
    socket: TcpStream,
    read_key: Option<TrafficKey>,
    write_key: Option<TrafficKey>,
    plain_buf: Vec<u8>,
    plain_pos: usize,
    handshake_buf: Vec<u8>,
    eof: bool,
    closed: bool,
    is_tls13: bool,
}

impl PureTlsStream {
    pub fn connect(host: &str, port: u16, timeout: Duration, low_latency: bool) -> R<Self> {
        let never = AtomicBool::new(false);
        Self::connect_cancellable(host, port, timeout, timeout, low_latency, &never)
    }

    pub fn from_tcp(host: &str, socket: TcpStream) -> R<Self> {
        let clean_host = host.trim().trim_start_matches('[').trim_end_matches(']');
        let io_timeout = socket
            .read_timeout()
            .ok()
            .flatten()
            .unwrap_or(Duration::from_secs(30));
        let _ = socket.set_read_timeout(Some(io_timeout.min(Duration::from_millis(100))));
        let _ = socket.set_write_timeout(Some(io_timeout.min(Duration::from_millis(250))));
        let deadline = Instant::now() + io_timeout;
        let never = AtomicBool::new(false);
        let mut stream = Self {
            socket,
            read_key: None,
            write_key: None,
            plain_buf: Vec::new(),
            plain_pos: 0,
            handshake_buf: Vec::new(),
            eof: false,
            closed: false,
            is_tls13: false,
        };
        stream.handshake(clean_host, deadline, &never)?;
        let _ = stream.socket.set_read_timeout(Some(io_timeout));
        let _ = stream.socket.set_write_timeout(Some(io_timeout));
        Ok(stream)
    }

    pub fn connect_cancellable(
        host: &str,
        port: u16,
        connect_timeout: Duration,
        io_timeout: Duration,
        low_latency: bool,
        cancel: &AtomicBool,
    ) -> R<Self> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let clean_host = host.trim().trim_start_matches('[').trim_end_matches(']');
        let addrs: Vec<_> = (clean_host, port)
            .to_socket_addrs()
            .map_err(|e| format!("Cannot reach the endpoint: {e}"))?
            .collect();
        if addrs.is_empty() {
            return Err("The endpoint has no address".into());
        }
        let connect_deadline = Instant::now() + connect_timeout;
        let mut last_err = None;
        let mut connected = None;
        for (idx, addr) in addrs.iter().enumerate() {
            if cancel.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let remaining = connect_deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let left = (addrs.len() - idx) as u32;
            let attempt = (remaining / left)
                .max(Duration::from_millis(250))
                .min(remaining);
            match TcpStream::connect_timeout(addr, attempt) {
                Ok(s) => {
                    connected = Some(s);
                    break;
                }
                Err(e) => last_err = Some(e),
            }
        }
        let socket = connected.ok_or_else(|| {
            let msg = last_err
                .map(|e| e.to_string())
                .unwrap_or_else(|| "timed out".to_owned());
            format!("Cannot reach the endpoint: {msg}")
        })?;
        let _ = socket.set_nodelay(low_latency);
        let _ = socket.set_read_timeout(Some(io_timeout.min(Duration::from_millis(100))));
        let _ = socket.set_write_timeout(Some(io_timeout.min(Duration::from_millis(250))));

        let deadline = Instant::now() + io_timeout;
        let mut stream = Self {
            socket,
            read_key: None,
            write_key: None,
            plain_buf: Vec::new(),
            plain_pos: 0,
            handshake_buf: Vec::new(),
            eof: false,
            closed: false,
            is_tls13: false,
        };
        stream.handshake(clean_host, deadline, cancel)?;
        let _ = stream.socket.set_read_timeout(Some(io_timeout));
        let _ = stream.socket.set_write_timeout(Some(io_timeout));
        Ok(stream)
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        self.socket.set_read_timeout(timeout)
    }

    fn read_exact_cancellable(
        &mut self,
        buf: &mut [u8],
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> R<bool> {
        let mut got = 0usize;
        while got < buf.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err("The peer did not answer in time".into());
            }
            match self.socket.read(&mut buf[got..]) {
                Ok(0) => {
                    if got == 0 {
                        return Ok(false);
                    }
                    return Err("The encrypted connection closed unexpectedly".into());
                }
                Ok(n) => got += n,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    if deadline.is_none() && cancel.is_none() && e.kind() != ErrorKind::Interrupted
                    {
                        return Err("The peer did not answer in time".into());
                    }
                    continue;
                }
                Err(e) => return Err(format!("The encrypted connection closed: {e}")),
            }
        }
        Ok(true)
    }

    fn write_all_cancellable(
        &mut self,
        buf: &[u8],
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        let mut sent = 0usize;
        while sent < buf.len() {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return Err("Cancelled".into());
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err("The peer did not answer in time".into());
            }
            match self.socket.write(&buf[sent..]) {
                Ok(0) => return Err("The encrypted connection closed".into()),
                Ok(n) => sent += n,
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                    ) =>
                {
                    if deadline.is_none() && cancel.is_none() && e.kind() != ErrorKind::Interrupted
                    {
                        return Err("The peer did not answer in time".into());
                    }
                    continue;
                }
                Err(e) => return Err(format!("The encrypted connection closed: {e}")),
            }
        }
        Ok(())
    }

    fn write_record(
        &mut self,
        content_type: u8,
        payload: &[u8],
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        for chunk in payload.chunks(16_384) {
            let record = if let Some(ref mut wk) = self.write_key {
                if wk.is_tls13 {
                    let mut inner = Vec::with_capacity(chunk.len() + 1);
                    inner.extend_from_slice(chunk);
                    inner.push(content_type);
                    let enc_len = inner.len() + 16;
                    let aad = [
                        CONTENT_APPLICATION_DATA,
                        0x03,
                        0x03,
                        (enc_len >> 8) as u8,
                        enc_len as u8,
                    ];
                    let nonce = wk.tls13_nonce();
                    wk.seq = wk.seq.checked_add(1).ok_or("TLS sequence overflow")?;
                    let ct = wk.aead.encrypt(&wk.key, &nonce, &aad, &inner)?;
                    let mut rec = Vec::with_capacity(5 + ct.len());
                    rec.extend_from_slice(&aad);
                    rec.extend_from_slice(&ct);
                    rec
                } else {
                    let seq_be = wk.seq.to_be_bytes();
                    let mut aad = [0u8; 13];
                    aad[..8].copy_from_slice(&seq_be);
                    aad[8] = content_type;
                    aad[9] = 0x03;
                    aad[10] = 0x03;
                    aad[11..13].copy_from_slice(&(chunk.len() as u16).to_be_bytes());
                    let nonce = wk.tls12_nonce(&seq_be);
                    wk.seq = wk.seq.checked_add(1).ok_or("TLS sequence overflow")?;
                    let ct = wk.aead.encrypt(&wk.key, &nonce, &aad, chunk)?;
                    let mut rec = Vec::with_capacity(5 + 8 + ct.len());
                    let explicit_len = if wk.aead == AeadKind::ChaCha20Poly1305 {
                        0
                    } else {
                        8
                    };
                    let body_len = explicit_len + ct.len();
                    rec.push(content_type);
                    rec.extend_from_slice(&[0x03, 0x03]);
                    rec.extend_from_slice(&(body_len as u16).to_be_bytes());
                    if explicit_len > 0 {
                        rec.extend_from_slice(&seq_be);
                    }
                    rec.extend_from_slice(&ct);
                    rec
                }
            } else {
                let mut rec = Vec::with_capacity(5 + chunk.len());
                rec.push(content_type);
                rec.extend_from_slice(&[0x03, 0x03]);
                rec.extend_from_slice(&(chunk.len() as u16).to_be_bytes());
                rec.extend_from_slice(chunk);
                rec
            };
            self.write_all_cancellable(&record, deadline, cancel)?;
        }
        Ok(())
    }

    fn read_record(
        &mut self,
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> R<Option<(u8, Vec<u8>)>> {
        loop {
            let mut hdr = [0u8; 5];
            if !self.read_exact_cancellable(&mut hdr, deadline, cancel)? {
                return Ok(None);
            }
            let rtype = hdr[0];
            let rlen = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
            if rlen > 18_432 {
                return Err("TLS record exceeds maximum length".into());
            }
            let mut body = vec![0u8; rlen];
            if !self.read_exact_cancellable(&mut body, deadline, cancel)? {
                return Err("Truncated TLS record body".into());
            }

            if let Some(ref mut rk) = self.read_key {
                if rk.is_tls13 {
                    // RFC 8446 §5: middlebox compatibility ChangeCipherSpec records are ignored.
                    if rtype == CONTENT_CHANGE_CIPHER_SPEC {
                        continue;
                    }
                    if rtype != CONTENT_APPLICATION_DATA {
                        if rtype == CONTENT_ALERT && body.len() >= 2 {
                            return Err(format!("TLS alert ({}, {})", body[0], body[1]));
                        }
                        return Err(format!("Unexpected plaintext TLS 1.3 record type {rtype}"));
                    }
                    let nonce = rk.tls13_nonce();
                    rk.seq = rk.seq.checked_add(1).ok_or("TLS sequence overflow")?;
                    let mut pt = rk.aead.decrypt(&rk.key, &nonce, &hdr, &body)?;
                    while pt.last() == Some(&0) {
                        pt.pop();
                    }
                    let inner_type = pt
                        .pop()
                        .ok_or_else(|| "Empty TLS 1.3 inner plaintext".to_owned())?;
                    return Ok(Some((inner_type, pt)));
                } else {
                    let seq_be = rk.seq.to_be_bytes();
                    let (nonce, ct) = if rk.aead == AeadKind::ChaCha20Poly1305 {
                        (rk.tls12_nonce(&seq_be), body.as_slice())
                    } else {
                        if body.len() < 8 + 16 {
                            return Err("Truncated TLS 1.2 AEAD record".into());
                        }
                        let mut explicit = [0u8; 8];
                        explicit.copy_from_slice(&body[..8]);
                        (rk.tls12_nonce(&explicit), &body[8..])
                    };
                    let pt_len = ct.len().saturating_sub(16);
                    let mut aad = [0u8; 13];
                    aad[..8].copy_from_slice(&seq_be);
                    aad[8] = rtype;
                    aad[9] = hdr[1];
                    aad[10] = hdr[2];
                    aad[11..13].copy_from_slice(&(pt_len as u16).to_be_bytes());
                    rk.seq = rk.seq.checked_add(1).ok_or("TLS sequence overflow")?;
                    let pt = rk.aead.decrypt(&rk.key, &nonce, &aad, ct)?;
                    return Ok(Some((rtype, pt)));
                }
            } else {
                return Ok(Some((rtype, body)));
            }
        }
    }

    fn read_handshake_msg(
        &mut self,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> R<(u8, Vec<u8>, Vec<u8>)> {
        loop {
            if self.handshake_buf.len() >= 4 {
                let htype = self.handshake_buf[0];
                let hlen = ((usize::from(self.handshake_buf[1]) << 16)
                    | (usize::from(self.handshake_buf[2]) << 8)
                    | usize::from(self.handshake_buf[3])) as usize;
                if self.handshake_buf.len() >= 4 + hlen {
                    let raw = self.handshake_buf[..4 + hlen].to_vec();
                    let body = self.handshake_buf[4..4 + hlen].to_vec();
                    self.handshake_buf.drain(..4 + hlen);
                    return Ok((htype, body, raw));
                }
            }
            let Some((rtype, data)) = self.read_record(Some(deadline), Some(cancel))? else {
                return Err("Peer closed connection during TLS handshake".into());
            };
            match rtype {
                CONTENT_HANDSHAKE => self.handshake_buf.extend_from_slice(&data),
                CONTENT_CHANGE_CIPHER_SPEC => {}
                CONTENT_ALERT => {
                    if data.len() >= 2 && data[1] == 0 {
                        return Err("Peer sent close_notify during handshake".into());
                    }
                    return Err(format!(
                        "Peer rejected TLS handshake with alert {:?}",
                        data.get(..2)
                    ));
                }
                other => return Err(format!("Unexpected record type {other} during handshake")),
            }
        }
    }

    fn handshake(&mut self, host: &str, deadline: Instant, cancel: &AtomicBool) -> R<()> {
        let mut client_random = [0u8; 32];
        fill_random(&mut client_random)?;
        let mut session_id = [0u8; 32];
        fill_random(&mut session_id)?;

        // Generate ephemeral X25519 + P-256 key shares.
        let mut x25519_priv = [0u8; 32];
        fill_random(&mut x25519_priv)?;
        let x25519_pub = x25519_public(&x25519_priv);

        let p256 = EcCurve::p256();
        let mut p256_priv_bytes = [0u8; 32];
        fill_random(&mut p256_priv_bytes)?;
        let mut p256_priv = BigUint::from_be_bytes(&p256_priv_bytes).rem(&p256.n);
        if p256_priv.is_zero() {
            p256_priv = BigUint::one();
        }
        let p256_pub = p256.encode_uncompressed(&p256.scalar_mul(&p256_priv, &p256.generator()));

        let ch_raw = build_client_hello(host, &client_random, &session_id, &x25519_pub, &p256_pub);
        self.write_record(CONTENT_HANDSHAKE, &ch_raw, Some(deadline), Some(cancel))?;

        let mut transcript = Vec::new();
        transcript.extend_from_slice(&ch_raw);

        let (htype, sh_body, sh_raw) = self.read_handshake_msg(deadline, cancel)?;
        if htype != 2 {
            return Err(format!("Expected ServerHello (2), got {htype}"));
        }
        let sh = parse_server_hello(&sh_body)?;

        // Check for TLS 1.3 HelloRetryRequest (RFC 8446 §4.1.3)
        const HRR_RANDOM: [u8; 32] = [
            0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11, 0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65,
            0xb8, 0x91, 0xc2, 0xa2, 0x11, 0x16, 0x7a, 0xbb, 0x8c, 0x5e, 0x07, 0x9e, 0x09, 0xe2,
            0xc8, 0xa8, 0x33, 0x9c,
        ];
        if sh.server_random == HRR_RANDOM {
            return Err("TLS 1.3 HelloRetryRequest with unsupported group".into());
        }

        transcript.extend_from_slice(&sh_raw);
        let (aead, hash_alg, is_tls13_suite) = cipher_suite_params(sh.cipher_suite)
            .ok_or_else(|| format!("Unsupported cipher suite 0x{:04x}", sh.cipher_suite))?;
        let negotiated_tls13 = sh.selected_version == Some(0x0304) || is_tls13_suite;

        if negotiated_tls13 {
            self.complete_tls13_handshake(
                host,
                aead,
                hash_alg,
                &sh,
                &x25519_priv,
                &p256_priv,
                &mut transcript,
                deadline,
                cancel,
            )
        } else {
            self.complete_tls12_handshake(
                host,
                aead,
                hash_alg,
                &client_random,
                &sh.server_random,
                &mut transcript,
                deadline,
                cancel,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_tls13_handshake(
        &mut self,
        host: &str,
        aead: AeadKind,
        hash_alg: HashAlg,
        sh: &ServerHello,
        x25519_priv: &[u8; 32],
        p256_priv: &BigUint,
        transcript: &mut Vec<u8>,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> R<()> {
        let (group, peer_pub) = sh
            .key_share
            .as_ref()
            .ok_or("TLS 1.3 ServerHello missing key_share")?;
        let shared = match *group {
            GROUP_X25519 => {
                let peer: [u8; 32] = peer_pub
                    .as_slice()
                    .try_into()
                    .map_err(|_| "Invalid X25519 key share length".to_owned())?;
                let ss = x25519(x25519_priv, &peer);
                if ss.iter().all(|&b| b == 0) {
                    return Err("X25519 shared secret is all zero".into());
                }
                ss.to_vec()
            }
            GROUP_SECP256R1 => {
                let p256 = EcCurve::p256();
                let pt = p256.parse_uncompressed(peer_pub)?;
                let res = p256.scalar_mul(p256_priv, &pt);
                if res.inf {
                    return Err("P-256 shared secret reached infinity".into());
                }
                res.x.to_be_bytes_padded(32)
            }
            other => return Err(format!("Unsupported TLS 1.3 key_share group 0x{other:04x}")),
        };

        let zero_ikm = vec![0u8; hash_alg.len()];
        let early_secret = hkdf_extract(hash_alg, &[], &zero_ikm);
        let empty_hash = hash_alg.digest(&[]);
        let derived_secret = hkdf_expand_label(
            hash_alg,
            &early_secret,
            b"derived",
            &empty_hash,
            hash_alg.len(),
        );
        let handshake_secret = hkdf_extract(hash_alg, &derived_secret, &shared);

        let th_sh = hash_alg.digest(transcript);
        let c_hs_secret = hkdf_expand_label(
            hash_alg,
            &handshake_secret,
            b"c hs traffic",
            &th_sh,
            hash_alg.len(),
        );
        let s_hs_secret = hkdf_expand_label(
            hash_alg,
            &handshake_secret,
            b"s hs traffic",
            &th_sh,
            hash_alg.len(),
        );

        self.read_key = Some(TrafficKey {
            aead,
            key: hkdf_expand_label(hash_alg, &s_hs_secret, b"key", &[], aead.key_len()),
            iv: hkdf_expand_label(hash_alg, &s_hs_secret, b"iv", &[], 12),
            seq: 0,
            is_tls13: true,
        });
        let c_hs_key = TrafficKey {
            aead,
            key: hkdf_expand_label(hash_alg, &c_hs_secret, b"key", &[], aead.key_len()),
            iv: hkdf_expand_label(hash_alg, &c_hs_secret, b"iv", &[], 12),
            seq: 0,
            is_tls13: true,
        };

        // Read EncryptedExtensions (8), optional CertificateRequest (13), Certificate (11), CertificateVerify (15), Finished (20)
        let mut leaf_cert: Option<X509Cert> = None;
        let mut cert_verified = false;
        let mut client_cert_requested = false;

        loop {
            let (htype, body, raw) = self.read_handshake_msg(deadline, cancel)?;
            match htype {
                8 => {
                    // EncryptedExtensions
                    transcript.extend_from_slice(&raw);
                }
                13 => {
                    // CertificateRequest
                    client_cert_requested = true;
                    transcript.extend_from_slice(&raw);
                }
                11 => {
                    // TLS 1.3 Certificate
                    let certs = parse_tls13_certificates(&body)?;
                    leaf_cert = Some(verify_cert_chain(&certs, host)?);
                    transcript.extend_from_slice(&raw);
                }
                15 => {
                    // CertificateVerify
                    let cert = leaf_cert
                        .as_ref()
                        .ok_or("CertificateVerify received before Certificate")?;
                    if body.len() < 4 {
                        return Err("Truncated CertificateVerify".into());
                    }
                    let scheme = u16::from_be_bytes([body[0], body[1]]);
                    let slen = u16::from_be_bytes([body[2], body[3]]) as usize;
                    if body.len() < 4 + slen {
                        return Err("Truncated CertificateVerify signature".into());
                    }
                    let th_before_cv = hash_alg.digest(transcript);
                    let mut signed_msg = Vec::with_capacity(64 + 34 + th_before_cv.len());
                    signed_msg.extend_from_slice(&[0x20u8; 64]);
                    signed_msg.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
                    signed_msg.extend_from_slice(&th_before_cv);
                    verify_tls_signature(&cert.pubkey, scheme, &signed_msg, &body[4..4 + slen])?;
                    cert_verified = true;
                    transcript.extend_from_slice(&raw);
                }
                20 => {
                    // Server Finished
                    if !cert_verified {
                        return Err("Server skipped CertificateVerify".into());
                    }
                    let th_before_fin = hash_alg.digest(transcript);
                    let fin_key =
                        hkdf_expand_label(hash_alg, &s_hs_secret, b"finished", &[], hash_alg.len());
                    let expected = hash_alg.hmac(&fin_key, &th_before_fin);
                    if !ct_eq(&body, &expected) {
                        return Err("TLS 1.3 server Finished verification failed".into());
                    }
                    transcript.extend_from_slice(&raw);
                    break;
                }
                other => return Err(format!("Unexpected TLS 1.3 handshake message {other}")),
            }
        }

        let th_sfin = hash_alg.digest(transcript);
        let derived2 = hkdf_expand_label(
            hash_alg,
            &handshake_secret,
            b"derived",
            &empty_hash,
            hash_alg.len(),
        );
        let master_secret = hkdf_extract(hash_alg, &derived2, &zero_ikm);
        let c_ap_secret = hkdf_expand_label(
            hash_alg,
            &master_secret,
            b"c ap traffic",
            &th_sfin,
            hash_alg.len(),
        );
        let s_ap_secret = hkdf_expand_label(
            hash_alg,
            &master_secret,
            b"s ap traffic",
            &th_sfin,
            hash_alg.len(),
        );

        // Send dummy ChangeCipherSpec for middlebox compatibility, then encrypted client Finished.
        let _ = self.write_record(
            CONTENT_CHANGE_CIPHER_SPEC,
            &[1u8],
            Some(deadline),
            Some(cancel),
        );
        self.write_key = Some(c_hs_key);
        if client_cert_requested {
            // Empty certificate list when server requests optional client cert
            let empty_cert = [11u8, 0, 0, 4, 0, 0, 0, 0];
            transcript.extend_from_slice(&empty_cert);
            self.write_record(CONTENT_HANDSHAKE, &empty_cert, Some(deadline), Some(cancel))?;
        }
        let th_cfin = hash_alg.digest(transcript);
        let c_fin_key = hkdf_expand_label(hash_alg, &c_hs_secret, b"finished", &[], hash_alg.len());
        let c_verify = hash_alg.hmac(&c_fin_key, &th_cfin);
        let mut cfin_msg = Vec::with_capacity(4 + c_verify.len());
        cfin_msg.push(20);
        cfin_msg.push(0);
        cfin_msg.push((c_verify.len() >> 8) as u8);
        cfin_msg.push(c_verify.len() as u8);
        cfin_msg.extend_from_slice(&c_verify);
        self.write_record(CONTENT_HANDSHAKE, &cfin_msg, Some(deadline), Some(cancel))?;

        self.read_key = Some(TrafficKey {
            aead,
            key: hkdf_expand_label(hash_alg, &s_ap_secret, b"key", &[], aead.key_len()),
            iv: hkdf_expand_label(hash_alg, &s_ap_secret, b"iv", &[], 12),
            seq: 0,
            is_tls13: true,
        });
        self.write_key = Some(TrafficKey {
            aead,
            key: hkdf_expand_label(hash_alg, &c_ap_secret, b"key", &[], aead.key_len()),
            iv: hkdf_expand_label(hash_alg, &c_ap_secret, b"iv", &[], 12),
            seq: 0,
            is_tls13: true,
        });
        self.is_tls13 = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn complete_tls12_handshake(
        &mut self,
        host: &str,
        aead: AeadKind,
        hash_alg: HashAlg,
        client_random: &[u8; 32],
        server_random: &[u8; 32],
        transcript: &mut Vec<u8>,
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> R<()> {
        let mut leaf_cert: Option<X509Cert> = None;
        let mut peer_ecdhe: Option<(u16, Vec<u8>)> = None;

        loop {
            let (htype, body, raw) = self.read_handshake_msg(deadline, cancel)?;
            transcript.extend_from_slice(&raw);
            match htype {
                11 => {
                    let certs = parse_tls12_certificates(&body)?;
                    leaf_cert = Some(verify_cert_chain(&certs, host)?);
                }
                12 => {
                    // ServerKeyExchange (ECDHE)
                    let cert = leaf_cert
                        .as_ref()
                        .ok_or("ServerKeyExchange received before Certificate")?;
                    if body.len() < 4 || body[0] != 3 {
                        return Err("Unsupported ServerKeyExchange curve type".into());
                    }
                    let group = u16::from_be_bytes([body[1], body[2]]);
                    let pub_len = usize::from(body[3]);
                    if body.len() < 4 + pub_len + 4 {
                        return Err("Truncated ServerKeyExchange".into());
                    }
                    let params_slice = &body[..4 + pub_len];
                    let peer_pub = body[4..4 + pub_len].to_vec();
                    let sig_off = 4 + pub_len;
                    let sig_scheme = u16::from_be_bytes([body[sig_off], body[sig_off + 1]]);
                    let sig_len =
                        u16::from_be_bytes([body[sig_off + 2], body[sig_off + 3]]) as usize;
                    if body.len() < sig_off + 4 + sig_len {
                        return Err("Truncated ServerKeyExchange signature".into());
                    }
                    let mut signed = Vec::with_capacity(64 + params_slice.len());
                    signed.extend_from_slice(client_random);
                    signed.extend_from_slice(server_random);
                    signed.extend_from_slice(params_slice);
                    verify_tls_signature(
                        &cert.pubkey,
                        sig_scheme,
                        &signed,
                        &body[sig_off + 4..sig_off + 4 + sig_len],
                    )?;
                    peer_ecdhe = Some((group, peer_pub));
                }
                13 => {
                    // CertificateRequest — tolerated; send empty cert if needed (most servers don't require)
                }
                14 => {
                    // ServerHelloDone
                    break;
                }
                other => return Err(format!("Unexpected TLS 1.2 handshake message {other}")),
            }
        }

        let (group, peer_pub) = peer_ecdhe.ok_or("Server omitted ECDHE ServerKeyExchange")?;
        let (client_pub, premaster) = match group {
            GROUP_X25519 => {
                let mut priv_k = [0u8; 32];
                fill_random(&mut priv_k)?;
                let pub_k = x25519_public(&priv_k);
                let peer: [u8; 32] = peer_pub
                    .as_slice()
                    .try_into()
                    .map_err(|_| "Invalid X25519 server key".to_owned())?;
                let ss = x25519(&priv_k, &peer);
                if ss.iter().all(|&b| b == 0) {
                    return Err("X25519 shared secret is zero".into());
                }
                (pub_k.to_vec(), ss.to_vec())
            }
            GROUP_SECP256R1 => {
                let p256 = EcCurve::p256();
                let mut priv_b = [0u8; 32];
                fill_random(&mut priv_b)?;
                let mut d = BigUint::from_be_bytes(&priv_b).rem(&p256.n);
                if d.is_zero() {
                    d = BigUint::one();
                }
                let pub_pt = p256.scalar_mul(&d, &p256.generator());
                let peer_pt = p256.parse_uncompressed(&peer_pub)?;
                let ss_pt = p256.scalar_mul(&d, &peer_pt);
                if ss_pt.inf {
                    return Err("P-256 shared secret reached infinity".into());
                }
                (
                    p256.encode_uncompressed(&pub_pt),
                    ss_pt.x.to_be_bytes_padded(32),
                )
            }
            other => return Err(format!("Unsupported TLS 1.2 ECDHE group 0x{other:04x}")),
        };

        // Send ClientKeyExchange (16)
        let mut cke = Vec::with_capacity(5 + client_pub.len());
        let body_len = 1 + client_pub.len();
        cke.push(16);
        cke.push(0);
        cke.push((body_len >> 8) as u8);
        cke.push(body_len as u8);
        cke.push(client_pub.len() as u8);
        cke.extend_from_slice(&client_pub);
        transcript.extend_from_slice(&cke);
        self.write_record(CONTENT_HANDSHAKE, &cke, Some(deadline), Some(cancel))?;

        // Derive master_secret and key_block
        let mut seed_ms = [0u8; 64];
        seed_ms[..32].copy_from_slice(client_random);
        seed_ms[32..].copy_from_slice(server_random);
        let master_secret = tls12_prf(hash_alg, &premaster, b"master secret", &seed_ms, 48);

        let mut seed_kb = [0u8; 64];
        seed_kb[..32].copy_from_slice(server_random);
        seed_kb[32..].copy_from_slice(client_random);
        let key_len = aead.key_len();
        let iv_len = if aead == AeadKind::ChaCha20Poly1305 {
            12
        } else {
            4
        };
        let kb = tls12_prf(
            hash_alg,
            &master_secret,
            b"key expansion",
            &seed_kb,
            2 * key_len + 2 * iv_len,
        );
        let c_key = kb[0..key_len].to_vec();
        let s_key = kb[key_len..2 * key_len].to_vec();
        let c_iv = kb[2 * key_len..2 * key_len + iv_len].to_vec();
        let s_iv = kb[2 * key_len + iv_len..2 * key_len + 2 * iv_len].to_vec();

        // Send ChangeCipherSpec
        self.write_record(
            CONTENT_CHANGE_CIPHER_SPEC,
            &[1u8],
            Some(deadline),
            Some(cancel),
        )?;
        self.write_key = Some(TrafficKey {
            aead,
            key: c_key,
            iv: c_iv,
            seq: 0,
            is_tls13: false,
        });

        // Send encrypted Client Finished
        let th_c = hash_alg.digest(transcript);
        let verify_c = tls12_prf(hash_alg, &master_secret, b"client finished", &th_c, 12);
        let mut cfin = Vec::with_capacity(16);
        cfin.extend_from_slice(&[20, 0, 0, 12]);
        cfin.extend_from_slice(&verify_c);
        transcript.extend_from_slice(&cfin);
        self.write_record(CONTENT_HANDSHAKE, &cfin, Some(deadline), Some(cancel))?;

        // Read server ChangeCipherSpec
        loop {
            let Some((rtype, data)) = self.read_record(Some(deadline), Some(cancel))? else {
                return Err("Peer closed before ChangeCipherSpec".into());
            };
            if rtype == CONTENT_CHANGE_CIPHER_SPEC {
                break;
            }
            if rtype == CONTENT_HANDSHAKE && !data.is_empty() && data[0] == 4 {
                // NewSessionTicket
                transcript.extend_from_slice(&data);
                continue;
            }
            if rtype == CONTENT_ALERT {
                return Err(format!(
                    "Peer sent TLS alert {:?} after ClientFinished",
                    data.get(..2)
                ));
            }
            return Err(format!("Expected ChangeCipherSpec, got {rtype}"));
        }

        self.read_key = Some(TrafficKey {
            aead,
            key: s_key,
            iv: s_iv,
            seq: 0,
            is_tls13: false,
        });
        let (htype, sfin_body, _) = self.read_handshake_msg(deadline, cancel)?;
        if htype != 20 {
            return Err(format!("Expected Server Finished (20), got {htype}"));
        }
        let th_s = hash_alg.digest(transcript);
        let expected_s = tls12_prf(hash_alg, &master_secret, b"server finished", &th_s, 12);
        if !ct_eq(&sfin_body, &expected_s) {
            return Err("TLS 1.2 server Finished verification failed".into());
        }
        self.is_tls13 = false;
        Ok(())
    }

    fn read_app_data(
        &mut self,
        buf: &mut [u8],
        deadline: Option<Instant>,
        cancel: Option<&AtomicBool>,
    ) -> R<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.plain_pos >= self.plain_buf.len() {
            if self.eof {
                return Ok(0);
            }
            self.plain_buf.clear();
            self.plain_pos = 0;
            let Some((rtype, data)) = self.read_record(deadline, cancel)? else {
                self.eof = true;
                return Ok(0);
            };
            match rtype {
                CONTENT_APPLICATION_DATA => {
                    if !data.is_empty() {
                        self.plain_buf = data;
                    }
                }
                CONTENT_HANDSHAKE if self.is_tls13 => {
                    // Post-handshake messages such as NewSessionTicket (4) are valid in TLS 1.3.
                    continue;
                }
                CONTENT_ALERT => {
                    if data.len() >= 2 && data[1] == 0 {
                        // close_notify
                        self.eof = true;
                        return Ok(0);
                    }
                    return Err(format!("TLS alert received: {:?}", data.get(..2)));
                }
                _ => continue,
            }
        }
        let avail = self.plain_buf.len() - self.plain_pos;
        let take = avail.min(buf.len());
        buf[..take].copy_from_slice(&self.plain_buf[self.plain_pos..self.plain_pos + take]);
        self.plain_pos += take;
        Ok(take)
    }

    pub fn write_all_with_cancel(
        &mut self,
        buf: &[u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> R<()> {
        let prev = self.socket.write_timeout().ok().flatten();
        let slice = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(50))
            .max(Duration::from_millis(1));
        let _ = self.socket.set_write_timeout(Some(slice));
        let res = self.write_record(CONTENT_APPLICATION_DATA, buf, Some(deadline), Some(cancel));
        let _ = self.socket.set_write_timeout(prev);
        res
    }

    pub fn read_with_cancel(
        &mut self,
        buf: &mut [u8],
        deadline: Instant,
        cancel: &AtomicBool,
    ) -> R<usize> {
        let prev = self.socket.read_timeout().ok().flatten();
        let slice = deadline
            .saturating_duration_since(Instant::now())
            .min(Duration::from_millis(50))
            .max(Duration::from_millis(1));
        let _ = self.socket.set_read_timeout(Some(slice));
        let res = self.read_app_data(buf, Some(deadline), Some(cancel));
        let _ = self.socket.set_read_timeout(prev);
        res
    }

    pub fn shutdown(&mut self) {
        if !self.closed {
            self.closed = true;
            let _ = self.write_record(CONTENT_ALERT, &[1, 0], None, None);
            let _ = self.socket.shutdown(Shutdown::Write);
        }
    }
}

impl Drop for PureTlsStream {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Read for PureTlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.read_app_data(buf, None, None)
            .map_err(|e| io::Error::new(ErrorKind::Other, e))
    }
}

impl Write for PureTlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        self.write_record(CONTENT_APPLICATION_DATA, buf, None, None)
            .map_err(|e| io::Error::new(ErrorKind::Other, e))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.socket.flush()
    }
}

// ---------------------------------------------------------------------------
// Wire message builders & parsers
// ---------------------------------------------------------------------------

struct ServerHello {
    server_random: [u8; 32],
    cipher_suite: u16,
    selected_version: Option<u16>,
    key_share: Option<(u16, Vec<u8>)>,
}

fn build_client_hello(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    x25519_pub: &[u8; 32],
    p256_pub: &[u8],
) -> Vec<u8> {
    let mut body = Vec::with_capacity(512);
    body.extend_from_slice(&[0x03, 0x03]); // legacy_version = TLS 1.2
    body.extend_from_slice(client_random);
    body.push(32);
    body.extend_from_slice(session_id);

    let suites: [u16; 9] = [
        CS_TLS13_AES_128_GCM_SHA256,
        CS_TLS13_AES_256_GCM_SHA384,
        CS_TLS13_CHACHA20_POLY1305_SHA256,
        CS_TLS12_ECDHE_ECDSA_AES_128_GCM_SHA256,
        CS_TLS12_ECDHE_RSA_AES_128_GCM_SHA256,
        CS_TLS12_ECDHE_ECDSA_AES_256_GCM_SHA384,
        CS_TLS12_ECDHE_RSA_AES_256_GCM_SHA384,
        CS_TLS12_ECDHE_ECDSA_CHACHA20_POLY1305,
        CS_TLS12_ECDHE_RSA_CHACHA20_POLY1305,
    ];
    body.extend_from_slice(&((suites.len() * 2) as u16).to_be_bytes());
    for cs in suites {
        body.extend_from_slice(&cs.to_be_bytes());
    }
    body.extend_from_slice(&[1, 0]); // compression methods: null

    let mut exts = Vec::new();
    // SNI (RFC 6066) — only for DNS hostnames, not raw IP literals.
    if host.parse::<IpAddr>().is_err() && !host.is_empty() {
        let hb = host.as_bytes();
        let entry_len = 1 + 2 + hb.len();
        let list_len = entry_len;
        exts.extend_from_slice(&0x0000u16.to_be_bytes());
        exts.extend_from_slice(&((2 + list_len) as u16).to_be_bytes());
        exts.extend_from_slice(&(list_len as u16).to_be_bytes());
        exts.push(0); // host_name
        exts.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        exts.extend_from_slice(hb);
    }
    // supported_groups: x25519, secp256r1
    exts.extend_from_slice(&0x000au16.to_be_bytes());
    exts.extend_from_slice(&6u16.to_be_bytes());
    exts.extend_from_slice(&4u16.to_be_bytes());
    exts.extend_from_slice(&GROUP_X25519.to_be_bytes());
    exts.extend_from_slice(&GROUP_SECP256R1.to_be_bytes());

    // ec_point_formats: uncompressed
    exts.extend_from_slice(&0x000bu16.to_be_bytes());
    exts.extend_from_slice(&2u16.to_be_bytes());
    exts.extend_from_slice(&[1, 0]);

    // signature_algorithms
    let sig_algs: [u16; 8] = [
        0x0403, // ecdsa_secp256r1_sha256
        0x0503, // ecdsa_secp384r1_sha384
        0x0804, // rsa_pss_rsae_sha256
        0x0805, // rsa_pss_rsae_sha384
        0x0806, // rsa_pss_rsae_sha512
        0x0401, // rsa_pkcs1_sha256
        0x0501, // rsa_pkcs1_sha384
        0x0601, // rsa_pkcs1_sha512
    ];
    exts.extend_from_slice(&0x000du16.to_be_bytes());
    exts.extend_from_slice(&((2 + sig_algs.len() * 2) as u16).to_be_bytes());
    exts.extend_from_slice(&((sig_algs.len() * 2) as u16).to_be_bytes());
    for sa in sig_algs {
        exts.extend_from_slice(&sa.to_be_bytes());
    }

    // supported_versions: TLS 1.3, TLS 1.2
    exts.extend_from_slice(&0x002bu16.to_be_bytes());
    exts.extend_from_slice(&5u16.to_be_bytes());
    exts.push(4);
    exts.extend_from_slice(&[0x03, 0x04, 0x03, 0x03]);

    // key_share (X25519 + secp256r1)
    let ks_entries_len = (4 + x25519_pub.len()) + (4 + p256_pub.len());
    exts.extend_from_slice(&0x0033u16.to_be_bytes());
    exts.extend_from_slice(&((2 + ks_entries_len) as u16).to_be_bytes());
    exts.extend_from_slice(&(ks_entries_len as u16).to_be_bytes());
    exts.extend_from_slice(&GROUP_X25519.to_be_bytes());
    exts.extend_from_slice(&(x25519_pub.len() as u16).to_be_bytes());
    exts.extend_from_slice(x25519_pub);
    exts.extend_from_slice(&GROUP_SECP256R1.to_be_bytes());
    exts.extend_from_slice(&(p256_pub.len() as u16).to_be_bytes());
    exts.extend_from_slice(p256_pub);

    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);

    let mut msg = Vec::with_capacity(4 + body.len());
    msg.push(1); // ClientHello
    msg.push(((body.len() >> 16) & 0xff) as u8);
    msg.push(((body.len() >> 8) & 0xff) as u8);
    msg.push((body.len() & 0xff) as u8);
    msg.extend_from_slice(&body);
    msg
}

fn parse_server_hello(body: &[u8]) -> R<ServerHello> {
    if body.len() < 38 {
        return Err("Truncated ServerHello".into());
    }
    let mut server_random = [0u8; 32];
    server_random.copy_from_slice(&body[2..34]);
    let sid_len = usize::from(body[34]);
    let mut pos = 35 + sid_len;
    if pos + 3 > body.len() {
        return Err("Truncated ServerHello cipher suite".into());
    }
    let cipher_suite = u16::from_be_bytes([body[pos], body[pos + 1]]);
    pos += 3; // suite + compression
    let mut selected_version = None;
    let mut key_share = None;
    if pos + 2 <= body.len() {
        let ext_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
        pos += 2;
        let end = (pos + ext_len).min(body.len());
        while pos + 4 <= end {
            let etype = u16::from_be_bytes([body[pos], body[pos + 1]]);
            let elen = u16::from_be_bytes([body[pos + 2], body[pos + 3]]) as usize;
            pos += 4;
            if pos + elen > end {
                break;
            }
            let edata = &body[pos..pos + elen];
            pos += elen;
            if etype == 0x002b && edata.len() == 2 {
                selected_version = Some(u16::from_be_bytes([edata[0], edata[1]]));
            } else if etype == 0x0033 && edata.len() >= 4 {
                let grp = u16::from_be_bytes([edata[0], edata[1]]);
                let klen = u16::from_be_bytes([edata[2], edata[3]]) as usize;
                if edata.len() >= 4 + klen {
                    key_share = Some((grp, edata[4..4 + klen].to_vec()));
                }
            }
        }
    }
    Ok(ServerHello {
        server_random,
        cipher_suite,
        selected_version,
        key_share,
    })
}

fn parse_tls12_certificates(body: &[u8]) -> R<Vec<Vec<u8>>> {
    if body.len() < 3 {
        return Err("Truncated TLS 1.2 Certificate message".into());
    }
    let total = (usize::from(body[0]) << 16) | (usize::from(body[1]) << 8) | usize::from(body[2]);
    if body.len() < 3 + total {
        return Err("Truncated TLS 1.2 Certificate list".into());
    }
    let mut out = Vec::new();
    let mut pos = 3usize;
    let end = 3 + total;
    while pos + 3 <= end {
        let clen = (usize::from(body[pos]) << 16)
            | (usize::from(body[pos + 1]) << 8)
            | usize::from(body[pos + 2]);
        pos += 3;
        if pos + clen > end {
            return Err("Truncated TLS 1.2 Certificate entry".into());
        }
        out.push(body[pos..pos + clen].to_vec());
        pos += clen;
    }
    Ok(out)
}

fn parse_tls13_certificates(body: &[u8]) -> R<Vec<Vec<u8>>> {
    if body.len() < 4 {
        return Err("Truncated TLS 1.3 Certificate message".into());
    }
    let ctx_len = usize::from(body[0]);
    let mut pos = 1 + ctx_len;
    if pos + 3 > body.len() {
        return Err("Truncated TLS 1.3 Certificate list".into());
    }
    let total = (usize::from(body[pos]) << 16)
        | (usize::from(body[pos + 1]) << 8)
        | usize::from(body[pos + 2]);
    pos += 3;
    let end = pos + total;
    if end > body.len() {
        return Err("TLS 1.3 Certificate list exceeds message".into());
    }
    let mut out = Vec::new();
    while pos + 3 <= end {
        let clen = (usize::from(body[pos]) << 16)
            | (usize::from(body[pos + 1]) << 8)
            | usize::from(body[pos + 2]);
        pos += 3;
        if pos + clen + 2 > end {
            return Err("Truncated TLS 1.3 Certificate entry".into());
        }
        out.push(body[pos..pos + clen].to_vec());
        pos += clen;
        let ext_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
        pos += 2 + ext_len;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// HTTP/1.1 over PureTlsStream (used on Linux and directly unit-tested everywhere)
// ---------------------------------------------------------------------------

const HEAD_LIMIT: usize = 64 * 1024;
const READ_BLOCK: usize = 16 * 1024;

pub(crate) enum Framing {
    Length(usize),
    Chunked,
    UntilEnd,
}

pub(crate) fn head(request: &super::tls_http::Request<'_>) -> Vec<u8> {
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\nConnection: close\r\nAccept: application/json\r\nContent-Length: {}\r\n",
        request.verb,
        request.path,
        request.host,
        request.port,
        request.body.len()
    );
    for (name, value) in request.headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    head.into_bytes()
}

pub(crate) fn status_code(head: &[u8]) -> Option<u16> {
    let end = head.iter().position(|b| *b == b'\r')?;
    std::str::from_utf8(&head[..end])
        .ok()?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

pub(crate) fn framing(head: &[u8]) -> Framing {
    for line in head.split(|b| *b == b'\n').skip(1) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let Some(split) = line.iter().position(|b| *b == b':') else {
            continue;
        };
        let (name, value) = (&line[..split], &line[split + 1..]);
        if name.eq_ignore_ascii_case(b"content-length") {
            let length = std::str::from_utf8(value)
                .map(|text| text.trim().parse::<usize>().ok())
                .unwrap_or(None);
            if let Some(length) = length {
                return Framing::Length(length);
            }
        }
        if name.eq_ignore_ascii_case(b"transfer-encoding")
            && value
                .windows(7)
                .any(|window| window.eq_ignore_ascii_case(b"chunked"))
        {
            return Framing::Chunked;
        }
    }
    Framing::UntilEnd
}

pub(crate) fn chunk_size(line: &[u8]) -> Option<usize> {
    let hex = std::str::from_utf8(line).ok()?.split(';').next()?.trim();
    usize::from_str_radix(hex, 16).ok()
}

pub(crate) fn chunked_complete(raw: &[u8], start: usize) -> bool {
    let mut position = start;
    loop {
        let Some(end) = raw[position..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .map(|index| position + index)
        else {
            return false;
        };
        let Some(size) = chunk_size(&raw[position..end]) else {
            return false;
        };
        position = end + 2;
        if size == 0 {
            return true;
        }
        if raw.len() < position + size + 2 {
            return false;
        }
        position += size + 2;
    }
}

pub(crate) fn dechunk(raw: &[u8], start: usize) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    let mut position = start;
    loop {
        let end = raw[position..]
            .windows(2)
            .position(|w| w == b"\r\n")
            .map(|index| position + index)?;
        let size = chunk_size(&raw[position..end])?;
        position = end + 2;
        if size == 0 {
            return Some(body);
        }
        if raw.len() < position + size + 2 {
            return None;
        }
        body.extend_from_slice(&raw[position..position + size]);
        position += size + 2;
    }
}

pub fn send_cancellable(
    request: &super::tls_http::Request<'_>,
    cancel: &AtomicBool,
) -> R<super::tls_http::Reply> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let deadline = Instant::now() + request.timeout;
    let mut stream = PureTlsStream::connect_cancellable(
        request.host,
        request.port,
        request.connect_timeout,
        request.timeout,
        false,
        cancel,
    )?;
    let mut wire = head(request);
    if !request.body.is_empty() {
        wire.extend_from_slice(request.body);
    }
    stream.write_all_with_cancel(&wire, deadline, cancel)?;

    let mut raw = Vec::new();
    let head_end = loop {
        if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
            break end + 4;
        }
        if raw.len() >= HEAD_LIMIT {
            return Err("The peer sent an incomplete answer".into());
        }
        let mut block = [0u8; READ_BLOCK];
        let count = stream.read_with_cancel(&mut block, deadline, cancel)?;
        if count == 0 {
            return Err("The peer sent an incomplete answer".into());
        }
        raw.extend_from_slice(&block[..count]);
    };

    let head_slice = &raw[..head_end];
    let code = status_code(head_slice).ok_or("The peer sent an incomplete answer")?;
    let limit = head_end.saturating_add(request.max_reply);
    let body = if code == 204 || code == 304 {
        Vec::new()
    } else {
        match framing(head_slice) {
            Framing::Length(length) => {
                let target = head_end.saturating_add(length).min(limit);
                while raw.len() < target {
                    let mut block = [0u8; READ_BLOCK];
                    let count = stream.read_with_cancel(&mut block, deadline, cancel)?;
                    if count == 0 {
                        break;
                    }
                    let take = count.min(target - raw.len());
                    raw.extend_from_slice(&block[..take]);
                }
                raw[head_end..].to_vec()
            }
            Framing::Chunked => {
                while !chunked_complete(&raw, head_end) && raw.len() < limit {
                    let mut block = [0u8; READ_BLOCK];
                    let count = stream.read_with_cancel(&mut block, deadline, cancel)?;
                    if count == 0 {
                        break;
                    }
                    let take = count.min(limit - raw.len());
                    raw.extend_from_slice(&block[..take]);
                }
                dechunk(&raw, head_end).ok_or("The peer sent an incomplete answer")?
            }
            Framing::UntilEnd => {
                while raw.len() < limit {
                    let mut block = [0u8; READ_BLOCK];
                    let count = stream.read_with_cancel(&mut block, deadline, cancel)?;
                    if count == 0 {
                        break;
                    }
                    let take = count.min(limit - raw.len());
                    raw.extend_from_slice(&block[..take]);
                }
                raw[head_end..].to_vec()
            }
        }
    };

    let mut resp_headers = Vec::new();
    if let Ok(head_text) = std::str::from_utf8(&raw[..head_end]) {
        for line in head_text.split("\r\n").skip(1) {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                if !key.is_empty() {
                    resp_headers.push((key.to_owned(), v.trim().to_owned()));
                }
            }
        }
    }
    stream.shutdown();
    Ok(super::tls_http::Reply {
        code,
        headers: resp_headers,
        body,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_and_sha384_match_nist_vectors() {
        let d256 = sha256(b"abc");
        let hex256: String = d256.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex256,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let d384 = sha384(b"abc");
        let hex384: String = d384.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex384,
            "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
        );
    }

    #[test]
    fn x25519_matches_rfc7748_vector() {
        let mut a_priv = [0u8; 32];
        let mut b_priv = [0u8; 32];
        let a_hex = "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a";
        let b_hex = "5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb";
        for i in 0..32 {
            a_priv[i] = u8::from_str_radix(&a_hex[i * 2..i * 2 + 2], 16).unwrap();
            b_priv[i] = u8::from_str_radix(&b_hex[i * 2..i * 2 + 2], 16).unwrap();
        }
        let a_pub = x25519_public(&a_priv);
        let b_pub = x25519_public(&b_priv);
        let s1 = x25519(&a_priv, &b_pub);
        let s2 = x25519(&b_priv, &a_pub);
        assert_eq!(s1, s2);
        let hex: String = s1.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        );
    }

    #[test]
    fn aes_gcm_and_chacha20_poly1305_roundtrip_and_reject_tamper() {
        let key16 = [0x42u8; 16];
        let key32 = [0x37u8; 32];
        let nonce = [0x11u8; 12];
        let aad = b"header";
        let pt = b"streaming radio audio bytes";

        let ct128 = aes_gcm_encrypt(&key16, &nonce, aad, pt).unwrap();
        assert_eq!(aes_gcm_decrypt(&key16, &nonce, aad, &ct128).unwrap(), pt);
        let mut bad = ct128.clone();
        bad[0] ^= 1;
        assert!(aes_gcm_decrypt(&key16, &nonce, aad, &bad).is_err());

        let ct256 = aes_gcm_encrypt(&key32, &nonce, aad, pt).unwrap();
        assert_eq!(aes_gcm_decrypt(&key32, &nonce, aad, &ct256).unwrap(), pt);

        let ct_cc = chacha20_poly1305_encrypt(&key32, &nonce, aad, pt).unwrap();
        assert_eq!(
            chacha20_poly1305_decrypt(&key32, &nonce, aad, &ct_cc).unwrap(),
            pt
        );
        let mut bad_cc = ct_cc.clone();
        bad_cc[3] ^= 0x80;
        assert!(chacha20_poly1305_decrypt(&key32, &nonce, aad, &bad_cc).is_err());
    }

    #[test]
    fn chunked_hex_decoding_and_hostname_matching_work() {
        let raw =
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\na\r\n0123456789\r\n0\r\n\r\n";
        let head_end = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        assert!(chunked_complete(raw, head_end));
        assert_eq!(dechunk(raw, head_end).unwrap(), b"0123456789");

        assert!(dns_pattern_matches("*.example.com", "radio.example.com"));
        assert!(!dns_pattern_matches("*.example.com", "a.b.example.com"));
        assert!(!dns_pattern_matches("*.com", "example.com"));
        assert!(dns_pattern_matches("localhost", "LOCALHOST."));
    }
}
