//! Pure-Rust cryptographic primitives for in-house TLS 1.2 / 1.3 and X.509
//! certificate verification. Zero external libraries, zero unsafe code.

use std::cmp::Ordering;
use std::fs::File;
use std::io::Read;

// ============================================================================
// CSPRNG
// ============================================================================

pub(crate) fn fill_random(buf: &mut [u8]) -> Result<(), String> {
    if buf.is_empty() {
        return Ok(());
    }
    let mut f = File::open("/dev/urandom")
        .map_err(|e| format!("Could not open /dev/urandom for TLS randomness: {e}"))?;
    f.read_exact(buf)
        .map_err(|e| format!("Could not read randomness from /dev/urandom: {e}"))
}

pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ============================================================================
// Hash Algorithms: SHA-1, SHA-256, SHA-384, SHA-512
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HashAlg {
    Sha1,
    Sha256,
    Sha384,
    Sha512,
}

impl HashAlg {
    pub(crate) fn output_len(self) -> usize {
        match self {
            HashAlg::Sha1 => 20,
            HashAlg::Sha256 => 32,
            HashAlg::Sha384 => 48,
            HashAlg::Sha512 => 64,
        }
    }

    pub(crate) fn block_len(self) -> usize {
        match self {
            HashAlg::Sha1 | HashAlg::Sha256 => 64,
            HashAlg::Sha384 | HashAlg::Sha512 => 128,
        }
    }

    pub(crate) fn digest(self, data: &[u8]) -> Vec<u8> {
        match self {
            HashAlg::Sha1 => sha1(data).to_vec(),
            HashAlg::Sha256 => sha256(data).to_vec(),
            HashAlg::Sha384 => sha384(data).to_vec(),
            HashAlg::Sha512 => sha512(data).to_vec(),
        }
    }

    pub(crate) fn hmac(self, key: &[u8], data: &[u8]) -> Vec<u8> {
        let blen = self.block_len();
        let mut k = vec![0u8; blen];
        if key.len() > blen {
            let h = self.digest(key);
            k[..h.len()].copy_from_slice(&h);
        } else {
            k[..key.len()].copy_from_slice(key);
        }
        let mut inner = vec![0x36u8; blen + data.len()];
        for i in 0..blen {
            inner[i] ^= k[i];
        }
        inner[blen..].copy_from_slice(data);
        let inner_hash = self.digest(&inner);

        let mut outer = vec![0x5cu8; blen + inner_hash.len()];
        for i in 0..blen {
            outer[i] ^= k[i];
        }
        outer[blen..].copy_from_slice(&inner_hash);
        self.digest(&outer)
    }
}

pub(crate) fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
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
    for i in 0..5 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for i in 0..8 {
        out[4 * i..4 * i + 4].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

const SHA512_K: [u64; 80] = [
    0x428a_2f98_d728_ae22,
    0x7137_4491_23ef_65cd,
    0xb5c0_fbcf_ec4d_3b2f,
    0xe9b5_dba5_8189_dbbc,
    0x3956_c25b_f348_b538,
    0x59f1_11f1_b605_d019,
    0x923f_82a4_af19_4f9b,
    0xab1c_5ed5_da6d_8118,
    0xd807_aa98_a303_0242,
    0x1283_5b01_4570_6fbe,
    0x2431_85be_4ee4_b28c,
    0x550c_7dc3_d5ff_b4e2,
    0x72be_5d74_f27b_896f,
    0x80de_b1fe_3b16_96b1,
    0x9bdc_06a7_25c7_1235,
    0xc19b_f174_cf69_2694,
    0xe49b_69c1_9ef1_4ad2,
    0xefbe_4786_384f_25e3,
    0x0fc1_9dc6_8b8c_d5b5,
    0x240c_a1cc_77ac_9c65,
    0x2de9_2c6f_592b_0275,
    0x4a74_84aa_6ea6_e483,
    0x5cb0_a9dc_bd41_fbd4,
    0x76f9_88da_8311_53b5,
    0x983e_5152_ee66_dfab,
    0xa831_c66d_2db4_3210,
    0xb003_27c8_98fb_213f,
    0xbf59_7fc7_beef_0ee4,
    0xc6e0_0bf3_3da8_8fc2,
    0xd5a7_9147_930a_a725,
    0x06ca_6351_e003_826f,
    0x1429_2967_0a0e_6e70,
    0x27b7_0a85_46d2_2ffc,
    0x2e1b_2138_5c26_c926,
    0x4d2c_6dfc_5ac4_2aed,
    0x5338_0d13_9d95_b3df,
    0x650a_7354_8baf_63de,
    0x766a_0abb_3c77_b2a8,
    0x81c2_c92e_47ed_aee6,
    0x9272_2c85_1482_353b,
    0xa2bf_e8a1_4cf1_0364,
    0xa81a_664b_bc42_3001,
    0xc24b_8b70_d0f8_9791,
    0xc76c_51a3_0654_be30,
    0xd192_e819_d6ef_5218,
    0xd699_0624_5565_a910,
    0xf40e_3585_5771_202a,
    0x106a_a070_32bb_d1b8,
    0x19a4_c116_b8d2_d0c8,
    0x1e37_6c08_5141_ab53,
    0x2748_774c_df8e_eb99,
    0x34b0_bcb5_e19b_48a8,
    0x391c_0cb3_c5c9_5a63,
    0x4ed8_aa4a_e341_8acb,
    0x5b9c_ca4f_7763_e373,
    0x682e_6ff3_d6b2_b8a3,
    0x748f_82ee_5def_b2fc,
    0x78a5_636f_4317_2f60,
    0x84c8_7814_a1f0_ab72,
    0x8cc7_0208_1a64_39ec,
    0x90be_fffa_2363_1e28,
    0xa450_6ceb_de82_bde9,
    0xbef9_a3f7_b2c6_7915,
    0xc671_78f2_e372_532b,
    0xca27_3ece_ea26_619c,
    0xd186_b8c7_21c0_c207,
    0xeada_7dd6_cde0_eb1e,
    0xf57d_4f7f_ee6e_d178,
    0x06f0_67aa_7217_6fba,
    0x0a63_7dc5_a2c8_98a6,
    0x113f_9804_bef9_0dae,
    0x1b71_0b35_131c_471b,
    0x28db_77f5_2304_7d84,
    0x32ca_ab7b_40c7_2493,
    0x3c9e_be0a_15c9_bebc,
    0x431d_67c4_9c10_0d4c,
    0x4cc5_d4be_cb3e_42b6,
    0x597f_299c_fc65_7e2a,
    0x5fcb_6fab_3ad6_faec,
    0x6c44_198c_4a47_5817,
];

fn sha512_core(mut h: [u64; 8], data: &[u8]) -> [u64; 8] {
    let bit_len = (data.len() as u128) * 8;
    let mut msg = data.to_vec();
    msg.push(0x80);
    while msg.len() % 128 != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes([
                chunk[8 * i],
                chunk[8 * i + 1],
                chunk[8 * i + 2],
                chunk[8 * i + 3],
                chunk[8 * i + 4],
                chunk[8 * i + 5],
                chunk[8 * i + 6],
                chunk[8 * i + 7],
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
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h
}

pub(crate) fn sha384(data: &[u8]) -> [u8; 48] {
    let h = sha512_core(
        [
            0xcbbb_9d5d_c105_9ed8,
            0x629a_292a_367c_d507,
            0x9159_015a_3070_dd17,
            0x152f_ecd8_f70e_5939,
            0x6733_2667_ffc0_0b31,
            0x8eb4_4a87_6858_1511,
            0xdb0c_2e0d_64f9_8fa7,
            0x47b5_481d_befa_4fa4,
        ],
        data,
    );
    let mut out = [0u8; 48];
    for i in 0..6 {
        out[8 * i..8 * i + 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

pub(crate) fn sha512(data: &[u8]) -> [u8; 64] {
    let h = sha512_core(
        [
            0x6a09_e667_f3bc_c908,
            0xbb67_ae85_84ca_a73b,
            0x3c6e_f372_fe94_f82b,
            0xa54f_f53a_5f1d_36f1,
            0x510e_527f_ade6_82d1,
            0x9b05_688c_2b3e_6c1f,
            0x1f83_d9ab_fb41_bd6b,
            0x5be0_cd19_137e_2179,
        ],
        data,
    );
    let mut out = [0u8; 64];
    for i in 0..8 {
        out[8 * i..8 * i + 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

// ============================================================================
// HKDF (RFC 5869 / RFC 8446 §7.1) & TLS 1.2 PRF (RFC 5246 §5)
// ============================================================================

pub(crate) fn hkdf_extract(alg: HashAlg, salt: &[u8], ikm: &[u8]) -> Vec<u8> {
    let zero;
    let key = if salt.is_empty() {
        zero = vec![0u8; alg.output_len()];
        &zero[..]
    } else {
        salt
    };
    alg.hmac(key, ikm)
}

pub(crate) fn hkdf_expand(alg: HashAlg, prk: &[u8], info: &[u8], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut prev: Vec<u8> = Vec::new();
    let mut counter = 1u8;
    while out.len() < len {
        let mut msg = Vec::with_capacity(prev.len() + info.len() + 1);
        msg.extend_from_slice(&prev);
        msg.extend_from_slice(info);
        msg.push(counter);
        prev = alg.hmac(prk, &msg);
        let take = (len - out.len()).min(prev.len());
        out.extend_from_slice(&prev[..take]);
        counter = counter.wrapping_add(1);
    }
    out
}

pub(crate) fn hkdf_expand_label(
    alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    context: &[u8],
    length: usize,
) -> Vec<u8> {
    let full_label_len = 6 + label.len();
    let mut hkdf_label = Vec::with_capacity(2 + 1 + full_label_len + 1 + context.len());
    hkdf_label.extend_from_slice(&(length as u16).to_be_bytes());
    hkdf_label.push(full_label_len as u8);
    hkdf_label.extend_from_slice(b"tls13 ");
    hkdf_label.extend_from_slice(label);
    hkdf_label.push(context.len() as u8);
    hkdf_label.extend_from_slice(context);
    hkdf_expand(alg, secret, &hkdf_label, length)
}

pub(crate) fn derive_secret(
    alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    transcript: &[u8],
) -> Vec<u8> {
    let th = alg.digest(transcript);
    hkdf_expand_label(alg, secret, label, &th, alg.output_len())
}

pub(crate) fn tls12_prf(
    alg: HashAlg,
    secret: &[u8],
    label: &[u8],
    seed: &[u8],
    out_len: usize,
) -> Vec<u8> {
    let mut ls = Vec::with_capacity(label.len() + seed.len());
    ls.extend_from_slice(label);
    ls.extend_from_slice(seed);
    let mut out = Vec::with_capacity(out_len);
    let mut a = alg.hmac(secret, &ls);
    while out.len() < out_len {
        let mut msg = Vec::with_capacity(a.len() + ls.len());
        msg.extend_from_slice(&a);
        msg.extend_from_slice(&ls);
        let block = alg.hmac(secret, &msg);
        let take = (out_len - out.len()).min(block.len());
        out.extend_from_slice(&block[..take]);
        a = alg.hmac(secret, &a);
    }
    out
}

// ============================================================================
// AES-128 & AES-256 + GCM (NIST FIPS 197 + SP 800-38D)
// ============================================================================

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

const AES_RCON: [u8; 11] = [
    0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36,
];

#[inline]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1) * 0x1b)
}

struct AesCipher {
    rounds: usize,
    rk: [[u8; 16]; 15],
}

impl AesCipher {
    fn new(key: &[u8]) -> Result<Self, String> {
        let (nk, nr) = match key.len() {
            16 => (4usize, 10usize),
            32 => (8usize, 14usize),
            n => return Err(format!("Unsupported AES key length {n}")),
        };
        let total_words = 4 * (nr + 1);
        let mut w = [[0u8; 4]; 60];
        for i in 0..nk {
            w[i].copy_from_slice(&key[4 * i..4 * i + 4]);
        }
        for i in nk..total_words {
            let mut t = w[i - 1];
            if i % nk == 0 {
                t = [
                    AES_SBOX[t[1] as usize] ^ AES_RCON[i / nk],
                    AES_SBOX[t[2] as usize],
                    AES_SBOX[t[3] as usize],
                    AES_SBOX[t[0] as usize],
                ];
            } else if nk > 6 && i % nk == 4 {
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
                rk[r][4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
            }
        }
        Ok(Self { rounds: nr, rk })
    }

    fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.rk[0][i];
        }
        for r in 1..self.rounds {
            for b in &mut s {
                *b = AES_SBOX[*b as usize];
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
            // MixColumns
            for c in 0..4 {
                let i = 4 * c;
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
        for i in 0..16 {
            s[i] ^= self.rk[self.rounds][i];
        }
        s
    }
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
    let mut feed = |bytes: &[u8]| {
        for chunk in bytes.chunks(16) {
            for i in 0..chunk.len() {
                y[i] ^= chunk[i];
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

pub(crate) fn aes_gcm_encrypt(
    key: &[u8],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<(Vec<u8>, [u8; 16]), String> {
    let aes = AesCipher::new(key)?;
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
    Ok((ct, tag))
}

pub(crate) fn aes_gcm_decrypt(
    key: &[u8],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Result<Vec<u8>, String> {
    let aes = AesCipher::new(key)?;
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s = ghash(h, aad, ciphertext);
    let ej0 = aes.encrypt_block(&j0);
    let mut expected = [0u8; 16];
    for i in 0..16 {
        expected[i] = s[i] ^ ej0[i];
    }
    if !ct_eq(&expected, tag) {
        return Err("TLS AES-GCM authentication tag mismatch".into());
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
// ChaCha20-Poly1305 (RFC 8439)
// ============================================================================

#[inline]
fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x6170_7865;
    state[1] = 0x3320_646e;
    state[2] = 0x7962_2d32;
    state[3] = 0x6b20_6574;
    for i in 0..8 {
        state[4 + i] =
            u32::from_le_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([
            nonce[4 * i],
            nonce[4 * i + 1],
            nonce[4 * i + 2],
            nonce[4 * i + 3],
        ]);
    }
    let mut w = state;
    for _ in 0..10 {
        quarter_round(&mut w, 0, 4, 8, 12);
        quarter_round(&mut w, 1, 5, 9, 13);
        quarter_round(&mut w, 2, 6, 10, 14);
        quarter_round(&mut w, 3, 7, 11, 15);
        quarter_round(&mut w, 0, 5, 10, 15);
        quarter_round(&mut w, 1, 6, 11, 12);
        quarter_round(&mut w, 2, 7, 8, 13);
        quarter_round(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let v = w[i].wrapping_add(state[i]);
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

fn chacha20_xor(key: &[u8; 32], counter: u32, nonce: &[u8; 12], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut ctr = counter;
    for chunk in data.chunks(64) {
        let block = chacha20_block(key, ctr, nonce);
        for (i, &b) in chunk.iter().enumerate() {
            out.push(b ^ block[i]);
        }
        ctr = ctr.wrapping_add(1);
    }
    out
}

fn poly1305_mac(otk: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    let r0 = u32::from_le_bytes([otk[0], otk[1], otk[2], otk[3]]) & 0x0fff_ffff;
    let r1 = u32::from_le_bytes([otk[4], otk[5], otk[6], otk[7]]) & 0x0fff_fffc;
    let r2 = u32::from_le_bytes([otk[8], otk[9], otk[10], otk[11]]) & 0x0fff_fffc;
    let r3 = u32::from_le_bytes([otk[12], otk[13], otk[14], otk[15]]) & 0x0fff_fffc;
    let r_lo: u128 = u128::from(r0) | (u128::from(r1) << 32);
    let r_hi: u128 = u128::from(r2) | (u128::from(r3) << 32);
    // Use 5x26-bit limbs mod 2^130 - 5 (Donna reference arithmetic)
    let r_full = r_lo | (r_hi << 64);
    let t0 = (r_full & 0x03ff_ffff) as u64;
    let t1 = ((r_full >> 26) & 0x03ff_ffff) as u64;
    let t2 = ((r_full >> 52) & 0x03ff_ffff) as u64;
    let t3 = ((r_full >> 78) & 0x03ff_ffff) as u64;
    let t4 = ((r_full >> 104) & 0x03ff_ffff) as u64;
    let s1 = t1 * 5;
    let s2 = t2 * 5;
    let s3 = t3 * 5;
    let s4 = t4 * 5;

    let (mut h0, mut h1, mut h2, mut h3, mut h4) = (0u64, 0u64, 0u64, 0u64, 0u64);
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let lo = u128::from_le_bytes(blk[..16].try_into().unwrap());
        let hi = u128::from(blk[16]);
        h0 += (lo & 0x03ff_ffff) as u64;
        h1 += ((lo >> 26) & 0x03ff_ffff) as u64;
        h2 += ((lo >> 52) & 0x03ff_ffff) as u64;
        h3 += ((lo >> 78) & 0x03ff_ffff) as u64;
        h4 += ((lo >> 104) | (hi << 24)) as u64;

        let d0 = u128::from(h0) * u128::from(t0)
            + u128::from(h1) * u128::from(s4)
            + u128::from(h2) * u128::from(s3)
            + u128::from(h3) * u128::from(s2)
            + u128::from(h4) * u128::from(s1);
        let mut d1 = u128::from(h0) * u128::from(t1)
            + u128::from(h1) * u128::from(t0)
            + u128::from(h2) * u128::from(s4)
            + u128::from(h3) * u128::from(s3)
            + u128::from(h4) * u128::from(s2);
        let mut d2 = u128::from(h0) * u128::from(t2)
            + u128::from(h1) * u128::from(t1)
            + u128::from(h2) * u128::from(t0)
            + u128::from(h3) * u128::from(s4)
            + u128::from(h4) * u128::from(s3);
        let mut d3 = u128::from(h0) * u128::from(t3)
            + u128::from(h1) * u128::from(t2)
            + u128::from(h2) * u128::from(t1)
            + u128::from(h3) * u128::from(t0)
            + u128::from(h4) * u128::from(s4);
        let mut d4 = u128::from(h0) * u128::from(t4)
            + u128::from(h1) * u128::from(t3)
            + u128::from(h2) * u128::from(t2)
            + u128::from(h3) * u128::from(t1)
            + u128::from(h4) * u128::from(t0);

        let mut c = (d0 >> 26) as u64;
        h0 = (d0 as u64) & 0x03ff_ffff;
        d1 += u128::from(c);
        c = (d1 >> 26) as u64;
        h1 = (d1 as u64) & 0x03ff_ffff;
        d2 += u128::from(c);
        c = (d2 >> 26) as u64;
        h2 = (d2 as u64) & 0x03ff_ffff;
        d3 += u128::from(c);
        c = (d3 >> 26) as u64;
        h3 = (d3 as u64) & 0x03ff_ffff;
        d4 += u128::from(c);
        c = (d4 >> 26) as u64;
        h4 = (d4 as u64) & 0x03ff_ffff;
        h0 += c * 5;
        c = h0 >> 26;
        h0 &= 0x03ff_ffff;
        h1 += c;
    }

    // Full carry + conditional subtraction of p = 2^130 - 5
    let mut c = h1 >> 26;
    h1 &= 0x03ff_ffff;
    h2 += c;
    c = h2 >> 26;
    h2 &= 0x03ff_ffff;
    h3 += c;
    c = h3 >> 26;
    h3 &= 0x03ff_ffff;
    h4 += c;
    c = h4 >> 26;
    h4 &= 0x03ff_ffff;
    h0 += c * 5;
    c = h0 >> 26;
    h0 &= 0x03ff_ffff;
    h1 += c;

    let mut g0 = h0.wrapping_add(5);
    c = g0 >> 26;
    g0 &= 0x03ff_ffff;
    let mut g1 = h1.wrapping_add(c);
    c = g1 >> 26;
    g1 &= 0x03ff_ffff;
    let mut g2 = h2.wrapping_add(c);
    c = g2 >> 26;
    g2 &= 0x03ff_ffff;
    let mut g3 = h3.wrapping_add(c);
    c = g3 >> 26;
    g3 &= 0x03ff_ffff;
    let g4 = h4.wrapping_add(c).wrapping_sub(1 << 26);
    let mask = (g4 >> 63).wrapping_sub(1);
    g0 &= mask;
    g1 &= mask;
    g2 &= mask;
    g3 &= mask;
    let nmask = !mask;
    h0 = (h0 & nmask) | g0;
    h1 = (h1 & nmask) | g1;
    h2 = (h2 & nmask) | g2;
    h3 = (h3 & nmask) | g3;
    h4 = (h4 & nmask) | (g4 & mask);

    let acc: u128 = u128::from(h0)
        | (u128::from(h1) << 26)
        | (u128::from(h2) << 52)
        | (u128::from(h3) << 78)
        | (u128::from(h4) << 104);
    let pad = u128::from_le_bytes(otk[16..32].try_into().unwrap());
    acc.wrapping_add(pad).to_le_bytes()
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

pub(crate) fn chacha20_poly1305_encrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> (Vec<u8>, [u8; 16]) {
    let blk0 = chacha20_block(key, 0, nonce);
    let otk: [u8; 32] = blk0[..32].try_into().unwrap();
    let ct = chacha20_xor(key, 1, nonce, plaintext);
    let mac_data = poly1305_aead_input(aad, &ct);
    let tag = poly1305_mac(&otk, &mac_data);
    (ct, tag)
}

pub(crate) fn chacha20_poly1305_decrypt(
    key: &[u8; 32],
    nonce: &[u8; 12],
    aad: &[u8],
    ciphertext: &[u8],
    tag: &[u8; 16],
) -> Result<Vec<u8>, String> {
    let blk0 = chacha20_block(key, 0, nonce);
    let otk: [u8; 32] = blk0[..32].try_into().unwrap();
    let mac_data = poly1305_aead_input(aad, ciphertext);
    let expected = poly1305_mac(&otk, &mac_data);
    if !ct_eq(&expected, tag) {
        return Err("TLS ChaCha20-Poly1305 authentication tag mismatch".into());
    }
    Ok(chacha20_xor(key, 1, nonce, ciphertext))
}

// ============================================================================
// X25519 (RFC 7748) — Curve25519 Montgomery Ladder in 5x51-bit Limbs
// ============================================================================

#[derive(Clone, Copy)]
struct Fe25519([u64; 5]);

const MASK51: u64 = (1u64 << 51) - 1;

impl Fe25519 {
    const ZERO: Self = Self([0; 5]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    fn from_bytes(b: &[u8; 32]) -> Self {
        let load = |off: usize| -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) };
        let l0 = load(0) & MASK51;
        let l1 = (load(6) >> 3) & MASK51;
        let l2 = (load(12) >> 6) & MASK51;
        let l3 = (load(19) >> 1) & MASK51;
        let l4 = (load(24) >> 12) & MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.0;
        // Full carry reduction
        for _ in 0..2 {
            let c0 = h[0] >> 51;
            h[0] &= MASK51;
            h[1] += c0;
            let c1 = h[1] >> 51;
            h[1] &= MASK51;
            h[2] += c1;
            let c2 = h[2] >> 51;
            h[2] &= MASK51;
            h[3] += c2;
            let c3 = h[3] >> 51;
            h[3] &= MASK51;
            h[4] += c3;
            let c4 = h[4] >> 51;
            h[4] &= MASK51;
            h[0] += c4 * 19;
        }
        // Conditional subtract p = 2^255 - 19
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        let c0 = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c0;
        let c1 = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c1;
        let c2 = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c2;
        let c3 = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c3;
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 4*p to stay non-negative (p = 2^255 - 19 in 5x51-bit limbs)
        const P0: u64 = 0x001f_ffff_ffff_ffb4; // 4 * (2^51 - 19)
        const P1: u64 = 0x001f_ffff_ffff_fffc; // 4 * (2^51 - 1)
        Self([
            self.0[0] + P0 - rhs.0[0],
            self.0[1] + P1 - rhs.0[1],
            self.0[2] + P1 - rhs.0[2],
            self.0[3] + P1 - rhs.0[3],
            self.0[4] + P1 - rhs.0[4],
        ])
    }

    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let b1_19 = u128::from(b[1]) * 19;
        let b2_19 = u128::from(b[2]) * 19;
        let b3_19 = u128::from(b[3]) * 19;
        let b4_19 = u128::from(b[4]) * 19;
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

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        let c0 = t0 >> 51;
        t0 &= u128::from(MASK51);
        t1 += c0;
        let c1 = t1 >> 51;
        t1 &= u128::from(MASK51);
        t2 += c1;
        let c2 = t2 >> 51;
        t2 &= u128::from(MASK51);
        t3 += c2;
        let c3 = t3 >> 51;
        t3 &= u128::from(MASK51);
        t4 += c3;
        let c4 = t4 >> 51;
        t4 &= u128::from(MASK51);
        t0 += c4 * 19;
        let c0b = t0 >> 51;
        t0 &= u128::from(MASK51);
        t1 += c0b;
        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn mul_a24(self) -> Self {
        const A24: u128 = 121665;
        let mut t0 = u128::from(self.0[0]) * A24;
        let mut t1 = u128::from(self.0[1]) * A24;
        let mut t2 = u128::from(self.0[2]) * A24;
        let mut t3 = u128::from(self.0[3]) * A24;
        let mut t4 = u128::from(self.0[4]) * A24;
        let c0 = t0 >> 51;
        t0 &= u128::from(MASK51);
        t1 += c0;
        let c1 = t1 >> 51;
        t1 &= u128::from(MASK51);
        t2 += c1;
        let c2 = t2 >> 51;
        t2 &= u128::from(MASK51);
        t3 += c2;
        let c3 = t3 >> 51;
        t3 &= u128::from(MASK51);
        t4 += c3;
        let c4 = t4 >> 51;
        t4 &= u128::from(MASK51);
        t0 += c4 * 19;
        let c0b = t0 >> 51;
        t0 &= u128::from(MASK51);
        t1 += c0b;
        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn invert(self) -> Self {
        let mut t = self;
        let mut out = Self::ONE;
        // p - 2 = 2^255 - 21
        // Compute via standard binary square-and-multiply on 255-bit exponent
        let exp: [u64; 4] = [
            0xffff_ffff_ffff_ffeb,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0x7fff_ffff_ffff_ffff,
        ];
        for i in 0..255 {
            if ((exp[i / 64] >> (i % 64)) & 1) != 0 {
                out = out.mul(t);
            }
            t = t.sq();
        }
        out
    }

    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let x = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= x;
            b.0[i] ^= x;
        }
    }
}

pub(crate) fn x25519(scalar: &[u8; 32], u_bytes: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let mut u_clamped = *u_bytes;
    u_clamped[31] &= 127;
    let x1 = Fe25519::from_bytes(&u_clamped);
    let mut x2 = Fe25519::ONE;
    let mut z2 = Fe25519::ZERO;
    let mut x3 = x1;
    let mut z3 = Fe25519::ONE;
    let mut swap = 0u64;

    for t in (0..255).rev() {
        let kt = u64::from((k[t / 8] >> (t % 8)) & 1);
        swap ^= kt;
        Fe25519::cswap(swap, &mut x2, &mut x3);
        Fe25519::cswap(swap, &mut z2, &mut z3);
        swap = kt;

        let a = x2.add(z2);
        let aa = a.sq();
        let b = x2.sub(z2);
        let bb = b.sq();
        let e = aa.sub(bb);
        let c = x3.add(z3);
        let d = x3.sub(z3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x3 = da.add(cb).sq();
        z3 = x1.mul(da.sub(cb).sq());
        x2 = aa.mul(bb);
        z2 = e.mul(aa.add(e.mul_a24()));
    }
    Fe25519::cswap(swap, &mut x2, &mut x3);
    Fe25519::cswap(swap, &mut z2, &mut z3);
    x2.mul(z2.invert()).to_bytes()
}

pub(crate) fn x25519_keypair() -> Result<([u8; 32], [u8; 32]), String> {
    let mut privkey = [0u8; 32];
    fill_random(&mut privkey)?;
    let mut base = [0u8; 32];
    base[0] = 9;
    let pubkey = x25519(&privkey, &base);
    Ok((privkey, pubkey))
}

// ============================================================================
// Arbitrary-Precision Unsigned Integer + CIOS Montgomery Arithmetic
// (Used for RSA 1024..4096+, NIST P-256, and NIST P-384)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BigUint {
    /// Little-endian 64-bit limbs, no trailing zero limbs (zero is empty).
    limbs: Vec<u64>,
}

impl BigUint {
    pub(crate) fn zero() -> Self {
        Self { limbs: Vec::new() }
    }

    pub(crate) fn one() -> Self {
        Self { limbs: vec![1] }
    }

    pub(crate) fn from_u64(v: u64) -> Self {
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

    pub(crate) fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    pub(crate) fn is_even(&self) -> bool {
        self.limbs.first().copied().unwrap_or(0) & 1 == 0
    }

    pub(crate) fn from_be_bytes(bytes: &[u8]) -> Self {
        let stripped = bytes
            .iter()
            .position(|&b| b != 0)
            .map_or(&[][..], |i| &bytes[i..]);
        if stripped.is_empty() {
            return Self::zero();
        }
        let n_limbs = (stripped.len() + 7) / 8;
        let mut limbs = vec![0u64; n_limbs];
        for (idx, &b) in stripped.iter().rev().enumerate() {
            limbs[idx / 8] |= u64::from(b) << (8 * (idx % 8));
        }
        let mut out = Self { limbs };
        out.trim();
        out
    }

    pub(crate) fn to_be_bytes_padded(&self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        for i in 0..len {
            let limb_idx = i / 8;
            let shift = 8 * (i % 8);
            let byte = if limb_idx < self.limbs.len() {
                ((self.limbs[limb_idx] >> shift) & 0xff) as u8
            } else {
                0
            };
            out[len - 1 - i] = byte;
        }
        out
    }

    pub(crate) fn bit_len(&self) -> usize {
        if let Some(&top) = self.limbs.last() {
            (self.limbs.len() - 1) * 64 + (64 - top.leading_zeros() as usize)
        } else {
            0
        }
    }

    pub(crate) fn bit(&self, idx: usize) -> bool {
        let l = idx / 64;
        if l >= self.limbs.len() {
            false
        } else {
            ((self.limbs[l] >> (idx % 64)) & 1) != 0
        }
    }

    pub(crate) fn cmp_val(&self, other: &Self) -> Ordering {
        if self.limbs.len() != other.limbs.len() {
            return self.limbs.len().cmp(&other.limbs.len());
        }
        for i in (0..self.limbs.len()).rev() {
            match self.limbs[i].cmp(&other.limbs[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    #[cfg(test)]
    fn mul_val(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let mut out = vec![0u64; self.limbs.len() + other.limbs.len()];
        for (i, &ai) in self.limbs.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &bj) in other.limbs.iter().enumerate() {
                let prod = u128::from(out[i + j]) + u128::from(ai) * u128::from(bj) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + other.limbs.len()] = carry as u64;
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    #[cfg(test)]
    fn add_val(&self, other: &Self) -> Self {
        let n = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let a = u128::from(*self.limbs.get(i).unwrap_or(&0));
            let b = u128::from(*other.limbs.get(i).unwrap_or(&0));
            let sum = a + b + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn sub_val(&self, other: &Self) -> Self {
        let mut out = Vec::with_capacity(self.limbs.len());
        let mut borrow = 0u128;
        for i in 0..self.limbs.len() {
            let a = u128::from(self.limbs[i]);
            let b = u128::from(*other.limbs.get(i).unwrap_or(&0)) + borrow;
            if a >= b {
                out.push((a - b) as u64);
                borrow = 0;
            } else {
                out.push(((1u128 << 64) + a - b) as u64);
                borrow = 1;
            }
        }
        let mut res = Self { limbs: out };
        res.trim();
        res
    }

    fn shl1(&mut self) {
        let mut carry = 0u64;
        for limb in &mut self.limbs {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if carry != 0 {
            self.limbs.push(carry);
        }
    }

    pub(crate) fn rem(&self, modulus: &Self) -> Self {
        if modulus.is_zero() || self.cmp_val(modulus) == Ordering::Less {
            return self.clone();
        }
        let mut r = Self::zero();
        for i in (0..self.bit_len()).rev() {
            r.shl1();
            if self.bit(i) {
                if r.limbs.is_empty() {
                    r.limbs.push(1);
                } else {
                    r.limbs[0] |= 1;
                }
            }
            if r.cmp_val(modulus) != Ordering::Less {
                r = r.sub_val(modulus);
            }
        }
        r
    }
}

/// Montgomery modular arithmetic context for any odd modulus `n > 1`.
pub(crate) struct MontCtx {
    n: Vec<u64>,
    k: usize,
    n0_inv: u64,
    r_mod_n: Vec<u64>,
    r2_mod_n: Vec<u64>,
}

impl MontCtx {
    pub(crate) fn new(modulus: &BigUint) -> Result<Self, String> {
        if modulus.is_zero()
            || modulus.is_even()
            || modulus.cmp_val(&BigUint::one()) != Ordering::Greater
        {
            return Err("Montgomery modulus must be odd and > 1".into());
        }
        let k = modulus.limbs.len();
        let n = modulus.limbs.clone();
        let n0 = n[0];
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
        }
        let n0_inv = inv.wrapping_neg();

        // Compute R mod n = 2^(64*k) mod n and R^2 mod n = 2^(128*k) mod n
        let mut cur = BigUint::one();
        let mut r_mod_n = BigUint::zero();
        for step in 0..(128 * k) {
            cur.shl1();
            if cur.cmp_val(modulus) != Ordering::Less {
                cur = cur.sub_val(modulus);
            }
            if step + 1 == 64 * k {
                r_mod_n = cur.clone();
            }
        }
        let mut r_limbs = r_mod_n.limbs;
        r_limbs.resize(k, 0);
        let mut r2_limbs = cur.limbs;
        r2_limbs.resize(k, 0);
        Ok(Self {
            n,
            k,
            n0_inv,
            r_mod_n: r_limbs,
            r2_mod_n: r2_limbs,
        })
    }

    fn sub_if_ge(&self, a: &mut [u64], extra: u64) {
        let ge = if extra != 0 {
            true
        } else {
            let mut cmp = Ordering::Equal;
            for i in (0..self.k).rev() {
                if a[i] != self.n[i] {
                    cmp = a[i].cmp(&self.n[i]);
                    break;
                }
            }
            cmp != Ordering::Less
        };
        if ge {
            let mut borrow = 0u128;
            for i in 0..self.k {
                let ai = u128::from(a[i]);
                let ni = u128::from(self.n[i]) + borrow;
                if ai >= ni {
                    a[i] = (ai - ni) as u64;
                    borrow = 0;
                } else {
                    a[i] = ((1u128 << 64) + ai - ni) as u64;
                    borrow = 1;
                }
            }
        }
    }

    /// CIOS Montgomery multiplication: computes `a * b * R^-1 mod n`.
    pub(crate) fn mont_mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let k = self.k;
        let mut t = vec![0u64; k + 2];
        for i in 0..k {
            let mut c = 0u128;
            let ai = u128::from(a[i]);
            for j in 0..k {
                let prod = u128::from(t[j]) + ai * u128::from(b[j]) + c;
                t[j] = prod as u64;
                c = prod >> 64;
            }
            let sum = u128::from(t[k]) + c;
            t[k] = sum as u64;
            t[k + 1] = (sum >> 64) as u64;

            let m = t[0].wrapping_mul(self.n0_inv);
            let mu = u128::from(m);
            let mut c = (u128::from(t[0]) + mu * u128::from(self.n[0])) >> 64;
            for j in 1..k {
                let prod = u128::from(t[j]) + mu * u128::from(self.n[j]) + c;
                t[j - 1] = prod as u64;
                c = prod >> 64;
            }
            let sum = u128::from(t[k]) + c;
            t[k - 1] = sum as u64;
            t[k] = (t[k + 1] as u128 + (sum >> 64)) as u64;
            t[k + 1] = 0;
        }
        let extra = t[k];
        let mut res = t[..k].to_vec();
        self.sub_if_ge(&mut res, extra);
        res
    }

    pub(crate) fn to_mont(&self, val: &BigUint) -> Vec<u64> {
        let n_big = BigUint {
            limbs: self.n.clone(),
        };
        let reduced = if val.cmp_val(&n_big) != Ordering::Less {
            val.rem(&n_big)
        } else {
            val.clone()
        };
        let mut limbs = reduced.limbs;
        limbs.resize(self.k, 0);
        self.mont_mul(&limbs, &self.r2_mod_n)
    }

    pub(crate) fn from_mont(&self, mont: &[u64]) -> BigUint {
        let mut one = vec![0u64; self.k];
        one[0] = 1;
        let limbs = self.mont_mul(mont, &one);
        let mut out = BigUint { limbs };
        out.trim();
        out
    }

    pub(crate) fn add_mont(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; self.k];
        let mut carry = 0u128;
        for i in 0..self.k {
            let s = u128::from(a[i]) + u128::from(b[i]) + carry;
            out[i] = s as u64;
            carry = s >> 64;
        }
        self.sub_if_ge(&mut out, carry as u64);
        out
    }

    pub(crate) fn sub_mont(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; self.k];
        let mut borrow = 0u128;
        for i in 0..self.k {
            let ai = u128::from(a[i]);
            let bi = u128::from(b[i]) + borrow;
            if ai >= bi {
                out[i] = (ai - bi) as u64;
                borrow = 0;
            } else {
                out[i] = ((1u128 << 64) + ai - bi) as u64;
                borrow = 1;
            }
        }
        if borrow != 0 {
            let mut carry = 0u128;
            for i in 0..self.k {
                let s = u128::from(out[i]) + u128::from(self.n[i]) + carry;
                out[i] = s as u64;
                carry = s >> 64;
            }
        }
        out
    }

    pub(crate) fn mod_pow(&self, base: &BigUint, exp: &BigUint) -> BigUint {
        let mut result = self.r_mod_n.clone();
        let mut b = self.to_mont(base);
        for i in 0..exp.bit_len() {
            if exp.bit(i) {
                result = self.mont_mul(&result, &b);
            }
            b = self.mont_mul(&b, &b);
        }
        self.from_mont(&result)
    }

    pub(crate) fn mont_pow(&self, base_mont: &[u64], exp: &BigUint) -> Vec<u64> {
        let mut result = self.r_mod_n.clone();
        let mut b = base_mont.to_vec();
        for i in 0..exp.bit_len() {
            if exp.bit(i) {
                result = self.mont_mul(&result, &b);
            }
            b = self.mont_mul(&b, &b);
        }
        result
    }

    /// Fermat modular inverse `a^(p - 2) mod p` (in Montgomery domain) for prime `p`.
    pub(crate) fn mont_inv_prime(&self, a_mont: &[u64]) -> Vec<u64> {
        let p = BigUint {
            limbs: self.n.clone(),
        };
        let exp = p.sub_val(&BigUint::from_u64(2));
        self.mont_pow(a_mont, &exp)
    }
}

// ============================================================================
// Short Weierstrass Prime Curves (y^2 = x^3 - 3x + b mod p): P-256 & P-384
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EcCurve {
    P256,
    P384,
}

struct CurveParams {
    coord_len: usize,
    p: BigUint,
    n: BigUint,
    b: BigUint,
    gx: BigUint,
    gy: BigUint,
    p_ctx: MontCtx,
    n_ctx: MontCtx,
}

impl EcCurve {
    #[cfg(test)]
    pub(crate) fn coord_len(self) -> usize {
        match self {
            EcCurve::P256 => 32,
            EcCurve::P384 => 48,
        }
    }

    fn params(self) -> CurveParams {
        match self {
            EcCurve::P256 => {
                let p = BigUint::from_be_bytes(&[
                    0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                ]);
                let n = BigUint::from_be_bytes(&[
                    0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xbc, 0xe6, 0xfa, 0xad, 0xa7, 0x17, 0x9e, 0x84, 0xf3, 0xb9,
                    0xca, 0xc2, 0xfc, 0x63, 0x25, 0x51,
                ]);
                let b = BigUint::from_be_bytes(&[
                    0x5a, 0xc6, 0x35, 0xd8, 0xaa, 0x3a, 0x93, 0xe7, 0xb3, 0xeb, 0xbd, 0x55, 0x76,
                    0x98, 0x86, 0xbc, 0x65, 0x1d, 0x06, 0xb0, 0xcc, 0x53, 0xb0, 0xf6, 0x3b, 0xce,
                    0x3c, 0x3e, 0x27, 0xd2, 0x60, 0x4b,
                ]);
                let gx = BigUint::from_be_bytes(&[
                    0x6b, 0x17, 0xd1, 0xf2, 0xe1, 0x2c, 0x42, 0x47, 0xf8, 0xbc, 0xe6, 0xe5, 0x63,
                    0xa4, 0x40, 0xf2, 0x77, 0x03, 0x7d, 0x81, 0x2d, 0xeb, 0x33, 0xa0, 0xf4, 0xa1,
                    0x39, 0x45, 0xd8, 0x98, 0xc2, 0x96,
                ]);
                let gy = BigUint::from_be_bytes(&[
                    0x4f, 0xe3, 0x42, 0xe2, 0xfe, 0x1a, 0x7f, 0x9b, 0x8e, 0xe7, 0xeb, 0x4a, 0x7c,
                    0x0f, 0x9e, 0x16, 0x2b, 0xce, 0x33, 0x57, 0x6b, 0x31, 0x5e, 0xce, 0xcb, 0xb6,
                    0x40, 0x68, 0x37, 0xbf, 0x51, 0xf5,
                ]);
                let p_ctx = MontCtx::new(&p).unwrap();
                let n_ctx = MontCtx::new(&n).unwrap();
                CurveParams {
                    coord_len: 32,
                    p,
                    n,
                    b,
                    gx,
                    gy,
                    p_ctx,
                    n_ctx,
                }
            }
            EcCurve::P384 => {
                let p = BigUint::from_be_bytes(&[
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xfe, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00,
                    0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff,
                ]);
                let n = BigUint::from_be_bytes(&[
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
                    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xc7, 0x63,
                    0x4d, 0x81, 0xf4, 0x37, 0x2d, 0xdf, 0x58, 0x1a, 0x0d, 0xb2, 0x48, 0xb0, 0xa7,
                    0x7a, 0xec, 0xec, 0x19, 0x6a, 0xcc, 0xc5, 0x29, 0x73,
                ]);
                let b = BigUint::from_be_bytes(&[
                    0xb3, 0x31, 0x2f, 0xa7, 0xe2, 0x3e, 0xe7, 0xe4, 0x98, 0x8e, 0x05, 0x6b, 0xe3,
                    0xf8, 0x2d, 0x19, 0x18, 0x1d, 0x9c, 0x6e, 0xfe, 0x81, 0x41, 0x12, 0x03, 0x14,
                    0x08, 0x8f, 0x50, 0x13, 0x87, 0x5a, 0xc6, 0x56, 0x39, 0x8d, 0x8a, 0x2e, 0xd1,
                    0x9d, 0x2a, 0x85, 0xc8, 0xed, 0xd3, 0xec, 0x2a, 0xef,
                ]);
                let gx = BigUint::from_be_bytes(&[
                    0xaa, 0x87, 0xca, 0x22, 0xbe, 0x8b, 0x05, 0x37, 0x8e, 0xb1, 0xc7, 0x1e, 0xf3,
                    0x20, 0xad, 0x74, 0x6e, 0x1d, 0x3b, 0x62, 0x8b, 0xa7, 0x9b, 0x98, 0x59, 0xf7,
                    0x41, 0xe0, 0x82, 0x54, 0x2a, 0x38, 0x55, 0x02, 0xf2, 0x5d, 0xbf, 0x55, 0x29,
                    0x6c, 0x3a, 0x54, 0x5e, 0x38, 0x72, 0x76, 0x0a, 0xb7,
                ]);
                let gy = BigUint::from_be_bytes(&[
                    0x36, 0x17, 0xde, 0x4a, 0x96, 0x26, 0x2c, 0x6f, 0x5d, 0x9e, 0x98, 0xbf, 0x92,
                    0x92, 0xdc, 0x29, 0xf8, 0xf4, 0x1d, 0xbd, 0x28, 0x9a, 0x14, 0x7c, 0xe9, 0xda,
                    0x31, 0x13, 0xb5, 0xf0, 0xb8, 0xc0, 0x0a, 0x60, 0xb1, 0xce, 0x1d, 0x7e, 0x81,
                    0x9d, 0x7a, 0x43, 0x1d, 0x7c, 0x90, 0xea, 0x0e, 0x5f,
                ]);
                let p_ctx = MontCtx::new(&p).unwrap();
                let n_ctx = MontCtx::new(&n).unwrap();
                CurveParams {
                    coord_len: 48,
                    p,
                    n,
                    b,
                    gx,
                    gy,
                    p_ctx,
                    n_ctx,
                }
            }
        }
    }
}

#[derive(Clone)]
struct JacPoint {
    x: Vec<u64>,
    y: Vec<u64>,
    z: Vec<u64>,
    inf: bool,
}

impl JacPoint {
    fn infinity(k: usize) -> Self {
        Self {
            x: vec![0; k],
            y: vec![0; k],
            z: vec![0; k],
            inf: true,
        }
    }

    fn from_affine(ctx: &MontCtx, x: &BigUint, y: &BigUint) -> Self {
        Self {
            x: ctx.to_mont(x),
            y: ctx.to_mont(y),
            z: ctx.r_mod_n.clone(),
            inf: false,
        }
    }

    fn to_affine(&self, ctx: &MontCtx) -> Option<(BigUint, BigUint)> {
        if self.inf || self.z.iter().all(|&w| w == 0) {
            return None;
        }
        let z_inv = ctx.mont_inv_prime(&self.z);
        let z_inv2 = ctx.mont_mul(&z_inv, &z_inv);
        let z_inv3 = ctx.mont_mul(&z_inv2, &z_inv);
        let ax = ctx.from_mont(&ctx.mont_mul(&self.x, &z_inv2));
        let ay = ctx.from_mont(&ctx.mont_mul(&self.y, &z_inv3));
        Some((ax, ay))
    }
}

/// Jacobian point doubling for curves with `a = -3` (`y^2 = x^3 - 3x + b`).
fn ec_double(ctx: &MontCtx, p: &JacPoint) -> JacPoint {
    if p.inf || p.y.iter().all(|&w| w == 0) {
        return JacPoint::infinity(ctx.k);
    }
    let delta = ctx.mont_mul(&p.z, &p.z);
    let gamma = ctx.mont_mul(&p.y, &p.y);
    let beta = ctx.mont_mul(&p.x, &gamma);
    // alpha = 3 * (X - delta) * (X + delta)
    let x_minus_d = ctx.sub_mont(&p.x, &delta);
    let x_plus_d = ctx.add_mont(&p.x, &delta);
    let prod = ctx.mont_mul(&x_minus_d, &x_plus_d);
    let alpha = ctx.add_mont(&ctx.add_mont(&prod, &prod), &prod);

    // X3 = alpha^2 - 8*beta
    let alpha2 = ctx.mont_mul(&alpha, &alpha);
    let beta2 = ctx.add_mont(&beta, &beta);
    let beta4 = ctx.add_mont(&beta2, &beta2);
    let beta8 = ctx.add_mont(&beta4, &beta4);
    let x3 = ctx.sub_mont(&alpha2, &beta8);

    // Z3 = (Y + Z)^2 - gamma - delta
    let y_plus_z = ctx.add_mont(&p.y, &p.z);
    let z3 = ctx.sub_mont(
        &ctx.sub_mont(&ctx.mont_mul(&y_plus_z, &y_plus_z), &gamma),
        &delta,
    );

    // Y3 = alpha * (4*beta - X3) - 8*gamma^2
    let gamma2 = ctx.mont_mul(&gamma, &gamma);
    let g2 = ctx.add_mont(&gamma2, &gamma2);
    let g4 = ctx.add_mont(&g2, &g2);
    let g8 = ctx.add_mont(&g4, &g4);
    let y3 = ctx.sub_mont(&ctx.mont_mul(&alpha, &ctx.sub_mont(&beta4, &x3)), &g8);
    JacPoint {
        x: x3,
        y: y3,
        z: z3,
        inf: false,
    }
}

fn ec_add(ctx: &MontCtx, p: &JacPoint, q: &JacPoint) -> JacPoint {
    if p.inf {
        return q.clone();
    }
    if q.inf {
        return p.clone();
    }
    let z1z1 = ctx.mont_mul(&p.z, &p.z);
    let z2z2 = ctx.mont_mul(&q.z, &q.z);
    let u1 = ctx.mont_mul(&p.x, &z2z2);
    let u2 = ctx.mont_mul(&q.x, &z1z1);
    let s1 = ctx.mont_mul(&p.y, &ctx.mont_mul(&q.z, &z2z2));
    let s2 = ctx.mont_mul(&q.y, &ctx.mont_mul(&p.z, &z1z1));
    let h = ctx.sub_mont(&u2, &u1);
    let r = ctx.sub_mont(&s2, &s1);
    if h.iter().all(|&w| w == 0) {
        if r.iter().all(|&w| w == 0) {
            return ec_double(ctx, p);
        } else {
            return JacPoint::infinity(ctx.k);
        }
    }
    let hh = ctx.mont_mul(&h, &h);
    let hhh = ctx.mont_mul(&h, &hh);
    let v = ctx.mont_mul(&u1, &hh);
    let v2 = ctx.add_mont(&v, &v);
    let x3 = ctx.sub_mont(&ctx.sub_mont(&ctx.mont_mul(&r, &r), &hhh), &v2);
    let y3 = ctx.sub_mont(
        &ctx.mont_mul(&r, &ctx.sub_mont(&v, &x3)),
        &ctx.mont_mul(&s1, &hhh),
    );
    let z3 = ctx.mont_mul(&ctx.mont_mul(&p.z, &q.z), &h);
    JacPoint {
        x: x3,
        y: y3,
        z: z3,
        inf: false,
    }
}

fn ec_scalar_mul(ctx: &MontCtx, base: &JacPoint, scalar: &BigUint) -> JacPoint {
    let mut acc = JacPoint::infinity(ctx.k);
    let mut cur = base.clone();
    for i in 0..scalar.bit_len() {
        if scalar.bit(i) {
            acc = ec_add(ctx, &acc, &cur);
        }
        cur = ec_double(ctx, &cur);
    }
    acc
}

fn ec_parse_uncompressed(params: &CurveParams, bytes: &[u8]) -> Result<JacPoint, String> {
    let cl = params.coord_len;
    if bytes.len() != 1 + 2 * cl || bytes[0] != 0x04 {
        return Err("Expected uncompressed EC public key".into());
    }
    let x = BigUint::from_be_bytes(&bytes[1..1 + cl]);
    let y = BigUint::from_be_bytes(&bytes[1 + cl..1 + 2 * cl]);
    if x.cmp_val(&params.p) != Ordering::Less || y.cmp_val(&params.p) != Ordering::Less {
        return Err("EC point coordinates out of field".into());
    }
    // Check on-curve: y^2 == x^3 - 3x + b (mod p)
    let xm = params.p_ctx.to_mont(&x);
    let ym = params.p_ctx.to_mont(&y);
    let bm = params.p_ctx.to_mont(&params.b);
    let lhs = params.p_ctx.mont_mul(&ym, &ym);
    let x2 = params.p_ctx.mont_mul(&xm, &xm);
    let x3 = params.p_ctx.mont_mul(&x2, &xm);
    let three_x = params.p_ctx.add_mont(&params.p_ctx.add_mont(&xm, &xm), &xm);
    let rhs = params
        .p_ctx
        .add_mont(&params.p_ctx.sub_mont(&x3, &three_x), &bm);
    if lhs != rhs {
        return Err("EC point is not on the curve".into());
    }
    Ok(JacPoint::from_affine(&params.p_ctx, &x, &y))
}

pub(crate) fn ecdhe_keypair(curve: EcCurve) -> Result<(Vec<u8>, Vec<u8>), String> {
    let params = curve.params();
    let cl = params.coord_len;
    let mut priv_bytes = vec![0u8; cl];
    let d = loop {
        fill_random(&mut priv_bytes)?;
        let cand = BigUint::from_be_bytes(&priv_bytes);
        if !cand.is_zero() && cand.cmp_val(&params.n) == Ordering::Less {
            break cand;
        }
    };
    let g = JacPoint::from_affine(&params.p_ctx, &params.gx, &params.gy);
    let q = ec_scalar_mul(&params.p_ctx, &g, &d);
    let (qx, qy) = q
        .to_affine(&params.p_ctx)
        .ok_or("Generated EC point at infinity")?;
    let mut pub_uncompressed = Vec::with_capacity(1 + 2 * cl);
    pub_uncompressed.push(0x04);
    pub_uncompressed.extend_from_slice(&qx.to_be_bytes_padded(cl));
    pub_uncompressed.extend_from_slice(&qy.to_be_bytes_padded(cl));
    Ok((d.to_be_bytes_padded(cl), pub_uncompressed))
}

pub(crate) fn ecdhe_shared_secret(
    curve: EcCurve,
    priv_bytes: &[u8],
    peer_uncompressed: &[u8],
) -> Result<Vec<u8>, String> {
    let params = curve.params();
    let d = BigUint::from_be_bytes(priv_bytes);
    if d.is_zero() || d.cmp_val(&params.n) != Ordering::Less {
        return Err("Invalid ECDHE private scalar".into());
    }
    let peer = ec_parse_uncompressed(&params, peer_uncompressed)?;
    let shared = ec_scalar_mul(&params.p_ctx, &peer, &d);
    let (sx, _) = shared
        .to_affine(&params.p_ctx)
        .ok_or("ECDHE shared point at infinity")?;
    Ok(sx.to_be_bytes_padded(params.coord_len))
}

/// Verify a DER-encoded ECDSA signature `(SEQUENCE { INTEGER r, INTEGER s })`
/// against an uncompressed public key and hash algorithm.
pub(crate) fn ecdsa_verify_der(
    curve: EcCurve,
    pubkey_uncompressed: &[u8],
    hash_alg: HashAlg,
    message: &[u8],
    der_sig: &[u8],
) -> Result<(), String> {
    let (r_bytes, s_bytes) = parse_ecdsa_der_rs(der_sig)?;
    let params = curve.params();
    let r = BigUint::from_be_bytes(r_bytes);
    let s = BigUint::from_be_bytes(s_bytes);
    if r.is_zero()
        || r.cmp_val(&params.n) != Ordering::Less
        || s.is_zero()
        || s.cmp_val(&params.n) != Ordering::Less
    {
        return Err("ECDSA signature scalars out of range".into());
    }
    let q = ec_parse_uncompressed(&params, pubkey_uncompressed)?;
    let digest = hash_alg.digest(message);
    let cl = params.coord_len;
    // Truncate leftmost bits of digest to curve order bit length when digest is longer
    let z = if digest.len() > cl {
        BigUint::from_be_bytes(&digest[..cl])
    } else {
        BigUint::from_be_bytes(&digest)
    };
    let s_mont = params.n_ctx.to_mont(&s);
    let w_mont = params.n_ctx.mont_inv_prime(&s_mont);
    let z_mont = params.n_ctx.to_mont(&z);
    let r_mont = params.n_ctx.to_mont(&r);
    let u1 = params
        .n_ctx
        .from_mont(&params.n_ctx.mont_mul(&z_mont, &w_mont));
    let u2 = params
        .n_ctx
        .from_mont(&params.n_ctx.mont_mul(&r_mont, &w_mont));

    let g = JacPoint::from_affine(&params.p_ctx, &params.gx, &params.gy);
    let p1 = ec_scalar_mul(&params.p_ctx, &g, &u1);
    let p2 = ec_scalar_mul(&params.p_ctx, &q, &u2);
    let sum = ec_add(&params.p_ctx, &p1, &p2);
    let (rx, _) = sum
        .to_affine(&params.p_ctx)
        .ok_or("ECDSA verification point at infinity")?;
    let v = rx.rem(&params.n);
    if v == r {
        Ok(())
    } else {
        Err("ECDSA signature verification failed".into())
    }
}

fn parse_ecdsa_der_rs(der: &[u8]) -> Result<(&[u8], &[u8]), String> {
    if der.len() < 8 || der[0] != 0x30 {
        return Err("Invalid ECDSA DER signature".into());
    }
    let (seq_len, mut pos) = read_der_len(&der[1..])?;
    pos += 1;
    if pos + seq_len != der.len() {
        return Err("Trailing bytes in ECDSA DER signature".into());
    }
    if pos >= der.len() || der[pos] != 0x02 {
        return Err("Missing ECDSA r integer".into());
    }
    let (r_len, hdr) = read_der_len(&der[pos + 1..])?;
    pos += 1 + hdr;
    if pos + r_len > der.len() || r_len == 0 {
        return Err("Truncated ECDSA r integer".into());
    }
    let r = &der[pos..pos + r_len];
    pos += r_len;
    if pos >= der.len() || der[pos] != 0x02 {
        return Err("Missing ECDSA s integer".into());
    }
    let (s_len, hdr) = read_der_len(&der[pos + 1..])?;
    pos += 1 + hdr;
    if pos + s_len != der.len() || s_len == 0 {
        return Err("Invalid ECDSA s integer".into());
    }
    let s = &der[pos..pos + s_len];
    Ok((r, s))
}

fn read_der_len(buf: &[u8]) -> Result<(usize, usize), String> {
    if buf.is_empty() {
        return Err("Truncated DER length".into());
    }
    if buf[0] < 0x80 {
        return Ok((buf[0] as usize, 1));
    }
    let n = (buf[0] & 0x7f) as usize;
    if n == 0 || n > 4 || buf.len() < 1 + n {
        return Err("Invalid DER length encoding".into());
    }
    let mut len = 0usize;
    for i in 0..n {
        len = (len << 8) | (buf[1 + i] as usize);
    }
    Ok((len, 1 + n))
}

// ============================================================================
// RSA PKCS#1 v1.5 & RSA-PSS Verification (+ Signing for Pure-Rust Test Server)
// ============================================================================

fn rsa_mod_len_bytes(n: &BigUint) -> usize {
    (n.bit_len() + 7) / 8
}

/// RFC 8017 §8.2.2 RSASSA-PKCS1-v1_5 verification.
pub(crate) fn rsa_pkcs1_verify(
    n_bytes: &[u8],
    e_bytes: &[u8],
    hash_alg: HashAlg,
    message: &[u8],
    signature: &[u8],
) -> Result<(), String> {
    let n = BigUint::from_be_bytes(n_bytes);
    let e = BigUint::from_be_bytes(e_bytes);
    let k = rsa_mod_len_bytes(&n);
    if k < 128 || signature.len() != k {
        return Err("Invalid RSA modulus or signature length".into());
    }
    let s = BigUint::from_be_bytes(signature);
    if s.cmp_val(&n) != Ordering::Less {
        return Err("RSA signature integer out of range".into());
    }
    let ctx = MontCtx::new(&n)?;
    let em = ctx.mod_pow(&s, &e).to_be_bytes_padded(k);
    let digest = hash_alg.digest(message);
    let prefix: &[u8] = match hash_alg {
        HashAlg::Sha1 => &[
            0x30, 0x21, 0x30, 0x09, 0x06, 0x05, 0x2b, 0x0e, 0x03, 0x02, 0x1a, 0x05, 0x00, 0x04,
            0x14,
        ],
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
        return Err("RSA key too small for PKCS#1 v1.5 digest".into());
    }
    let ps_len = k - t_len - 3;
    let mut expected = Vec::with_capacity(k);
    expected.push(0x00);
    expected.push(0x01);
    expected.resize(2 + ps_len, 0xff);
    expected.push(0x00);
    expected.extend_from_slice(prefix);
    expected.extend_from_slice(&digest);
    if ct_eq(&em, &expected) {
        Ok(())
    } else {
        Err("RSA PKCS#1 v1.5 signature verification failed".into())
    }
}

fn mgf1(hash_alg: HashAlg, seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(out_len);
    let mut counter = 0u32;
    let mut input = Vec::with_capacity(seed.len() + 4);
    while out.len() < out_len {
        input.clear();
        input.extend_from_slice(seed);
        input.extend_from_slice(&counter.to_be_bytes());
        let h = hash_alg.digest(&input);
        let take = (out_len - out.len()).min(h.len());
        out.extend_from_slice(&h[..take]);
        counter = counter.wrapping_add(1);
    }
    out
}

/// RFC 8017 §8.1.2 / §9.1.2 RSASSA-PSS verification.
pub(crate) fn rsa_pss_verify(
    n_bytes: &[u8],
    e_bytes: &[u8],
    hash_alg: HashAlg,
    mgf_alg: HashAlg,
    salt_len: Option<usize>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), String> {
    let n = BigUint::from_be_bytes(n_bytes);
    let e = BigUint::from_be_bytes(e_bytes);
    let mod_bits = n.bit_len();
    let k = rsa_mod_len_bytes(&n);
    if k < 128 || signature.len() != k {
        return Err("Invalid RSA-PSS modulus or signature length".into());
    }
    let s = BigUint::from_be_bytes(signature);
    if s.cmp_val(&n) != Ordering::Less {
        return Err("RSA-PSS signature integer out of range".into());
    }
    let ctx = MontCtx::new(&n)?;
    let em_bits = mod_bits - 1;
    let em_len = (em_bits + 7) / 8;
    let full = ctx.mod_pow(&s, &e).to_be_bytes_padded(k);
    if k > em_len && full[0] != 0 {
        return Err("RSA-PSS encoded message leading byte non-zero".into());
    }
    let em = &full[k - em_len..];
    let h_len = hash_alg.output_len();
    let min_salt = salt_len.unwrap_or(0);
    if em_len < h_len + min_salt + 2 {
        return Err("RSA-PSS encoded message too short".into());
    }
    if em[em_len - 1] != 0xbc {
        return Err("RSA-PSS trailer byte mismatch".into());
    }
    let db_len = em_len - h_len - 1;
    let masked_db = &em[..db_len];
    let h = &em[db_len..db_len + h_len];
    let unused_bits = 8 * em_len - em_bits;
    if unused_bits > 0 && (masked_db[0] >> (8 - unused_bits)) != 0 {
        return Err("RSA-PSS unused high bits non-zero".into());
    }
    let db_mask = mgf1(mgf_alg, h, db_len);
    let mut db = vec![0u8; db_len];
    for i in 0..db_len {
        db[i] = masked_db[i] ^ db_mask[i];
    }
    if unused_bits > 0 {
        db[0] &= 0xffu8 >> unused_bits;
    }
    let sep = db
        .iter()
        .position(|&b| b != 0)
        .ok_or("RSA-PSS missing 0x01 separator")?;
    if db[sep] != 0x01 {
        return Err("RSA-PSS invalid padding byte".into());
    }
    let salt = &db[sep + 1..];
    if let Some(expected_salt) = salt_len {
        if salt.len() != expected_salt {
            return Err("RSA-PSS salt length mismatch".into());
        }
    }
    let m_hash = hash_alg.digest(message);
    let mut m_prime = Vec::with_capacity(8 + h_len + salt.len());
    m_prime.extend_from_slice(&[0u8; 8]);
    m_prime.extend_from_slice(&m_hash);
    m_prime.extend_from_slice(salt);
    let h_prime = hash_alg.digest(&m_prime);
    if ct_eq(h, &h_prime) {
        Ok(())
    } else {
        Err("RSA-PSS signature verification failed".into())
    }
}

/// RSA-PSS signing using CRT (used by pure-Rust TLS test server with test RSA private keys).
#[cfg(test)]
pub(crate) fn rsa_pss_sign_sha256_crt(
    n_bytes: &[u8],
    p_bytes: &[u8],
    q_bytes: &[u8],
    dp_bytes: &[u8],
    dq_bytes: &[u8],
    qinv_bytes: &[u8],
    message: &[u8],
) -> Result<Vec<u8>, String> {
    let n = BigUint::from_be_bytes(n_bytes);
    let mod_bits = n.bit_len();
    let k = rsa_mod_len_bytes(&n);
    let em_bits = mod_bits - 1;
    let em_len = (em_bits + 7) / 8;
    let h_len = 32usize;
    let mut salt = [0u8; 32];
    fill_random(&mut salt)?;
    let m_hash = sha256(message);
    let mut m_prime = Vec::with_capacity(8 + h_len + salt.len());
    m_prime.extend_from_slice(&[0u8; 8]);
    m_prime.extend_from_slice(&m_hash);
    m_prime.extend_from_slice(&salt);
    let h = sha256(&m_prime);

    let db_len = em_len - h_len - 1;
    let mut db = vec![0u8; db_len];
    db[db_len - salt.len() - 1] = 0x01;
    db[db_len - salt.len()..].copy_from_slice(&salt);
    let db_mask = mgf1(HashAlg::Sha256, &h, db_len);
    let mut masked_db = vec![0u8; db_len];
    for i in 0..db_len {
        masked_db[i] = db[i] ^ db_mask[i];
    }
    let unused_bits = 8 * em_len - em_bits;
    if unused_bits > 0 {
        masked_db[0] &= 0xffu8 >> unused_bits;
    }
    let mut em = Vec::with_capacity(em_len);
    em.extend_from_slice(&masked_db);
    em.extend_from_slice(&h);
    em.push(0xbc);

    let m = BigUint::from_be_bytes(&em);
    let p = BigUint::from_be_bytes(p_bytes);
    let q = BigUint::from_be_bytes(q_bytes);
    let dp = BigUint::from_be_bytes(dp_bytes);
    let dq = BigUint::from_be_bytes(dq_bytes);
    let qinv = BigUint::from_be_bytes(qinv_bytes);
    let p_ctx = MontCtx::new(&p)?;
    let q_ctx = MontCtx::new(&q)?;
    let m1 = p_ctx.mod_pow(&m.rem(&p), &dp);
    let m2 = q_ctx.mod_pow(&m.rem(&q), &dq);
    let m2_mod_p = m2.rem(&p);
    let diff = if m1.cmp_val(&m2_mod_p) != Ordering::Less {
        m1.sub_val(&m2_mod_p)
    } else {
        m1.add_val(&p).sub_val(&m2_mod_p)
    };
    let h_crt = p_ctx.from_mont(&p_ctx.mont_mul(&p_ctx.to_mont(&qinv), &p_ctx.to_mont(&diff)));
    let s = m2.add_val(&h_crt.mul_val(&q));
    Ok(s.to_be_bytes_padded(k))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let b: Vec<u8> = s.bytes().filter(|c| !c.is_ascii_whitespace()).collect();
        (0..b.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(std::str::from_utf8(&b[i..i + 2]).unwrap(), 16).unwrap())
            .collect()
    }

    #[test]
    fn sha_hashes_match_nist_vectors() {
        assert_eq!(
            sha256(b"abc").to_vec(),
            hex("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        );
        assert_eq!(
            sha384(b"abc").to_vec(),
            hex("cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7")
        );
        assert_eq!(
            sha512(b"abc").to_vec(),
            hex("ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f")
        );
        assert_eq!(
            sha1(b"abc").to_vec(),
            hex("a9993e364706816aba3e25717850c26c9cd0d89d")
        );
    }

    #[test]
    fn aes_gcm_matches_nist_sp800_38d_vectors() {
        // Test Case 4 (AES-128-GCM)
        let key = hex("feffe9928665731c6d6a8f9467308308");
        let iv: [u8; 12] = hex("cafebabefacedbaddecaf888").try_into().unwrap();
        let pt = hex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72\
             1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        );
        let aad = hex("feedfacedeadbeeffeedfacedeadbeefabaddad2");
        let (ct, tag) = aes_gcm_encrypt(&key, &iv, &aad, &pt).unwrap();
        assert_eq!(
            ct,
            hex(
                "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e\
                 21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091"
            )
        );
        assert_eq!(tag.to_vec(), hex("5bc94fbc3221a5db94fae95ae7121a47"));
        assert_eq!(aes_gcm_decrypt(&key, &iv, &aad, &ct, &tag).unwrap(), pt);

        // Test Case 16 (AES-256-GCM)
        let key256 = hex("feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308");
        let (ct2, tag2) = aes_gcm_encrypt(&key256, &iv, &aad, &pt).unwrap();
        assert_eq!(
            ct2,
            hex(
                "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa\
                 8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662"
            )
        );
        assert_eq!(tag2.to_vec(), hex("76fc6ece0f4e1768cddf8853bb2d551b"));
        assert_eq!(
            aes_gcm_decrypt(&key256, &iv, &aad, &ct2, &tag2).unwrap(),
            pt
        );
    }

    #[test]
    fn chacha20_poly1305_matches_rfc8439_vector() {
        let key: [u8; 32] = hex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f")
            .try_into()
            .unwrap();
        let nonce: [u8; 12] = hex("070000004041424344454647").try_into().unwrap();
        let aad = hex("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let (ct, tag) = chacha20_poly1305_encrypt(&key, &nonce, &aad, pt);
        assert_eq!(
            ct,
            hex(
                "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d6\
                 3dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b36\
                 92ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc\
                 3ff4def08e4b7a9de576d26586cec64b6116"
            )
        );
        assert_eq!(tag.to_vec(), hex("1ae10b594f09e26a7e902ecbd0600691"));
        assert_eq!(
            chacha20_poly1305_decrypt(&key, &nonce, &aad, &ct, &tag).unwrap(),
            pt
        );
    }

    #[test]
    fn x25519_matches_rfc7748_vector() {
        let scalar: [u8; 32] =
            hex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
                .try_into()
                .unwrap();
        let u: [u8; 32] = hex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
            .try_into()
            .unwrap();
        assert_eq!(
            x25519(&scalar, &u).to_vec(),
            hex("c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552")
        );
    }

    #[test]
    fn p256_and_p384_ecdhe_agree() {
        for curve in [EcCurve::P256, EcCurve::P384] {
            let (a_priv, a_pub) = ecdhe_keypair(curve).unwrap();
            let (b_priv, b_pub) = ecdhe_keypair(curve).unwrap();
            let s1 = ecdhe_shared_secret(curve, &a_priv, &b_pub).unwrap();
            let s2 = ecdhe_shared_secret(curve, &b_priv, &a_pub).unwrap();
            assert_eq!(s1, s2);
            assert_eq!(s1.len(), curve.coord_len());
        }
    }
}
