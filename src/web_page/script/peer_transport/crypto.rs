//! In-house cryptographic primitives for the peer secure transport.
//!
//! SHA-256, HMAC-SHA256, AES-128 in GCM mode and the TLS 1.2 PRF are written
//! here so the transport owns every bit of the key schedule instead of
//! borrowing an engine it cannot audit.

pub(crate) const SHA256_OUTPUT: usize = 32;
pub(crate) const AES128_KEY: usize = 16;
pub(crate) const AES128_BLOCK: usize = 16;
pub(crate) const GCM_TAG: usize = 16;
pub(crate) const GCM_NONCE: usize = 12;

// ---------------------------------------------------------------------------
// SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

/// The SHA-256 digest of `data`.
pub(crate) fn sha256(data: &[u8]) -> [u8; SHA256_OUTPUT] {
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
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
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
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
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
    let mut out = [0u8; SHA256_OUTPUT];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// The HMAC-SHA256 of `data` under `key`.
pub(crate) fn hmac_sha256(key: &[u8], data: &[u8]) -> [u8; SHA256_OUTPUT] {
    let mut block = [0u8; 64];
    if key.len() > 64 {
        block[..SHA256_OUTPUT].copy_from_slice(&sha256(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..64 {
        ipad[i] ^= block[i];
        opad[i] ^= block[i];
    }
    let mut inner = Vec::with_capacity(64 + data.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(data);
    let inner_digest = sha256(&inner);
    let mut outer = Vec::with_capacity(64 + SHA256_OUTPUT);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_digest);
    sha256(&outer)
}

// ---------------------------------------------------------------------------
// AES-128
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

/// The AES-128 round keys derived from a 16-byte key.
#[derive(Clone)]
pub(crate) struct Aes128 {
    round_keys: [[u8; AES128_BLOCK]; 11],
}

impl Aes128 {
    /// Expand a 16-byte key into the eleven AES-128 round keys.
    pub(crate) fn new(key: &[u8; AES128_KEY]) -> Self {
        let mut words = [[0u8; 4]; 44];
        for (i, word) in words.iter_mut().enumerate().take(4) {
            word.copy_from_slice(&key[i * 4..i * 4 + 4]);
        }
        let mut rcon = 1u8;
        for i in 4..44 {
            let mut temp = words[i - 1];
            if i % 4 == 0 {
                temp.rotate_left(1);
                for byte in temp.iter_mut() {
                    *byte = AES_SBOX[*byte as usize];
                }
                temp[0] ^= rcon;
                rcon = xtime(rcon);
            }
            for j in 0..4 {
                words[i][j] = words[i - 4][j] ^ temp[j];
            }
        }
        let mut round_keys = [[0u8; AES128_BLOCK]; 11];
        for round in 0..11 {
            for word in 0..4 {
                round_keys[round][word * 4..word * 4 + 4]
                    .copy_from_slice(&words[round * 4 + word]);
            }
        }
        Self { round_keys }
    }

    /// Encrypt one 16-byte block with this key schedule.
    pub(crate) fn encrypt_block(&self, block: &[u8; AES128_BLOCK]) -> [u8; AES128_BLOCK] {
        let mut state = *block;
        add_round_key(&mut state, &self.round_keys[0]);
        for round in 1..10 {
            sub_bytes(&mut state);
            shift_rows(&mut state);
            mix_columns(&mut state);
            add_round_key(&mut state, &self.round_keys[round]);
        }
        sub_bytes(&mut state);
        shift_rows(&mut state);
        add_round_key(&mut state, &self.round_keys[10]);
        state
    }
}

fn xtime(b: u8) -> u8 {
    (b << 1) ^ (((b >> 7) & 1) * 0x1b)
}

fn add_round_key(state: &mut [u8; AES128_BLOCK], key: &[u8; AES128_BLOCK]) {
    for i in 0..AES128_BLOCK {
        state[i] ^= key[i];
    }
}

fn sub_bytes(state: &mut [u8; AES128_BLOCK]) {
    for byte in state.iter_mut() {
        *byte = AES_SBOX[*byte as usize];
    }
}

fn shift_rows(state: &mut [u8; AES128_BLOCK]) {
    let original = *state;
    for row in 0..4 {
        for col in 0..4 {
            state[col * 4 + row] = original[((col + row) % 4) * 4 + row];
        }
    }
}

fn mix_columns(state: &mut [u8; AES128_BLOCK]) {
    for col in 0..4 {
        let base = col * 4;
        let a0 = state[base];
        let a1 = state[base + 1];
        let a2 = state[base + 2];
        let a3 = state[base + 3];
        state[base] = xtime(a0) ^ (xtime(a1) ^ a1) ^ a2 ^ a3;
        state[base + 1] = a0 ^ xtime(a1) ^ (xtime(a2) ^ a2) ^ a3;
        state[base + 2] = a0 ^ a1 ^ xtime(a2) ^ (xtime(a3) ^ a3);
        state[base + 3] = (xtime(a0) ^ a0) ^ a1 ^ a2 ^ xtime(a3);
    }
}

// ---------------------------------------------------------------------------
// AES-GCM
// ---------------------------------------------------------------------------

/// Multiplication in GF(2^128) with the GCM bit ordering.
fn gf_mul(x: &[u8; 16], y: &[u8; 16]) -> [u8; 16] {
    let mut z = [0u8; 16];
    let mut v = *y;
    for i in 0..128 {
        if (x[i / 8] >> (7 - (i % 8))) & 1 == 1 {
            for j in 0..16 {
                z[j] ^= v[j];
            }
        }
        let lsb = v[15] & 1;
        for j in (1..16).rev() {
            v[j] = (v[j] >> 1) | ((v[j - 1] & 1) << 7);
        }
        v[0] >>= 1;
        if lsb == 1 {
            v[0] ^= 0xe1;
        }
    }
    z
}

fn ghash(h: &[u8; 16], data: &[u8]) -> [u8; 16] {
    let mut y = [0u8; 16];
    for chunk in data.chunks(16) {
        let mut block = [0u8; 16];
        block[..chunk.len()].copy_from_slice(chunk);
        for i in 0..16 {
            y[i] ^= block[i];
        }
        y = gf_mul(&y, h);
    }
    y
}

fn ctr_xor(aes: &Aes128, counter: &mut [u8; 16], data: &mut [u8]) {
    for chunk in data.chunks_mut(16) {
        increment_counter(counter);
        let ks = aes.encrypt_block(counter);
        for (i, byte) in chunk.iter_mut().enumerate() {
            *byte ^= ks[i];
        }
    }
}

fn increment_counter(counter: &mut [u8; 16]) {
    for i in (0..16).rev() {
        counter[i] = counter[i].wrapping_add(1);
        if counter[i] != 0 {
            break;
        }
    }
}

fn gcm_tag(aes: &Aes128, h: &[u8; 16], j0: &[u8; 16], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
    let mut input = Vec::with_capacity(aad.len() + ciphertext.len() + 32);
    input.extend_from_slice(aad);
    while input.len() % 16 != 0 {
        input.push(0);
    }
    input.extend_from_slice(ciphertext);
    while input.len() % 16 != 0 {
        input.push(0);
    }
    input.extend_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    input.extend_from_slice(&((ciphertext.len() as u64) * 8).to_be_bytes());
    let s = ghash(h, &input);
    let ek = aes.encrypt_block(j0);
    let mut tag = [0u8; 16];
    for i in 0..16 {
        tag[i] = s[i] ^ ek[i];
    }
    tag
}

/// Encrypt `plaintext` with AES-128-GCM, returning ciphertext followed by the
/// 16-byte authentication tag.
pub(crate) fn gcm_encrypt(
    key: &[u8; AES128_KEY],
    nonce: &[u8; GCM_NONCE],
    aad: &[u8],
    plaintext: &[u8],
) -> Vec<u8> {
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..GCM_NONCE].copy_from_slice(nonce);
    j0[15] = 1;
    let mut ciphertext = plaintext.to_vec();
    let mut counter = j0;
    ctr_xor(&aes, &mut counter, &mut ciphertext);
    let tag = gcm_tag(&aes, &h, &j0, aad, &ciphertext);
    ciphertext.extend_from_slice(&tag);
    ciphertext
}

/// Decrypt and authenticate `ciphertext` (ciphertext followed by the 16-byte
/// tag) with AES-128-GCM. A tag mismatch is an error and no plaintext is
/// returned.
pub(crate) fn gcm_decrypt(
    key: &[u8; AES128_KEY],
    nonce: &[u8; GCM_NONCE],
    aad: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<u8>, String> {
    if ciphertext.len() < GCM_TAG {
        return Err("AEAD ciphertext is shorter than its authentication tag".into());
    }
    let (body, tag) = ciphertext.split_at(ciphertext.len() - GCM_TAG);
    let aes = Aes128::new(key);
    let h = aes.encrypt_block(&[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..GCM_NONCE].copy_from_slice(nonce);
    j0[15] = 1;
    let expected = gcm_tag(&aes, &h, &j0, aad, body);
    if !constant_time_eq(&expected, tag) {
        return Err("AEAD authentication tag mismatch".into());
    }
    let mut plaintext = body.to_vec();
    let mut counter = j0;
    ctr_xor(&aes, &mut counter, &mut plaintext);
    Ok(plaintext)
}

/// Compare two byte strings without leaking their contents through timing.
pub(crate) fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

// ---------------------------------------------------------------------------
// TLS 1.2 PRF
// ---------------------------------------------------------------------------

/// The TLS 1.2 pseudo-random function with SHA-256.
pub(crate) fn prf_sha256(secret: &[u8], label: &[u8], seed: &[u8], out_len: usize) -> Vec<u8> {
    let mut label_seed = Vec::with_capacity(label.len() + seed.len());
    label_seed.extend_from_slice(label);
    label_seed.extend_from_slice(seed);
    let mut out = Vec::with_capacity(out_len + SHA256_OUTPUT);
    let mut a = hmac_sha256(secret, &label_seed);
    while out.len() < out_len {
        let mut input = Vec::with_capacity(a.len() + label_seed.len());
        input.extend_from_slice(&a);
        input.extend_from_slice(&label_seed);
        out.extend_from_slice(&hmac_sha256(secret, &input));
        a = hmac_sha256(secret, &a);
    }
    out.truncate(out_len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vectors() {
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = vec![b'a'; 1000];
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&sha256(&long)),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
    }

    #[test]
    fn hmac_sha256_matches_known_vectors() {
        // RFC 4231 test case 1.
        let key = [0x0bu8; 20];
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&hmac_sha256(
                &key,
                b"Hi There"
            )),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // RFC 4231 test case 2.
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&hmac_sha256(
                b"Jefe",
                b"what do ya want for nothing?"
            )),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
    }

    #[test]
    fn aes128_matches_fips197_vector() {
        let key = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let plaintext = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
            0xee, 0xff,
        ];
        let aes = Aes128::new(&key);
        let out = aes.encrypt_block(&plaintext);
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&out),
            "69c4e0d86a7b0430d8cdb78070b4c55a"
        );
    }

    #[test]
    fn gcm_matches_known_vector() {
        // NIST GCM test case 2: empty plaintext and AAD.
        let key = [0u8; 16];
        let nonce = [0u8; 12];
        let out = gcm_encrypt(&key, &nonce, &[], &[]);
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&out),
            "58e2fccefa7e3061367f1d57a4e7455a"
        );
        // NIST GCM test case 3: one plaintext block, no AAD.
        let plaintext = [0u8; 16];
        let out = gcm_encrypt(&key, &nonce, &[], &plaintext);
        assert_eq!(
            crate::web_page::script::peer_transport::tests_support::hex(&out),
            "0388dace60b6a392f328c2b971b2fe78ab6e47d42cec13bdf53a67b21257bddf"
        );
        let back = gcm_decrypt(&key, &nonce, &[], &out).unwrap();
        assert_eq!(back, plaintext);
    }

    #[test]
    fn gcm_rejects_a_tampered_tag() {
        let key = [7u8; 16];
        let nonce = [9u8; 12];
        let mut sealed = gcm_encrypt(&key, &nonce, b"header", b"secret payload");
        let last = sealed.len() - 1;
        sealed[last] ^= 0x01;
        assert!(gcm_decrypt(&key, &nonce, b"header", &sealed).is_err());
        assert!(gcm_decrypt(&key, &nonce, b"other", &sealed).is_err());
    }

    #[test]
    fn prf_expands_deterministically() {
        let a = prf_sha256(b"secret", b"label", b"seed", 48);
        let b = prf_sha256(b"secret", b"label", b"seed", 48);
        assert_eq!(a, b);
        assert_eq!(a.len(), 48);
        assert_ne!(a, prf_sha256(b"secret", b"label", b"other", 48));
    }
}
