//! Pure-Rust TLS 1.3 (RFC 8446) and TLS 1.2 (RFC 5246) client state machine,
//! plus a pure-Rust TLS 1.3 test server for offline unit tests.

use std::io::{self, ErrorKind, Read, Write};
use std::net::IpAddr;

use super::crypto::{
    aes_gcm_decrypt, aes_gcm_encrypt, chacha20_poly1305_decrypt, chacha20_poly1305_encrypt, ct_eq,
    derive_secret, ecdhe_keypair, ecdhe_shared_secret, ecdsa_verify_der, fill_random,
    hkdf_expand_label, hkdf_extract, rsa_pkcs1_verify, rsa_pss_verify, tls12_prf, x25519,
    x25519_keypair, EcCurve, HashAlg,
};
use super::x509::{verify_server_chain, PublicKey};

const CT_CHANGE_CIPHER_SPEC: u8 = 20;
const CT_ALERT: u8 = 21;
const CT_HANDSHAKE: u8 = 22;
const CT_APP_DATA: u8 = 23;

const HS_CLIENT_HELLO: u8 = 1;
const HS_SERVER_HELLO: u8 = 2;
const HS_NEW_SESSION_TICKET: u8 = 4;
const HS_ENCRYPTED_EXTENSIONS: u8 = 8;
const HS_CERTIFICATE: u8 = 11;
const HS_SERVER_KEY_EXCHANGE: u8 = 12;
const HS_CERTIFICATE_REQUEST: u8 = 13;
const HS_SERVER_HELLO_DONE: u8 = 14;
const HS_CERTIFICATE_VERIFY: u8 = 15;
const HS_CLIENT_KEY_EXCHANGE: u8 = 16;
const HS_FINISHED: u8 = 20;
const HS_KEY_UPDATE: u8 = 24;

// TLS 1.3 Cipher Suites
const CS_TLS13_AES_128_GCM_SHA256: u16 = 0x1301;
const CS_TLS13_AES_256_GCM_SHA384: u16 = 0x1302;
const CS_TLS13_CHACHA20_POLY1305_SHA256: u16 = 0x1303;

// TLS 1.2 ECDHE AEAD Cipher Suites
const CS_TLS12_ECDHE_ECDSA_AES_128_GCM_SHA256: u16 = 0xC02B;
const CS_TLS12_ECDHE_ECDSA_AES_256_GCM_SHA384: u16 = 0xC02C;
const CS_TLS12_ECDHE_RSA_AES_128_GCM_SHA256: u16 = 0xC02F;
const CS_TLS12_ECDHE_RSA_AES_256_GCM_SHA384: u16 = 0xC030;
const CS_TLS12_ECDHE_RSA_CHACHA20_POLY1305: u16 = 0xCCA8;
const CS_TLS12_ECDHE_ECDSA_CHACHA20_POLY1305: u16 = 0xCCA9;

// Named Groups
const GROUP_SECP256R1: u16 = 0x0017;
const GROUP_SECP384R1: u16 = 0x0018;
const GROUP_X25519: u16 = 0x001D;

// Signature Schemes
const SIG_RSA_PKCS1_SHA256: u16 = 0x0401;
const SIG_ECDSA_SECP256R1_SHA256: u16 = 0x0403;
const SIG_RSA_PKCS1_SHA384: u16 = 0x0501;
const SIG_ECDSA_SECP384R1_SHA384: u16 = 0x0503;
const SIG_RSA_PKCS1_SHA512: u16 = 0x0601;
const SIG_RSA_PSS_RSAE_SHA256: u16 = 0x0804;
const SIG_RSA_PSS_RSAE_SHA384: u16 = 0x0805;
const SIG_RSA_PSS_RSAE_SHA512: u16 = 0x0806;
const SIG_RSA_PSS_PSS_SHA256: u16 = 0x0809;
const SIG_RSA_PSS_PSS_SHA384: u16 = 0x080A;
const SIG_RSA_PSS_PSS_SHA512: u16 = 0x080B;

const HRR_RANDOM: [u8; 32] = [
    0xCF, 0x21, 0xAD, 0x74, 0xE5, 0x9A, 0x61, 0x11, 0xBE, 0x1D, 0x8C, 0x02, 0x1E, 0x65, 0xB8, 0x91,
    0xC2, 0xA2, 0x11, 0x16, 0x7A, 0xBB, 0x8C, 0x5E, 0x07, 0x9E, 0x09, 0xE2, 0xC8, 0xA8, 0x33, 0x9C,
];

const MAX_PLAINTEXT_RECORD: usize = 16384;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    fn tls12_iv_len(self) -> usize {
        match self {
            AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => 4,
            AeadKind::ChaCha20Poly1305 => 12,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SuiteSpec {
    is_tls13: bool,
    aead: AeadKind,
    hash: HashAlg,
}

fn suite_spec(code: u16) -> Option<SuiteSpec> {
    match code {
        CS_TLS13_AES_128_GCM_SHA256 => Some(SuiteSpec {
            is_tls13: true,
            aead: AeadKind::Aes128Gcm,
            hash: HashAlg::Sha256,
        }),
        CS_TLS13_AES_256_GCM_SHA384 => Some(SuiteSpec {
            is_tls13: true,
            aead: AeadKind::Aes256Gcm,
            hash: HashAlg::Sha384,
        }),
        CS_TLS13_CHACHA20_POLY1305_SHA256 => Some(SuiteSpec {
            is_tls13: true,
            aead: AeadKind::ChaCha20Poly1305,
            hash: HashAlg::Sha256,
        }),
        CS_TLS12_ECDHE_ECDSA_AES_128_GCM_SHA256 | CS_TLS12_ECDHE_RSA_AES_128_GCM_SHA256 => {
            Some(SuiteSpec {
                is_tls13: false,
                aead: AeadKind::Aes128Gcm,
                hash: HashAlg::Sha256,
            })
        }
        CS_TLS12_ECDHE_ECDSA_AES_256_GCM_SHA384 | CS_TLS12_ECDHE_RSA_AES_256_GCM_SHA384 => {
            Some(SuiteSpec {
                is_tls13: false,
                aead: AeadKind::Aes256Gcm,
                hash: HashAlg::Sha384,
            })
        }
        CS_TLS12_ECDHE_RSA_CHACHA20_POLY1305 | CS_TLS12_ECDHE_ECDSA_CHACHA20_POLY1305 => {
            Some(SuiteSpec {
                is_tls13: false,
                aead: AeadKind::ChaCha20Poly1305,
                hash: HashAlg::Sha256,
            })
        }
        _ => None,
    }
}

#[derive(Clone)]
struct TrafficCipher {
    is_tls13: bool,
    aead: AeadKind,
    key: Vec<u8>,
    iv: Vec<u8>,
    seq: u64,
}

impl TrafficCipher {
    fn from_tls13_secret(spec: SuiteSpec, secret: &[u8]) -> Self {
        let key = hkdf_expand_label(spec.hash, secret, b"key", &[], spec.aead.key_len());
        let iv = hkdf_expand_label(spec.hash, secret, b"iv", &[], 12);
        Self {
            is_tls13: true,
            aead: spec.aead,
            key,
            iv,
            seq: 0,
        }
    }

    fn xor_nonce(&self, seq: u64) -> [u8; 12] {
        let mut nonce = [0u8; 12];
        nonce.copy_from_slice(&self.iv[..12]);
        let sb = seq.to_be_bytes();
        for i in 0..8 {
            nonce[4 + i] ^= sb[i];
        }
        nonce
    }

    fn encrypt_record(&mut self, content_type: u8, payload: &[u8]) -> Result<Vec<u8>, String> {
        let seq = self.seq;
        self.seq = self
            .seq
            .checked_add(1)
            .ok_or("TLS record sequence overflow")?;
        if self.is_tls13 {
            let mut inner = Vec::with_capacity(payload.len() + 1);
            inner.extend_from_slice(payload);
            inner.push(content_type);
            let out_len = inner.len() + 16;
            let aad = [
                CT_APP_DATA,
                0x03,
                0x03,
                (out_len >> 8) as u8,
                (out_len & 0xff) as u8,
            ];
            let nonce = self.xor_nonce(seq);
            let (ct, tag) = match self.aead {
                AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => {
                    aes_gcm_encrypt(&self.key, &nonce, &aad, &inner)?
                }
                AeadKind::ChaCha20Poly1305 => {
                    let k: [u8; 32] = self.key.as_slice().try_into().unwrap();
                    chacha20_poly1305_encrypt(&k, &nonce, &aad, &inner)
                }
            };
            let mut rec = Vec::with_capacity(5 + ct.len() + 16);
            rec.extend_from_slice(&aad);
            rec.extend_from_slice(&ct);
            rec.extend_from_slice(&tag);
            Ok(rec)
        } else {
            let mut aad = [0u8; 13];
            aad[0..8].copy_from_slice(&seq.to_be_bytes());
            aad[8] = content_type;
            aad[9] = 0x03;
            aad[10] = 0x03;
            aad[11..13].copy_from_slice(&(payload.len() as u16).to_be_bytes());
            match self.aead {
                AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => {
                    let explicit = seq.to_be_bytes();
                    let mut nonce = [0u8; 12];
                    nonce[0..4].copy_from_slice(&self.iv[0..4]);
                    nonce[4..12].copy_from_slice(&explicit);
                    let (ct, tag) = aes_gcm_encrypt(&self.key, &nonce, &aad, payload)?;
                    let total = 8 + ct.len() + 16;
                    let mut rec = Vec::with_capacity(5 + total);
                    rec.extend_from_slice(&[
                        content_type,
                        0x03,
                        0x03,
                        (total >> 8) as u8,
                        (total & 0xff) as u8,
                    ]);
                    rec.extend_from_slice(&explicit);
                    rec.extend_from_slice(&ct);
                    rec.extend_from_slice(&tag);
                    Ok(rec)
                }
                AeadKind::ChaCha20Poly1305 => {
                    let nonce = self.xor_nonce(seq);
                    let k: [u8; 32] = self.key.as_slice().try_into().unwrap();
                    let (ct, tag) = chacha20_poly1305_encrypt(&k, &nonce, &aad, payload);
                    let total = ct.len() + 16;
                    let mut rec = Vec::with_capacity(5 + total);
                    rec.extend_from_slice(&[
                        content_type,
                        0x03,
                        0x03,
                        (total >> 8) as u8,
                        (total & 0xff) as u8,
                    ]);
                    rec.extend_from_slice(&ct);
                    rec.extend_from_slice(&tag);
                    Ok(rec)
                }
            }
        }
    }

    fn decrypt_record(
        &mut self,
        outer_type: u8,
        header: &[u8; 5],
        body: &[u8],
    ) -> Result<(u8, Vec<u8>), String> {
        let seq = self.seq;
        self.seq = self
            .seq
            .checked_add(1)
            .ok_or("TLS record sequence overflow")?;
        if self.is_tls13 {
            if outer_type != CT_APP_DATA || body.len() < 17 {
                return Err("Malformed encrypted TLS 1.3 record".into());
            }
            let ct = &body[..body.len() - 16];
            let tag: [u8; 16] = body[body.len() - 16..].try_into().unwrap();
            let nonce = self.xor_nonce(seq);
            let mut plain = match self.aead {
                AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => {
                    aes_gcm_decrypt(&self.key, &nonce, header, ct, &tag)?
                }
                AeadKind::ChaCha20Poly1305 => {
                    let k: [u8; 32] = self.key.as_slice().try_into().unwrap();
                    chacha20_poly1305_decrypt(&k, &nonce, header, ct, &tag)?
                }
            };
            while plain.last() == Some(&0) {
                plain.pop();
            }
            let inner_type = plain.pop().ok_or("Empty TLS 1.3 inner plaintext")?;
            Ok((inner_type, plain))
        } else {
            match self.aead {
                AeadKind::Aes128Gcm | AeadKind::Aes256Gcm => {
                    if body.len() < 24 {
                        return Err("Truncated TLS 1.2 AES-GCM record".into());
                    }
                    let explicit = &body[0..8];
                    let ct = &body[8..body.len() - 16];
                    let tag: [u8; 16] = body[body.len() - 16..].try_into().unwrap();
                    let mut nonce = [0u8; 12];
                    nonce[0..4].copy_from_slice(&self.iv[0..4]);
                    nonce[4..12].copy_from_slice(explicit);
                    let mut aad = [0u8; 13];
                    aad[0..8].copy_from_slice(&seq.to_be_bytes());
                    aad[8] = outer_type;
                    aad[9] = 0x03;
                    aad[10] = 0x03;
                    aad[11..13].copy_from_slice(&(ct.len() as u16).to_be_bytes());
                    let plain = aes_gcm_decrypt(&self.key, &nonce, &aad, ct, &tag)?;
                    Ok((outer_type, plain))
                }
                AeadKind::ChaCha20Poly1305 => {
                    if body.len() < 16 {
                        return Err("Truncated TLS 1.2 ChaCha20 record".into());
                    }
                    let ct = &body[..body.len() - 16];
                    let tag: [u8; 16] = body[body.len() - 16..].try_into().unwrap();
                    let nonce = self.xor_nonce(seq);
                    let mut aad = [0u8; 13];
                    aad[0..8].copy_from_slice(&seq.to_be_bytes());
                    aad[8] = outer_type;
                    aad[9] = 0x03;
                    aad[10] = 0x03;
                    aad[11..13].copy_from_slice(&(ct.len() as u16).to_be_bytes());
                    let k: [u8; 32] = self.key.as_slice().try_into().unwrap();
                    let plain = chacha20_poly1305_decrypt(&k, &nonce, &aad, ct, &tag)?;
                    Ok((outer_type, plain))
                }
            }
        }
    }
}

fn write_plain_record<W: Write>(
    w: &mut W,
    content_type: u8,
    ver: [u8; 2],
    payload: &[u8],
) -> io::Result<()> {
    let mut rec = Vec::with_capacity(5 + payload.len());
    rec.push(content_type);
    rec.extend_from_slice(&ver);
    rec.extend_from_slice(&(payload.len() as u16).to_be_bytes());
    rec.extend_from_slice(payload);
    w.write_all(&rec)
}

fn read_raw_record<R: Read>(r: &mut R) -> io::Result<([u8; 5], Vec<u8>)> {
    let mut hdr = [0u8; 5];
    r.read_exact(&mut hdr)?;
    let len = u16::from_be_bytes([hdr[3], hdr[4]]) as usize;
    if len > 18_432 {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "TLS record exceeds maximum size",
        ));
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok((hdr, body))
}

fn map_io_err(e: io::Error, default_msg: &str) -> String {
    if e.kind() == ErrorKind::TimedOut {
        return "The peer did not answer in time".into();
    }
    let s = e.to_string();
    if s == "Cancelled" || s == "The peer did not answer in time" {
        return s;
    }
    default_msg.to_string()
}

fn wrap_handshake(hs_type: u8, body: &[u8]) -> Vec<u8> {
    let len = body.len();
    let mut msg = Vec::with_capacity(4 + len);
    msg.push(hs_type);
    msg.push(((len >> 16) & 0xff) as u8);
    msg.push(((len >> 8) & 0xff) as u8);
    msg.push((len & 0xff) as u8);
    msg.extend_from_slice(body);
    msg
}

fn verify_tls_signature(
    pubkey: &PublicKey,
    scheme: u16,
    message: &[u8],
    sig: &[u8],
) -> Result<(), String> {
    match (scheme, pubkey) {
        (SIG_RSA_PSS_RSAE_SHA256 | SIG_RSA_PSS_PSS_SHA256, PublicKey::Rsa { n, e }) => {
            rsa_pss_verify(
                n,
                e,
                HashAlg::Sha256,
                HashAlg::Sha256,
                Some(32),
                message,
                sig,
            )
        }
        (SIG_RSA_PSS_RSAE_SHA384 | SIG_RSA_PSS_PSS_SHA384, PublicKey::Rsa { n, e }) => {
            rsa_pss_verify(
                n,
                e,
                HashAlg::Sha384,
                HashAlg::Sha384,
                Some(48),
                message,
                sig,
            )
        }
        (SIG_RSA_PSS_RSAE_SHA512 | SIG_RSA_PSS_PSS_SHA512, PublicKey::Rsa { n, e }) => {
            rsa_pss_verify(
                n,
                e,
                HashAlg::Sha512,
                HashAlg::Sha512,
                Some(64),
                message,
                sig,
            )
        }
        (SIG_RSA_PKCS1_SHA256, PublicKey::Rsa { n, e }) => {
            rsa_pkcs1_verify(n, e, HashAlg::Sha256, message, sig)
        }
        (SIG_RSA_PKCS1_SHA384, PublicKey::Rsa { n, e }) => {
            rsa_pkcs1_verify(n, e, HashAlg::Sha384, message, sig)
        }
        (SIG_RSA_PKCS1_SHA512, PublicKey::Rsa { n, e }) => {
            rsa_pkcs1_verify(n, e, HashAlg::Sha512, message, sig)
        }
        (
            SIG_ECDSA_SECP256R1_SHA256,
            PublicKey::Ec {
                curve: EcCurve::P256,
                uncompressed,
            },
        ) => ecdsa_verify_der(EcCurve::P256, uncompressed, HashAlg::Sha256, message, sig),
        (
            SIG_ECDSA_SECP384R1_SHA384,
            PublicKey::Ec {
                curve: EcCurve::P384,
                uncompressed,
            },
        ) => ecdsa_verify_der(EcCurve::P384, uncompressed, HashAlg::Sha384, message, sig),
        _ => Err(format!("Unsupported TLS signature scheme 0x{scheme:04x}")),
    }
}

fn build_client_hello(
    host: &str,
    client_random: &[u8; 32],
    session_id: &[u8; 32],
    key_shares: &[(u16, Vec<u8>)],
    cookie: Option<&[u8]>,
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
    for s in suites {
        body.extend_from_slice(&s.to_be_bytes());
    }
    body.push(1);
    body.push(0); // null compression

    let mut exts = Vec::new();
    let push_ext = |exts: &mut Vec<u8>, kind: u16, data: &[u8]| {
        exts.extend_from_slice(&kind.to_be_bytes());
        exts.extend_from_slice(&(data.len() as u16).to_be_bytes());
        exts.extend_from_slice(data);
    };

    // 1. SNI (omit for IP literals per RFC 6066 §3)
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    if !clean_host.is_empty() && clean_host.parse::<IpAddr>().is_err() {
        let hb = clean_host.as_bytes();
        let mut sni = Vec::with_capacity(5 + hb.len());
        sni.extend_from_slice(&((hb.len() + 3) as u16).to_be_bytes());
        sni.push(0); // host_name
        sni.extend_from_slice(&(hb.len() as u16).to_be_bytes());
        sni.extend_from_slice(hb);
        push_ext(&mut exts, 0x0000, &sni);
    }

    // 2. supported_groups: x25519, secp256r1, secp384r1
    let groups: [u16; 3] = [GROUP_X25519, GROUP_SECP256R1, GROUP_SECP384R1];
    let mut sg = Vec::with_capacity(2 + groups.len() * 2);
    sg.extend_from_slice(&((groups.len() * 2) as u16).to_be_bytes());
    for g in groups {
        sg.extend_from_slice(&g.to_be_bytes());
    }
    push_ext(&mut exts, 0x000a, &sg);

    // 3. ec_point_formats: uncompressed (TLS 1.2 compat)
    push_ext(&mut exts, 0x000b, &[1, 0]);

    // 4. signature_algorithms
    let sigs: [u16; 8] = [
        SIG_ECDSA_SECP256R1_SHA256,
        SIG_ECDSA_SECP384R1_SHA384,
        SIG_RSA_PSS_RSAE_SHA256,
        SIG_RSA_PSS_RSAE_SHA384,
        SIG_RSA_PSS_RSAE_SHA512,
        SIG_RSA_PKCS1_SHA256,
        SIG_RSA_PKCS1_SHA384,
        SIG_RSA_PKCS1_SHA512,
    ];
    let mut sa = Vec::with_capacity(2 + sigs.len() * 2);
    sa.extend_from_slice(&((sigs.len() * 2) as u16).to_be_bytes());
    for s in sigs {
        sa.extend_from_slice(&s.to_be_bytes());
    }
    push_ext(&mut exts, 0x000d, &sa);

    // 5. extended_master_secret (RFC 7627) & renegotiation_info (RFC 5746)
    push_ext(&mut exts, 0x0017, &[]);
    push_ext(&mut exts, 0xff01, &[0]);

    // 6. supported_versions: TLS 1.3, TLS 1.2
    push_ext(&mut exts, 0x002b, &[4, 0x03, 0x04, 0x03, 0x03]);

    // 7. key_share
    let mut ks_entries = Vec::new();
    for (group, pubkey) in key_shares {
        ks_entries.extend_from_slice(&group.to_be_bytes());
        ks_entries.extend_from_slice(&(pubkey.len() as u16).to_be_bytes());
        ks_entries.extend_from_slice(pubkey);
    }
    let mut ks = Vec::with_capacity(2 + ks_entries.len());
    ks.extend_from_slice(&(ks_entries.len() as u16).to_be_bytes());
    ks.extend_from_slice(&ks_entries);
    push_ext(&mut exts, 0x0033, &ks);

    // 8. optional cookie (after HelloRetryRequest)
    if let Some(c) = cookie {
        let mut ck = Vec::with_capacity(2 + c.len());
        ck.extend_from_slice(&(c.len() as u16).to_be_bytes());
        ck.extend_from_slice(c);
        push_ext(&mut exts, 0x002c, &ck);
    }

    body.extend_from_slice(&(exts.len() as u16).to_be_bytes());
    body.extend_from_slice(&exts);
    wrap_handshake(HS_CLIENT_HELLO, &body)
}

struct ParsedServerHello {
    random: [u8; 32],
    cipher_suite: u16,
    selected_version: u16,
    key_share_group: Option<u16>,
    key_share_pub: Vec<u8>,
    cookie: Option<Vec<u8>>,
    extended_master_secret: bool,
}

fn parse_server_hello(body: &[u8]) -> Result<ParsedServerHello, String> {
    if body.len() < 38 {
        return Err("Truncated ServerHello".into());
    }
    let legacy_ver = u16::from_be_bytes([body[0], body[1]]);
    let mut random = [0u8; 32];
    random.copy_from_slice(&body[2..34]);
    let sid_len = body[34] as usize;
    let mut pos = 35 + sid_len;
    if pos + 3 > body.len() {
        return Err("Truncated ServerHello session id".into());
    }
    let cipher_suite = u16::from_be_bytes([body[pos], body[pos + 1]]);
    pos += 2;
    let compression = body[pos];
    pos += 1;
    if compression != 0 {
        return Err("Server selected unsupported TLS compression".into());
    }

    let mut selected_version = legacy_ver;
    let mut key_share_group = None;
    let mut key_share_pub = Vec::new();
    let mut cookie = None;
    let mut extended_master_secret = false;

    if pos + 2 <= body.len() {
        let ext_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
        pos += 2;
        if pos + ext_len > body.len() {
            return Err("Truncated ServerHello extensions".into());
        }
        let end = pos + ext_len;
        while pos + 4 <= end {
            let etype = u16::from_be_bytes([body[pos], body[pos + 1]]);
            let elen = u16::from_be_bytes([body[pos + 2], body[pos + 3]]) as usize;
            pos += 4;
            if pos + elen > end {
                return Err("Truncated ServerHello extension".into());
            }
            let edata = &body[pos..pos + elen];
            pos += elen;
            match etype {
                0x002b if edata.len() == 2 => {
                    selected_version = u16::from_be_bytes([edata[0], edata[1]]);
                }
                0x0033 if edata.len() >= 2 => {
                    let grp = u16::from_be_bytes([edata[0], edata[1]]);
                    key_share_group = Some(grp);
                    if edata.len() >= 4 {
                        let klen = u16::from_be_bytes([edata[2], edata[3]]) as usize;
                        if 4 + klen <= edata.len() {
                            key_share_pub = edata[4..4 + klen].to_vec();
                        }
                    }
                }
                0x002c if edata.len() >= 2 => {
                    let clen = u16::from_be_bytes([edata[0], edata[1]]) as usize;
                    if 2 + clen <= edata.len() {
                        cookie = Some(edata[2..2 + clen].to_vec());
                    }
                }
                0x0017 => {
                    extended_master_secret = true;
                }
                _ => {}
            }
        }
    }

    Ok(ParsedServerHello {
        random,
        cipher_suite,
        selected_version,
        key_share_group,
        key_share_pub,
        cookie,
        extended_master_secret,
    })
}

/// Pure-Rust verified TLS 1.2 / 1.3 client connection over any `Read + Write` transport.
pub(crate) struct TlsConn<S: Read + Write> {
    stream: S,
    spec: SuiteSpec,
    read_cipher: Option<TrafficCipher>,
    write_cipher: Option<TrafficCipher>,
    server_app_secret: Vec<u8>,
    client_app_secret: Vec<u8>,
    hs_buf: Vec<u8>,
    app_buf: Vec<u8>,
    app_pos: usize,
    eof: bool,
}

impl<S: Read + Write> TlsConn<S> {
    pub(crate) fn connect(stream: S, host: &str) -> Result<Self, String> {
        let mut conn = Self {
            stream,
            spec: SuiteSpec {
                is_tls13: true,
                aead: AeadKind::Aes128Gcm,
                hash: HashAlg::Sha256,
            },
            read_cipher: None,
            write_cipher: None,
            server_app_secret: Vec::new(),
            client_app_secret: Vec::new(),
            hs_buf: Vec::new(),
            app_buf: Vec::new(),
            app_pos: 0,
            eof: false,
        };
        conn.handshake(host)?;
        Ok(conn)
    }

    fn read_next_handshake_msg(&mut self) -> Result<(u8, Vec<u8>, Vec<u8>), String> {
        loop {
            if self.hs_buf.len() >= 4 {
                let hs_type = self.hs_buf[0];
                let len = ((self.hs_buf[1] as usize) << 16)
                    | ((self.hs_buf[2] as usize) << 8)
                    | (self.hs_buf[3] as usize);
                if self.hs_buf.len() >= 4 + len {
                    let raw = self.hs_buf[..4 + len].to_vec();
                    let body = self.hs_buf[4..4 + len].to_vec();
                    self.hs_buf.drain(..4 + len);
                    return Ok((hs_type, body, raw));
                }
            }
            let (hdr, body) = read_raw_record(&mut self.stream)
                .map_err(|e| map_io_err(e, "The encrypted connection could not be established"))?;
            let outer_type = hdr[0];
            if outer_type == CT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let (ct, plain) = if let Some(ref mut cipher) = self.read_cipher {
                cipher.decrypt_record(outer_type, &hdr, &body)?
            } else {
                (outer_type, body)
            };
            match ct {
                CT_HANDSHAKE => self.hs_buf.extend_from_slice(&plain),
                CT_ALERT => {
                    let desc = plain.get(1).copied().unwrap_or(0);
                    return Err(format!("TLS peer sent alert ({desc})"));
                }
                _ => return Err("Unexpected TLS record during handshake".into()),
            }
        }
    }

    fn send_handshake_msg(&mut self, raw: &[u8]) -> Result<(), String> {
        for chunk in raw.chunks(MAX_PLAINTEXT_RECORD) {
            if let Some(ref mut cipher) = self.write_cipher {
                let rec = cipher.encrypt_record(CT_HANDSHAKE, chunk)?;
                self.stream
                    .write_all(&rec)
                    .map_err(|e| map_io_err(e, "The encrypted connection closed"))?;
            } else {
                write_plain_record(&mut self.stream, CT_HANDSHAKE, [0x03, 0x01], chunk)
                    .map_err(|e| map_io_err(e, "The encrypted connection closed"))?;
            }
        }
        Ok(())
    }

    fn handshake(&mut self, host: &str) -> Result<(), String> {
        let mut client_random = [0u8; 32];
        let mut session_id = [0u8; 32];
        fill_random(&mut client_random)?;
        fill_random(&mut session_id)?;

        let (x25519_priv, x25519_pub) = x25519_keypair()?;
        let (p256_priv, p256_pub) = ecdhe_keypair(EcCurve::P256)?;
        let mut p384_pair: Option<(Vec<u8>, Vec<u8>)> = None;

        let ch1 = build_client_hello(
            host,
            &client_random,
            &session_id,
            &[
                (GROUP_X25519, x25519_pub.to_vec()),
                (GROUP_SECP256R1, p256_pub.clone()),
            ],
            None,
        );
        self.send_handshake_msg(&ch1)?;
        let _ = self.stream.flush();

        let mut transcript = ch1.clone();
        let (hs_type, sh_body, sh_raw) = self.read_next_handshake_msg()?;
        if hs_type != HS_SERVER_HELLO {
            return Err("Expected TLS ServerHello".into());
        }
        let mut sh = parse_server_hello(&sh_body)?;

        // Handle TLS 1.3 HelloRetryRequest (RFC 8446 §4.1.3 & §4.4.1)
        if sh.random == HRR_RANDOM {
            let spec = suite_spec(sh.cipher_suite)
                .filter(|s| s.is_tls13)
                .ok_or("Unsupported TLS 1.3 cipher suite in HelloRetryRequest")?;
            let ch1_hash = spec.hash.digest(&ch1);
            transcript.clear();
            transcript.push(254); // message_hash
            transcript.push(0);
            transcript.push(0);
            transcript.push(ch1_hash.len() as u8);
            transcript.extend_from_slice(&ch1_hash);
            transcript.extend_from_slice(&sh_raw);

            let wanted = sh
                .key_share_group
                .ok_or("HelloRetryRequest missing key_share group")?;
            let share = match wanted {
                GROUP_X25519 => (GROUP_X25519, x25519_pub.to_vec()),
                GROUP_SECP256R1 => (GROUP_SECP256R1, p256_pub.clone()),
                GROUP_SECP384R1 => {
                    let pair = ecdhe_keypair(EcCurve::P384)?;
                    let pub_k = pair.1.clone();
                    p384_pair = Some(pair);
                    (GROUP_SECP384R1, pub_k)
                }
                _ => return Err("Server requested unsupported key_share group".into()),
            };
            let ch2 = build_client_hello(
                host,
                &client_random,
                &session_id,
                &[share],
                sh.cookie.as_deref(),
            );
            // Send dummy CCS before CH2 for middlebox compatibility
            let _ = write_plain_record(&mut self.stream, CT_CHANGE_CIPHER_SPEC, [0x03, 0x03], &[1]);
            self.send_handshake_msg(&ch2)?;
            let _ = self.stream.flush();
            transcript.extend_from_slice(&ch2);

            let (hs_type2, sh_body2, sh_raw2) = self.read_next_handshake_msg()?;
            if hs_type2 != HS_SERVER_HELLO {
                return Err("Expected TLS ServerHello after HelloRetryRequest".into());
            }
            sh = parse_server_hello(&sh_body2)?;
            transcript.extend_from_slice(&sh_raw2);
        } else {
            transcript.extend_from_slice(&sh_raw);
        }

        let spec =
            suite_spec(sh.cipher_suite).ok_or("Server selected unsupported TLS cipher suite")?;
        self.spec = spec;

        if sh.selected_version == 0x0304 && spec.is_tls13 {
            let shared_secret = match sh.key_share_group {
                Some(GROUP_X25519) => {
                    if sh.key_share_pub.len() != 32 {
                        return Err("Invalid server X25519 key_share length".into());
                    }
                    let peer: [u8; 32] = sh.key_share_pub.as_slice().try_into().unwrap();
                    let ss = x25519(&x25519_priv, &peer);
                    if ss.iter().all(|&b| b == 0) {
                        return Err("Low-order X25519 key share rejected".into());
                    }
                    ss.to_vec()
                }
                Some(GROUP_SECP256R1) => {
                    ecdhe_shared_secret(EcCurve::P256, &p256_priv, &sh.key_share_pub)?
                }
                Some(GROUP_SECP384R1) => {
                    let (ref priv_k, _) = p384_pair
                        .as_ref()
                        .ok_or("Unexpected P-384 key share from server")?;
                    ecdhe_shared_secret(EcCurve::P384, priv_k, &sh.key_share_pub)?
                }
                _ => return Err("Missing or unsupported TLS 1.3 key_share".into()),
            };
            self.finish_tls13_handshake(host, spec, &shared_secret, transcript)
        } else if sh.selected_version == 0x0303 && !spec.is_tls13 {
            self.finish_tls12_handshake(
                host,
                spec,
                &client_random,
                &sh.random,
                sh.extended_master_secret,
                transcript,
            )
        } else {
            Err("Server negotiated an unsupported TLS version".into())
        }
    }

    fn finish_tls13_handshake(
        &mut self,
        host: &str,
        spec: SuiteSpec,
        shared_secret: &[u8],
        mut transcript: Vec<u8>,
    ) -> Result<(), String> {
        let hlen = spec.hash.output_len();
        let zeros = vec![0u8; hlen];
        let early_secret = hkdf_extract(spec.hash, &zeros, &zeros);
        let derived_early = derive_secret(spec.hash, &early_secret, b"derived", &[]);
        let handshake_secret = hkdf_extract(spec.hash, &derived_early, shared_secret);
        let c_hs_secret = derive_secret(spec.hash, &handshake_secret, b"c hs traffic", &transcript);
        let s_hs_secret = derive_secret(spec.hash, &handshake_secret, b"s hs traffic", &transcript);

        self.read_cipher = Some(TrafficCipher::from_tls13_secret(spec, &s_hs_secret));
        self.write_cipher = Some(TrafficCipher::from_tls13_secret(spec, &c_hs_secret));

        // 1. EncryptedExtensions
        let (t, _ee, raw) = self.read_next_handshake_msg()?;
        if t != HS_ENCRYPTED_EXTENSIONS {
            return Err("Expected TLS 1.3 EncryptedExtensions".into());
        }
        transcript.extend_from_slice(&raw);

        // 2. Optional CertificateRequest, then Certificate
        let mut cert_requested = false;
        let (mut t, mut body, mut raw) = self.read_next_handshake_msg()?;
        if t == HS_CERTIFICATE_REQUEST {
            cert_requested = true;
            transcript.extend_from_slice(&raw);
            let next = self.read_next_handshake_msg()?;
            t = next.0;
            body = next.1;
            raw = next.2;
        }
        if t != HS_CERTIFICATE {
            return Err("Expected TLS 1.3 Certificate".into());
        }
        let chain = parse_tls13_certificate(&body)?;
        let leaf_pubkey = verify_server_chain(&chain, host)?;
        transcript.extend_from_slice(&raw);

        // 3. CertificateVerify
        let transcript_hash_before_cv = spec.hash.digest(&transcript);
        let (t, cv_body, cv_raw) = self.read_next_handshake_msg()?;
        if t != HS_CERTIFICATE_VERIFY {
            return Err("Expected TLS 1.3 CertificateVerify".into());
        }
        if cv_body.len() < 4 {
            return Err("Truncated CertificateVerify".into());
        }
        let scheme = u16::from_be_bytes([cv_body[0], cv_body[1]]);
        let sig_len = u16::from_be_bytes([cv_body[2], cv_body[3]]) as usize;
        if 4 + sig_len != cv_body.len() {
            return Err("Invalid CertificateVerify signature length".into());
        }
        let mut signed_content = Vec::with_capacity(64 + 34 + transcript_hash_before_cv.len());
        signed_content.resize(64, 0x20);
        signed_content.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
        signed_content.extend_from_slice(&transcript_hash_before_cv);
        verify_tls_signature(&leaf_pubkey, scheme, &signed_content, &cv_body[4..])
            .map_err(|_| "The peer certificate is not trusted".to_string())?;
        transcript.extend_from_slice(&cv_raw);

        // 4. Server Finished
        let transcript_hash_before_sf = spec.hash.digest(&transcript);
        let (t, sf_body, sf_raw) = self.read_next_handshake_msg()?;
        if t != HS_FINISHED {
            return Err("Expected TLS 1.3 server Finished".into());
        }
        let s_fin_key = hkdf_expand_label(spec.hash, &s_hs_secret, b"finished", &[], hlen);
        let expected_sf = spec.hash.hmac(&s_fin_key, &transcript_hash_before_sf);
        if !ct_eq(&sf_body, &expected_sf) {
            return Err("TLS 1.3 server Finished verification failed".into());
        }
        transcript.extend_from_slice(&sf_raw);

        // Derive application traffic secrets
        let derived_hs = derive_secret(spec.hash, &handshake_secret, b"derived", &[]);
        let master_secret = hkdf_extract(spec.hash, &derived_hs, &zeros);
        let c_app_secret = derive_secret(spec.hash, &master_secret, b"c ap traffic", &transcript);
        let s_app_secret = derive_secret(spec.hash, &master_secret, b"s ap traffic", &transcript);

        // Send dummy CCS + optional empty Certificate + client Finished under handshake write key
        let _ = write_plain_record(&mut self.stream, CT_CHANGE_CIPHER_SPEC, [0x03, 0x03], &[1]);
        if cert_requested {
            let empty_cert = wrap_handshake(HS_CERTIFICATE, &[0, 0, 0, 0]);
            self.send_handshake_msg(&empty_cert)?;
            transcript.extend_from_slice(&empty_cert);
        }
        let c_fin_key = hkdf_expand_label(spec.hash, &c_hs_secret, b"finished", &[], hlen);
        let c_verify = spec.hash.hmac(&c_fin_key, &spec.hash.digest(&transcript));
        let c_fin = wrap_handshake(HS_FINISHED, &c_verify);
        self.send_handshake_msg(&c_fin)?;
        let _ = self.stream.flush();

        // Switch both directions to application traffic keys
        self.read_cipher = Some(TrafficCipher::from_tls13_secret(spec, &s_app_secret));
        self.write_cipher = Some(TrafficCipher::from_tls13_secret(spec, &c_app_secret));
        self.server_app_secret = s_app_secret;
        self.client_app_secret = c_app_secret;
        Ok(())
    }

    fn finish_tls12_handshake(
        &mut self,
        host: &str,
        spec: SuiteSpec,
        client_random: &[u8; 32],
        server_random: &[u8; 32],
        extended_master_secret: bool,
        mut transcript: Vec<u8>,
    ) -> Result<(), String> {
        // 1. Certificate
        let (t, cert_body, cert_raw) = self.read_next_handshake_msg()?;
        if t != HS_CERTIFICATE {
            return Err("Expected TLS 1.2 Certificate".into());
        }
        let chain = parse_tls12_certificate(&cert_body)?;
        let leaf_pubkey = verify_server_chain(&chain, host)?;
        transcript.extend_from_slice(&cert_raw);

        // 2. ServerKeyExchange (ECDHE named_curve)
        let (t, ske_body, ske_raw) = self.read_next_handshake_msg()?;
        if t != HS_SERVER_KEY_EXCHANGE {
            return Err("Expected TLS 1.2 ServerKeyExchange".into());
        }
        if ske_body.len() < 4 || ske_body[0] != 3 {
            return Err("Unsupported TLS 1.2 key exchange format".into());
        }
        let group = u16::from_be_bytes([ske_body[1], ske_body[2]]);
        let pub_len = ske_body[3] as usize;
        let params_end = 4 + pub_len;
        if params_end + 4 > ske_body.len() {
            return Err("Truncated TLS 1.2 ServerKeyExchange".into());
        }
        let server_pub = &ske_body[4..params_end];
        let scheme = u16::from_be_bytes([ske_body[params_end], ske_body[params_end + 1]]);
        let sig_len =
            u16::from_be_bytes([ske_body[params_end + 2], ske_body[params_end + 3]]) as usize;
        if params_end + 4 + sig_len != ske_body.len() {
            return Err("Invalid TLS 1.2 ServerKeyExchange signature length".into());
        }
        let mut signed = Vec::with_capacity(64 + params_end);
        signed.extend_from_slice(client_random);
        signed.extend_from_slice(server_random);
        signed.extend_from_slice(&ske_body[..params_end]);
        verify_tls_signature(&leaf_pubkey, scheme, &signed, &ske_body[params_end + 4..])
            .map_err(|_| "The peer certificate is not trusted".to_string())?;
        transcript.extend_from_slice(&ske_raw);

        // 3. Optional CertificateRequest + ServerHelloDone
        let mut cert_requested = false;
        let (mut t, _b, mut raw) = self.read_next_handshake_msg()?;
        if t == HS_CERTIFICATE_REQUEST {
            cert_requested = true;
            transcript.extend_from_slice(&raw);
            let next = self.read_next_handshake_msg()?;
            t = next.0;
            raw = next.2;
        }
        if t != HS_SERVER_HELLO_DONE {
            return Err("Expected TLS 1.2 ServerHelloDone".into());
        }
        transcript.extend_from_slice(&raw);

        // 4. Generate client ECDHE key and compute premaster secret
        let (client_pub, premaster) = match group {
            GROUP_X25519 => {
                if server_pub.len() != 32 {
                    return Err("Invalid TLS 1.2 X25519 server key".into());
                }
                let (priv_k, pub_k) = x25519_keypair()?;
                let peer: [u8; 32] = server_pub.try_into().unwrap();
                let ss = x25519(&priv_k, &peer);
                if ss.iter().all(|&b| b == 0) {
                    return Err("Low-order X25519 server key rejected".into());
                }
                (pub_k.to_vec(), ss.to_vec())
            }
            GROUP_SECP256R1 => {
                let (priv_k, pub_k) = ecdhe_keypair(EcCurve::P256)?;
                let ss = ecdhe_shared_secret(EcCurve::P256, &priv_k, server_pub)?;
                (pub_k, ss)
            }
            GROUP_SECP384R1 => {
                let (priv_k, pub_k) = ecdhe_keypair(EcCurve::P384)?;
                let ss = ecdhe_shared_secret(EcCurve::P384, &priv_k, server_pub)?;
                (pub_k, ss)
            }
            _ => return Err("Server selected unsupported ECDHE group".into()),
        };

        if cert_requested {
            let empty_cert = wrap_handshake(HS_CERTIFICATE, &[0, 0, 0]);
            self.send_handshake_msg(&empty_cert)?;
            transcript.extend_from_slice(&empty_cert);
        }

        let mut cke_body = Vec::with_capacity(1 + client_pub.len());
        cke_body.push(client_pub.len() as u8);
        cke_body.extend_from_slice(&client_pub);
        let cke = wrap_handshake(HS_CLIENT_KEY_EXCHANGE, &cke_body);
        self.send_handshake_msg(&cke)?;
        transcript.extend_from_slice(&cke);

        let master_secret = if extended_master_secret {
            let shash = spec.hash.digest(&transcript);
            tls12_prf(spec.hash, &premaster, b"extended master secret", &shash, 48)
        } else {
            let mut seed = [0u8; 64];
            seed[0..32].copy_from_slice(client_random);
            seed[32..64].copy_from_slice(server_random);
            tls12_prf(spec.hash, &premaster, b"master secret", &seed, 48)
        };

        let klen = spec.aead.key_len();
        let ivlen = spec.aead.tls12_iv_len();
        let mut kb_seed = [0u8; 64];
        kb_seed[0..32].copy_from_slice(server_random);
        kb_seed[32..64].copy_from_slice(client_random);
        let kb = tls12_prf(
            spec.hash,
            &master_secret,
            b"key expansion",
            &kb_seed,
            2 * klen + 2 * ivlen,
        );
        let client_write_key = kb[0..klen].to_vec();
        let server_write_key = kb[klen..2 * klen].to_vec();
        let client_write_iv = kb[2 * klen..2 * klen + ivlen].to_vec();
        let server_write_iv = kb[2 * klen + ivlen..2 * klen + 2 * ivlen].to_vec();

        // Send ChangeCipherSpec + encrypted Finished
        write_plain_record(&mut self.stream, CT_CHANGE_CIPHER_SPEC, [0x03, 0x03], &[1])
            .map_err(|e| map_io_err(e, "The encrypted connection closed"))?;
        self.write_cipher = Some(TrafficCipher {
            is_tls13: false,
            aead: spec.aead,
            key: client_write_key,
            iv: client_write_iv,
            seq: 0,
        });
        let th_client = spec.hash.digest(&transcript);
        let c_verify = tls12_prf(
            spec.hash,
            &master_secret,
            b"client finished",
            &th_client,
            12,
        );
        let c_fin = wrap_handshake(HS_FINISHED, &c_verify);
        self.send_handshake_msg(&c_fin)?;
        let _ = self.stream.flush();
        transcript.extend_from_slice(&c_fin);

        // Read optional NewSessionTicket (plaintext before CCS), then CCS, then encrypted Finished
        loop {
            let (hdr, body) = read_raw_record(&mut self.stream)
                .map_err(|e| map_io_err(e, "The encrypted connection could not be established"))?;
            match hdr[0] {
                CT_CHANGE_CIPHER_SPEC => break,
                CT_HANDSHAKE => {
                    // RFC 5077 NewSessionTicket may arrive before CCS
                    transcript.extend_from_slice(&body);
                }
                CT_ALERT => {
                    let desc = body.get(1).copied().unwrap_or(0);
                    return Err(format!("TLS peer sent alert ({desc})"));
                }
                _ => return Err("Expected TLS 1.2 ChangeCipherSpec".into()),
            }
        }
        self.read_cipher = Some(TrafficCipher {
            is_tls13: false,
            aead: spec.aead,
            key: server_write_key,
            iv: server_write_iv,
            seq: 0,
        });
        let (t, sf_body, _sf_raw) = self.read_next_handshake_msg()?;
        if t != HS_FINISHED {
            return Err("Expected TLS 1.2 server Finished".into());
        }
        let th_server = spec.hash.digest(&transcript);
        let expected_sf = tls12_prf(
            spec.hash,
            &master_secret,
            b"server finished",
            &th_server,
            12,
        );
        if !ct_eq(&sf_body, &expected_sf) {
            return Err("TLS 1.2 server Finished verification failed".into());
        }
        Ok(())
    }

    pub(crate) fn shutdown(&mut self) {
        if let Some(ref mut cipher) = self.write_cipher {
            if let Ok(rec) = cipher.encrypt_record(CT_ALERT, &[1, 0]) {
                let _ = self.stream.write_all(&rec);
                let _ = self.stream.flush();
            }
        }
    }

    fn handle_post_handshake(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.hs_buf.extend_from_slice(bytes);
        while self.hs_buf.len() >= 4 {
            let hs_type = self.hs_buf[0];
            let len = ((self.hs_buf[1] as usize) << 16)
                | ((self.hs_buf[2] as usize) << 8)
                | (self.hs_buf[3] as usize);
            if self.hs_buf.len() < 4 + len {
                break;
            }
            let body = self.hs_buf[4..4 + len].to_vec();
            self.hs_buf.drain(..4 + len);
            match hs_type {
                HS_NEW_SESSION_TICKET => {}
                HS_KEY_UPDATE if self.spec.is_tls13 => {
                    let req = body.first().copied().unwrap_or(0);
                    self.server_app_secret = hkdf_expand_label(
                        self.spec.hash,
                        &self.server_app_secret,
                        b"traffic upd",
                        &[],
                        self.spec.hash.output_len(),
                    );
                    self.read_cipher = Some(TrafficCipher::from_tls13_secret(
                        self.spec,
                        &self.server_app_secret,
                    ));
                    if req == 1 {
                        let ku = wrap_handshake(HS_KEY_UPDATE, &[0]);
                        self.send_handshake_msg(&ku)
                            .map_err(|e| io::Error::new(ErrorKind::Other, e))?;
                        self.client_app_secret = hkdf_expand_label(
                            self.spec.hash,
                            &self.client_app_secret,
                            b"traffic upd",
                            &[],
                            self.spec.hash.output_len(),
                        );
                        self.write_cipher = Some(TrafficCipher::from_tls13_secret(
                            self.spec,
                            &self.client_app_secret,
                        ));
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl<S: Read + Write> Read for TlsConn<S> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.app_pos < self.app_buf.len() {
                let n = (self.app_buf.len() - self.app_pos).min(buf.len());
                buf[..n].copy_from_slice(&self.app_buf[self.app_pos..self.app_pos + n]);
                self.app_pos += n;
                if self.app_pos == self.app_buf.len() {
                    self.app_buf.clear();
                    self.app_pos = 0;
                }
                return Ok(n);
            }
            if self.eof {
                return Ok(0);
            }
            let (hdr, body) = match read_raw_record(&mut self.stream) {
                Ok(v) => v,
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                    self.eof = true;
                    return Ok(0);
                }
                Err(e) => return Err(e),
            };
            if hdr[0] == CT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let cipher = self
                .read_cipher
                .as_mut()
                .ok_or_else(|| io::Error::new(ErrorKind::NotConnected, "TLS read key missing"))?;
            let (ct, plain) = cipher
                .decrypt_record(hdr[0], &hdr, &body)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
            match ct {
                CT_APP_DATA => {
                    if !plain.is_empty() {
                        self.app_buf = plain;
                        self.app_pos = 0;
                    }
                }
                CT_HANDSHAKE => {
                    self.handle_post_handshake(&plain)?;
                }
                CT_ALERT => {
                    let level = plain.first().copied().unwrap_or(0);
                    let desc = plain.get(1).copied().unwrap_or(0);
                    if desc == 0 {
                        // close_notify
                        self.eof = true;
                        return Ok(0);
                    }
                    if level == 2 {
                        return Err(io::Error::new(
                            ErrorKind::ConnectionAborted,
                            format!("TLS fatal alert ({desc})"),
                        ));
                    }
                }
                _ => {}
            }
        }
    }
}

impl<S: Read + Write> Write for TlsConn<S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let chunk = &buf[..buf.len().min(MAX_PLAINTEXT_RECORD)];
        let cipher = self
            .write_cipher
            .as_mut()
            .ok_or_else(|| io::Error::new(ErrorKind::NotConnected, "TLS write key missing"))?;
        let rec = cipher
            .encrypt_record(CT_APP_DATA, chunk)
            .map_err(|e| io::Error::new(ErrorKind::Other, e))?;
        self.stream.write_all(&rec)?;
        Ok(chunk.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}

fn parse_tls13_certificate(body: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    if body.len() < 4 {
        return Err("Truncated TLS 1.3 Certificate".into());
    }
    let ctx_len = body[0] as usize;
    let mut pos = 1 + ctx_len;
    if pos + 3 > body.len() {
        return Err("Truncated TLS 1.3 Certificate list".into());
    }
    let list_len =
        ((body[pos] as usize) << 16) | ((body[pos + 1] as usize) << 8) | (body[pos + 2] as usize);
    pos += 3;
    if pos + list_len > body.len() {
        return Err("Truncated TLS 1.3 Certificate entries".into());
    }
    let end = pos + list_len;
    let mut chain = Vec::new();
    while pos < end {
        if pos + 3 > end {
            return Err("Truncated TLS 1.3 Certificate entry length".into());
        }
        let clen = ((body[pos] as usize) << 16)
            | ((body[pos + 1] as usize) << 8)
            | (body[pos + 2] as usize);
        pos += 3;
        if pos + clen + 2 > end {
            return Err("Truncated TLS 1.3 Certificate entry".into());
        }
        chain.push(body[pos..pos + clen].to_vec());
        pos += clen;
        let ext_len = u16::from_be_bytes([body[pos], body[pos + 1]]) as usize;
        pos += 2 + ext_len;
        if pos > end {
            return Err("Truncated TLS 1.3 Certificate entry extensions".into());
        }
    }
    Ok(chain)
}

fn parse_tls12_certificate(body: &[u8]) -> Result<Vec<Vec<u8>>, String> {
    if body.len() < 3 {
        return Err("Truncated TLS 1.2 Certificate".into());
    }
    let list_len = ((body[0] as usize) << 16) | ((body[1] as usize) << 8) | (body[2] as usize);
    if 3 + list_len > body.len() {
        return Err("Truncated TLS 1.2 Certificate list".into());
    }
    let mut pos = 3;
    let end = 3 + list_len;
    let mut chain = Vec::new();
    while pos < end {
        if pos + 3 > end {
            return Err("Truncated TLS 1.2 Certificate entry".into());
        }
        let clen = ((body[pos] as usize) << 16)
            | ((body[pos + 1] as usize) << 8)
            | (body[pos + 2] as usize);
        pos += 3;
        if pos + clen > end {
            return Err("Truncated TLS 1.2 Certificate bytes".into());
        }
        chain.push(body[pos..pos + clen].to_vec());
        pos += clen;
    }
    Ok(chain)
}

// ============================================================================
// Pure-Rust TLS 1.3 Test Server (no external TLS library in unit tests)
// ============================================================================

#[cfg(test)]
pub(crate) struct TestTlsServer<S: Read + Write> {
    stream: S,
    read_cipher: TrafficCipher,
    write_cipher: TrafficCipher,
    app_buf: Vec<u8>,
    app_pos: usize,
    eof: bool,
}

#[cfg(test)]
impl<S: Read + Write> TestTlsServer<S> {
    pub(crate) fn accept(mut stream: S, cert_pem: &str, key_pem: &str) -> Result<Self, String> {
        let chain = super::x509::decode_pem_blocks(cert_pem, "CERTIFICATE");
        if chain.is_empty() {
            return Err("No certificate in PEM".into());
        }
        let rsa_key = super::x509::parse_pkcs8_rsa_private_key_pem(key_pem)?;

        // Read ClientHello
        let (hdr, body) = read_raw_record(&mut stream).map_err(|e| e.to_string())?;
        if hdr[0] != CT_HANDSHAKE || body.len() < 42 || body[0] != HS_CLIENT_HELLO {
            return Err("Test server expected ClientHello".into());
        }
        let ch_len = ((body[1] as usize) << 16) | ((body[2] as usize) << 8) | (body[3] as usize);
        let ch_raw = body[..4 + ch_len].to_vec();
        let ch = &body[4..4 + ch_len];
        let sid_len = ch[34] as usize;
        let session_id = ch[35..35 + sid_len].to_vec();
        let mut pos = 35 + sid_len;
        let cs_len = u16::from_be_bytes([ch[pos], ch[pos + 1]]) as usize;
        pos += 2 + cs_len;
        let comp_len = ch[pos] as usize;
        pos += 1 + comp_len;
        let ext_len = u16::from_be_bytes([ch[pos], ch[pos + 1]]) as usize;
        pos += 2;
        let end = pos + ext_len;

        let mut client_x25519 = None;
        while pos + 4 <= end {
            let etype = u16::from_be_bytes([ch[pos], ch[pos + 1]]);
            let elen = u16::from_be_bytes([ch[pos + 2], ch[pos + 3]]) as usize;
            pos += 4;
            let edata = &ch[pos..pos + elen];
            pos += elen;
            if etype == 0x0033 && edata.len() >= 2 {
                let mut kp = 2;
                while kp + 4 <= edata.len() {
                    let grp = u16::from_be_bytes([edata[kp], edata[kp + 1]]);
                    let kl = u16::from_be_bytes([edata[kp + 2], edata[kp + 3]]) as usize;
                    kp += 4;
                    if grp == GROUP_X25519 && kl == 32 && kp + kl <= edata.len() {
                        let arr: [u8; 32] = edata[kp..kp + 32].try_into().unwrap();
                        client_x25519 = Some(arr);
                    }
                    kp += kl;
                }
            }
        }
        let peer_x25519 = client_x25519.ok_or("ClientHello missing X25519 key_share")?;
        let (srv_priv, srv_pub) = x25519_keypair()?;
        let shared = x25519(&srv_priv, &peer_x25519);

        let mut srv_random = [0u8; 32];
        fill_random(&mut srv_random)?;

        // Build ServerHello
        let mut sh_body = Vec::new();
        sh_body.extend_from_slice(&[0x03, 0x03]);
        sh_body.extend_from_slice(&srv_random);
        sh_body.push(session_id.len() as u8);
        sh_body.extend_from_slice(&session_id);
        sh_body.extend_from_slice(&CS_TLS13_AES_128_GCM_SHA256.to_be_bytes());
        sh_body.push(0); // compression
        let mut sh_exts = Vec::new();
        sh_exts.extend_from_slice(&0x002bu16.to_be_bytes());
        sh_exts.extend_from_slice(&2u16.to_be_bytes());
        sh_exts.extend_from_slice(&0x0304u16.to_be_bytes());
        sh_exts.extend_from_slice(&0x0033u16.to_be_bytes());
        sh_exts.extend_from_slice(&36u16.to_be_bytes());
        sh_exts.extend_from_slice(&GROUP_X25519.to_be_bytes());
        sh_exts.extend_from_slice(&32u16.to_be_bytes());
        sh_exts.extend_from_slice(&srv_pub);
        sh_body.extend_from_slice(&(sh_exts.len() as u16).to_be_bytes());
        sh_body.extend_from_slice(&sh_exts);
        let sh_raw = wrap_handshake(HS_SERVER_HELLO, &sh_body);

        write_plain_record(&mut stream, CT_HANDSHAKE, [0x03, 0x03], &sh_raw)
            .map_err(|e| e.to_string())?;
        write_plain_record(&mut stream, CT_CHANGE_CIPHER_SPEC, [0x03, 0x03], &[1])
            .map_err(|e| e.to_string())?;

        let spec = suite_spec(CS_TLS13_AES_128_GCM_SHA256).unwrap();
        let mut transcript = ch_raw;
        transcript.extend_from_slice(&sh_raw);

        let zeros = [0u8; 32];
        let early = hkdf_extract(spec.hash, &zeros, &zeros);
        let d_early = derive_secret(spec.hash, &early, b"derived", &[]);
        let hs_secret = hkdf_extract(spec.hash, &d_early, &shared);
        let c_hs = derive_secret(spec.hash, &hs_secret, b"c hs traffic", &transcript);
        let s_hs = derive_secret(spec.hash, &hs_secret, b"s hs traffic", &transcript);

        let mut s_hs_cipher = TrafficCipher::from_tls13_secret(spec, &s_hs);
        let mut c_hs_cipher = TrafficCipher::from_tls13_secret(spec, &c_hs);

        // EncryptedExtensions
        let ee = wrap_handshake(HS_ENCRYPTED_EXTENSIONS, &[0, 0]);
        transcript.extend_from_slice(&ee);

        // Certificate
        let mut cert_entries = Vec::new();
        for c in &chain {
            let l = c.len();
            cert_entries.push(((l >> 16) & 0xff) as u8);
            cert_entries.push(((l >> 8) & 0xff) as u8);
            cert_entries.push((l & 0xff) as u8);
            cert_entries.extend_from_slice(c);
            cert_entries.extend_from_slice(&[0, 0]); // entry extensions
        }
        let mut cert_body = Vec::new();
        cert_body.push(0); // request context
        let tl = cert_entries.len();
        cert_body.push(((tl >> 16) & 0xff) as u8);
        cert_body.push(((tl >> 8) & 0xff) as u8);
        cert_body.push((tl & 0xff) as u8);
        cert_body.extend_from_slice(&cert_entries);
        let cert_msg = wrap_handshake(HS_CERTIFICATE, &cert_body);
        transcript.extend_from_slice(&cert_msg);

        // CertificateVerify (RSA-PSS-RSAE-SHA256)
        let th_cv = spec.hash.digest(&transcript);
        let mut signed = Vec::with_capacity(64 + 34 + 32);
        signed.resize(64, 0x20);
        signed.extend_from_slice(b"TLS 1.3, server CertificateVerify\0");
        signed.extend_from_slice(&th_cv);
        let sig = super::crypto::rsa_pss_sign_sha256_crt(
            &rsa_key.n,
            &rsa_key.p,
            &rsa_key.q,
            &rsa_key.dp,
            &rsa_key.dq,
            &rsa_key.qinv,
            &signed,
        )?;
        let mut cv_body = Vec::with_capacity(4 + sig.len());
        cv_body.extend_from_slice(&SIG_RSA_PSS_RSAE_SHA256.to_be_bytes());
        cv_body.extend_from_slice(&(sig.len() as u16).to_be_bytes());
        cv_body.extend_from_slice(&sig);
        let cv_msg = wrap_handshake(HS_CERTIFICATE_VERIFY, &cv_body);
        transcript.extend_from_slice(&cv_msg);

        // Server Finished
        let s_fin_key = hkdf_expand_label(spec.hash, &s_hs, b"finished", &[], 32);
        let s_verify = spec.hash.hmac(&s_fin_key, &spec.hash.digest(&transcript));
        let sf_msg = wrap_handshake(HS_FINISHED, &s_verify);
        transcript.extend_from_slice(&sf_msg);

        let mut flight = Vec::new();
        flight.extend_from_slice(&ee);
        flight.extend_from_slice(&cert_msg);
        flight.extend_from_slice(&cv_msg);
        flight.extend_from_slice(&sf_msg);
        let rec = s_hs_cipher.encrypt_record(CT_HANDSHAKE, &flight)?;
        stream.write_all(&rec).map_err(|e| e.to_string())?;
        let _ = stream.flush();

        // Derive application traffic keys
        let d_hs = derive_secret(spec.hash, &hs_secret, b"derived", &[]);
        let master = hkdf_extract(spec.hash, &d_hs, &zeros);
        let c_app = derive_secret(spec.hash, &master, b"c ap traffic", &transcript);
        let s_app = derive_secret(spec.hash, &master, b"s ap traffic", &transcript);

        // Read client Finished (skipping dummy CCS)
        loop {
            let (hdr, body) = read_raw_record(&mut stream).map_err(|e| e.to_string())?;
            if hdr[0] == CT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let (ct, plain) = c_hs_cipher.decrypt_record(hdr[0], &hdr, &body)?;
            if ct != CT_HANDSHAKE || plain.len() < 4 || plain[0] != HS_FINISHED {
                return Err("Test server expected client Finished".into());
            }
            let c_fin_key = hkdf_expand_label(spec.hash, &c_hs, b"finished", &[], 32);
            let expected = spec.hash.hmac(&c_fin_key, &spec.hash.digest(&transcript));
            if !ct_eq(&plain[4..], &expected) {
                return Err("Test server client Finished mismatch".into());
            }
            break;
        }

        Ok(Self {
            stream,
            read_cipher: TrafficCipher::from_tls13_secret(spec, &c_app),
            write_cipher: TrafficCipher::from_tls13_secret(spec, &s_app),
            app_buf: Vec::new(),
            app_pos: 0,
            eof: false,
        })
    }

    pub(crate) fn shutdown(&mut self) {
        if let Ok(rec) = self.write_cipher.encrypt_record(CT_ALERT, &[1, 0]) {
            let _ = self.stream.write_all(&rec);
            let _ = self.stream.flush();
        }
    }
}

#[cfg(test)]
impl<S: Read + Write> Read for TestTlsServer<S> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        loop {
            if self.app_pos < self.app_buf.len() {
                let n = (self.app_buf.len() - self.app_pos).min(buf.len());
                buf[..n].copy_from_slice(&self.app_buf[self.app_pos..self.app_pos + n]);
                self.app_pos += n;
                if self.app_pos == self.app_buf.len() {
                    self.app_buf.clear();
                    self.app_pos = 0;
                }
                return Ok(n);
            }
            if self.eof {
                return Ok(0);
            }
            let (hdr, body) = match read_raw_record(&mut self.stream) {
                Ok(v) => v,
                Err(e) if e.kind() == ErrorKind::UnexpectedEof => {
                    self.eof = true;
                    return Ok(0);
                }
                Err(e) => return Err(e),
            };
            if hdr[0] == CT_CHANGE_CIPHER_SPEC {
                continue;
            }
            let (ct, plain) = self
                .read_cipher
                .decrypt_record(hdr[0], &hdr, &body)
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
            match ct {
                CT_APP_DATA => {
                    if !plain.is_empty() {
                        self.app_buf = plain;
                        self.app_pos = 0;
                    }
                }
                CT_ALERT => {
                    self.eof = true;
                    return Ok(0);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
impl<S: Read + Write> Write for TestTlsServer<S> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let chunk = &buf[..buf.len().min(MAX_PLAINTEXT_RECORD)];
        let rec = self
            .write_cipher
            .encrypt_record(CT_APP_DATA, chunk)
            .map_err(|e| io::Error::new(ErrorKind::Other, e))?;
        self.stream.write_all(&rec)?;
        Ok(chunk.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
