//! Authenticode signing and verification for PE images, written with the
//! product's own RSA, SHA-256 and DER code so no external signing tool is
//! ever spawned.
//!
//! The signer reproduces the exact byte layout the reference artifacts carry:
//! the skip-concatenate file digest with zero padding to an 8-byte boundary,
//! the SpcPeImageData template with the `<<<Obsolete>>>` label, the four
//! authenticated attributes (content type, signing time, the individual code
//! signing statement and the SPC message digest), the `31 81 88`-wrapped
//! signature input, a PKCS#1 v1.5 signature over a plain SHA-256 DigestInfo,
//! the PKCS#7 ContentInfo, the aligned WIN_CERTIFICATE table, the certificate
//! directory entry and the fold-plus-size PE checksum.

use sha2::{Digest, Sha256};

use crate::packaging::bigint::{self, Big};
use crate::packaging::der::{self, Tlv};

/// The product's own RSA-2048 signing key, PKCS#8 DER, base64.
pub const TEST_KEY_PKCS8_BASE64: &str = concat!(
    "MIIEvAIBADANBgkqhkiG9w0BAQEFAASCBKYwggSiAgEAAoIBAQDQDVtjplbXeXNPhSSMEARG2zf1",
    "MCGwNKYRDjLLtmmwnaBbZGvHinOO7OmyM3H5nY9e/uAc3cHgcyPDjKlMcyR0cGJSqG/71Jsdd1/Q",
    "01EF8GDzcTI4nGCJgleBNqlNdHgGdZSf6WAMmMRGlBFZnsr8YE4Ov7clVBTnzoDtLWxAtVEc0qwP",
    "o/MAVRlOWMBDNqyvMW4l3zwbUB3WdtD4q9KG0JWZub2ueM8mcP2UnoLK97IbBv104u6xY6JdyHdk",
    "N8jFDpMl6BQf/oacsx+dmJ093YkRGW/G2lV363hQ4A6CE+yJcwjcBKWKxXdGWe9QnoaeyLqUpASQ",
    "lSMvEmX4A2ORAgMBAAECgf8Qjv+XDsYaoC/tREuEWkH84bWybgJAY/BTqy2fyQTgaas5muR5HSvV",
    "VEXFSRLpKwEeLmrn4T5s/rz581gGHaPpIIiyy3UeNe2iir21gRwRvO/6cCfvGYMVbqpIPnF7GKn0",
    "2abak1hxqDb25xH6cAj3zTJpOhj5f5eqW2Une1YCUEczIBU/5mcnpxa83Jt6/7zCcfpmSFhq3vJh",
    "aoaub1UEggvDdQBcjSX1ZuWKyL45QwO6MFfEl8y30FRPqTtSGa3uY475RZKwOPi7hxWSveR7N1zS",
    "hzVgdoT79UR0IeUwF/EdlLPbiZPiL1QL7AAbk4YuSQ0oD3DQj1miU52SGlkCgYEA9qfcMJ556vmb",
    "47V1njYNVJlIlzCq9TNYfiP+jCgtAcVdYWTuoc8cgT3iC75WvqhurVrNkU7bmhClFvRqH/FcXIk2",
    "klu7AnwKJAOMorDtYhxFxI7o3f/PwDEaKLYRRO88eN4md7uRw0WY5/EZ2rVAB1aLoiWsGoYs7mOI",
    "o9lW5ikCgYEA1+8bw7AzG8Dri8if+aEHMkkDsaT4qOhkIHbwzcxGGysdmHOT879JVaLSuf/78AMQ",
    "O9uCW2pebo+c98e45QcHZY45gbsIW/UNExCFc83ffW7A/iIwLnTJ7FIX9zFE6BoMypBQbDT95/mh",
    "QpvsQDXj6GudH3JGyqEsBmGpLKL/LykCgYEAib6OWdx2q4F/zDePGq6G3ULI5h34qvxko/UH90+M",
    "atvEXVqXZWebPJXJgdNm8Axx2n/GIyrNuoknGN2f0nzgnpDGGBAALNAGfbw5srVprAur7qv8YdW1",
    "OFhzil664CtWMw2kn+Lw8QMR9B2R2bC0tCRh0EiHhzx9JRgSu6XpQJkCgYAFvi8/2hzR3SSmmBRh",
    "ID4/wR9fByMx4tRe5Krs3kTzDgeAeXpy3iCGLYlrNvqtXHd/EAx8f+y5BgrHsEEjnjc9JTY0VBQZ",
    "1f+eBS93b/9Ep8BsQd6ELcj9BwXqJh5OCftTG9l3t0UVeVcnnVwALS69jLcmEfT+CKFSHiDQthkR",
    "WQKBgQD0IazWQ0W45Vp/EZm3w0zNfJcab6yvVIZ7Zgt99Mno3EkhypOAR0HvYswzVU1ARRvnJ/1D",
    "dgDsQgAkw6FV6rWV1YjQVGgm3d58voTbTO9AVCxPWtOqjotriL7ulCa7ZzzTv01JLwXHi5yM41zg",
    "EcVhH81nbm60/GGtSHsoaDX9Ug==",
);

/// The product's own X.509 certificate for the signing key, DER, base64.
pub const TEST_CERT_DER_BASE64: &str = concat!(
    "MIIDYTCCAkmgAwIBAgIUTjFAyqvaLq1o6PH4VsoGPIdybNQwDQYJKoZIhvcNAQELBQAwQDEaMBgG",
    "A1UEAwwRRGlzYyBMaWJyYXJ5IFRlc3QxFTATBgNVBAoMDERpc2MgTGlicmFyeTELMAkGA1UEBhMC",
    "VVMwHhcNMjYxMjI1MjMxODUyWhcNMzYxMjIyMjMxODUyWjBAMRowGAYDVQQDDBFEaXNjIExpYnJh",
    "cnkgVGVzdDEVMBMGA1UECgwMRGlzYyBMaWJyYXJ5MQswCQYDVQQGEwJVUzCCASIwDQYJKoZIhvcN",
    "AQEBBQADggEPADCCAQoCggEBANANW2OmVtd5c0+FJIwQBEbbN/UwIbA0phEOMsu2abCdoFtka8eK",
    "c47s6bIzcfmdj17+4BzdweBzI8OMqUxzJHRwYlKob/vUmx13X9DTUQXwYPNxMjicYImCV4E2qU10",
    "eAZ1lJ/pYAyYxEaUEVmeyvxgTg6/tyVUFOfOgO0tbEC1URzSrA+j8wBVGU5YwEM2rK8xbiXfPBtQ",
    "HdZ20Pir0obQlZm5va54zyZw/ZSegsr3shsG/XTi7rFjol3Id2Q3yMUOkyXoFB/+hpyzH52YnT3d",
    "iREZb8baVXfreFDgDoIT7IlzCNwEpYrFd0ZZ71Cehp7IupSkBJCVIy8SZfgDY5ECAwEAAaNTMFEw",
    "HQYDVR0OBBYEFIxpc0XoRZueDv/jls4Fg8JPZNG2MB8GA1UdIwQYMBaAFIxpc0XoRZueDv/jls4F",
    "g8JPZNG2MA8GA1UdEwEB/wQFMAMBAf8wDQYJKoZIhvcNAQELBQADggEBAKrY6jbhigw31bm5AfvG",
    "8xSxHSNmXROd/6CrAWBtu1eHVVJo3+R1qt1Eq9XFirLc7Ccu5CeU+cGIZXMjPmPF+0zwA8prBdU2",
    "0yvCS9e3fg05OkDxvK0l7tSU4G/e0f2J9BXpero9hxanuT3twJDIavWZ13PtqOf4ksVIn4u6OIV4",
    "Sz0IXdZkWycSTs0X6M+XxxqNvwjllIteQMd/VuTixbypn9gSRewhUIqXLSVcLI4OJ7B4D/ndyR4R",
    "0HSctEalk8aeE6+tbfb6yc/tLS14Bk6BMUXnPbtf1kykfQ6zT2IvDipuReeJj/23M5xQKkKiA9rF",
    "XUfOGSckMKUt7TQ9KD8=",
);

/// The SpcPeImageData label the reference certificate carries: UTF-16BE
/// `<<<Obsolete>>>`, 14 characters over 28 bytes.
const SPC_LABEL: [u8; 28] = [
    0x00, 0x3c, 0x00, 0x3c, 0x00, 0x3c, 0x00, 0x4f, 0x00, 0x62, 0x00, 0x73, 0x00, 0x6f, 0x00,
    0x6c, 0x00, 0x65, 0x00, 0x74, 0x00, 0x65, 0x00, 0x3e, 0x00, 0x3e, 0x00, 0x3e,
];

const OID_SPC: &str = "1.3.6.1.4.1.311.2.1.15";
const OID_SPC_INDIRECT: &str = "1.3.6.1.4.1.311.2.1.4";
const OID_STATEMENT: &str = "1.3.6.1.4.1.311.2.1.11";
const OID_INDIVIDUAL_SIGNING: &str = "1.3.6.1.4.1.311.2.1.21";
const OID_SHA256: &str = "2.16.840.1.101.3.4.2.1";
const OID_RSA_ENCRYPTION: &str = "1.2.840.113549.1.1.1";
const OID_CONTENT_TYPE: &str = "1.2.840.113549.1.9.3";
const OID_SIGNING_TIME: &str = "1.2.840.113549.1.9.5";
const OID_MESSAGE_DIGEST: &str = "1.2.840.113549.1.9.4";
const OID_SIGNED_DATA: &str = "1.2.840.113549.1.7.2";
const OID_COMMON_NAME: &str = "2.5.4.3";

fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

fn read_u16(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn read_u32(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]])
}

/// Concatenate the encoded parts of a constructed value.
fn concat_bytes<const N: usize>(parts: [Vec<u8>; N]) -> Vec<u8> {
    let mut out = Vec::new();
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

/// Decode standard base64, skipping whitespace and ignoring padding.
pub fn base64_decode(text: &str) -> Result<Vec<u8>, String> {
    const TABLE: &[u8; 64] =
        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::new();
    let mut accumulator = 0u32;
    let mut bits = 0u32;
    for &byte in text.as_bytes() {
        if byte == b' ' || byte == b'\n' || byte == b'\r' || byte == b'\t' || byte == b'=' {
            continue;
        }
        let position = TABLE
            .iter()
            .position(|&candidate| candidate == byte)
            .ok_or_else(|| format!("Invalid base64 byte {:02x}", byte))?;
        accumulator = (accumulator << 6) | position as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((accumulator >> bits) as u8);
        }
    }
    Ok(out)
}

/// The PE layout fields every Authenticode computation needs.
pub struct PeLayout {
    /// File offset of the PE signature.
    pub lfanew: usize,
    /// True when the optional header carries the PE32+ magic.
    pub pe32_plus: bool,
}

impl PeLayout {
    /// Offset of the 4-byte CheckSum field inside the optional header.
    pub fn checksum_offset(&self) -> usize {
        self.lfanew + 88
    }

    /// Offset of the 8-byte certificate data-directory entry.
    pub fn certificate_directory_offset(&self) -> usize {
        self.lfanew + 152 + if self.pe32_plus { 16 } else { 0 }
    }

    /// Offset just past the certificate directory entry, where the hashed
    /// region three begins.
    pub fn region_three_offset(&self) -> usize {
        self.certificate_directory_offset() + 8
    }
}

/// Read and validate the PE layout of `data`.
pub fn pe_layout(data: &[u8]) -> Result<PeLayout, String> {
    if data.len() < 0x40 {
        return Err("The file is too small to be a PE image".into());
    }
    if &data[0..2] != b"MZ" {
        return Err("The file does not start with the DOS header marker".into());
    }
    let lfanew = read_u32(data, 0x3c) as usize;
    if lfanew + 26 > data.len() {
        return Err("The PE header pointer runs past the file".into());
    }
    if &data[lfanew..lfanew + 4] != b"PE\0\0" {
        return Err("The file carries no PE signature".into());
    }
    let magic = read_u16(data, lfanew + 24);
    let pe32_plus = match magic {
        0x20b => true,
        0x10b => false,
        other => return Err(format!("Unknown optional header magic {other:#05x}")),
    };
    Ok(PeLayout { lfanew, pe32_plus })
}

fn digest_regions(data: &[u8], layout: &PeLayout, tail_end: usize) -> Result<(), String> {
    let region_two_end = layout.certificate_directory_offset();
    let region_three = layout.region_three_offset();
    if region_two_end > data.len() || region_three > tail_end {
        return Err("The PE image is too small for its directory layout".into());
    }
    Ok(())
}

/// The Authenticode digest of an unsigned PE image: the file with the 4-byte
/// CheckSum field and the 8-byte certificate directory entry skipped, and the
/// remainder zero-padded up to an 8-byte boundary.
pub fn file_digest(data: &[u8]) -> Result<[u8; 32], String> {
    let layout = pe_layout(data)?;
    let padded_len = (data.len() + 7) / 8 * 8;
    digest_regions(data, &layout, padded_len)?;
    let mut hasher = Sha256::new();
    hasher.update(&data[..layout.checksum_offset()]);
    let region_two_end = layout.certificate_directory_offset();
    hasher.update(&data[layout.checksum_offset() + 4..region_two_end]);
    hasher.update(&data[layout.region_three_offset()..]);
    let zeros = [0u8; 64];
    let mut remaining = padded_len - data.len();
    while remaining > 0 {
        let step = remaining.min(zeros.len());
        hasher.update(&zeros[..step]);
        remaining -= step;
    }
    Ok(hasher.finalize().into())
}

/// The Authenticode digest of a signed PE image: the same skipped regions, but
/// region three ends where the certificate table begins instead of at a padded
/// boundary.
pub fn signed_digest(data: &[u8], certificate_offset: usize) -> Result<[u8; 32], String> {
    let layout = pe_layout(data)?;
    if certificate_offset > data.len() {
        return Err("The certificate table offset runs past the file".into());
    }
    digest_regions(data, &layout, certificate_offset)?;
    let region_two_end = layout.certificate_directory_offset();
    let mut hasher = Sha256::new();
    hasher.update(&data[..layout.checksum_offset()]);
    hasher.update(&data[layout.checksum_offset() + 4..region_two_end]);
    hasher.update(&data[layout.region_three_offset()..certificate_offset]);
    Ok(hasher.finalize().into())
}

/// The PE checksum: every 16-bit word of the final image summed with the
/// CheckSum field zeroed, folded to 16 bits, then the file size added once.
pub fn pe_checksum(data: &[u8]) -> Result<u32, String> {
    let layout = pe_layout(data)?;
    let checksum = layout.checksum_offset();
    if checksum + 4 > data.len() {
        return Err("The PE image is too small for its header".into());
    }
    let mut work = data.to_vec();
    work[checksum..checksum + 4].copy_from_slice(&[0u8; 4]);
    let mut sum = 0u64;
    let mut index = 0usize;
    while index + 1 < work.len() {
        sum += u16::from_le_bytes([work[index], work[index + 1]]) as u64;
        index += 2;
    }
    if index < work.len() {
        sum += work[index] as u64;
    }
    let mut folded = sum;
    while folded > 0xffff {
        folded = (folded & 0xffff) + (folded >> 16);
    }
    Ok((folded + data.len() as u64) as u32)
}

/// An RSA key pair parsed from the product's own key material.
pub struct RsaPrivateKey {
    pub modulus: Big,
    pub exponent: Big,
    pub private_exponent: Big,
}

/// An RSA public key parsed from an X.509 certificate.
pub struct RsaPublicKey {
    pub modulus: Big,
    pub exponent: Big,
}

fn integer_to_big(tlv: &Tlv<'_>) -> Result<Big, String> {
    if tlv.tag != der::TAG_INTEGER {
        return Err("Expected an INTEGER".into());
    }
    let start = if !tlv.value.is_empty() && tlv.value[0] == 0 { 1 } else { 0 };
    Ok(bigint::from_be_bytes(&tlv.value[start..]))
}

/// Parse the PKCS#8 wrapper of the product's signing key and pull the RSA
/// private key out of its OCTET STRING.
pub fn parse_private_key_pkcs8(pkcs8: &[u8]) -> Result<RsaPrivateKey, String> {
    let outer = der::read_tlv(pkcs8, 0)?;
    if outer.tag != der::TAG_SEQUENCE {
        return Err("The key does not start with a SEQUENCE".into());
    }
    let children = der::children(outer.value)?;
    if children.len() < 3 || children[2].tag != der::TAG_OCTET_STRING {
        return Err("The PKCS#8 wrapper carries no key data".into());
    }
    let inner = der::read_tlv(children[2].value, 0)?;
    if inner.tag != der::TAG_SEQUENCE {
        return Err("The private key does not start with a SEQUENCE".into());
    }
    let integers = der::children(inner.value)?;
    if integers.len() < 4 {
        return Err("The private key is missing its integers".into());
    }
    Ok(RsaPrivateKey {
        modulus: integer_to_big(&integers[1])?,
        exponent: integer_to_big(&integers[2])?,
        private_exponent: integer_to_big(&integers[3])?,
    })
}

/// The certificate fields the signer and verifier need: the issuer name and
/// serial number reproduced verbatim into the signer info, and the public key
/// used to verify the signature.
pub struct Certificate {
    pub issuer: Vec<u8>,
    pub serial: Vec<u8>,
    pub public_key: RsaPublicKey,
}

fn extract_common_name(name: &[u8]) -> Option<String> {
    let rdns = der::children(name).ok()?;
    for rdn in rdns {
        let values = der::children(rdn.value).ok()?;
        for attribute in values {
            let parts = der::children(attribute.value).ok()?;
            if parts.len() == 2
                && parts[0].tag == der::TAG_OID
                && der::decode_oid(parts[0].value).ok().as_deref() == Some(OID_COMMON_NAME)
            {
                return String::from_utf8(parts[1].value.to_vec()).ok();
            }
        }
    }
    None
}

/// Parse the embedded X.509 certificate.
pub fn parse_certificate(cert: &[u8]) -> Result<Certificate, String> {
    let outer = der::read_tlv(cert, 0)?;
    if outer.tag != der::TAG_SEQUENCE {
        return Err("The certificate does not start with a SEQUENCE".into());
    }
    let top = der::children(outer.value)?;
    if top.len() < 3 {
        return Err("The certificate is missing its signed data".into());
    }
    let tbs_children = der::children(top[0].value)?;
    let offset = if tbs_children.first().map(|t| t.tag) == Some(0xa0) { 1 } else { 0 };
    if tbs_children.len() < offset + 6 {
        return Err("The certificate's signed data is too short".into());
    }
    let serial = der::tlv(tbs_children[offset].tag, tbs_children[offset].value);
    let issuer = der::tlv(tbs_children[offset + 2].tag, tbs_children[offset + 2].value);
    let key_parts = der::children(tbs_children[offset + 5].value)?;
    if key_parts.len() < 2 || key_parts[1].tag != der::TAG_BIT_STRING {
        return Err("The certificate carries no public key".into());
    }
    if key_parts[1].value.is_empty() || key_parts[1].value[0] != 0 {
        return Err("The certificate's public key bits are not zero-padded".into());
    }
    let rsa = der::read_tlv(&key_parts[1].value[1..], 0)?;
    if rsa.tag != der::TAG_SEQUENCE {
        return Err("The public key is not an RSA key".into());
    }
    let rsa_parts = der::children(rsa.value)?;
    if rsa_parts.len() < 2 {
        return Err("The RSA public key is missing its integers".into());
    }
    Ok(Certificate {
        issuer,
        serial,
        public_key: RsaPublicKey {
            modulus: integer_to_big(&rsa_parts[0])?,
            exponent: integer_to_big(&rsa_parts[1])?,
        },
    })
}

/// `SEQUENCE { algorithm OBJECT IDENTIFIER, NULL }` for the plain SHA-256 OID.
fn sha256_algorithm() -> Vec<u8> {
    der::sequence(&concat_bytes([der::oid(OID_SHA256), der::null()]))
}

fn rsa_encryption_algorithm() -> Vec<u8> {
    der::sequence(&concat_bytes([der::oid(OID_RSA_ENCRYPTION), der::null()]))
}

/// The SpcPeImageData triple: the content type OID, the bit string, the
/// `[0] { [2] { [0] { label } } }` chain and the file digest inside a plain
/// SHA-256 DigestInfo. 107 bytes total.
fn build_spc(digest: &[u8; 32]) -> Vec<u8> {
    let data = der::sequence(&concat_bytes([
        der::oid(OID_SPC),
        der::sequence(&concat_bytes([
            der::tlv(der::TAG_BIT_STRING, &[0x07, 0x80]),
            der::tlv(0xa0, &der::tlv(0xa2, &der::tlv(0x80, &SPC_LABEL))),
        ])),
    ]));
    let digest_info = der::sequence(&concat_bytes([sha256_algorithm(), der::octet_string(digest)]));
    der::sequence(&concat_bytes([data, digest_info]))
}

/// The four authenticated attributes the reference signature carries, in
/// order: content type, signing time, the individual code signing statement
/// and the SPC message digest. 136 bytes total.
fn build_attributes(spc_content: &[u8], signing_time: &str) -> Vec<u8> {
    let content_type = der::sequence(&concat_bytes([
        der::oid(OID_CONTENT_TYPE),
        der::set(&der::oid(OID_SPC_INDIRECT)),
    ]));
    let time = der::sequence(&concat_bytes([
        der::oid(OID_SIGNING_TIME),
        der::set(&der::utc_time(signing_time)),
    ]));
    let statement = der::sequence(&concat_bytes([
        der::oid(OID_STATEMENT),
        der::set(&der::sequence(&der::oid(OID_INDIVIDUAL_SIGNING))),
    ]));
    let message = der::sequence(&concat_bytes([
        der::oid(OID_MESSAGE_DIGEST),
        der::set(&der::octet_string(&sha256(spc_content))),
    ]));
    let mut out = Vec::with_capacity(136);
    out.extend_from_slice(&content_type);
    out.extend_from_slice(&time);
    out.extend_from_slice(&statement);
    out.extend_from_slice(&message);
    out
}

fn build_signer_info(cert: &Certificate, attributes: &[u8], signature: &[u8]) -> Vec<u8> {
    let issuer_and_serial =
        der::sequence(&concat_bytes([cert.issuer.clone(), cert.serial.clone()]));
    der::sequence(&concat_bytes([
        der::int_u64(1),
        issuer_and_serial,
        sha256_algorithm(),
        der::tlv(der::TAG_CONTEXT_SPECIFIC, attributes),
        rsa_encryption_algorithm(),
        der::octet_string(signature),
    ]))
}

/// The PKCS#7 ContentInfo wrapping the SPC, the certificate and the single
/// signer info.
fn build_content_info(spc: &[u8], cert: &[u8], signer_info: &[u8]) -> Vec<u8> {
    let signed_data = der::sequence(&concat_bytes([
        der::int_u64(1),
        der::set(&sha256_algorithm()),
        der::sequence(&concat_bytes([der::oid(OID_SPC_INDIRECT), der::tlv(0xa0, spc)])),
        der::tlv(0xa0, cert),
        der::set(signer_info),
    ]));
    der::sequence(&concat_bytes([der::oid(OID_SIGNED_DATA), der::tlv(0xa0, &signed_data)]))
}

fn validate_signing_time(text: &str) -> Result<(), String> {
    let bytes = text.as_bytes();
    if bytes.len() != 13 || bytes[12] != b'Z' {
        return Err(format!("The signing time {text:?} is not a UTC UTCTime"));
    }
    for &byte in &bytes[..12] {
        if !byte.is_ascii_digit() {
            return Err(format!("The signing time {text:?} is not a UTC UTCTime"));
        }
    }
    Ok(())
}

/// PKCS#1 v1.5 signature over the given DigestInfo: `00 01 FF.. FF 00` padding
/// then the DigestInfo, encrypted with the private exponent.
fn rsa_sign_pkcs1_v15(key: &RsaPrivateKey, digest_info: &[u8]) -> Result<Vec<u8>, String> {
    let modulus_len = (bigint::byte_length(&key.modulus) + 7) / 8 * 8;
    if digest_info.len() + 3 > modulus_len {
        return Err("The DigestInfo does not fit the modulus".into());
    }
    let mut encoded = vec![0u8; modulus_len];
    encoded[0] = 0x00;
    encoded[1] = 0x01;
    encoded[2..modulus_len - digest_info.len() - 1].fill(0xff);
    encoded[modulus_len - digest_info.len() - 1] = 0x00;
    encoded[modulus_len - digest_info.len()..].copy_from_slice(digest_info);
    let message = bigint::from_be_bytes(&encoded);
    let signature = bigint::pow_mod(&message, &key.private_exponent, &key.modulus);
    let mut out = vec![0u8; modulus_len];
    bigint::to_be_bytes(&signature, modulus_len, &mut out);
    Ok(out)
}

/// Recover the encoded message with the public exponent and compare it against
/// the expected DigestInfo with the PKCS#1 v1.5 padding shape.
fn rsa_verify_pkcs1_v15(
    public_key: &RsaPublicKey,
    signature: &[u8],
    digest_info: &[u8],
) -> bool {
    let modulus_len = signature.len();
    let recovered = bigint::pow_mod(
        &bigint::from_be_bytes(signature),
        &public_key.exponent,
        &public_key.modulus,
    );
    let mut encoded = vec![0u8; modulus_len];
    bigint::to_be_bytes(&recovered, modulus_len, &mut encoded);
    if encoded[0] != 0x00 || encoded[1] != 0x01 {
        return false;
    }
    let mut index = 2;
    while index < encoded.len() && encoded[index] == 0xff {
        index += 1;
    }
    if index < 10 || encoded[index] != 0x00 {
        return false;
    }
    &encoded[index + 1..] == digest_info
}

/// Sign a PE image and return the signed file: the image zero-padded to an
/// 8-byte boundary, the aligned WIN_CERTIFICATE table appended, the certificate
/// directory entry and the PE checksum updated.
pub fn sign_file(data: &[u8], signing_time: &str) -> Result<Vec<u8>, String> {
    validate_signing_time(signing_time)?;
    let layout = pe_layout(data)?;
    let directory = layout.certificate_directory_offset();
    if directory + 8 > data.len() {
        return Err("The PE image is too small for its certificate directory".into());
    }
    let existing_offset = read_u32(data, directory) as usize;
    let existing_size = read_u32(data, directory + 4) as usize;
    if existing_offset != 0 || existing_size != 0 {
        return Err("The file already carries an Authenticode signature".into());
    }
    let digest = file_digest(data)?;
    let spc = build_spc(&digest);
    let spc_content = der::read_tlv(&spc, 0)?.value;
    let attributes = build_attributes(spc_content, signing_time);
    let signature_input = der::set(&attributes);
    let signature_digest = sha256(&signature_input);
    let digest_info =
        der::sequence(&concat_bytes([sha256_algorithm(), der::octet_string(&signature_digest)]));
    let key = parse_private_key_pkcs8(&base64_decode(TEST_KEY_PKCS8_BASE64)?)?;
    let signature = rsa_sign_pkcs1_v15(&key, &digest_info)?;
    let cert = base64_decode(TEST_CERT_DER_BASE64)?;
    let cert_info = parse_certificate(&cert)?;
    let signer_info = build_signer_info(&cert_info, &attributes, &signature);
    let content_info = build_content_info(&spc, &cert, &signer_info);
    let table_length = (content_info.len() + 8 + 7) / 8 * 8;
    let mut table = Vec::with_capacity(table_length);
    table.extend_from_slice(&(table_length as u32).to_le_bytes());
    table.extend_from_slice(&0x0200u16.to_le_bytes());
    table.extend_from_slice(&0x0002u16.to_le_bytes());
    table.extend_from_slice(&content_info);
    table.resize(table_length, 0);
    let mut out = data.to_vec();
    while out.len() % 8 != 0 {
        out.push(0);
    }
    let certificate_offset = out.len();
    out.extend_from_slice(&table);
    out[directory..directory + 4].copy_from_slice(&(certificate_offset as u32).to_le_bytes());
    out[directory + 4..directory + 8].copy_from_slice(&(table_length as u32).to_le_bytes());
    let checksum = pe_checksum(&out)?;
    out[layout.checksum_offset()..layout.checksum_offset() + 4]
        .copy_from_slice(&checksum.to_le_bytes());
    Ok(out)
}

/// What a verified signature reports.
#[derive(Debug)]
pub struct Verification {
    /// The Authenticode digest of the signed image.
    pub digest: [u8; 32],
    /// The signing time attribute, as UTCTime text.
    pub signing_time: String,
    /// The certificate subject common name.
    pub subject: String,
    /// The certificate serial number, big-endian hex.
    pub serial: String,
}

fn attribute_value(attributes: &[u8], oid: &str) -> Option<Vec<u8>> {
    let mut offset = 0;
    while offset < attributes.len() {
        let attribute = der::read_tlv(attributes, offset).ok()?;
        offset = attribute.next;
        let parts = der::children(attribute.value).ok()?;
        if parts.len() != 2 || parts[0].tag != der::TAG_OID {
            continue;
        }
        if der::decode_oid(parts[0].value).ok().as_deref() != Some(oid) {
            continue;
        }
        if parts[1].tag != der::TAG_SET {
            continue;
        }
        let value = der::read_tlv(parts[1].value, 0).ok()?;
        return Some(value.value.to_vec());
    }
    None
}

fn extract_spc_digest(spc: &[u8]) -> Result<[u8; 32], String> {
    let inner = der::read_tlv(spc, 0)?;
    if inner.tag != der::TAG_SEQUENCE {
        return Err("The SPC does not start with a SEQUENCE".into());
    }
    let parts = der::children(inner.value)?;
    if parts.len() != 2 {
        return Err("The SPC is missing its digest".into());
    }
    let info = der::children(parts[1].value)?;
    if info.len() != 2 || info[1].tag != der::TAG_OCTET_STRING || info[1].value.len() != 32 {
        return Err("The SPC digest is malformed".into());
    }
    let algorithm = der::children(info[0].value)?;
    if algorithm.len() != 2
        || algorithm[0].tag != der::TAG_OID
        || der::decode_oid(algorithm[0].value)? != OID_SHA256
    {
        return Err("The SPC does not use SHA-256".into());
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(info[1].value);
    Ok(out)
}

/// Verify a signed PE image: the certificate table, the SPC digest, the
/// message digest attribute, the RSA signature over the attribute set, the
/// issuer and serial match and the PE checksum.
pub fn verify_file(data: &[u8]) -> Result<Verification, String> {
    let layout = pe_layout(data)?;
    let directory = layout.certificate_directory_offset();
    if directory + 8 > data.len() {
        return Err("The PE image is too small for its certificate directory".into());
    }
    let certificate_offset = read_u32(data, directory) as usize;
    let certificate_size = read_u32(data, directory + 4) as usize;
    if certificate_offset == 0 || certificate_size == 0 {
        return Err("The file carries no Authenticode signature".into());
    }
    if certificate_size < 8 {
        return Err("The certificate table is too short".into());
    }
    if certificate_offset + certificate_size > data.len() {
        return Err("The certificate table runs past the file".into());
    }
    let table = &data[certificate_offset..certificate_offset + certificate_size];
    let table_length = read_u32(table, 0) as usize;
    if table_length < 8 || table_length > certificate_size {
        return Err("The WIN_CERTIFICATE length is malformed".into());
    }
    let certificate_type = read_u16(table, 6);
    if certificate_type != 0x0002 {
        return Err("The certificate table does not carry PKCS#7 data".into());
    }
    let blob = &table[8..table_length];
    let content_info = der::read_tlv(blob, 0)?;
    if content_info.tag != der::TAG_SEQUENCE {
        return Err("The PKCS#7 content does not start with a SEQUENCE".into());
    }
    let content_parts = der::children(content_info.value)?;
    if content_parts.len() != 2 || content_parts[0].tag != der::TAG_OID {
        return Err("The PKCS#7 content is malformed".into());
    }
    if der::decode_oid(content_parts[0].value)? != OID_SIGNED_DATA {
        return Err("The PKCS#7 content is not signed data".into());
    }
    let wrapper = der::read_tlv(content_parts[1].value, 0)?;
    let signed_parts = der::children(wrapper.value)?;
    if signed_parts.len() != 5 {
        return Err("The SignedData is missing one of its five fields".into());
    }
    if signed_parts[0].tag != der::TAG_INTEGER || signed_parts[0].value != [1] {
        return Err("The SignedData version is not 1".into());
    }
    let encap_parts = der::children(signed_parts[2].value)?;
    if encap_parts.len() != 2 || der::decode_oid(encap_parts[0].value)? != OID_SPC_INDIRECT {
        return Err("The encapsulated content is not an SPC".into());
    }
    let spc = encap_parts[1].value;
    let cert = signed_parts[3].value;
    let signers = der::children(signed_parts[4].value)?;
    if signers.len() != 1 || signers[0].tag != der::TAG_SEQUENCE {
        return Err("The signature does not carry exactly one SignerInfo".into());
    }
    let signer_parts = der::children(signers[0].value)?;
    if signer_parts.len() != 6 {
        return Err("The SignerInfo is missing one of its six fields".into());
    }
    let algorithm = der::read_tlv(signer_parts[2].value, 0)?;
    if algorithm.tag != der::TAG_OID || der::decode_oid(algorithm.value)? != OID_SHA256 {
        return Err("The signer does not use SHA-256".into());
    }
    let signature_algorithm = der::read_tlv(signer_parts[4].value, 0)?;
    if signature_algorithm.tag != der::TAG_OID
        || der::decode_oid(signature_algorithm.value)? != OID_RSA_ENCRYPTION
    {
        return Err("The signer does not use RSA".into());
    }
    let attributes = signer_parts[3].value;
    let signature = signer_parts[5].value;
    if signature.is_empty() {
        return Err("The signer carries an empty signature".into());
    }
    let cert_info = parse_certificate(cert)?;
    let expected_issuer_and_serial =
        der::sequence(&concat_bytes([cert_info.issuer.clone(), cert_info.serial.clone()]));
    let issuer_and_serial = der::sequence(signer_parts[1].value);
    if issuer_and_serial != expected_issuer_and_serial {
        return Err("The signer does not match the embedded certificate".into());
    }
    let digest = signed_digest(data, certificate_offset)?;
    let spc_digest = extract_spc_digest(spc)?;
    if spc_digest != digest {
        return Err("The SPC digest does not match the file".into());
    }
    let spc_content = der::read_tlv(spc, 0)?.value;
    let message_digest = attribute_value(attributes, OID_MESSAGE_DIGEST)
        .ok_or("The signer carries no message digest attribute")?;
    if message_digest != sha256(spc_content) {
        return Err("The message digest does not match the SPC".into());
    }
    let signing_time = attribute_value(attributes, OID_SIGNING_TIME)
        .ok_or("The signer carries no signing time attribute")?;
    let signing_time = String::from_utf8(signing_time)
        .map_err(|_| "The signing time is not text".to_string())?;
    validate_signing_time(&signing_time)?;
    let signature_input = der::set(attributes);
    let signature_digest = sha256(&signature_input);
    let digest_info =
        der::sequence(&concat_bytes([sha256_algorithm(), der::octet_string(&signature_digest)]));
    if !rsa_verify_pkcs1_v15(&cert_info.public_key, signature, &digest_info) {
        return Err("The signature does not verify".into());
    }
    let stored_checksum = u32::from_le_bytes(
        data[layout.checksum_offset()..layout.checksum_offset() + 4]
            .try_into()
            .map_err(|_| "The checksum field is truncated".to_string())?,
    );
    if pe_checksum(data)? != stored_checksum {
        return Err("The PE checksum does not match the image".into());
    }
    let subject = attribute_common_name(cert)?;
    Ok(Verification {
        digest,
        signing_time,
        subject,
        serial: hex_encode(&cert_info.serial[2.min(cert_info.serial.len())..]),
    })
}

fn attribute_common_name(cert: &[u8]) -> Result<String, String> {
    let outer = der::read_tlv(cert, 0)?;
    let top = der::children(outer.value)?;
    if top.len() < 3 {
        return Err("The certificate is missing its signed data".into());
    }
    let tbs_children = der::children(top[0].value)?;
    let offset = if tbs_children.first().map(|t| t.tag) == Some(0xa0) { 1 } else { 0 };
    if tbs_children.len() < offset + 5 {
        return Err("The certificate's signed data is too short".into());
    }
    extract_common_name(tbs_children[offset + 4].value)
        .ok_or_else(|| "The certificate carries no common name".into())
}

fn hex_encode(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// The current UTC time as UTCTime text (`YYMMDDHHMMSSZ`).
pub fn utctime_now() -> String {
    let seconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    utctime_from_epoch(seconds)
}

/// Civil date from days since the Unix epoch (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let shifted = days + 719468;
    let era = if shifted >= 0 { shifted } else { shifted - 146096 } / 146097;
    let day_of_era = (shifted - era * 146097) as u64;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36524 - day_of_era / 146096) / 365;
    let year = year_of_era as i64 + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * shifted_month + 2) / 5 + 1) as u32;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    } as u32;
    (year + if month <= 2 { 1 } else { 0 }, month, day)
}

/// UTCTime text for a count of seconds since the Unix epoch.
pub fn utctime_from_epoch(seconds: u64) -> String {
    let days = (seconds / 86400) as i64;
    let remainder = seconds % 86400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:02}{:02}{:02}{:02}{:02}{:02}Z",
        (year.rem_euclid(100)) as u32,
        month,
        day,
        remainder / 3600,
        (remainder % 3600) / 60,
        remainder % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|index| u8::from_str_radix(&text[2 * index..2 * index + 2], 16).unwrap())
            .collect()
    }

    /// The reference SPC triple: the exact 107 bytes the reference blob
    /// carries, over the reference file digest.
    const REFERENCE_SPC: &str = concat!(
        "30693034060A2B06010401823702010F302603020780A020A21E801C",
        "003C003C003C004F00620073006F006C006500740065003E003E003E",
        "3031300D06096086480165030402010500042012FF8A6C4FE6746C",
        "EADB67963DF0AF8033DF57CF7A007F56C2293E1D74AEA935",
    );

    /// The reference attribute set: the exact 136 bytes over the reference SPC
    /// content and the reference signing time.
    const REFERENCE_ATTRIBUTES: &str = concat!(
        "301906092A864886F70D010903310C060A2B060104018237020104",
        "301C06092A864886F70D010905310F170D3236313232363032353130345A",
        "301C060A2B06010401823702010B310E300C060A2B060104018237020115",
        "302F06092A864886F70D01090431220420D98FC8D515EB985D6468D9E1C1C6",
        "0165180863EEF42C8D6F2193125D2F7AB0A7",
    );

    /// The reference signature over the reference attribute set.
    const REFERENCE_SIGNATURE: &str = concat!(
        "B4F99FEB77958CC9E7FBA2C64D85AFDA1D9E7A0C92E1851C81429429084A614",
        "DDBE124AEE9E5F68E77662EEEE465349F882D99EA4CDCA34F9B08539AD75EC8F",
        "17EB0AB8A4BCD5D9442264FBA8B1D02D17CCCED697FAE4E92B3D2F3AEDB7B349",
        "E7988DBDAC0F1C7337778D26BD20DDE0D1BADCB5F519471AA029546716491E8F",
        "42551976812EB82325B3306CF86522459D4596550110F83D3AC8A956B1CA6F9DA",
        "9DE92F87E82D7613E6580304C04DAAEF5D1602CD21974DF04BDA13B3B259E0E",
        "9FF2458FA2E76C1EFDD94F8A983B9DB4C3C1FDD491CEF21E790A00940D1B6A5D",
        "E629A50E79DC7B2A6CD4F38513562919E86ED41D42095873A8D1F3527E88B0154",
    );

    const REFERENCE_SIGNING_TIME: &str = "261226025104Z";

    fn reference_digest() -> [u8; 32] {
        let mut out = [0u8; 32];
        out.copy_from_slice(&unhex("12FF8A6C4FE6746CEADB67963DF0AF8033DF57CF7A007F56C2293E1D74AEA935"));
        out
    }

    fn synthetic_pe() -> Vec<u8> {
        let mut pe = vec![0u8; 600];
        for (index, byte) in pe.iter_mut().enumerate() {
            *byte = (index as u32).wrapping_mul(31).wrapping_add(7) as u8;
        }
        pe[0] = b'M';
        pe[1] = b'Z';
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        pe[0x94..0x96].copy_from_slice(&240u16.to_le_bytes());
        pe[0x98..0x9a].copy_from_slice(&0x20bu16.to_le_bytes());
        // An unsigned image carries a zero certificate directory entry.
        pe[0x128..0x130].copy_from_slice(&[0u8; 8]);
        pe
    }

    #[test]
    fn embedded_constants_decode_to_the_reference_pair() {
        let key = base64_decode(TEST_KEY_PKCS8_BASE64).unwrap();
        let cert = base64_decode(TEST_CERT_DER_BASE64).unwrap();
        assert_eq!(key.len(), 1216);
        assert_eq!(cert.len(), 869);
        let private = parse_private_key_pkcs8(&key).unwrap();
        let public = parse_certificate(&cert).unwrap();
        assert_eq!(bigint::byte_length(&private.modulus), 256);
        assert_eq!(private.modulus, public.public_key.modulus);
        assert_eq!(private.exponent, public.public_key.exponent);
        assert_eq!(
            bigint::byte_length(&private.exponent),
            3,
            "the public exponent is 65537"
        );
        assert!(!public.issuer.is_empty());
        assert!(!public.serial.is_empty());
    }

    #[test]
    fn spc_template_matches_the_reference_byte_for_byte() {
        let spc = build_spc(&reference_digest());
        assert_eq!(spc.len(), 107);
        assert_eq!(spc, unhex(REFERENCE_SPC));
        let spc_content = &spc[2..];
        assert_eq!(spc_content.len(), 105);
    }

    #[test]
    fn attribute_template_matches_the_reference_byte_for_byte() {
        let spc = unhex(REFERENCE_SPC);
        let attributes = build_attributes(&spc[2..], REFERENCE_SIGNING_TIME);
        assert_eq!(attributes.len(), 136);
        assert_eq!(attributes, unhex(REFERENCE_ATTRIBUTES));
    }

    #[test]
    fn reference_signature_verifies_over_the_attribute_set() {
        let cert = base64_decode(TEST_CERT_DER_BASE64).unwrap();
        let cert_info = parse_certificate(&cert).unwrap();
        let attributes = unhex(REFERENCE_ATTRIBUTES);
        let signature_input = der::set(&attributes);
        assert_eq!(signature_input.len(), 139);
        assert_eq!(&signature_input[..3], &[0x31, 0x81, 0x88]);
        let digest = sha256(&signature_input);
        let digest_info =
            der::sequence(&concat_bytes([sha256_algorithm(), der::octet_string(&digest)]));
        let signature = unhex(REFERENCE_SIGNATURE);
        assert_eq!(signature.len(), 256);
        assert!(rsa_verify_pkcs1_v15(&cert_info.public_key, &signature, &digest_info));
    }

    #[test]
    fn signing_and_verifying_a_synthetic_image_round_trips() {
        let pe = synthetic_pe();
        let signed = sign_file(&pe, REFERENCE_SIGNING_TIME).unwrap();
        // The signed image is the padded file plus the 1584-byte table.
        assert_eq!(signed.len(), 600 + 1584);
        let report = verify_file(&signed).unwrap();
        assert_eq!(report.digest, file_digest(&pe).unwrap());
        assert_eq!(report.signing_time, REFERENCE_SIGNING_TIME);
        assert_eq!(report.subject, "Disc Library Test");
        assert!(report.serial.starts_with("4e3140"));
        // The certificate directory entry points at the table.
        let directory = 0x80 + 152 + 16;
        let offset = read_u32(&signed, directory) as usize;
        let size = read_u32(&signed, directory + 4) as usize;
        assert_eq!(offset, 600);
        assert_eq!(size, 1584);
        // The table header carries the aligned length and the PKCS#7 type.
        assert_eq!(read_u32(&signed, 600), 1584);
        assert_eq!(read_u16(&signed, 604), 0x0200);
        assert_eq!(read_u16(&signed, 606), 0x0002);
    }

    #[test]
    fn signing_twice_is_refused() {
        let pe = synthetic_pe();
        let signed = sign_file(&pe, REFERENCE_SIGNING_TIME).unwrap();
        let error = sign_file(&signed, REFERENCE_SIGNING_TIME).unwrap_err();
        assert!(error.contains("already carries"), "{error}");
    }

    #[test]
    fn file_digest_skips_the_checksum_and_the_certificate_entry() {
        let pe = synthetic_pe();
        let checksum = 0x80 + 88;
        let region_two_end = checksum + 4 + 60 + 16;
        let region_three = 0x80 + 152 + 16 + 8;
        let mut hasher = Sha256::new();
        hasher.update(&pe[..checksum]);
        hasher.update(&pe[checksum + 4..region_two_end]);
        hasher.update(&pe[region_three..]);
        let expected: [u8; 32] = hasher.finalize().into();
        assert_eq!(file_digest(&pe).unwrap(), expected);
    }

    #[test]
    fn pe_checksum_folds_every_word_and_adds_the_file_size() {
        let pe = synthetic_pe();
        let signed = sign_file(&pe, REFERENCE_SIGNING_TIME).unwrap();
        let mut work = signed.clone();
        let checksum = 0x80 + 88;
        work[checksum..checksum + 4].copy_from_slice(&[0u8; 4]);
        let mut sum = 0u128;
        for pair in work.chunks_exact(2) {
            sum += u16::from_le_bytes([pair[0], pair[1]]) as u128;
        }
        let mut folded = sum;
        while folded > 0xffff {
            folded = (folded & 0xffff) + (folded >> 16);
        }
        let expected = (folded + signed.len() as u128) as u32;
        assert_eq!(pe_checksum(&signed).unwrap(), expected);
        let stored = read_u32(&signed, checksum);
        assert_eq!(stored, expected);
    }

    #[test]
    fn tampering_is_detected() {
        let pe = synthetic_pe();
        let signed = sign_file(&pe, REFERENCE_SIGNING_TIME).unwrap();
        // A code byte changes the hashed region.
        let mut code = signed.clone();
        code[0x200] ^= 0x01;
        assert!(verify_file(&code).is_err());
        // A certificate byte keeps the digest but breaks the signature.
        let mut table = signed.clone();
        table[700] ^= 0x01;
        assert!(verify_file(&table).is_err());
        // A checksum byte is skipped by the digest but caught by the check.
        let mut header = signed.clone();
        let checksum = 0x80 + 88;
        header[checksum] ^= 0x01;
        let error = verify_file(&header).unwrap_err();
        assert!(error.contains("checksum"), "{error}");
    }

    #[test]
    fn verify_refuses_an_unsigned_image() {
        let pe = synthetic_pe();
        let error = verify_file(&pe).unwrap_err();
        assert!(error.contains("no Authenticode signature"), "{error}");
    }

    #[test]
    fn utctime_formats_known_instants() {
        assert_eq!(utctime_from_epoch(0), "700101000000Z");
        assert_eq!(utctime_from_epoch(946684800), "000101000000Z");
        // 2026-12-26T02:51:04Z, the reference signing time.
        assert_eq!(utctime_from_epoch(1798253464), "261226025104Z");
        let now = utctime_now();
        assert_eq!(now.len(), 13);
        assert!(now.ends_with('Z'));
        validate_signing_time(&now).unwrap();
    }

    #[test]
    fn malformed_inputs_are_refused() {
        assert!(sign_file(&synthetic_pe(), "not-a-time").is_err());
        assert!(pe_layout(b"\0\0\0\0").is_err());
        assert!(file_digest(&[]).is_err());
        let mut broken = synthetic_pe();
        broken[0x98] = 0x99;
        assert!(pe_layout(&broken).is_err());
    }
}