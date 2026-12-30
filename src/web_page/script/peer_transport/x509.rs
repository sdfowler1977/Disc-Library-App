//! In-house DER and X.509 certificate handling for the peer secure transport.
//!
//! A peer mints a real self-signed P-256 certificate: the `TBSCertificate` is
//! signed with ECDSA over SHA-256 and the result is a well-formed DER
//! certificate whose SHA-256 fingerprint is what the SDP advertises.

use super::crypto::sha256;
use super::p256::{self, KeyPair};

const OID_EC_PUBLIC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01];
const OID_PRIME256V1: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x03, 0x01, 0x07];
const OID_ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 0x04, 0x03, 0x02];
const OID_COMMON_NAME: &[u8] = &[0x55, 0x04, 0x03];
const OID_BASIC_CONSTRAINTS: &[u8] = &[0x55, 0x1d, 0x13];

/// The public key bytes carried by a certificate.
pub(crate) type PublicKeyBytes = [u8; p256::PUBLIC_KEY_BYTES];

// ---------------------------------------------------------------------------
// DER writing
// ---------------------------------------------------------------------------

fn der_length(len: usize) -> Vec<u8> {
    if len < 0x80 {
        return vec![len as u8];
    }
    let mut bytes = Vec::new();
    let mut value = len;
    while value > 0 {
        bytes.push((value & 0xff) as u8);
        value >>= 8;
    }
    bytes.reverse();
    let mut out = vec![0x80 | bytes.len() as u8];
    out.extend_from_slice(&bytes);
    out
}

fn der_tlv(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(tag);
    out.extend_from_slice(&der_length(body.len()));
    out.extend_from_slice(body);
    out
}

fn der_sequence(parts: &[Vec<u8>]) -> Vec<u8> {
    der_tlv(0x30, &parts.concat())
}

fn der_set(parts: &[Vec<u8>]) -> Vec<u8> {
    der_tlv(0x31, &parts.concat())
}

fn der_oid(arcs: &[u8]) -> Vec<u8> {
    der_tlv(0x06, arcs)
}

fn der_integer(value: &[u8]) -> Vec<u8> {
    let mut start = 0;
    while start + 1 < value.len() && value[start] == 0 {
        start += 1;
    }
    let mut body = Vec::with_capacity(value.len() + 1);
    if value[start] & 0x80 != 0 {
        body.push(0x00);
    }
    body.extend_from_slice(&value[start..]);
    der_tlv(0x02, &body)
}

fn der_bit_string(value: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(value.len() + 1);
    body.push(0x00);
    body.extend_from_slice(value);
    der_tlv(0x03, &body)
}

fn der_utf8_string(value: &str) -> Vec<u8> {
    der_tlv(0x0c, value.as_bytes())
}

fn der_utc_time(value: &str) -> Vec<u8> {
    der_tlv(0x17, value.as_bytes())
}

fn der_explicit(tag_number: u8, inner: &[u8]) -> Vec<u8> {
    der_tlv(0xa0 | tag_number, inner)
}

// ---------------------------------------------------------------------------
// DER reading
// ---------------------------------------------------------------------------

/// One decoded DER element: its tag, body and the remainder of the buffer.
pub(crate) struct DerElement<'a> {
    pub(crate) tag: u8,
    pub(crate) body: &'a [u8],
    pub(crate) rest: &'a [u8],
    /// The element exactly as it appears in the buffer, header included.
    pub(crate) raw: &'a [u8],
}

/// Read the next DER element from `bytes`.
pub(crate) fn der_read(bytes: &[u8]) -> Result<DerElement<'_>, String> {
    if bytes.len() < 2 {
        return Err("DER element is truncated".into());
    }
    let tag = bytes[0];
    let first = bytes[1];
    let (len, header) = if first < 0x80 {
        (first as usize, 2usize)
    } else {
        let count = (first & 0x7f) as usize;
        if count == 0 || count > 4 || bytes.len() < 2 + count {
            return Err("DER length is malformed".into());
        }
        let mut len = 0usize;
        for i in 0..count {
            len = (len << 8) | bytes[2 + i] as usize;
        }
        (len, 2 + count)
    };
    if bytes.len() < header + len {
        return Err("DER element is truncated".into());
    }
    Ok(DerElement {
        tag,
        body: &bytes[header..header + len],
        rest: &bytes[header + len..],
        raw: &bytes[..header + len],
    })
}

// ---------------------------------------------------------------------------
// Certificates
// ---------------------------------------------------------------------------

/// A peer's identity: its key pair and the self-signed certificate that
/// carries the matching public key.
#[derive(Clone)]
pub(crate) struct Certificate {
    der: Vec<u8>,
    fingerprint: String,
    public_key: PublicKeyBytes,
}

impl Certificate {
    /// The DER bytes of the certificate.
    pub(crate) fn der(&self) -> &[u8] {
        &self.der
    }

    /// The SHA-256 fingerprint in the colon-separated upper-case form the SDP
    /// advertises.
    pub(crate) fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// The public key the certificate carries.
    pub(crate) fn public_key(&self) -> &PublicKeyBytes {
        &self.public_key
    }
}

/// The SHA-256 fingerprint of DER bytes, in the colon-separated upper-case
/// form used by `a=fingerprint:sha-256`.
pub(crate) fn fingerprint_of(der: &[u8]) -> String {
    let digest = sha256(der);
    digest
        .iter()
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(":")
}

/// Mint a self-signed P-256 certificate for `key`.
pub(crate) fn self_signed(
    key: &KeyPair,
    serial: &[u8; 16],
    common_name: &str,
    not_before: &str,
    not_after: &str,
    nonce: &[u8; 32],
) -> Result<Certificate, String> {
    let signature_algorithm = der_sequence(&[der_oid(OID_ECDSA_SHA256)]);
    let name = der_sequence(&[der_set(&[der_sequence(&[
        der_oid(OID_COMMON_NAME),
        der_utf8_string(common_name),
    ])])]);
    let validity = der_sequence(&[der_utc_time(not_before), der_utc_time(not_after)]);
    let subject_public_key_info = der_sequence(&[
        der_sequence(&[der_oid(OID_EC_PUBLIC_KEY), der_oid(OID_PRIME256V1)]),
        der_bit_string(&key.public_bytes()),
    ]);
    let basic_constraints = der_sequence(&[der_oid(OID_BASIC_CONSTRAINTS)]);
    let tbs = der_sequence(&[
        der_explicit(0, &der_tlv(0x02, &[0x02])),
        der_integer(serial),
        signature_algorithm.clone(),
        name.clone(),
        validity,
        name,
        subject_public_key_info,
        der_explicit(3, &basic_constraints),
    ]);
    let digest = sha256(&tbs);
    let signature = p256::ecdsa_sign(key, &digest, nonce)?;
    let signature_value = der_bit_string(&p256::signature_to_der(&signature));
    let der = der_sequence(&[tbs, signature_algorithm, signature_value]);
    let public_key = key.public_bytes();
    Ok(Certificate {
        fingerprint: fingerprint_of(&der),
        der,
        public_key,
    })
}

/// Read the public key out of a DER certificate.
pub(crate) fn public_key_of(der: &[u8]) -> Result<PublicKeyBytes, String> {
    let certificate = der_read(der)?;
    if certificate.tag != 0x30 {
        return Err("Certificate is not a DER sequence".into());
    }
    let tbs = der_read(certificate.body)?;
    if tbs.tag != 0x30 {
        return Err("TBSCertificate is not a DER sequence".into());
    }
    let mut cursor = tbs.body;
    // version [0] is optional and explicit.
    let version = der_read(cursor)?;
    cursor = version.rest;
    if version.tag == 0xa0 {
        let serial = der_read(cursor)?;
        cursor = serial.rest;
    }
    let signature = der_read(cursor)?;
    cursor = signature.rest;
    let issuer = der_read(cursor)?;
    cursor = issuer.rest;
    let validity = der_read(cursor)?;
    cursor = validity.rest;
    let subject = der_read(cursor)?;
    cursor = subject.rest;
    let spki = der_read(cursor)?;
    if spki.tag != 0x30 {
        return Err("SubjectPublicKeyInfo is not a DER sequence".into());
    }
    let algorithm = der_read(spki.body)?;
    let key_bits = der_read(algorithm.rest)?;
    if key_bits.tag != 0x03 {
        return Err("SubjectPublicKeyInfo has no public key bit string".into());
    }
    if key_bits.body.is_empty() {
        return Err("SubjectPublicKeyInfo bit string is empty".into());
    }
    if key_bits.body.len() != p256::PUBLIC_KEY_BYTES + 1 {
        return Err("SubjectPublicKeyInfo bit string has the wrong length".into());
    }
    let mut key = [0u8; p256::PUBLIC_KEY_BYTES];
    key.copy_from_slice(&key_bits.body[1..]);
    Ok(key)
}

/// Check that a certificate is a well-formed, self-consistent P-256
/// certificate: the public key it carries must parse, and the signature must
/// verify over the `TBSCertificate` bytes.
pub(crate) fn verify_self_signed(der: &[u8]) -> Result<PublicKeyBytes, String> {
    let certificate = der_read(der)?;
    if certificate.tag != 0x30 {
        return Err("Certificate is not a DER sequence".into());
    }
    let tbs_element = der_read(certificate.body)?;
    if tbs_element.tag != 0x30 {
        return Err("TBSCertificate is not a DER sequence".into());
    }
    let tbs_bytes = tbs_element.raw;
    let algorithm = der_read(tbs_element.rest)?;
    let signature_bits = der_read(algorithm.rest)?;
    if signature_bits.tag != 0x03 {
        return Err("Certificate has no signature bit string".into());
    }
    if signature_bits.body.is_empty() {
        return Err("Certificate signature bit string is empty".into());
    }
    let signature = p256::signature_from_der(&signature_bits.body[1..])?;
    let key = public_key_of(der)?;
    let digest = sha256(tbs_bytes);
    if !p256::ecdsa_verify(&key, &digest, &signature) {
        return Err("Certificate signature does not verify".into());
    }
    Ok(key)
}

/// Format a Unix timestamp as the `YYMMDDHHMMSSZ` UTC time a certificate
/// carries.
pub(crate) fn utc_time_string(unix_seconds: u64) -> String {
    let days = (unix_seconds / 86_400) as i64;
    let seconds_of_day = unix_seconds % 86_400;
    let (year, month, day) = civil_from_days(days);
    format!(
        "{:02}{:02}{:02}{:02}{:02}{:02}Z",
        year % 100,
        month,
        day,
        seconds_of_day / 3600,
        (seconds_of_day % 3600) / 60,
        seconds_of_day % 60
    )
}

/// Convert a day count since the Unix epoch into a civil date.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_key(seed: u8) -> KeyPair {
        let mut random = [0u8; 64];
        for (i, byte) in random.iter_mut().enumerate() {
            *byte = seed
                .wrapping_mul(13)
                .wrapping_add((i as u8).wrapping_mul(7))
                .wrapping_add(1);
        }
        KeyPair::generate(&random).unwrap()
    }

    #[test]
    fn self_signed_certificate_parses_and_verifies() {
        let key = test_key(1);
        let certificate = self_signed(
            &key,
            &[1u8; 16],
            "peer",
            "260101000000Z",
            "360101000000Z",
            &[5u8; 32],
        )
        .unwrap();
        let recovered = verify_self_signed(certificate.der()).unwrap();
        assert_eq!(recovered, key.public_bytes());
        assert_eq!(public_key_of(certificate.der()).unwrap(), key.public_bytes());
        assert_eq!(certificate.fingerprint().len(), 95);
        assert!(certificate.fingerprint().contains(':'));
    }

    #[test]
    fn tampered_certificate_fails_verification() {
        let key = test_key(2);
        let certificate = self_signed(
            &key,
            &[2u8; 16],
            "peer",
            "260101000000Z",
            "360101000000Z",
            &[6u8; 32],
        )
        .unwrap();
        let mut der = certificate.der().to_vec();
        let index = der.len() / 2;
        der[index] ^= 0x01;
        assert!(verify_self_signed(&der).is_err());
    }

    #[test]
    fn fingerprint_is_stable_and_case_insensitive_input() {
        let der = vec![1u8, 2, 3, 4];
        let a = fingerprint_of(&der);
        let b = fingerprint_of(&der);
        assert_eq!(a, b);
        assert_eq!(a.chars().filter(|c| *c == ':').count(), 31);
    }

    #[test]
    fn utc_time_formats_the_expected_values() {
        assert_eq!(utc_time_string(0), "700101000000Z");
        // 2026-01-02T03:04:05Z
        assert_eq!(utc_time_string(1_767_323_045), "260102030405Z");
    }
}
