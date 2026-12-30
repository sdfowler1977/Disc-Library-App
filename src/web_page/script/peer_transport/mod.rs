//! The peer secure transport.
//!
//! A peer connection is only useful when the two sides actually agree on a
//! key and the traffic between them is protected. This module owns that
//! guarantee end to end:
//!
//! * `crypto` holds the primitives (SHA-256, HMAC, AES-128-GCM, the TLS
//!   pseudo-random function), `p256` the NIST P-256 field, curve, ECDSA and
//!   ECDH arithmetic, and `x509` the DER writer and reader that mints and
//!   parses the peer certificate.
//! * `handshake` runs a DTLS 1.2 handshake over UDP with
//!   `TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256`, verifying the peer
//!   certificate against the fingerprint the session description advertised.
//! * `channel` frames data channel traffic into the packets the transport
//!   carries.
//!
//! Nothing here reports success it has not observed: a channel exists only
//! after both sides finished the handshake and derived the same keys.

pub(crate) mod channel;
pub(crate) mod crypto;
pub(crate) mod handshake;
pub(crate) mod p256;
pub(crate) mod x509;

use std::time::{SystemTime, UNIX_EPOCH};

pub(crate) use handshake::Identity;

/// The number of random bytes a P-256 key pair is drawn from.
const KEY_MATERIAL_BYTES: usize = 64;

/// Fill `buffer` with operating system entropy.
pub(crate) fn random_bytes(buffer: &mut [u8]) -> Result<(), String> {
    getrandom::fill(buffer)
        .map_err(|error| format!("Cannot read operating system entropy: {error}"))
}

/// Mint a fresh peer identity: a P-256 key pair and the self-signed
/// certificate that carries the matching public key.
pub(crate) fn generate_identity() -> Result<Identity, String> {
    let mut key_material = [0u8; KEY_MATERIAL_BYTES];
    random_bytes(&mut key_material)?;
    let key_pair = p256::KeyPair::generate(&key_material)?;
    let mut nonce = [0u8; 32];
    random_bytes(&mut nonce)?;
    let mut serial = [0u8; 16];
    random_bytes(&mut serial)?;
    serial[0] &= 0x7f;
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| format!("The system clock is before the Unix epoch: {error}"))?
        .as_secs();
    let not_before = x509::utc_time_string(now.saturating_sub(86_400));
    let not_after = x509::utc_time_string(now.saturating_add(86_400 * 365));
    let certificate = x509::self_signed(
        &key_pair,
        &serial,
        "peer",
        &not_before,
        &not_after,
        &nonce,
    )?;
    Ok(Identity::new(key_pair, certificate))
}

/// The SHA-256 fingerprint of a certificate, in the colon-separated upper-case
/// form `a=fingerprint:sha-256` carries.
pub(crate) fn fingerprint_of(der: &[u8]) -> String {
    x509::fingerprint_of(der)
}

#[cfg(test)]
pub(crate) mod tests_support {
    /// Render `bytes` as lower-case hexadecimal.
    pub(crate) fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_generated_identity_carries_a_verifiable_certificate() {
        let identity = generate_identity().unwrap();
        let certificate = identity.certificate();
        let der = certificate.der();
        let key = x509::verify_self_signed(der).unwrap();
        assert_eq!(&key, certificate.public_key());
        assert_eq!(fingerprint_of(der), certificate.fingerprint());
    }

    #[test]
    fn two_generated_identities_differ() {
        let first = generate_identity().unwrap();
        let second = generate_identity().unwrap();
        assert_ne!(
            first.certificate().fingerprint(),
            second.certificate().fingerprint()
        );
    }

    #[test]
    fn random_bytes_are_not_repeated() {
        let mut first = [0u8; 32];
        let mut second = [0u8; 32];
        random_bytes(&mut first).unwrap();
        random_bytes(&mut second).unwrap();
        assert_ne!(first, second);
    }
}
