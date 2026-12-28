//! In-house pure-Rust TLS 1.2 / 1.3 client with X.509 certificate validation
//! against the operating system trust store (no third-party TLS library).

pub(crate) mod client;
pub(crate) mod crypto;
pub(crate) mod x509;
