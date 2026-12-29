//! Pure-Rust ASN.1 DER, PEM, X.509v3 certificate parsing, OS trust-store
//! loading, and strict RFC 5280 / RFC 6125 chain & hostname verification.

use std::fs;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::Path;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use super::crypto::{ecdsa_verify_der, rsa_pkcs1_verify, rsa_pss_verify, EcCurve, HashAlg};

// ============================================================================
// ASN.1 DER Reader
// ============================================================================

#[derive(Clone, Copy)]
pub(crate) struct DerReader<'a> {
    data: &'a [u8],
    pos: usize,
}

#[derive(Clone, Copy)]
pub(crate) struct DerTlv<'a> {
    pub(crate) tag: u8,
    pub(crate) value: &'a [u8],
    pub(crate) full: &'a [u8],
}

impl<'a> DerReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    pub(crate) fn peek_tag(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    pub(crate) fn read_tlv(&mut self) -> Result<DerTlv<'a>, String> {
        let start = self.pos;
        if self.pos >= self.data.len() {
            return Err("Unexpected end of DER input".into());
        }
        let tag = self.data[self.pos];
        self.pos += 1;
        if self.pos >= self.data.len() {
            return Err("Truncated DER length".into());
        }
        let first = self.data[self.pos];
        self.pos += 1;
        let len = if first < 0x80 {
            first as usize
        } else {
            let n = (first & 0x7f) as usize;
            if n == 0 || n > 4 || self.pos + n > self.data.len() {
                return Err("Invalid DER length encoding".into());
            }
            let mut v = 0usize;
            for _ in 0..n {
                v = (v << 8) | (self.data[self.pos] as usize);
                self.pos += 1;
            }
            v
        };
        if self.pos + len > self.data.len() {
            return Err("Truncated DER value".into());
        }
        let value = &self.data[self.pos..self.pos + len];
        self.pos += len;
        let full = &self.data[start..self.pos];
        Ok(DerTlv { tag, value, full })
    }

    pub(crate) fn expect_tag(&mut self, expected: u8) -> Result<DerTlv<'a>, String> {
        let tlv = self.read_tlv()?;
        if tlv.tag != expected {
            return Err(format!(
                "Unexpected DER tag 0x{:02x}, expected 0x{:02x}",
                tlv.tag, expected
            ));
        }
        Ok(tlv)
    }

    pub(crate) fn read_seq(&mut self) -> Result<DerReader<'a>, String> {
        let tlv = self.expect_tag(0x30)?;
        Ok(DerReader::new(tlv.value))
    }

    pub(crate) fn read_int_bytes(&mut self) -> Result<&'a [u8], String> {
        let tlv = self.expect_tag(0x02)?;
        if tlv.value.is_empty() {
            return Err("Empty DER integer".into());
        }
        // Strip single leading sign-extension zero byte if present
        if tlv.value.len() > 1 && tlv.value[0] == 0x00 {
            Ok(&tlv.value[1..])
        } else {
            Ok(tlv.value)
        }
    }

    pub(crate) fn read_bit_string(&mut self) -> Result<(u8, &'a [u8]), String> {
        let tlv = self.expect_tag(0x03)?;
        if tlv.value.is_empty() {
            return Err("Empty DER bit string".into());
        }
        let unused = tlv.value[0];
        if unused > 7 {
            return Err("Invalid DER bit string unused bits".into());
        }
        Ok((unused, &tlv.value[1..]))
    }

    pub(crate) fn read_octet_string(&mut self) -> Result<&'a [u8], String> {
        Ok(self.expect_tag(0x04)?.value)
    }

    pub(crate) fn read_oid(&mut self) -> Result<String, String> {
        let tlv = self.expect_tag(0x06)?;
        decode_oid(tlv.value)
    }
}

fn decode_oid(bytes: &[u8]) -> Result<String, String> {
    if bytes.is_empty() {
        return Err("Empty OID".into());
    }
    let first = bytes[0];
    let (a, b) = if first < 40 {
        (0u32, u32::from(first))
    } else if first < 80 {
        (1u32, u32::from(first - 40))
    } else {
        (2u32, u32::from(first - 80))
    };
    let mut parts = vec![a.to_string(), b.to_string()];
    let mut pos = 1usize;
    while pos < bytes.len() {
        let mut val = 0u64;
        loop {
            if pos >= bytes.len() {
                return Err("Truncated OID arc".into());
            }
            let byte = bytes[pos];
            pos += 1;
            val = (val << 7) | u64::from(byte & 0x7f);
            if (byte & 0x80) == 0 {
                break;
            }
        }
        parts.push(val.to_string());
    }
    Ok(parts.join("."))
}

// ============================================================================
// PEM & Base64 Decoding
// ============================================================================

fn b64_val(c: u8) -> Option<u8> {
    match c {
        b'A'..=b'Z' => Some(c - b'A'),
        b'a'..=b'z' => Some(c - b'a' + 26),
        b'0'..=b'9' => Some(c - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            buf[count] = 0;
            count += 1;
            pad += 1;
        } else if let Some(v) = b64_val(b) {
            if pad > 0 {
                return Err("Invalid base64 padding".into());
            }
            buf[count] = v;
            count += 1;
        } else {
            return Err("Invalid base64 character".into());
        }
        if count == 4 {
            out.push((buf[0] << 2) | (buf[1] >> 4));
            if pad < 2 {
                out.push((buf[1] << 4) | (buf[2] >> 2));
            }
            if pad < 1 {
                out.push((buf[2] << 6) | buf[3]);
            }
            count = 0;
            pad = 0;
        }
    }
    if count != 0 {
        return Err("Truncated base64 block".into());
    }
    Ok(out)
}

pub(crate) fn decode_pem_blocks(pem: &str, label: &str) -> Vec<Vec<u8>> {
    let begin = format!("-----BEGIN {label}-----");
    let end = format!("-----END {label}-----");
    let mut blocks = Vec::new();
    let mut rest = pem;
    while let Some(start) = rest.find(&begin) {
        let after_begin = &rest[start + begin.len()..];
        let Some(stop) = after_begin.find(&end) else {
            break;
        };
        let body = &after_begin[..stop];
        if let Ok(der) = base64_decode(body) {
            if !der.is_empty() {
                blocks.push(der);
            }
        }
        rest = &after_begin[stop + end.len()..];
    }
    blocks
}

// ============================================================================
// X.509v3 Certificate Structures & Parsing
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) enum PublicKey {
    Rsa {
        n: Vec<u8>,
        e: Vec<u8>,
    },
    Ec {
        curve: EcCurve,
        uncompressed: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum CertSigAlg {
    RsaPkcs1(HashAlg),
    RsaPss {
        hash: HashAlg,
        mgf: HashAlg,
        salt_len: usize,
    },
    Ecdsa(HashAlg),
    Unsupported,
}

#[derive(Clone, Debug)]
pub(crate) struct Certificate {
    pub(crate) raw_der: Vec<u8>,
    pub(crate) tbs_der: Vec<u8>,
    pub(crate) version: u8,
    pub(crate) sig_alg: CertSigAlg,
    pub(crate) sig_bytes: Vec<u8>,
    pub(crate) issuer_der: Vec<u8>,
    pub(crate) subject_der: Vec<u8>,
    pub(crate) subject_cn: Option<String>,
    pub(crate) not_before: i64,
    pub(crate) not_after: i64,
    pub(crate) public_key: PublicKey,
    pub(crate) is_ca: Option<bool>,
    pub(crate) path_len: Option<u32>,
    pub(crate) key_usage_cert_sign: Option<bool>,
    pub(crate) eku_server_auth: Option<bool>,
    pub(crate) san_dns: Vec<String>,
    pub(crate) san_ips: Vec<IpAddr>,
}

fn oid_to_hash(oid: &str) -> Option<HashAlg> {
    match oid {
        "1.3.14.3.2.26" => Some(HashAlg::Sha1),
        "2.16.840.1.101.3.4.2.1" => Some(HashAlg::Sha256),
        "2.16.840.1.101.3.4.2.2" => Some(HashAlg::Sha384),
        "2.16.840.1.101.3.4.2.3" => Some(HashAlg::Sha512),
        _ => None,
    }
}

fn parse_sig_alg(seq: &mut DerReader<'_>) -> Result<CertSigAlg, String> {
    let oid = seq.read_oid()?;
    match oid.as_str() {
        "1.2.840.113549.1.1.5" => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha1)),
        "1.2.840.113549.1.1.11" => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha256)),
        "1.2.840.113549.1.1.12" => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha384)),
        "1.2.840.113549.1.1.13" => Ok(CertSigAlg::RsaPkcs1(HashAlg::Sha512)),
        "1.2.840.10045.4.3.2" => Ok(CertSigAlg::Ecdsa(HashAlg::Sha256)),
        "1.2.840.10045.4.3.3" => Ok(CertSigAlg::Ecdsa(HashAlg::Sha384)),
        "1.2.840.10045.4.3.4" => Ok(CertSigAlg::Ecdsa(HashAlg::Sha512)),
        "1.2.840.113549.1.1.10" => {
            let mut hash = HashAlg::Sha1;
            let mut mgf = HashAlg::Sha1;
            let mut salt_len = 20usize;
            if !seq.is_empty() && seq.peek_tag() == Some(0x30) {
                let mut params = seq.read_seq()?;
                while !params.is_empty() {
                    let tlv = params.read_tlv()?;
                    match tlv.tag {
                        0xa0 => {
                            let mut inner = DerReader::new(tlv.value);
                            let mut alg = inner.read_seq()?;
                            let h_oid = alg.read_oid()?;
                            if let Some(h) = oid_to_hash(&h_oid) {
                                hash = h;
                            }
                        }
                        0xa1 => {
                            let mut inner = DerReader::new(tlv.value);
                            let mut mgf_seq = inner.read_seq()?;
                            let _mgf_oid = mgf_seq.read_oid()?;
                            if !mgf_seq.is_empty() {
                                let mut h_seq = mgf_seq.read_seq()?;
                                let h_oid = h_seq.read_oid()?;
                                if let Some(h) = oid_to_hash(&h_oid) {
                                    mgf = h;
                                }
                            }
                        }
                        0xa2 => {
                            let mut inner = DerReader::new(tlv.value);
                            let b = inner.read_int_bytes()?;
                            let mut v = 0usize;
                            for &byte in b {
                                v = (v << 8) | (byte as usize);
                            }
                            salt_len = v;
                        }
                        _ => {}
                    }
                }
            }
            Ok(CertSigAlg::RsaPss {
                hash,
                mgf,
                salt_len,
            })
        }
        _ => Ok(CertSigAlg::Unsupported),
    }
}

fn parse_spki(spki: &mut DerReader<'_>) -> Result<PublicKey, String> {
    let mut alg = spki.read_seq()?;
    let alg_oid = alg.read_oid()?;
    let (_unused, key_bits) = spki.read_bit_string()?;
    match alg_oid.as_str() {
        "1.2.840.113549.1.1.1" | "1.2.840.113549.1.1.10" => {
            let mut rsa_seq = DerReader::new(key_bits).read_seq()?;
            let n = rsa_seq.read_int_bytes()?.to_vec();
            let e = rsa_seq.read_int_bytes()?.to_vec();
            Ok(PublicKey::Rsa { n, e })
        }
        "1.2.840.10045.2.1" => {
            let curve_oid = alg.read_oid()?;
            let curve = match curve_oid.as_str() {
                "1.2.840.10045.3.1.7" => EcCurve::P256,
                "1.3.132.0.34" => EcCurve::P384,
                other => return Err(format!("Unsupported EC curve OID {other}")),
            };
            Ok(PublicKey::Ec {
                curve,
                uncompressed: key_bits.to_vec(),
            })
        }
        other => Err(format!("Unsupported certificate public key OID {other}")),
    }
}

fn extract_cn(name_der: &[u8]) -> Option<String> {
    let mut seq = DerReader::new(name_der).read_seq().ok()?;
    let mut last_cn = None;
    while !seq.is_empty() {
        let set_tlv = seq.read_tlv().ok()?;
        if set_tlv.tag != 0x31 {
            continue;
        }
        let mut set_r = DerReader::new(set_tlv.value);
        while !set_r.is_empty() {
            let mut atv = set_r.read_seq().ok()?;
            let oid = atv.read_oid().ok()?;
            let val = atv.read_tlv().ok()?;
            if oid == "2.5.4.3" {
                if let Ok(s) = std::str::from_utf8(val.value) {
                    last_cn = Some(s.to_string());
                }
            }
        }
    }
    last_cn
}

/// Howard Hinnant's civil-from-days inverse: converts UTC (year, month 1..=12, day 1..=31)
/// to days since 1970-01-01.
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = year - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let m_adj = if month > 2 { month - 3 } else { month + 9 };
    let doy = (153 * m_adj + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn parse_asn1_time(tlv: DerTlv<'_>) -> Result<i64, String> {
    let s = std::str::from_utf8(tlv.value).map_err(|_| "Non-UTF8 ASN.1 time")?;
    let parse_two = |slice: &str| -> Result<i64, String> {
        slice
            .parse::<i64>()
            .map_err(|_| "Invalid ASN.1 time digits".to_string())
    };
    let (year, rest) = match tlv.tag {
        0x17 => {
            // UTCTime: YYMMDDHHMMSSZ
            if s.len() < 13 || !s.ends_with('Z') {
                return Err("Malformed UTCTime".into());
            }
            let yy = parse_two(&s[0..2])?;
            let year = if yy >= 50 { 1900 + yy } else { 2000 + yy };
            (year, &s[2..])
        }
        0x18 => {
            // GeneralizedTime: YYYYMMDDHHMMSSZ
            if s.len() < 15 || !s.ends_with('Z') {
                return Err("Malformed GeneralizedTime".into());
            }
            let year = s[0..4]
                .parse::<i64>()
                .map_err(|_| "Invalid GeneralizedTime year")?;
            (year, &s[4..])
        }
        _ => return Err("Expected UTCTime or GeneralizedTime".into()),
    };
    let month = parse_two(&rest[0..2])?;
    let day = parse_two(&rest[2..4])?;
    let hour = parse_two(&rest[4..6])?;
    let min = parse_two(&rest[6..8])?;
    let sec = parse_two(&rest[8..10])?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || !(0..=23).contains(&hour)
        || !(0..=59).contains(&min)
        || !(0..=60).contains(&sec)
    {
        return Err("ASN.1 time field out of range".into());
    }
    let days = days_from_civil(year, month, day);
    Ok(days * 86_400 + hour * 3_600 + min * 60 + sec)
}

pub(crate) fn parse_certificate(der: &[u8]) -> Result<Certificate, String> {
    let mut root = DerReader::new(der);
    let mut cert_seq = root.read_seq()?;
    let tbs_tlv = cert_seq.expect_tag(0x30)?;
    let tbs_der = tbs_tlv.full.to_vec();
    let mut outer_sig_alg_seq = cert_seq.read_seq()?;
    let sig_alg = parse_sig_alg(&mut outer_sig_alg_seq)?;
    let (_unused, sig_bytes) = cert_seq.read_bit_string()?;

    let mut tbs = DerReader::new(tbs_tlv.value);
    let mut version = 1u8;
    if tbs.peek_tag() == Some(0xa0) {
        let v_wrap = tbs.read_tlv()?;
        let mut vr = DerReader::new(v_wrap.value);
        let vb = vr.read_int_bytes()?;
        if let Some(&b) = vb.last() {
            version = b.saturating_add(1);
        }
    }
    let _serial = tbs.expect_tag(0x02)?;
    let _inner_sig_alg = tbs.expect_tag(0x30)?;
    let issuer_tlv = tbs.expect_tag(0x30)?;
    let issuer_der = issuer_tlv.full.to_vec();

    let mut validity = tbs.read_seq()?;
    let not_before = parse_asn1_time(validity.read_tlv()?)?;
    let not_after = parse_asn1_time(validity.read_tlv()?)?;

    let subject_tlv = tbs.expect_tag(0x30)?;
    let subject_der = subject_tlv.full.to_vec();
    let subject_cn = extract_cn(&subject_der);

    let mut spki = tbs.read_seq()?;
    let public_key = parse_spki(&mut spki)?;

    let mut is_ca = None;
    let mut path_len = None;
    let mut key_usage_cert_sign = None;
    let mut eku_server_auth = None;
    let mut san_dns = Vec::new();
    let mut san_ips = Vec::new();

    while !tbs.is_empty() {
        let tlv = tbs.read_tlv()?;
        if tlv.tag == 0xa3 {
            let mut exts = DerReader::new(tlv.value).read_seq()?;
            while !exts.is_empty() {
                let mut ext = exts.read_seq()?;
                let oid = ext.read_oid()?;
                if ext.peek_tag() == Some(0x01) {
                    let _critical = ext.read_tlv()?;
                }
                let ext_val = ext.read_octet_string()?;
                match oid.as_str() {
                    "2.5.29.19" => {
                        // BasicConstraints
                        if let Ok(mut bc) = DerReader::new(ext_val).read_seq() {
                            let mut ca_flag = false;
                            if bc.peek_tag() == Some(0x01) {
                                if let Ok(b_tlv) = bc.read_tlv() {
                                    ca_flag = b_tlv.value.first().copied().unwrap_or(0) != 0;
                                }
                            }
                            is_ca = Some(ca_flag);
                            if bc.peek_tag() == Some(0x02) {
                                if let Ok(pl_bytes) = bc.read_int_bytes() {
                                    let mut v = 0u32;
                                    for &b in pl_bytes {
                                        v = v.saturating_mul(256).saturating_add(u32::from(b));
                                    }
                                    path_len = Some(v);
                                }
                            }
                        }
                    }
                    "2.5.29.15" => {
                        // KeyUsage
                        if let Ok((_u, bits)) = DerReader::new(ext_val).read_bit_string() {
                            let cert_sign = bits.first().copied().unwrap_or(0) & 0x04 != 0;
                            key_usage_cert_sign = Some(cert_sign);
                        }
                    }
                    "2.5.29.37" => {
                        // ExtendedKeyUsage
                        if let Ok(mut eku) = DerReader::new(ext_val).read_seq() {
                            let mut allows = false;
                            while !eku.is_empty() {
                                if let Ok(u_oid) = eku.read_oid() {
                                    if u_oid == "1.3.6.1.5.5.7.3.1" || u_oid == "2.5.29.37.0" {
                                        allows = true;
                                    }
                                } else {
                                    break;
                                }
                            }
                            eku_server_auth = Some(allows);
                        }
                    }
                    "2.5.29.17" => {
                        // SubjectAlternativeName
                        if let Ok(mut san) = DerReader::new(ext_val).read_seq() {
                            while !san.is_empty() {
                                let Ok(name_tlv) = san.read_tlv() else {
                                    break;
                                };
                                match name_tlv.tag {
                                    0x82 => {
                                        if let Ok(dns) = std::str::from_utf8(name_tlv.value) {
                                            san_dns.push(dns.to_string());
                                        }
                                    }
                                    0x87 => match name_tlv.value.len() {
                                        4 => {
                                            let b: [u8; 4] = name_tlv.value.try_into().unwrap();
                                            san_ips.push(IpAddr::V4(Ipv4Addr::from(b)));
                                        }
                                        16 => {
                                            let b: [u8; 16] = name_tlv.value.try_into().unwrap();
                                            san_ips.push(IpAddr::V6(Ipv6Addr::from(b)));
                                        }
                                        _ => {}
                                    },
                                    _ => {}
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(Certificate {
        raw_der: der.to_vec(),
        tbs_der,
        version,
        sig_alg,
        sig_bytes: sig_bytes.to_vec(),
        issuer_der,
        subject_der,
        subject_cn,
        not_before,
        not_after,
        public_key,
        is_ca,
        path_len,
        key_usage_cert_sign,
        eku_server_auth,
        san_dns,
        san_ips,
    })
}

// ============================================================================
// Certificate Signature, Hostname, Validity, and Chain Verification
// ============================================================================

fn verify_cert_signature(child: &Certificate, issuer: &Certificate) -> Result<(), String> {
    match (&child.sig_alg, &issuer.public_key) {
        (CertSigAlg::RsaPkcs1(hash), PublicKey::Rsa { n, e }) => {
            rsa_pkcs1_verify(n, e, *hash, &child.tbs_der, &child.sig_bytes)
        }
        (
            CertSigAlg::RsaPss {
                hash,
                mgf,
                salt_len,
            },
            PublicKey::Rsa { n, e },
        ) => rsa_pss_verify(
            n,
            e,
            *hash,
            *mgf,
            Some(*salt_len),
            &child.tbs_der,
            &child.sig_bytes,
        ),
        (
            CertSigAlg::Ecdsa(hash),
            PublicKey::Ec {
                curve,
                uncompressed,
            },
        ) => ecdsa_verify_der(
            *curve,
            uncompressed,
            *hash,
            &child.tbs_der,
            &child.sig_bytes,
        ),
        _ => Err("Certificate signature algorithm does not match issuer public key".into()),
    }
}

fn dns_pattern_matches(pattern: &str, host: &str) -> bool {
    let pat = pattern.trim_end_matches('.').to_ascii_lowercase();
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    if pat.is_empty() || host.is_empty() {
        return false;
    }
    if let Some(rest) = pat.strip_prefix("*.") {
        // RFC 6125: wildcard covers exactly one leftmost label and requires at least two labels after "*."
        if !rest.contains('.') || rest.contains('*') {
            return false;
        }
        if let Some((left, suffix)) = host.split_once('.') {
            !left.is_empty() && suffix == rest
        } else {
            false
        }
    } else if pat.contains('*') {
        false
    } else {
        pat == host
    }
}

fn hostname_matches(cert: &Certificate, host: &str) -> bool {
    let clean = host.trim_start_matches('[').trim_end_matches(']');
    if let Ok(ip) = clean.parse::<IpAddr>() {
        return cert.san_ips.iter().any(|&cand| cand == ip);
    }
    if !cert.san_dns.is_empty() {
        return cert
            .san_dns
            .iter()
            .any(|pat| dns_pattern_matches(pat, clean));
    }
    cert.subject_cn
        .as_deref()
        .is_some_and(|cn| dns_pattern_matches(cn, clean))
}

fn check_validity(cert: &Certificate, now_unix: i64) -> Result<(), String> {
    if now_unix < cert.not_before || now_unix > cert.not_after {
        return Err("The peer certificate is not trusted".into());
    }
    Ok(())
}

fn can_act_as_ca(cert: &Certificate, is_trust_anchor: bool, depth_below: u32) -> bool {
    if let Some(ca) = cert.is_ca {
        if !ca {
            return false;
        }
    } else if !is_trust_anchor || cert.version >= 3 {
        // v3 intermediate without BasicConstraints is not a valid CA; v1 trust anchors are permitted.
        if !is_trust_anchor {
            return false;
        }
    }
    if let Some(max_len) = cert.path_len {
        if depth_below > max_len {
            return false;
        }
    }
    if let Some(cert_sign) = cert.key_usage_cert_sign {
        if !cert_sign {
            return false;
        }
    }
    true
}

fn load_pem_file_certs(path: &Path, out: &mut Vec<Certificate>) {
    if let Ok(text) = fs::read_to_string(path) {
        for der in decode_pem_blocks(&text, "CERTIFICATE") {
            if let Ok(cert) = parse_certificate(&der) {
                out.push(cert);
            }
        }
    }
}

fn load_default_system_roots() -> &'static Vec<Certificate> {
    static ROOTS: OnceLock<Vec<Certificate>> = OnceLock::new();
    ROOTS.get_or_init(|| {
        let mut roots = Vec::new();
        const CANDIDATES: &[&str] = &[
            "/etc/ssl/certs/ca-certificates.crt",
            "/etc/pki/tls/certs/ca-bundle.crt",
            "/etc/ssl/ca-bundle.pem",
            "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
            "/etc/ssl/cert.pem",
        ];
        for path in CANDIDATES {
            let p = Path::new(path);
            if p.is_file() {
                load_pem_file_certs(p, &mut roots);
                if !roots.is_empty() {
                    return roots;
                }
            }
        }
        let dir = Path::new("/etc/ssl/certs");
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() {
                    if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                        if ext.eq_ignore_ascii_case("pem") || ext.eq_ignore_ascii_case("crt") {
                            load_pem_file_certs(&p, &mut roots);
                        }
                    }
                }
            }
        }
        roots
    })
}

fn load_trust_anchors() -> Vec<Certificate> {
    let cert_file = std::env::var_os("SSL_CERT_FILE");
    let cert_dir = std::env::var_os("SSL_CERT_DIR");
    if cert_file.is_some() || cert_dir.is_some() {
        let mut custom = Vec::new();
        if let Some(file) = cert_file {
            if !file.is_empty() {
                load_pem_file_certs(Path::new(&file), &mut custom);
            }
        }
        if let Some(dir) = cert_dir {
            if !dir.is_empty() {
                if let Ok(entries) = fs::read_dir(Path::new(&dir)) {
                    for entry in entries.flatten() {
                        let p = entry.path();
                        if p.is_file() {
                            load_pem_file_certs(&p, &mut custom);
                        }
                    }
                }
            }
        }
        return custom;
    }
    load_default_system_roots().clone()
}

fn verify_chain_recursive(
    current: &Certificate,
    intermediates: &[Certificate],
    anchors: &[Certificate],
    now_unix: i64,
    depth_below: u32,
    visited: &mut Vec<Vec<u8>>,
) -> bool {
    if depth_below > 10 {
        return false;
    }
    // 1. Check if `current` is directly signed by any trust anchor.
    for anchor in anchors {
        if anchor.subject_der == current.issuer_der
            && check_validity(anchor, now_unix).is_ok()
            && can_act_as_ca(anchor, true, depth_below)
            && verify_cert_signature(current, anchor).is_ok()
        {
            return true;
        }
    }
    // 2. Otherwise try each server-provided intermediate CA.
    for inter in intermediates {
        if visited.iter().any(|v| v == &inter.raw_der) {
            continue;
        }
        if inter.subject_der == current.issuer_der
            && check_validity(inter, now_unix).is_ok()
            && can_act_as_ca(inter, false, depth_below)
            && verify_cert_signature(current, inter).is_ok()
        {
            visited.push(inter.raw_der.clone());
            if verify_chain_recursive(
                inter,
                intermediates,
                anchors,
                now_unix,
                depth_below + 1,
                visited,
            ) {
                return true;
            }
            visited.pop();
        }
    }
    false
}

/// Strictly verify the peer's X.509 certificate chain against the OS trust store
/// (or `SSL_CERT_FILE`/`SSL_CERT_DIR`), checking validity window, EKU, hostname/IP
/// matching, CA constraints, and cryptographic signatures along the chain.
pub(crate) fn verify_server_chain(chain_der: &[Vec<u8>], host: &str) -> Result<PublicKey, String> {
    if chain_der.is_empty() {
        return Err("The peer certificate is not trusted".into());
    }
    let leaf = parse_certificate(&chain_der[0])
        .map_err(|_| "The peer certificate is not trusted".to_string())?;
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);

    check_validity(&leaf, now_unix)?;
    if leaf.eku_server_auth == Some(false) {
        return Err("The peer certificate is not trusted".into());
    }
    if !hostname_matches(&leaf, host) {
        return Err("The peer certificate is not trusted".into());
    }

    let anchors = load_trust_anchors();
    if anchors.is_empty() {
        return Err("The peer certificate is not trusted".into());
    }

    // Direct trust-anchor match (e.g., a self-signed certificate pinned via SSL_CERT_FILE)
    if anchors.iter().any(|a| a.raw_der == leaf.raw_der) {
        return Ok(leaf.public_key);
    }

    let mut intermediates = Vec::new();
    for raw in &chain_der[1..] {
        if let Ok(c) = parse_certificate(raw) {
            intermediates.push(c);
        }
    }
    let mut visited = vec![leaf.raw_der.clone()];
    if verify_chain_recursive(&leaf, &intermediates, &anchors, now_unix, 0, &mut visited) {
        Ok(leaf.public_key)
    } else {
        Err("The peer certificate is not trusted".into())
    }
}

#[cfg(test)]
pub(crate) struct RsaPrivateKeyCrt {
    pub(crate) n: Vec<u8>,
    pub(crate) p: Vec<u8>,
    pub(crate) q: Vec<u8>,
    pub(crate) dp: Vec<u8>,
    pub(crate) dq: Vec<u8>,
    pub(crate) qinv: Vec<u8>,
}

/// Parse a PKCS#8 PEM RSA private key with CRT components for the pure-Rust TLS test server.
#[cfg(test)]
pub(crate) fn parse_pkcs8_rsa_private_key_pem(pem: &str) -> Result<RsaPrivateKeyCrt, String> {
    let blocks = decode_pem_blocks(pem, "PRIVATE KEY");
    let der = blocks.first().ok_or("Missing PRIVATE KEY PEM block")?;
    let mut pkcs8 = DerReader::new(der).read_seq()?;
    let _ver = pkcs8.read_int_bytes()?;
    let _alg = pkcs8.read_seq()?;
    let key_octets = pkcs8.read_octet_string()?;
    let mut rsa = DerReader::new(key_octets).read_seq()?;
    let _rsa_ver = rsa.read_int_bytes()?;
    let n = rsa.read_int_bytes()?.to_vec();
    let _e = rsa.read_int_bytes()?;
    let _d = rsa.read_int_bytes()?;
    let p = rsa.read_int_bytes()?.to_vec();
    let q = rsa.read_int_bytes()?.to_vec();
    let dp = rsa.read_int_bytes()?.to_vec();
    let dq = rsa.read_int_bytes()?.to_vec();
    let qinv = rsa.read_int_bytes()?.to_vec();
    Ok(RsaPrivateKeyCrt {
        n,
        p,
        q,
        dp,
        dq,
        qinv,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dns_wildcard_matching_obeys_rfc6125() {
        assert!(dns_pattern_matches("example.com", "EXAMPLE.COM"));
        assert!(dns_pattern_matches("*.example.com", "api.example.com"));
        assert!(!dns_pattern_matches("*.example.com", "example.com"));
        assert!(!dns_pattern_matches("*.example.com", "a.b.example.com"));
        assert!(!dns_pattern_matches("a*.example.com", "api.example.com"));
        assert!(!dns_pattern_matches("*.com", "example.com"));
    }

    #[test]
    fn asn1_time_conversion_matches_unix_epoch() {
        let t1 = DerTlv {
            tag: 0x17,
            value: b"700101000000Z",
            full: &[],
        };
        assert_eq!(parse_asn1_time(t1).unwrap(), 0);
        let t2 = DerTlv {
            tag: 0x18,
            value: b"20261219161956Z",
            full: &[],
        };
        let ts = parse_asn1_time(t2).unwrap();
        assert!(ts > 1_790_000_000 && ts < 1_800_000_000, "{ts}");
    }
}
