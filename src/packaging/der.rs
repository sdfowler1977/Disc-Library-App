//! Minimal DER/ASN.1 encoding and TLV walking for the Authenticode, PKCS#7 and
//! X.509 structures the packaging workflow writes and reads.
//!
//! Only the constructs the product actually emits or parses are implemented:
//! SEQUENCE, SET, OBJECT IDENTIFIER, INTEGER, OCTET STRING, BIT STRING, NULL and
//! the string/time types X.509 names use. Everything is definite-length.

use crate::packaging::bigint::{self, Big};

pub const TAG_SEQUENCE: u8 = 0x30;
pub const TAG_SET: u8 = 0x31;
pub const TAG_OID: u8 = 0x06;
pub const TAG_INTEGER: u8 = 0x02;
pub const TAG_OCTET_STRING: u8 = 0x04;
pub const TAG_BIT_STRING: u8 = 0x03;
pub const TAG_NULL: u8 = 0x05;
pub const TAG_PRINTABLE_STRING: u8 = 0x13;
pub const TAG_IA5_STRING: u8 = 0x16;
pub const TAG_UTF8_STRING: u8 = 0x0c;
pub const TAG_UTCTIME: u8 = 0x17;
pub const TAG_GENERALIZED_TIME: u8 = 0x18;
pub const TAG_CONTEXT_SPECIFIC: u8 = 0xa0;

/// Definite-form length bytes for `len`.
pub fn length(len: usize) -> Vec<u8> {
    if len < 0x80 {
        vec![len as u8]
    } else {
        let mut bytes = Vec::new();
        let mut value = len as u64;
        while value > 0 {
            bytes.push((value & 0xff) as u8);
            value >>= 8;
        }
        let mut out = vec![0x80 | bytes.len() as u8];
        bytes.reverse();
        out.extend_from_slice(&bytes);
        out
    }
}

/// Wrap `value` in a tag-length-value triple.
pub fn tlv(tag: u8, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(value.len() + 4);
    out.push(tag);
    out.extend_from_slice(&length(value.len()));
    out.extend_from_slice(value);
    out
}

pub fn sequence(contents: &[u8]) -> Vec<u8> {
    tlv(TAG_SEQUENCE, contents)
}

pub fn set(contents: &[u8]) -> Vec<u8> {
    tlv(TAG_SET, contents)
}

pub fn null() -> Vec<u8> {
    tlv(TAG_NULL, &[])
}

pub fn octet_string(bytes: &[u8]) -> Vec<u8> {
    tlv(TAG_OCTET_STRING, bytes)
}

pub fn bit_string(bytes: &[u8]) -> Vec<u8> {
    let mut value = Vec::with_capacity(bytes.len() + 1);
    value.push(0x00);
    value.extend_from_slice(bytes);
    tlv(TAG_BIT_STRING, &value)
}

pub fn printable_string(text: &str) -> Vec<u8> {
    tlv(TAG_PRINTABLE_STRING, text.as_bytes())
}

pub fn ia5_string(text: &str) -> Vec<u8> {
    tlv(TAG_IA5_STRING, text.as_bytes())
}

pub fn utf8_string(text: &str) -> Vec<u8> {
    tlv(TAG_UTF8_STRING, text.as_bytes())
}

pub fn utc_time(text: &str) -> Vec<u8> {
    tlv(TAG_UTCTIME, text.as_bytes())
}

pub fn generalized_time(text: &str) -> Vec<u8> {
    tlv(TAG_GENERALIZED_TIME, text.as_bytes())
}

/// Encode an object identifier body from its dotted-decimal form. The first two
/// arcs are combined as `40*x + y` per the X.208 packing rule.
pub fn oid_body(dotted: &str) -> Vec<u8> {
    let mut iter = dotted.split('.').map(|part| part.parse::<u32>().unwrap_or(0));
    let mut out = Vec::new();
    let mut pending_first = true;
    while let Some(arc) = iter.next() {
        if pending_first {
            let combined = arc * 40 + iter.next().unwrap_or(0);
            push_base_128(&mut out, combined);
            pending_first = false;
        } else {
            push_base_128(&mut out, arc);
        }
    }
    out
}

/// Append one base-128 arc: every byte except the last carries the continuation
/// bit, most-significant group first.
fn push_base_128(out: &mut Vec<u8>, mut value: u32) {
    let mut buffer = [0u8; 5];
    let mut count = 0;
    buffer[count] = (value & 0x7f) as u8;
    count += 1;
    value >>= 7;
    while value > 0 {
        buffer[count] = ((value & 0x7f) as u8) | 0x80;
        count += 1;
        value >>= 7;
    }
    for index in (0..count).rev() {
        out.push(buffer[index]);
    }
}

/// A complete OBJECT IDENTIFIER triple for `dotted`.
pub fn oid(dotted: &str) -> Vec<u8> {
    tlv(TAG_OID, &oid_body(dotted))
}

/// Decode an object identifier body back to dotted-decimal.
pub fn decode_oid(body: &[u8]) -> Result<String, String> {
    if body.is_empty() {
        return Err("Empty object identifier".into());
    }
    let mut arcs: Vec<u64> = Vec::new();
    let mut value: u64 = 0;
    let mut first = true;
    let mut pending = false;
    for &byte in body {
        value = (value << 7) | (byte & 0x7f) as u64;
        if byte & 0x80 == 0 {
            if first {
                arcs.push(value / 40);
                arcs.push(value % 40);
                first = false;
            } else {
                arcs.push(value);
            }
            value = 0;
            pending = false;
        } else {
            pending = true;
        }
    }
    if pending {
        if first {
            arcs.push(value / 40);
            arcs.push(value % 40);
        } else {
            arcs.push(value);
        }
    }
    let parts: Vec<String> = arcs.iter().map(|arc| arc.to_string()).collect();
    Ok(parts.join("."))
}

/// Encode big-endian magnitude bytes as a DER INTEGER, adding a leading zero
/// byte when the high bit would otherwise read as a negative number.
pub fn integer_from_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut start = 0;
    while start + 1 < bytes.len() && bytes[start] == 0 && bytes[start + 1] < 0x80 {
        start += 1;
    }
    let mut value = bytes[start..].to_vec();
    if value.is_empty() {
        value.push(0);
    }
    if value[0] & 0x80 != 0 {
        value.insert(0, 0);
    }
    tlv(TAG_INTEGER, &value)
}

/// Encode a non-negative bignum as a DER INTEGER.
pub fn integer(value: &Big) -> Vec<u8> {
    let len = bigint::byte_length(value);
    let mut bytes = vec![0u8; len];
    bigint::to_be_bytes(value, len, &mut bytes);
    integer_from_bytes(&bytes)
}

/// Encode a small non-negative integer as a DER INTEGER.
pub fn int_u64(value: u64) -> Vec<u8> {
    let mut big = bigint::zero();
    big[0] = value;
    integer(&big)
}

/// A parsed tag-length-value triple.
pub struct Tlv<'a> {
    pub tag: u8,
    pub value: &'a [u8],
    pub next: usize,
}

/// Read the TLV at `offset`, returning its tag, value bytes and the offset just
/// past the triple.
pub fn read_tlv(data: &[u8], offset: usize) -> Result<Tlv<'_>, String> {
    if offset + 2 > data.len() {
        return Err("Truncated TLV header".into());
    }
    let tag = data[offset];
    let mut cursor = offset + 1;
    let first = data[cursor];
    cursor += 1;
    let value_len = if first < 0x80 {
        first as usize
    } else {
        let count = (first & 0x7f) as usize;
        if count == 0 || cursor + count > data.len() {
            return Err("Bad long-form length".into());
        }
        let mut len = 0usize;
        for _ in 0..count {
            len = (len << 8) | data[cursor] as usize;
            cursor += 1;
        }
        len
    };
    if cursor + value_len > data.len() {
        return Err("TLV value runs past the buffer".into());
    }
    Ok(Tlv {
        tag,
        value: &data[cursor..cursor + value_len],
        next: cursor + value_len,
    })
}

/// Walk the children of a constructed value already sliced to its contents.
pub fn children(data: &[u8]) -> Result<Vec<Tlv<'_>>, String> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < data.len() {
        let tlv = read_tlv(data, offset)?;
        offset = tlv.next;
        out.push(tlv);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn length_encoding_matches_definite_form() {
        assert_eq!(length(0), vec![0x00]);
        assert_eq!(length(0x7f), vec![0x7f]);
        assert_eq!(length(0x80), vec![0x81, 0x80]);
        assert_eq!(length(0x100), vec![0x82, 0x01, 0x00]);
    }

    #[test]
    fn oid_round_trips() {
        let body = oid_body("1.3.6.1.4.1.311.2.1.15");
        assert_eq!(decode_oid(&body).unwrap(), "1.3.6.1.4.1.311.2.1.15");
        let body = oid_body("1.2.840.113549.1.1.11");
        assert_eq!(decode_oid(&body).unwrap(), "1.2.840.113549.1.1.11");
    }

    #[test]
    fn integer_adds_sign_byte() {
        let encoded = integer_from_bytes(&[0xff, 0x01]);
        assert_eq!(encoded, vec![0x02, 0x03, 0x00, 0xff, 0x01]);
        let encoded = integer_from_bytes(&[0x7f, 0x01]);
        assert_eq!(encoded, vec![0x02, 0x02, 0x7f, 0x01]);
    }

    #[test]
    fn tlv_walk_finds_children() {
        let inner = sequence(&[0x0c, 0x00]);
        let outer = set(&inner);
        let parsed = read_tlv(&outer, 0).unwrap();
        assert_eq!(parsed.tag, TAG_SET);
        let kids = children(parsed.value).unwrap();
        assert_eq!(kids.len(), 1);
        assert_eq!(kids[0].tag, TAG_SEQUENCE);
    }
}