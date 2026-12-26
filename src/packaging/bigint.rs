//! Fixed-width 2048-bit unsigned integer arithmetic for RSA signing and
//! verification, written with Montgomery multiplication so a private-key
//! exponentiation costs a few milliseconds without a bignum dependency.
//!
//! Every value is a little-endian array of 32 `u64` words (2048 bits). The
//! Authenticode test key and certificate are both RSA-2048, so one width covers
//! the modulus, the primes, the exponents and the encoded message alike.

use std::cmp::Ordering;

/// Number of 64-bit words in one bignum (2048 bits).
pub const WORDS: usize = 32;

/// A 2048-bit unsigned integer in little-endian word order.
pub type Big = [u64; WORDS];

pub const fn zero() -> Big {
    [0u64; WORDS]
}

pub const fn one() -> Big {
    let mut out = zero();
    out[0] = 1;
    out
}

/// Interpret big-endian bytes (as carried by a DER INTEGER) as a bignum, right
/// aligned and zero-extended to the full width.
pub fn from_be_bytes(bytes: &[u8]) -> Big {
    let mut out = zero();
    let mut word = 0u64;
    let mut shift = 0u32;
    let mut index = 0usize;
    for &byte in bytes.iter().rev() {
        word |= (byte as u64) << shift;
        shift += 8;
        if shift == 64 {
            if index < WORDS {
                out[index] = word;
            }
            index += 1;
            word = 0;
            shift = 0;
        }
    }
    if shift != 0 && index < WORDS {
        out[index] = word;
    }
    out
}

/// Render a bignum as exactly `len` big-endian bytes, zero-padding on the left.
pub fn to_be_bytes(value: &Big, len: usize, out: &mut [u8]) {
    out.fill(0);
    let mut written = 0;
    for &word in value.iter() {
        for byte in 0..8 {
            if written >= len {
                return;
            }
            out[len - 1 - written] = (word >> (byte * 8)) as u8;
            written += 1;
        }
    }
}

/// Number of bytes needed to hold the value (at least one).
pub fn byte_length(value: &Big) -> usize {
    for (index, &word) in value.iter().enumerate().rev() {
        if word != 0 {
            return (index + 1) * 8 - word.leading_zeros() as usize / 8;
        }
    }
    1
}

pub fn cmp(a: &Big, b: &Big) -> Ordering {
    for index in (0..WORDS).rev() {
        match a[index].cmp(&b[index]) {
            Ordering::Equal => continue,
            other => return other,
        }
    }
    Ordering::Equal
}

pub fn is_zero(value: &Big) -> bool {
    value.iter().all(|&word| word == 0)
}

/// `a + b`, returning the sum and the carry out of the top word.
pub fn add(a: &Big, b: &Big) -> (Big, u64) {
    let mut out = zero();
    let mut carry = 0u64;
    for index in 0..WORDS {
        let (sum, c1) = a[index].overflowing_add(b[index]);
        let (sum, c2) = sum.overflowing_add(carry);
        out[index] = sum;
        carry = (c1 as u64) + (c2 as u64);
    }
    (out, carry)
}

/// `a - b` assuming `a >= b`.
pub fn sub(a: &Big, b: &Big) -> Big {
    let mut out = zero();
    let mut borrow = 0u64;
    for index in 0..WORDS {
        let (diff, b1) = a[index].overflowing_sub(b[index]);
        let (diff, b2) = diff.overflowing_sub(borrow);
        out[index] = diff;
        borrow = (b1 as u64) + (b2 as u64);
    }
    out
}

fn sub_with_high(remainder: &mut [u64; WORDS + 1], n: &Big) {
    let mut borrow = 0u64;
    for index in 0..WORDS {
        let (diff, b1) = remainder[index].overflowing_sub(n[index]);
        let (diff, b2) = diff.overflowing_sub(borrow);
        remainder[index] = diff;
        borrow = (b1 as u64) + (b2 as u64);
    }
    remainder[WORDS] = remainder[WORDS].wrapping_sub(borrow);
}

fn ge_high(remainder: &[u64; WORDS + 1], n: &Big) -> bool {
    if remainder[WORDS] != 0 {
        return true;
    }
    for index in (0..WORDS).rev() {
        match remainder[index].cmp(&n[index]) {
            Ordering::Equal => continue,
            other => return other == Ordering::Greater,
        }
    }
    false
}

/// Full schoolbook product of two bignums into 64 words.
pub fn mul(a: &Big, b: &Big) -> [u64; WORDS * 2] {
    let mut out = [0u64; WORDS * 2];
    for index in 0..WORDS {
        let mut carry = 0u128;
        for inner in 0..WORDS {
            let current = out[index + inner] as u128
                + (a[index] as u128) * (b[inner] as u128)
                + carry;
            out[index + inner] = current as u64;
            carry = current >> 64;
        }
        let mut position = index + WORDS;
        while carry != 0 {
            let current = out[position] as u128 + carry;
            out[position] = current as u64;
            carry = current >> 64;
            position += 1;
        }
    }
    out
}

/// Modular inverse of an odd word modulo 2^64, via Newton iteration.
fn inverse_mod_2_64(odd: u64) -> u64 {
    let mut x = 1u64;
    for _ in 0..6 {
        x = x.wrapping_mul(2u64.wrapping_sub(odd.wrapping_mul(x)));
    }
    x
}

/// The Montgomery constant `-n^-1 mod 2^64` for an odd modulus.
pub fn n_prime(n: &Big) -> u64 {
    inverse_mod_2_64(n[0]).wrapping_neg()
}

/// `R^2 mod n` where `R = 2^2048`, computed by bit-serial long division of the
/// single hot bit at position 4096. This is the value [`to_mont`] folds in.
pub fn r_squared(n: &Big) -> Big {
    let hot_bit = WORDS * 64 * 2;
    let mut rem = [0u64; WORDS + 1];
    for bit in (0..=hot_bit).rev() {
        let value_bit = u64::from(bit == hot_bit);
        let mut carry = value_bit;
        for slot in rem.iter_mut() {
            let next = *slot >> 63;
            *slot = (*slot << 1) | carry;
            carry = next;
        }
        while ge_high(&rem, n) {
            sub_with_high(&mut rem, n);
        }
    }
    let mut out = zero();
    out.copy_from_slice(&rem[..WORDS]);
    out
}

/// Montgomery multiplication: `a * b * n^-1 mod n`. Inputs are ordinary bignums
/// below the modulus; `n_prime` is [`n_prime`].
pub fn mont_mul(a: &Big, b: &Big, n: &Big, n_prime: u64) -> Big {
    let mut t = [0u64; WORDS * 2 + 1];
    t[..WORDS * 2].copy_from_slice(&mul(a, b));
    for index in 0..WORDS {
        let m = t[index].wrapping_mul(n_prime);
        let mut carry = 0u64;
        for inner in 0..WORDS {
            let current =
                t[index + inner] as u128 + (m as u128) * (n[inner] as u128) + carry as u128;
            t[index + inner] = current as u64;
            carry = (current >> 64) as u64;
        }
        let mut position = index + WORDS;
        while carry != 0 {
            let current = t[position] as u128 + carry as u128;
            t[position] = current as u64;
            carry = (current >> 64) as u64;
            position += 1;
        }
    }
    let mut r = zero();
    r.copy_from_slice(&t[WORDS..WORDS * 2]);
    if t[WORDS * 2] != 0 {
        // The reduction reached 2^2048, so the value sits in [2^2048, 2n) and
        // exceeds the modulus. Folding in `2^2048 - n` brings it below n.
        let mut complement = zero();
        for index in 0..WORDS {
            complement[index] = !n[index];
        }
        let (complement, _) = add(&complement, &one());
        r = add(&r, &complement).0;
    } else if cmp(&r, n) != Ordering::Less {
        r = sub(&r, n);
    }
    r
}

/// Convert an ordinary value below `n` into Montgomery form.
pub fn to_mont(value: &Big, n: &Big, r2: &Big, n_prime: u64) -> Big {
    mont_mul(value, r2, n, n_prime)
}

/// Convert a Montgomery-form value back to an ordinary value below `n`.
pub fn from_mont(value: &Big, n: &Big, n_prime: u64) -> Big {
    mont_mul(value, &one(), n, n_prime)
}

/// `base^exp mod n` by square-and-multiply in the Montgomery domain.
pub fn pow_mod(base: &Big, exp: &Big, n: &Big) -> Big {
    let n_prime = n_prime(n);
    let r2 = r_squared(n);
    let base_mont = to_mont(base, n, &r2, n_prime);
    let mut result = to_mont(&one(), n, &r2, n_prime);
    for index in (0..WORDS).rev() {
        let word = exp[index];
        for bit in (0..64).rev() {
            result = mont_mul(&result, &result, n, n_prime);
            if (word >> bit) & 1 == 1 {
                result = mont_mul(&result, &base_mont, n, n_prime);
            }
        }
    }
    from_mont(&result, n, n_prime)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_sub_and_compare_round_trip() {
        let a = from_be_bytes(&[0x01, 0x02, 0x03, 0x04]);
        let b = from_be_bytes(&[0x00, 0x00, 0x00, 0x07]);
        let (sum, carry) = add(&a, &b);
        assert_eq!(carry, 0);
        assert_eq!(sub(&sum, &b), a);
        assert_eq!(cmp(&a, &b), Ordering::Greater);
        assert!(is_zero(&zero()));
    }

    #[test]
    fn be_round_trip_is_exact() {
        let value = from_be_bytes(&[0xde, 0xad, 0xbe, 0xef]);
        let mut out = [0u8; 4];
        to_be_bytes(&value, 4, &mut out);
        assert_eq!(out, [0xde, 0xad, 0xbe, 0xef]);
        assert_eq!(byte_length(&value), 4);
    }

    #[test]
    fn montgomery_pow_mod_matches_repeated_modmul() {
        let mut n = zero();
        n[0] = 65537;
        let mut base = zero();
        base[0] = 3;
        let mut exp = zero();
        exp[0] = 100;
        let got = pow_mod(&base, &exp, &n);
        let mut expected: u128 = 1;
        for _ in 0..100 {
            expected = (expected * 3) % 65537;
        }
        assert_eq!(got[0], expected as u64);
        assert!(got[1..].iter().all(|&w| w == 0));
    }

    #[test]
    fn r_squared_is_r_power_two_mod_n() {
        let mut n = zero();
        n[0] = 65537;
        let r2 = r_squared(&n);
        let mut expected: u128 = 1;
        for _ in 0..(WORDS * 64 * 2) {
            expected = (expected * 2) % 65537;
        }
        assert_eq!(r2[0], expected as u64);
        assert!(r2[1..].iter().all(|&w| w == 0));
    }

    #[test]
    fn mul_is_exact_for_known_product() {
        let mut a = zero();
        a[0] = 1u64 << 63;
        let mut b = zero();
        b[0] = 4;
        let product = mul(&a, &b);
        assert_eq!(product[0], 0);
        assert_eq!(product[1], 2);
        assert!(product[2..].iter().all(|&w| w == 0));
    }
}