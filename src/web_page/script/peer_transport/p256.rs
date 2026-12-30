//! In-house NIST P-256 (secp256r1) arithmetic, ECDH and ECDSA.
//!
//! The field elements are four 64-bit limbs in little-endian order. The
//! prime has the fast-reduction shape `p = 2^256 - c`, so a 512-bit product is
//! folded back with `2^256 = c (mod p)`. Group arithmetic runs in Jacobian
//! coordinates so a scalar multiplication costs one field inversion at most.

/// A field element modulo the curve prime.
pub(crate) type Fe = [u64; 4];

/// The curve prime `p = 2^256 - 2^224 + 2^192 + 2^96 - 1`.
const P: Fe = [
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFF,
    0x0000_0000_0000_0000,
    0xFFFF_FFFF_0000_0001,
];

/// The folding constant `c = 2^256 - p`.
const C: Fe = [
    0x0000_0000_0000_0001,
    0xFFFF_FFFF_0000_0000,
    0xFFFF_FFFF_FFFF_FFFF,
    0x0000_0000_FFFF_FFFE,
];

/// The group order `n`.
const N: Fe = [
    0xF3B9_CAC2_FC63_2551,
    0xBCE6_FAAD_A717_9E84,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_0000_0000,
];

/// The curve coefficient `b`.
const B: Fe = [
    0x3BCE_3C3E_27D2_604B,
    0x651D_06B0_CC53_B0F6,
    0xB3EB_BD55_7698_86BC,
    0x5AC6_35D8_AA3A_93E7,
];

/// The field constant three.
const THREE: Fe = [3, 0, 0, 0];

/// The base point x coordinate.
const GX: Fe = [
    0xF4A1_3945_D898_C296,
    0x7703_7D81_2DEB_33A0,
    0xF8BC_E6E5_63A4_40F2,
    0x6B17_D1F2_E12C_4247,
];

/// The base point y coordinate.
const GY: Fe = [
    0xCBB6_4068_37BF_51F5,
    0x2BCE_3357_6B31_5ECE,
    0x8EE7_EB4A_7C0F_9E16,
    0x4FE3_42E2_FE1A_7F9B,
];

/// The order of the curve, in bytes.
pub(crate) const ORDER_BYTES: usize = 32;

/// The uncompressed encoding length of a public key.
pub(crate) const PUBLIC_KEY_BYTES: usize = 65;

// ---------------------------------------------------------------------------
// Field arithmetic modulo p
// ---------------------------------------------------------------------------

fn fe_cmp(a: &Fe, b: &Fe) -> core::cmp::Ordering {
    for i in (0..4).rev() {
        match a[i].cmp(&b[i]) {
            core::cmp::Ordering::Equal => continue,
            other => return other,
        }
    }
    core::cmp::Ordering::Equal
}

fn fe_is_zero(a: &Fe) -> bool {
    a.iter().all(|l| *l == 0)
}

fn fe_add(a: &Fe, b: &Fe) -> Fe {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = (a[i] as u128) + (b[i] as u128) + carry;
        out[i] = t as u64;
        carry = t >> 64;
    }
    if carry == 1 {
        // `a + b` exceeded 2^256; fold with 2^256 = c (mod p).
        let mut folded = [0u64; 4];
        let mut c = 0u128;
        for i in 0..4 {
            let t = (out[i] as u128) + (C[i] as u128) + c;
            folded[i] = t as u64;
            c = t >> 64;
        }
        out = folded;
    }
    fe_reduce_once(out)
}

fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (t1, b1) = a[i].overflowing_sub(b[i]);
        let (t2, b2) = t1.overflowing_sub(borrow);
        out[i] = t2;
        borrow = (b1 as u64) | (b2 as u64);
    }
    if borrow == 1 {
        let mut carry = 0u128;
        for i in 0..4 {
            let t = (out[i] as u128) + (P[i] as u128) + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
    }
    out
}

/// Subtract the prime once from a value known to be below `2^256`.
fn fe_reduce_once(mut t: Fe) -> Fe {
    if fe_cmp(&t, &P) != core::cmp::Ordering::Less {
        t = fe_sub(&t, &P);
    }
    t
}

fn mul_wide(a: &Fe, b: &Fe) -> [u64; 8] {
    let mut r = [0u64; 8];
    for i in 0..4 {
        let mut carry: u128 = 0;
        for j in 0..4 {
            let t = (a[i] as u128) * (b[j] as u128) + (r[i + j] as u128) + carry;
            r[i + j] = t as u64;
            carry = t >> 64;
        }
        r[i + 4] = carry as u64;
    }
    r
}

/// Fold a 512-bit value back into the prime field.
///
/// The value is `hi * 2^256 + lo` and `2^256` is congruent to the folding
/// constant, so the high half folds into the low half as `hi * c`. The
/// replacement strictly shrinks the value, so the fold converges.
fn reduce_wide(mut x: [u64; 8]) -> Fe {
    loop {
        let hi = [x[4], x[5], x[6], x[7]];
        if hi.iter().all(|l| *l == 0) {
            break;
        }
        let product = mul_wide(&hi, &C);
        let mut out = [0u64; 8];
        let mut carry = 0u128;
        for i in 0..4 {
            let t = (x[i] as u128) + (product[i] as u128) + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
        for i in 4..8 {
            let t = (product[i] as u128) + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
        x = out;
    }
    fe_reduce_once([x[0], x[1], x[2], x[3]])
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    reduce_wide(mul_wide(a, b))
}

fn fe_sqr(a: &Fe) -> Fe {
    fe_mul(a, a)
}

/// Multiply a field element by two.
fn fe_double(a: &Fe) -> Fe {
    fe_add(a, a)
}

/// Multiply a field element by four.
fn fe_quadruple(a: &Fe) -> Fe {
    let doubled = fe_double(a);
    fe_double(&doubled)
}

/// Multiply a field element by eight.
fn fe_octuple(a: &Fe) -> Fe {
    let quadrupled = fe_quadruple(a);
    fe_double(&quadrupled)
}

/// The multiplicative inverse of `a` modulo the prime.
fn fe_inv(a: &Fe) -> Fe {
    // a^(p-2) by square-and-multiply over the binary expansion of p-2.
    const EXP: Fe = [
        0xFFFF_FFFF_FFFF_FFFD,
        0x0000_0000_FFFF_FFFF,
        0x0000_0000_0000_0000,
        0xFFFF_FFFF_0000_0001,
    ];
    let mut result: Fe = [1, 0, 0, 0];
    let base = *a;
    for bit in (0..256).rev() {
        result = fe_sqr(&result);
        if (EXP[bit / 64] >> (bit % 64)) & 1 == 1 {
            result = fe_mul(&result, &base);
        }
    }
    result
}

fn fe_from_bytes(bytes: &[u8; 32]) -> Option<Fe> {
    let mut out = [0u64; 4];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        out[3 - i] = u64::from_be_bytes(limb);
    }
    if fe_cmp(&out, &P) != core::cmp::Ordering::Less {
        return None;
    }
    Some(out)
}

fn fe_to_bytes(value: &Fe) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&value[3 - i].to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Scalar arithmetic modulo n
// ---------------------------------------------------------------------------

/// Reduce a 512-bit value modulo `modulus` by binary long division.
///
/// The accumulator keeps five limbs so the shift-and-subtract step never
/// loses a carry: before every step the accumulator is below the modulus, so
/// doubling it stays below twice the modulus and a single conditional
/// subtraction restores the invariant.
fn reduce_generic(x: [u64; 8], modulus: &Fe) -> Fe {
    let mut r = [0u64; 5];
    let mut start = 0usize;
    for i in (0..512).rev() {
        if (x[i / 64] >> (i % 64)) & 1 == 1 {
            start = i;
            break;
        }
    }
    for i in (0..=start).rev() {
        let bit = (x[i / 64] >> (i % 64)) & 1;
        let mut carry = bit;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if accumulator_reaches_modulus(&r, modulus) {
            accumulator_reduce_once(&mut r, modulus);
        }
    }
    [r[0], r[1], r[2], r[3]]
}

/// Whether the five-limb accumulator has reached the modulus.
fn accumulator_reaches_modulus(r: &[u64; 5], modulus: &Fe) -> bool {
    if r[4] != 0 {
        return true;
    }
    for i in (0..4).rev() {
        if r[i] != modulus[i] {
            return r[i] > modulus[i];
        }
    }
    true
}

/// Subtract the modulus from the five-limb accumulator.
fn accumulator_reduce_once(r: &mut [u64; 5], modulus: &Fe) {
    let mut borrow = 0u64;
    for i in 0..4 {
        let (t1, b1) = r[i].overflowing_sub(modulus[i]);
        let (t2, b2) = t1.overflowing_sub(borrow);
        r[i] = t2;
        borrow = (b1 as u64) | (b2 as u64);
    }
    r[4] = r[4].wrapping_sub(borrow);
}

fn n_mul(a: &Fe, b: &Fe) -> Fe {
    reduce_generic(mul_wide(a, b), &N)
}

fn n_add(a: &Fe, b: &Fe) -> Fe {
    let mut out = [0u64; 4];
    let mut carry = 0u128;
    for i in 0..4 {
        let t = (a[i] as u128) + (b[i] as u128) + carry;
        out[i] = t as u64;
        carry = t >> 64;
    }
    if carry == 1 {
        let mut borrow = 0u64;
        for j in 0..4 {
            let (t1, b1) = out[j].overflowing_sub(N[j]);
            let (t2, b2) = t1.overflowing_sub(borrow);
            out[j] = t2;
            borrow = (b1 as u64) | (b2 as u64);
        }
    }
    out
}

fn n_sub(a: &Fe, b: &Fe) -> Fe {
    let mut out = [0u64; 4];
    let mut borrow = 0u64;
    for i in 0..4 {
        let (t1, b1) = a[i].overflowing_sub(b[i]);
        let (t2, b2) = t1.overflowing_sub(borrow);
        out[i] = t2;
        borrow = (b1 as u64) | (b2 as u64);
    }
    if borrow == 1 {
        let mut carry = 0u128;
        for i in 0..4 {
            let t = (out[i] as u128) + (N[i] as u128) + carry;
            out[i] = t as u64;
            carry = t >> 64;
        }
    }
    out
}

/// The multiplicative inverse of `a` modulo the group order.
fn n_inv(a: &Fe) -> Fe {
    const EXP: Fe = [
        0xF3B9_CAC2_FC63_254F,
        0xBCE6_FAAD_A717_9E84,
        0xFFFF_FFFF_FFFF_FFFF,
        0xFFFF_FFFF_0000_0000,
    ];
    let mut result: Fe = [1, 0, 0, 0];
    let base = *a;
    for bit in (0..256).rev() {
        result = n_mul(&result, &result);
        if (EXP[bit / 64] >> (bit % 64)) & 1 == 1 {
            result = n_mul(&result, &base);
        }
    }
    result
}

fn n_from_bytes(bytes: &[u8; 32]) -> Fe {
    let mut wide = [0u64; 8];
    for i in 0..4 {
        let mut limb = [0u8; 8];
        limb.copy_from_slice(&bytes[i * 8..i * 8 + 8]);
        wide[3 - i] = u64::from_be_bytes(limb);
    }
    reduce_generic(wide, &N)
}

fn n_to_bytes(value: &Fe) -> [u8; 32] {
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[i * 8..i * 8 + 8].copy_from_slice(&value[3 - i].to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Curve points
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Jacobian {
    x: Fe,
    y: Fe,
    z: Fe,
}

impl Jacobian {
    fn infinity() -> Self {
        Self {
            x: [1, 0, 0, 0],
            y: [1, 0, 0, 0],
            z: [0, 0, 0, 0],
        }
    }

    fn is_infinity(&self) -> bool {
        fe_is_zero(&self.z)
    }
}

fn jac_double(p: &Jacobian) -> Jacobian {
    if p.is_infinity() {
        return *p;
    }
    // delta = Z^2, gamma = Y^2, beta = X * gamma
    let delta = fe_sqr(&p.z);
    let gamma = fe_sqr(&p.y);
    let beta = fe_mul(&p.x, &gamma);
    // alpha = 3 * (X - delta) * (X + delta)
    let alpha = fe_mul(
        &THREE,
        &fe_mul(&fe_sub(&p.x, &delta), &fe_add(&p.x, &delta)),
    );
    let x3 = fe_sub(&fe_sqr(&alpha), &fe_octuple(&beta));
    let z3 = fe_sub(&fe_sub(&fe_sqr(&fe_add(&p.y, &p.z)), &gamma), &delta);
    let y3 = fe_sub(
        &fe_mul(&alpha, &fe_sub(&fe_quadruple(&beta), &x3)),
        &fe_octuple(&fe_sqr(&gamma)),
    );
    Jacobian {
        x: x3,
        y: y3,
        z: z3,
    }
}

fn jac_add(p: &Jacobian, q: &Jacobian) -> Jacobian {
    if p.is_infinity() {
        return *q;
    }
    if q.is_infinity() {
        return *p;
    }
    let z1z1 = fe_sqr(&p.z);
    let z2z2 = fe_sqr(&q.z);
    let u1 = fe_mul(&p.x, &z2z2);
    let u2 = fe_mul(&q.x, &z1z1);
    let s1 = fe_mul(&fe_mul(&p.y, &q.z), &z2z2);
    let s2 = fe_mul(&fe_mul(&q.y, &p.z), &z1z1);
    let h = fe_sub(&u2, &u1);
    let r = fe_double(&fe_sub(&s2, &s1));
    if fe_is_zero(&h) {
        if fe_is_zero(&r) {
            return jac_double(p);
        }
        return Jacobian::infinity();
    }
    let i = fe_sqr(&fe_double(&h));
    let j = fe_mul(&h, &i);
    let v = fe_mul(&u1, &i);
    let x3 = fe_sub(&fe_sub(&fe_sqr(&r), &j), &fe_double(&v));
    let y3 = fe_sub(
        &fe_mul(&r, &fe_sub(&v, &x3)),
        &fe_double(&fe_mul(&s1, &j)),
    );
    let z3 = fe_mul(
        &fe_sub(&fe_sub(&fe_sqr(&fe_add(&p.z, &q.z)), &z1z1), &z2z2),
        &h,
    );
    Jacobian {
        x: x3,
        y: y3,
        z: z3,
    }
}

fn jac_to_affine(p: &Jacobian) -> Option<(Fe, Fe)> {
    if p.is_infinity() {
        return None;
    }
    let zinv = fe_inv(&p.z);
    let zinv2 = fe_sqr(&zinv);
    let zinv3 = fe_mul(&zinv2, &zinv);
    Some((fe_mul(&p.x, &zinv2), fe_mul(&p.y, &zinv3)))
}

fn base_point() -> Jacobian {
    Jacobian {
        x: GX,
        y: GY,
        z: [1, 0, 0, 0],
    }
}

fn scalar_mul(scalar: &[u8; 32], point: &Jacobian) -> Jacobian {
    let mut acc = Jacobian::infinity();
    for bit in (0..256).rev() {
        acc = jac_double(&acc);
        // The scalar is stored most significant byte first, so the bit that
        // carries the weight `2^bit` lives in the byte counted from the end.
        if (scalar[31 - bit / 8] >> (bit % 8)) & 1 == 1 {
            acc = jac_add(&acc, point);
        }
    }
    acc
}

/// An affine curve point.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Point {
    x: Fe,
    y: Fe,
}

impl Point {
    /// The curve base point.
    pub(crate) fn generator() -> Self {
        Self { x: GX, y: GY }
    }

    /// The uncompressed SEC1 encoding of this point.
    pub(crate) fn to_uncompressed(&self) -> [u8; PUBLIC_KEY_BYTES] {
        let mut out = [0u8; PUBLIC_KEY_BYTES];
        out[0] = 0x04;
        out[1..33].copy_from_slice(&fe_to_bytes(&self.x));
        out[33..65].copy_from_slice(&fe_to_bytes(&self.y));
        out
    }

    /// Decode and validate an uncompressed SEC1 point on the curve.
    pub(crate) fn from_uncompressed(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() != PUBLIC_KEY_BYTES {
            return Err("P-256 public key has the wrong length".into());
        }
        if bytes[0] != 0x04 {
            return Err("P-256 public key is not in uncompressed form".into());
        }
        let mut x_bytes = [0u8; 32];
        x_bytes.copy_from_slice(&bytes[1..33]);
        let mut y_bytes = [0u8; 32];
        y_bytes.copy_from_slice(&bytes[33..65]);
        let x = fe_from_bytes(&x_bytes).ok_or("P-256 public key x coordinate is out of range")?;
        let y = fe_from_bytes(&y_bytes).ok_or("P-256 public key y coordinate is out of range")?;
        if !is_on_curve(&x, &y) {
            return Err("P-256 public key is not a point on the curve".into());
        }
        Ok(Self { x, y })
    }
}

fn is_on_curve(x: &Fe, y: &Fe) -> bool {
    let lhs = fe_sqr(y);
    let x3 = fe_mul(&fe_sqr(x), x);
    let three_x = fe_add(&fe_add(x, x), x);
    let rhs = fe_add(&fe_sub(&x3, &three_x), &B);
    lhs == rhs
}

// ---------------------------------------------------------------------------
// Keys, ECDH and ECDSA
// ---------------------------------------------------------------------------

/// A P-256 key pair used for DTLS certificate signing and key agreement.
#[derive(Clone)]
pub(crate) struct KeyPair {
    secret: Fe,
    public: [u8; PUBLIC_KEY_BYTES],
}

impl KeyPair {
    /// Draw a fresh key pair from the supplied random bytes.
    pub(crate) fn generate(random: &[u8; 64]) -> Result<Self, String> {
        for attempt in 0..2u32 {
            let offset = attempt as usize * 32;
            let mut candidate = [0u8; 32];
            candidate.copy_from_slice(&random[offset..offset + 32]);
            // Mix in the other half so a 32-byte draw still spans the group.
            for (i, byte) in random[32 - offset..64 - offset].iter().enumerate() {
                candidate[i % 32] ^= byte.wrapping_add(attempt as u8).rotate_left(i as u32 % 8);
            }
            let secret = n_from_bytes(&candidate);
            if fe_is_zero(&secret) {
                continue;
            }
            let point = jac_to_affine(&scalar_mul(&n_to_bytes(&secret), &base_point()))
                .ok_or("P-256 key generation produced the point at infinity")?;
            return Ok(Self {
                secret,
                public: Point { x: point.0, y: point.1 }.to_uncompressed(),
            });
        }
        Err("P-256 key generation failed".into())
    }

    /// The private scalar, big-endian.
    pub(crate) fn secret_bytes(&self) -> [u8; 32] {
        n_to_bytes(&self.secret)
    }

    /// The uncompressed public key.
    pub(crate) fn public_bytes(&self) -> [u8; PUBLIC_KEY_BYTES] {
        self.public
    }
}

/// The shared secret of an ECDH exchange, as the 32-byte x coordinate.
pub(crate) fn ecdh(secret: &[u8; 32], peer_public: &[u8]) -> Result<[u8; 32], String> {
    let point = Point::from_uncompressed(peer_public)?;
    let scalar = n_from_bytes(secret);
    if fe_is_zero(&scalar) {
        return Err("ECDH private scalar is zero".into());
    }
    let jac = Jacobian {
        x: point.x,
        y: point.y,
        z: [1, 0, 0, 0],
    };
    let shared = jac_to_affine(&scalar_mul(&n_to_bytes(&scalar), &jac))
        .ok_or("ECDH produced the point at infinity")?;
    Ok(fe_to_bytes(&shared.0))
}

/// An ECDSA signature as a pair of big-endian integers.
pub(crate) struct Signature {
    pub(crate) r: [u8; 32],
    pub(crate) s: [u8; 32],
}

/// Sign a SHA-256 digest with the key pair.
pub(crate) fn ecdsa_sign(key: &KeyPair, digest: &[u8; 32], nonce: &[u8; 32]) -> Result<Signature, String> {
    let z = n_from_bytes(digest);
    for attempt in 0..16u8 {
        let mut candidate = *nonce;
        candidate[0] ^= attempt.wrapping_mul(0x9e);
        candidate[31] ^= attempt.wrapping_mul(0x37);
        let k = n_from_bytes(&candidate);
        if fe_is_zero(&k) {
            continue;
        }
        let point = jac_to_affine(&scalar_mul(&n_to_bytes(&k), &base_point()))
            .ok_or("ECDSA signing produced the point at infinity")?;
        // The signature carries the x coordinate of the ephemeral point
        // reduced modulo the group order, as ECDSA requires.
        let r = n_from_bytes(&fe_to_bytes(&point.0));
        if fe_is_zero(&r) {
            continue;
        }
        let k_inv = n_inv(&k);
        let rd = n_mul(&r, &key.secret);
        let s = n_mul(&k_inv, &n_add(&z, &rd));
        if fe_is_zero(&s) {
            continue;
        }
        return Ok(Signature {
            r: n_to_bytes(&r),
            s: n_to_bytes(&s),
        });
    }
    Err("ECDSA signing failed to find a usable nonce".into())
}

/// Verify an ECDSA signature against a public key and digest.
pub(crate) fn ecdsa_verify(public: &[u8], digest: &[u8; 32], signature: &Signature) -> bool {
    let point = match Point::from_uncompressed(public) {
        Ok(p) => p,
        Err(_) => return false,
    };
    let r = n_from_bytes(&signature.r);
    let s = n_from_bytes(&signature.s);
    if fe_is_zero(&r) || fe_is_zero(&s) {
        return false;
    }
    let z = n_from_bytes(digest);
    let s_inv = n_inv(&s);
    let u1 = n_mul(&z, &s_inv);
    let u2 = n_mul(&r, &s_inv);
    let p1 = scalar_mul(&n_to_bytes(&u1), &base_point());
    let q = Jacobian {
        x: point.x,
        y: point.y,
        z: [1, 0, 0, 0],
    };
    let p2 = scalar_mul(&n_to_bytes(&u2), &q);
    let sum = jac_add(&p1, &p2);
    let affine = match jac_to_affine(&sum) {
        Some(a) => a,
        None => return false,
    };
    // The signature carries the x coordinate of the verification point
    // reduced modulo the group order, as ECDSA requires.
    let computed = n_from_bytes(&fe_to_bytes(&affine.0));
    computed == r
}

/// Encode an ECDSA signature as the DER `SEQUENCE { r INTEGER, s INTEGER }`.
pub(crate) fn signature_to_der(signature: &Signature) -> Vec<u8> {
    let mut body = Vec::with_capacity(72);
    body.extend_from_slice(&der_integer(&signature.r));
    body.extend_from_slice(&der_integer(&signature.s));
    let mut out = Vec::with_capacity(body.len() + 4);
    out.push(0x30);
    if body.len() < 0x80 {
        out.push(body.len() as u8);
    } else {
        out.push(0x81);
        out.push(body.len() as u8);
    }
    out.extend_from_slice(&body);
    out
}

/// Decode a DER `SEQUENCE { r INTEGER, s INTEGER }` signature.
pub(crate) fn signature_from_der(bytes: &[u8]) -> Result<Signature, String> {
    let (tag, body, _) = der_read_tlv(bytes)?;
    if tag != 0x30 {
        return Err("ECDSA signature is not a DER sequence".into());
    }
    let (r, rest) = der_read_integer(body)?;
    let (s, rest) = der_read_integer(rest)?;
    if !rest.is_empty() {
        return Err("ECDSA signature has trailing bytes".into());
    }
    Ok(Signature { r, s })
}

/// Encode a big-endian integer as a DER `INTEGER`.
fn der_integer(value: &[u8; 32]) -> Vec<u8> {
    let mut start = 0;
    while start < 31 && value[start] == 0 {
        start += 1;
    }
    let mut body = Vec::with_capacity(33);
    if value[start] & 0x80 != 0 {
        body.push(0x00);
    }
    body.extend_from_slice(&value[start..]);
    let mut out = Vec::with_capacity(body.len() + 2);
    out.push(0x02);
    if body.len() < 0x80 {
        out.push(body.len() as u8);
    } else {
        out.push(0x81);
        out.push(body.len() as u8);
    }
    out.extend_from_slice(&body);
    out
}

/// Read one DER element, returning its tag, its body and the number of bytes
/// the element occupies in the buffer.
fn der_read_tlv(bytes: &[u8]) -> Result<(u8, &[u8], usize), String> {
    if bytes.len() < 2 {
        return Err("DER value is truncated".into());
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
        return Err("DER value is truncated".into());
    }
    Ok((tag, &bytes[header..header + len], header + len))
}

fn der_read_integer(bytes: &[u8]) -> Result<([u8; 32], &[u8]), String> {
    let (tag, body, consumed) = der_read_tlv(bytes)?;
    if tag != 0x02 {
        return Err("DER value is not an integer".into());
    }
    if body.is_empty() || body.len() > 33 {
        return Err("DER integer has an invalid length".into());
    }
    let mut value = [0u8; 32];
    let source = if body.len() == 33 {
        if body[0] != 0 {
            return Err("DER integer is negative".into());
        }
        // The leading zero marks the value as positive even when the most
        // significant bit of the remainder is set.
        &body[1..]
    } else {
        if body[0] & 0x80 != 0 {
            return Err("DER integer is negative".into());
        }
        body
    };
    value[32 - source.len()..].copy_from_slice(source);
    Ok((value, &bytes[consumed..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn random_bytes(seed: u8) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (i, byte) in out.iter_mut().enumerate() {
            *byte = seed
                .wrapping_mul(31)
                .wrapping_add((i as u8).wrapping_mul(17))
                .wrapping_add(3);
        }
        out
    }

    #[test]
    fn field_arithmetic_agrees_with_hand_computed_values() {
        let mut p_minus_one = P;
        p_minus_one[0] -= 1;
        assert_eq!(fe_add(&p_minus_one, &[1, 0, 0, 0]), [0, 0, 0, 0]);
        assert_eq!(fe_sub(&[0, 0, 0, 0], &[1, 0, 0, 0]), p_minus_one);
        // (p-1)^2 = 1 (mod p)
        assert_eq!(fe_mul(&p_minus_one, &p_minus_one), [1, 0, 0, 0]);
        let inv = fe_inv(&[2, 0, 0, 0]);
        assert_eq!(fe_mul(&[2, 0, 0, 0], &inv), [1, 0, 0, 0]);
    }

    #[test]
    fn base_point_is_on_the_curve_and_has_the_expected_order() {
        assert!(is_on_curve(&GX, &GY));
        let n = n_to_bytes(&N);
        // The order of the base point annihilates it, so the product is the
        // point at infinity.
        assert!(scalar_mul(&n, &base_point()).is_infinity());
    }

    #[test]
    fn generator_scalar_multiplication_matches_a_repeated_addition() {
        let k = {
            let mut bytes = [0u8; 32];
            bytes[31] = 7;
            bytes
        };
        let fast = jac_to_affine(&scalar_mul(&k, &base_point())).unwrap();
        let mut slow = Jacobian::infinity();
        for _ in 0..7 {
            slow = jac_add(&slow, &base_point());
        }
        let slow = jac_to_affine(&slow).unwrap();
        assert_eq!(fast, slow);
    }

    #[test]
    fn ecdh_is_symmetric() {
        let a = KeyPair::generate(&random_bytes(1)).unwrap();
        let b = KeyPair::generate(&random_bytes(2)).unwrap();
        let shared_a = ecdh(&a.secret_bytes(), &b.public_bytes()).unwrap();
        let shared_b = ecdh(&b.secret_bytes(), &a.public_bytes()).unwrap();
        assert_eq!(shared_a, shared_b);
    }

    #[test]
    fn ecdsa_round_trips_and_rejects_tampering() {
        let key = KeyPair::generate(&random_bytes(3)).unwrap();
        let digest = crate::web_page::script::peer_transport::crypto::sha256(b"message");
        let signature = ecdsa_sign(&key, &digest, &[9u8; 32]).unwrap();
        assert!(ecdsa_verify(&key.public_bytes(), &digest, &signature));
        let mut tampered = digest;
        tampered[0] ^= 0x01;
        assert!(!ecdsa_verify(&key.public_bytes(), &tampered, &signature));
        let other = KeyPair::generate(&random_bytes(4)).unwrap();
        assert!(!ecdsa_verify(&other.public_bytes(), &digest, &signature));
    }

    #[test]
    fn signature_der_round_trips() {
        let key = KeyPair::generate(&random_bytes(5)).unwrap();
        let digest = crate::web_page::script::peer_transport::crypto::sha256(b"der");
        let signature = ecdsa_sign(&key, &digest, &[4u8; 32]).unwrap();
        let der = signature_to_der(&signature);
        let parsed = signature_from_der(&der).unwrap();
        assert_eq!(parsed.r, signature.r);
        assert_eq!(parsed.s, signature.s);
        assert!(ecdsa_verify(&key.public_bytes(), &digest, &parsed));
    }

    #[test]
    fn public_key_encoding_round_trips() {
        let key = KeyPair::generate(&random_bytes(6)).unwrap();
        let decoded = Point::from_uncompressed(&key.public_bytes()).unwrap();
        assert_eq!(decoded.to_uncompressed(), key.public_bytes());
        let mut bad = key.public_bytes();
        bad[64] ^= 0x01;
        assert!(Point::from_uncompressed(&bad).is_err());
    }

    #[test]
    fn scalar_modulus_matches_known_order() {
        assert_eq!(
            hex(&n_to_bytes(&N)),
            "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551"
        );
    }

    /// Decode a hexadecimal string into a field element.
    fn fe_from_hex(text: &str) -> Fe {
        let mut bytes = [0u8; 32];
        let text = text.as_bytes();
        for i in 0..32 {
            let high = (text[i * 2] as char).to_digit(16).unwrap() as u8;
            let low = (text[i * 2 + 1] as char).to_digit(16).unwrap() as u8;
            bytes[i] = (high << 4) | low;
        }
        fe_from_bytes(&bytes).unwrap()
    }

    /// Decode a hexadecimal string into a scalar.
    fn n_from_hex(text: &str) -> Fe {
        let mut bytes = [0u8; 32];
        let text = text.as_bytes();
        for i in 0..32 {
            let high = (text[i * 2] as char).to_digit(16).unwrap() as u8;
            let low = (text[i * 2 + 1] as char).to_digit(16).unwrap() as u8;
            bytes[i] = (high << 4) | low;
        }
        n_from_bytes(&bytes)
    }

    /// The affine coordinates of `k` times the base point.
    fn base_multiple(k: u32) -> (String, String) {
        let mut scalar = [0u8; 32];
        scalar[28..32].copy_from_slice(&k.to_be_bytes());
        let point = jac_to_affine(&scalar_mul(&scalar, &base_point())).unwrap();
        (hex(&fe_to_bytes(&point.0)), hex(&fe_to_bytes(&point.1)))
    }

    #[test]
    fn scalar_multiplication_matches_the_published_base_point_multiples() {
        // The published multiples of the P-256 base point.
        assert_eq!(
            base_multiple(2),
            (
                "7cf27b188d034f7e8a52380304b51ac3c08969e277f21b35a60b48fc47669978".to_string(),
                "07775510db8ed040293d9ac69f7430dbba7dade63ce982299e04b79d227873d1".to_string(),
            )
        );
        assert_eq!(
            base_multiple(3),
            (
                "5ecbe4d1a6330a44c8f7ef951d4bf165e6c6b721efada985fb41661bc6e7fd6c".to_string(),
                "8734640c4998ff7e374b06ce1a64a2ecd82ab036384fb83d9a79b127a27d5032".to_string(),
            )
        );
        assert_eq!(
            base_multiple(4),
            (
                "e2534a3532d08fbba02dde659ee62bd0031fe2db785596ef509302446b030852".to_string(),
                "e0f1575a4c633cc719dfee5fda862d764efc96c3f30ee0055c42c23f184ed8c6".to_string(),
            )
        );
    }

    #[test]
    fn adding_the_base_point_to_itself_matches_the_doubled_point() {
        let doubled = jac_to_affine(&jac_double(&base_point())).unwrap();
        let sum = jac_to_affine(&jac_add(&base_point(), &base_point())).unwrap();
        assert_eq!(doubled, sum);
        // Two times the base point plus the base point is three times it.
        let affine_double = Jacobian {
            x: doubled.0,
            y: doubled.1,
            z: [1, 0, 0, 0],
        };
        let triple = jac_to_affine(&jac_add(&affine_double, &base_point())).unwrap();
        assert_eq!(hex(&fe_to_bytes(&triple.0)), base_multiple(3).0);
    }

    #[test]
    fn field_multiplication_matches_the_published_product() {
        let a = fe_from_hex("0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        let b = fe_from_hex("fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210");
        let product = fe_mul(&a, &b);
        assert_eq!(
            hex(&fe_to_bytes(&product)),
            "75e0fb4dfbe38a54f2f1809043cd2b48a801bd52c02492164d2810a05c7a8411"
        );
        let inverse = fe_inv(&a);
        assert_eq!(
            hex(&fe_to_bytes(&inverse)),
            "de81eb370af1f92cc7b6d08f0a124a1ec6de1a033b9b93de117b5254f0490691"
        );
    }

    #[test]
    fn scalar_multiplication_modulo_the_order_matches_the_published_product() {
        let a = n_from_hex("f0e0d0c0b0a09080706050403020100f0e0d0c0b0a090807060504030201000f");
        let b = n_from_hex("0102030405060708090a0b0c0d0e0f00112233445566778899aabbccddeeff00");
        assert_eq!(
            hex(&n_to_bytes(&n_mul(&a, &b))),
            "0c51a15949c65391ecb9cf5be650e28d221b172190f78d9bc12618f6af933285"
        );
        assert_eq!(
            hex(&n_to_bytes(&n_inv(&a))),
            "29323cf45c6b739c2fd39bb0a306b5a9a314385020fb84f5f05c55fd6abcec97"
        );
    }

    #[test]
    fn reducing_a_wide_value_modulo_the_order_matches_the_published_remainder() {
        let widest = [u64::MAX; 8];
        assert_eq!(
            hex(&n_to_bytes(&reduce_generic(widest, &N))),
            "66e12d94f3d956202845b2392b6bec594699799c49bd6fa683244c95be79eea1"
        );
        // The modulus itself reduces to zero and one more than the modulus
        // reduces to one.
        let modulus = [N[0], N[1], N[2], N[3], 0, 0, 0, 0];
        assert_eq!(reduce_generic(modulus, &N), [0, 0, 0, 0]);
        let mut over = modulus;
        over[0] = N[0].wrapping_add(5);
        assert_eq!(reduce_generic(over, &N)[0], 5);
    }
}
