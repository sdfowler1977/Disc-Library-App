//! Pure-Rust RFC 6716 (CELT) and RFC 7845 (Ogg Opus) audio encoder and decoder.
//!
//! Encodes fullband (48 kHz, 20 ms CELT) Opus bitstreams wrapped in RFC 7845
//! `OpusHead` + `OpusTags` (empty vendor string, zero provenance) inside
//! RFC 3533 Ogg pages, supporting 1 to 8 channels (mapping families 0 and 1)
//! and multi-track logical bitstreams. Decodes CELT Opus frames (2.5/5/10/20 ms,
//! NB/WB/SWB/FB, single and multi-stream, Ogg Opus and Matroska `A_OPUS`).

use std::f64::consts::PI;

use super::ogg::{demux_ogg, write_packet_pages};
use super::opus_tables::{
    BAND_ALLOCATION, BETA_COEF, BETA_INTRA, CACHE_BITS50, CACHE_CAPS50, CACHE_INDEX50, EBANDS_5MS,
    E_MEANS, E_PROB_MODEL, LOG2_FRAC_TABLE, LOG_N400, PRED_COEF, SMALL_ENERGY_ICDF, SPREAD_ICDF,
    TAPSET_ICDF, TF_SELECT_TABLE, TRIM_ICDF, WINDOW120,
};
use super::{normalize_language_code, resample_f32, PcmTrack};

const BITRES: i32 = 3;
const NB_EBANDS: usize = 21;
const SHORT_MDCT_SIZE: usize = 120;
const OVERLAP: usize = 120;
const MAX_LM: usize = 3;
const MAX_FINE_BITS: i32 = 8;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const ALLOC_STEPS: usize = 6;
const NB_ALLOC_VECTORS: usize = 11;
const CELT_SIG_SCALE: f64 = 32768.0;
const PREEMPH_A: f64 = 0.85000610;
const PRE_SKIP: u16 = 120;

const SPREAD_NONE: i32 = 0;
const SPREAD_NORMAL: i32 = 2;
const SPREAD_AGGRESSIVE: i32 = 3;

// ---------------------------------------------------------------------------
// RFC 6716 Range Coder (ec_enc / ec_dec)
// ---------------------------------------------------------------------------

const EC_SYM_BITS: u32 = 8;
const EC_CODE_BITS: u32 = 32;
const EC_SYM_MAX: u32 = (1u32 << EC_SYM_BITS) - 1;
const EC_CODE_SHIFT: u32 = EC_CODE_BITS - EC_SYM_BITS - 1; // 23
const EC_CODE_TOP: u32 = 1u32 << (EC_CODE_BITS - 1); // 0x8000_0000
const EC_CODE_BOT: u32 = EC_CODE_TOP >> EC_SYM_BITS; // 0x0080_0000
const EC_CODE_EXTRA: u32 = (EC_CODE_BITS - 2) % EC_SYM_BITS + 1; // 7
const EC_UINT_BITS: i32 = 8;
const EC_WINDOW_SIZE: u32 = 32;

#[inline]
fn ec_ilog(v: u32) -> i32 {
    if v == 0 {
        0
    } else {
        (32 - v.leading_zeros()) as i32
    }
}

#[inline]
fn isqrt32(mut val: u32) -> u32 {
    let mut g = 0u32;
    let mut bshift = (ec_ilog(val) - 1) >> 1;
    if bshift < 0 {
        return 0;
    }
    let mut b = 1u32 << (bshift as u32);
    loop {
        let t = ((g << 1) + b) << (bshift as u32);
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
        if bshift < 0 {
            break;
        }
    }
    g
}

#[derive(Clone)]
struct EcEnc {
    buf: Vec<u8>,
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    rem: i32,
    ext: u32,
    error: bool,
}

impl EcEnc {
    fn new(size: usize) -> Self {
        Self {
            buf: vec![0u8; size],
            storage: size,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1) as i32,
            rng: EC_CODE_TOP,
            val: 0,
            rem: -1,
            ext: 0,
            error: false,
        }
    }

    fn write_byte(&mut self, value: u32) {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return;
        }
        self.buf[self.offs] = (value & 0xFF) as u8;
        self.offs += 1;
    }

    fn write_byte_at_end(&mut self, value: u32) {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return;
        }
        self.end_offs += 1;
        let idx = self.storage - self.end_offs;
        self.buf[idx] = (value & 0xFF) as u8;
    }

    fn carry_out(&mut self, c: i32) {
        if c != EC_SYM_MAX as i32 {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 {
                let b = (self.rem + carry) as u32;
                self.write_byte(b);
            }
            if self.ext > 0 {
                let sym = ((EC_SYM_MAX as i32 + carry) as u32) & EC_SYM_MAX;
                while self.ext > 0 {
                    self.write_byte(sym);
                    self.ext -= 1;
                }
            }
            self.rem = c & (EC_SYM_MAX as i32);
        } else {
            self.ext += 1;
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS as i32;
        }
    }

    fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r.wrapping_mul(ft - fl));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng -= r.wrapping_mul(ft - fh);
        }
        self.normalize();
    }

    fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        if fl > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng - r.wrapping_mul((1u32 << bits) - fl));
            self.rng = r.wrapping_mul(fh - fl);
        } else {
            self.rng -= r.wrapping_mul((1u32 << bits) - fh);
        }
        self.normalize();
    }

    fn enc_bit_logp(&mut self, val: i32, logp: u32) {
        let mut r = self.rng;
        let l = self.val;
        let s = r >> logp;
        r -= s;
        if val != 0 {
            self.val = l.wrapping_add(r);
        }
        self.rng = if val != 0 { s } else { r };
        self.normalize();
    }

    fn enc_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            self.val = self
                .val
                .wrapping_add(self.rng - r.wrapping_mul(u32::from(icdf[s - 1])));
            self.rng = r.wrapping_mul(u32::from(icdf[s - 1] - icdf[s]));
        } else {
            self.rng -= r.wrapping_mul(u32::from(icdf[s]));
        }
        self.normalize();
    }

    fn enc_bits(&mut self, fl: u32, bits: u32) {
        if bits == 0 {
            return;
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        if used + bits > EC_WINDOW_SIZE {
            while used >= EC_SYM_BITS {
                self.write_byte_at_end(window & EC_SYM_MAX);
                window >>= EC_SYM_BITS;
                used -= EC_SYM_BITS;
            }
        }
        window |= fl << used;
        used += bits;
        self.end_window = window;
        self.nend_bits = used;
        self.nbits_total += bits as i32;
    }

    fn enc_uint(&mut self, fl: u32, mut ft: u32) {
        if ft <= 1 {
            return;
        }
        ft -= 1;
        let mut ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            let ftu = (ft >> (ftb as u32)) + 1;
            let flu = fl >> (ftb as u32);
            self.encode(flu, flu + 1, ftu);
            self.enc_bits(fl & ((1u32 << (ftb as u32)) - 1), ftb as u32);
        } else {
            self.encode(fl, fl + 1, ft + 1);
        }
    }

    fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    fn tell_frac(&self) -> i32 {
        let nbits = self.nbits_total << BITRES;
        let mut l = ec_ilog(self.rng);
        let mut r = self.rng >> ((l - 16).max(0) as u32);
        for _ in 0..BITRES {
            r = (r.wrapping_mul(r)) >> 15;
            let b = (r >> 16) as i32;
            l = (l << 1) | b;
            r >>= b as u32;
        }
        nbits - l
    }

    fn done(mut self) -> Vec<u8> {
        let mut l = EC_CODE_BITS as i32 - ec_ilog(self.rng);
        let mut msk = (EC_CODE_TOP - 1) >> (l as u32);
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS as i32;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS {
            self.write_byte_at_end(window & EC_SYM_MAX);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        if !self.error {
            let clear_end = self.storage.saturating_sub(self.end_offs);
            if self.offs < clear_end {
                for b in &mut self.buf[self.offs..clear_end] {
                    *b = 0;
                }
            }
            if used > 0 && self.end_offs < self.storage {
                let neg_l = -l;
                if self.offs + self.end_offs >= self.storage && neg_l < used as i32 {
                    window &= (1u32 << (neg_l.max(0) as u32)) - 1;
                }
                let idx = self.storage - self.end_offs - 1;
                self.buf[idx] |= (window & 0xFF) as u8;
            }
        }
        self.buf
    }
}

struct EcDec<'a> {
    buf: &'a [u8],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: u32,
    nbits_total: i32,
    rng: u32,
    val: u32,
    rem: u32,
    ext: u32,
    error: bool,
}

impl<'a> EcDec<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: (EC_CODE_BITS + 1) as i32
                - (((EC_CODE_BITS - EC_CODE_EXTRA) / EC_SYM_BITS) * EC_SYM_BITS) as i32,
            rng: 1u32 << EC_CODE_EXTRA,
            val: 0,
            rem: 0,
            ext: 0,
            error: false,
        };
        dec.rem = dec.read_byte();
        dec.val = dec.rng - 1 - (dec.rem >> (EC_SYM_BITS - EC_CODE_EXTRA));
        dec.normalize();
        dec
    }

    fn read_byte(&mut self) -> u32 {
        if self.offs < self.storage {
            let b = u32::from(self.buf[self.offs]);
            self.offs += 1;
            b
        } else {
            0
        }
    }

    fn read_byte_from_end(&mut self) -> u32 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            u32::from(self.buf[self.storage - self.end_offs])
        } else {
            0
        }
    }

    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS as i32;
            self.rng <<= EC_SYM_BITS;
            let mut sym = self.rem;
            self.rem = self.read_byte();
            sym = ((sym << EC_SYM_BITS) | self.rem) >> (EC_SYM_BITS - EC_CODE_EXTRA);
            self.val =
                ((self.val << EC_SYM_BITS).wrapping_add(EC_SYM_MAX & !sym)) & (EC_CODE_TOP - 1);
        }
    }

    fn decode(&mut self, ft: u32) -> u32 {
        self.ext = self.rng / ft;
        let s = self.val / self.ext;
        ft - (s + 1).min(ft)
    }

    fn decode_bin(&mut self, bits: u32) -> u32 {
        self.ext = self.rng >> bits;
        let s = self.val / self.ext;
        (1u32 << bits) - (s + 1).min(1u32 << bits)
    }

    fn update(&mut self, fl: u32, fh: u32, ft: u32) {
        let s = self.ext.wrapping_mul(ft - fh);
        self.val = self.val.wrapping_sub(s);
        self.rng = if fl > 0 {
            self.ext.wrapping_mul(fh - fl)
        } else {
            self.rng.wrapping_sub(s)
        };
        self.normalize();
    }

    fn dec_bit_logp(&mut self, logp: u32) -> i32 {
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = d < s;
        if !ret {
            self.val = d - s;
        }
        self.rng = if ret { s } else { r - s };
        self.normalize();
        if ret {
            1
        } else {
            0
        }
    }

    fn dec_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let mut s = self.rng;
        let d = self.val;
        let r = s >> ftb;
        let mut idx = 0usize;
        let mut t;
        loop {
            t = s;
            s = r.wrapping_mul(u32::from(icdf[idx]));
            if d >= s {
                break;
            }
            idx += 1;
            if idx >= icdf.len() {
                idx = icdf.len() - 1;
                break;
            }
        }
        self.val = d - s;
        self.rng = t - s;
        self.normalize();
        idx
    }

    fn dec_bits(&mut self, bits: u32) -> u32 {
        if bits == 0 {
            return 0;
        }
        let mut window = self.end_window;
        let mut available = self.nend_bits;
        if available < bits {
            while available <= EC_WINDOW_SIZE - EC_SYM_BITS {
                window |= self.read_byte_from_end() << available;
                available += EC_SYM_BITS;
            }
        }
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let ret = window & mask;
        window >>= bits;
        available = available.saturating_sub(bits);
        self.end_window = window;
        self.nend_bits = available;
        self.nbits_total += bits as i32;
        ret
    }

    fn dec_uint(&mut self, mut ft: u32) -> u32 {
        if ft <= 1 {
            return 0;
        }
        ft -= 1;
        let mut ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            ftb -= EC_UINT_BITS;
            let ftu = (ft >> (ftb as u32)) + 1;
            let s = self.decode(ftu);
            self.update(s, s + 1, ftu);
            let t = (s << (ftb as u32)) | self.dec_bits(ftb as u32);
            if t <= ft {
                t
            } else {
                self.error = true;
                ft
            }
        } else {
            let ftu = ft + 1;
            let s = self.decode(ftu);
            self.update(s, s + 1, ftu);
            s
        }
    }

    fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    fn tell_frac(&self) -> i32 {
        let nbits = self.nbits_total << BITRES;
        let mut l = ec_ilog(self.rng);
        let mut r = self.rng >> ((l - 16).max(0) as u32);
        for _ in 0..BITRES {
            r = (r.wrapping_mul(r)) >> 15;
            let b = (r >> 16) as i32;
            l = (l << 1) | b;
            r >>= b as u32;
        }
        nbits - l
    }
}

/// Shared encoder/decoder entropy context so allocation and band quantization
/// execute identical bitstream transitions in both directions.
enum EcCtx<'a, 'b> {
    Enc(&'a mut EcEnc),
    Dec(&'a mut EcDec<'b>),
}

impl<'a, 'b> EcCtx<'a, 'b> {
    fn is_enc(&self) -> bool {
        matches!(self, Self::Enc(_))
    }

    fn tell_frac(&self) -> i32 {
        match self {
            Self::Enc(e) => e.tell_frac(),
            Self::Dec(d) => d.tell_frac(),
        }
    }
}

// ---------------------------------------------------------------------------
// Laplace Coding (RFC 6716 Section 4.3.2)
// ---------------------------------------------------------------------------

const LAPLACE_MINP: u32 = 1;
const LAPLACE_NMIN: u32 = 16;

fn ec_laplace_get_freq1(fs0: u32, decay: i32) -> u32 {
    let ft = 32768 - LAPLACE_MINP * (2 * LAPLACE_NMIN) - fs0;
    (ft * (16384 - decay) as u32) >> 15
}

fn ec_laplace_encode(enc: &mut EcEnc, value: &mut i32, mut fs: u32, decay: i32) {
    let mut val = *value;
    let mut fl = 0u32;
    if val != 0 {
        let s = if val < 0 { -1i32 } else { 0i32 };
        val = (val + s) ^ s;
        fl = fs;
        fs = ec_laplace_get_freq1(fs, decay);
        let mut i = 1i32;
        while fs > 0 && i < val {
            fs *= 2;
            fl += fs + 2 * LAPLACE_MINP;
            fs = ((fs as i64 * i64::from(decay)) >> 15) as u32;
            i += 1;
        }
        if fs == 0 {
            let ndi_max = (((32768 - fl) as i32) - s) >> 1;
            let di = (val - i).min(ndi_max - 1).max(0);
            fl += ((2 * di + 1 + s) as u32) * LAPLACE_MINP;
            fs = LAPLACE_MINP.min(32768 - fl);
            *value = (i + di + s) ^ s;
        } else {
            fs += LAPLACE_MINP;
            fl += fs & ((!s) as u32);
        }
    }
    enc.encode_bin(fl, fl + fs, 15);
}

fn ec_laplace_decode(dec: &mut EcDec<'_>, mut fs: u32, decay: i32) -> i32 {
    let mut val = 0i32;
    let fm = dec.decode_bin(15);
    let mut fl = 0u32;
    if fm >= fs {
        val += 1;
        fl = fs;
        fs = ec_laplace_get_freq1(fs, decay) + LAPLACE_MINP;
        while fs > LAPLACE_MINP && fm >= fl + 2 * fs {
            fs *= 2;
            fl += fs;
            fs = (((fs - 2 * LAPLACE_MINP) as i64 * i64::from(decay)) >> 15) as u32;
            fs += LAPLACE_MINP;
            val += 1;
        }
        if fs <= LAPLACE_MINP {
            let di = (fm - fl) >> 1;
            val += di as i32;
            fl += 2 * di * LAPLACE_MINP;
        }
        if fm < fl + fs {
            val = -val;
        } else {
            fl += fs;
        }
    }
    dec.update(fl, (fl + fs).min(32768), 32768);
    val
}

// ---------------------------------------------------------------------------
// CWRS Pyramid Vector Quantizer Indexing (RFC 6716 Section 4.3.4.2)
// ---------------------------------------------------------------------------

fn unext(ui: &mut [u32], len: usize, mut ui0: u32) {
    for j in 1..len {
        let ui1 = ui[j].wrapping_add(ui[j - 1]).wrapping_add(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
    }
    ui[len - 1] = ui0;
}

fn uprev(ui: &mut [u32], n: usize, mut ui0: u32) {
    for j in 1..n {
        let ui1 = ui[j].wrapping_sub(ui[j - 1]).wrapping_sub(ui0);
        ui[j - 1] = ui0;
        ui0 = ui1;
    }
    ui[n - 1] = ui0;
}

fn ncwrs_urow(n: usize, k: usize, u: &mut [u32]) -> u32 {
    let len = k + 2;
    u[0] = 0;
    u[1] = 1;
    for j in 2..len {
        u[j] = ((j as u32) << 1) - 1;
    }
    for _ in 2..n {
        unext(&mut u[1..], k + 1, 1);
    }
    u[k].wrapping_add(u[k + 1])
}

fn icwrs(n: usize, k_total: usize, y: &[i32]) -> (u32, u32) {
    if n == 1 {
        return (if y[0] < 0 { 1 } else { 0 }, 2);
    }
    let mut u = vec![0u32; k_total + 2];
    for idx in 1..=k_total + 1 {
        u[idx] = ((idx as u32) << 1) - 1;
    }
    let mut k = y[n - 1].unsigned_abs() as usize;
    let mut i = if y[n - 1] < 0 { 1u32 } else { 0u32 };
    let mut j = n - 2;
    i = i.wrapping_add(u[k]);
    k += y[j].unsigned_abs() as usize;
    if y[j] < 0 {
        i = i.wrapping_add(u[k + 1]);
    }
    while j > 0 {
        j -= 1;
        unext(&mut u, k_total + 2, 0);
        i = i.wrapping_add(u[k]);
        k += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            i = i.wrapping_add(u[k + 1]);
        }
    }
    let nc = u[k].wrapping_add(u[k + 1]);
    (i, nc)
}

fn cwrsi(n: usize, mut k: usize, mut i: u32, y: &mut [i32], u: &mut [u32]) {
    for j in 0..n {
        let mut p = u[k + 1];
        let neg = i >= p;
        if neg {
            i = i.wrapping_sub(p);
        }
        let mut yj = k as i32;
        p = u[k];
        while p > i {
            k -= 1;
            p = u[k];
        }
        i = i.wrapping_sub(p);
        yj -= k as i32;
        y[j] = if neg { -yj } else { yj };
        uprev(u, k + 2, 0);
    }
}

fn encode_pulses(y: &[i32], n: usize, k: usize, enc: &mut EcEnc) {
    let (idx, nc) = icwrs(n, k, y);
    enc.enc_uint(idx, nc);
}

fn decode_pulses(y: &mut [i32], n: usize, k: usize, dec: &mut EcDec<'_>) {
    if n == 1 {
        let sign = dec.dec_uint(2);
        y[0] = if sign != 0 { -(k as i32) } else { k as i32 };
        return;
    }
    let mut u = vec![0u32; k + 2];
    let nc = ncwrs_urow(n, k, &mut u);
    let idx = dec.dec_uint(nc);
    cwrsi(n, k, idx, y, &mut u);
}

// ---------------------------------------------------------------------------
// Pulse Rate Tables & Allocation (RFC 6716 Section 4.3.3)
// ---------------------------------------------------------------------------

#[inline]
fn get_pulses(i: i32) -> i32 {
    if i < 8 {
        i
    } else {
        (8 + (i & 7)) << ((i >> 3) - 1)
    }
}

fn bits2pulses(band: usize, lm: i32, bits: i32) -> i32 {
    let idx = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + band];
    if idx < 0 {
        return 0;
    }
    let cache = &CACHE_BITS50[idx as usize..];
    let mut lo = 0usize;
    let mut hi = usize::from(cache[0]);
    let target = bits - 1;
    for _ in 0..6 {
        let mid = (lo + hi + 1) >> 1;
        if i32::from(cache[mid]) >= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_val = if lo == 0 { -1 } else { i32::from(cache[lo]) };
    if target - lo_val <= i32::from(cache[hi]) - target {
        lo as i32
    } else {
        hi as i32
    }
}

fn pulses2bits(band: usize, lm: i32, pulses: i32) -> i32 {
    if pulses == 0 {
        return 0;
    }
    let idx = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + band];
    if idx < 0 {
        return 0;
    }
    i32::from(CACHE_BITS50[idx as usize + pulses as usize]) + 1
}

fn init_caps(cap: &mut [i32; NB_EBANDS], lm: usize, c: usize) {
    for i in 0..NB_EBANDS {
        let n = (EBANDS_5MS[i + 1] - EBANDS_5MS[i]) << lm;
        let raw = i32::from(CACHE_CAPS50[NB_EBANDS * (2 * lm + c - 1) + i]) + 64;
        cap[i] = (raw * (c as i32) * (n as i32)) >> 2;
    }
}

#[allow(clippy::too_many_arguments)]
fn interp_bits2pulses(
    start: usize,
    end: usize,
    skip_start: usize,
    bits1: &[i32; NB_EBANDS],
    bits2: &[i32; NB_EBANDS],
    thresh: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    mut total: i32,
    out_balance: &mut i32,
    skip_rsv: i32,
    intensity: &mut usize,
    mut intensity_rsv: i32,
    dual_stereo: &mut bool,
    mut dual_stereo_rsv: i32,
    bits: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    c: usize,
    lm: usize,
    ec: &mut EcCtx<'_, '_>,
    prev: usize,
) -> usize {
    let alloc_floor = (c as i32) << BITRES;
    let stereo = usize::from(c > 1);
    let log_m = (lm as i32) << BITRES;

    let mut lo = 0i32;
    let mut hi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (lo + hi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            hi = mid;
        } else {
            lo = mid;
        }
    }

    let mut psum = 0i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((lo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        bits[j] = tmp;
        psum += tmp;
    }

    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = (EBANDS_5MS[coded_bands] - EBANDS_5MS[start]) as i32;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - (EBANDS_5MS[j] - EBANDS_5MS[start]) as i32).max(0);
        let band_width = (EBANDS_5MS[coded_bands] - EBANDS_5MS[j]) as i32;
        let mut band_bits = bits[j] + percoeff * band_width + rem;
        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            let stop = match ec {
                EcCtx::Enc(e) => {
                    let threshold =
                        ((if j < prev { 7 } else { 9 } * band_width) << lm << BITRES) >> 4;
                    if band_bits > threshold {
                        e.enc_bit_logp(1, 1);
                        true
                    } else {
                        e.enc_bit_logp(0, 1);
                        false
                    }
                }
                EcCtx::Dec(d) => d.dec_bit_logp(1) != 0,
            };
            if stop {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= bits[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start];
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            bits[j] = alloc_floor;
        } else {
            bits[j] = 0;
        }
        coded_bands -= 1;
    }

    if intensity_rsv > 0 {
        match ec {
            EcCtx::Enc(e) => {
                *intensity = (*intensity).min(coded_bands).max(start);
                e.enc_uint(
                    (*intensity - start) as u32,
                    (coded_bands + 1 - start) as u32,
                );
            }
            EcCtx::Dec(d) => {
                *intensity = start + d.dec_uint((coded_bands + 1 - start) as u32) as usize;
            }
        }
    } else {
        *intensity = 0;
    }

    if *intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        match ec {
            EcCtx::Enc(e) => e.enc_bit_logp(i32::from(*dual_stereo), 1),
            EcCtx::Dec(d) => *dual_stereo = d.dec_bit_logp(1) != 0,
        }
    } else {
        *dual_stereo = false;
    }

    let mut left = total - psum;
    let span = (EBANDS_5MS[coded_bands] - EBANDS_5MS[start]) as i32;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in start..coded_bands {
        bits[j] += percoeff * (EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32;
    }
    for j in start..coded_bands {
        let tmp = left.min((EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32);
        bits[j] += tmp;
        left -= tmp;
    }

    let mut balance = 0i32;
    for j in start..coded_bands {
        let n0 = (EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32;
        let n = n0 << lm;
        bits[j] += balance;
        let mut excess;
        if n > 1 {
            excess = (bits[j] - cap[j]).max(0);
            bits[j] -= excess;
            let den =
                (c as i32) * n + i32::from(c == 2 && n > 2 && !*dual_stereo && j < *intensity);
            let nc_log_n = den * (LOG_N400[j] + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if bits[j] + offset < (den * 2) << BITRES {
                offset += nc_log_n >> 2;
            } else if bits[j] + offset < (den * 3) << BITRES {
                offset += nc_log_n >> 3;
            }
            ebits[j] = ((bits[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if (c as i32) * ebits[j] > (bits[j] >> BITRES) {
                ebits[j] = bits[j] >> stereo >> BITRES;
            }
            ebits[j] = ebits[j].min(MAX_FINE_BITS);
            fine_priority[j] = i32::from(ebits[j] * (den << BITRES) >= bits[j] + offset);
            bits[j] -= (c as i32) * ebits[j] << BITRES;
        } else {
            excess = (bits[j] - ((c as i32) << BITRES)).max(0);
            bits[j] -= excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }
        if excess > 0 {
            let extra_fine = (excess >> (stereo as i32 + BITRES)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * (c as i32)) << BITRES;
            fine_priority[j] = i32::from(extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    *out_balance = balance;

    for j in coded_bands..end {
        ebits[j] = bits[j] >> stereo >> BITRES;
        bits[j] = 0;
        fine_priority[j] = i32::from(ebits[j] < 1);
    }
    coded_bands
}

#[allow(clippy::too_many_arguments)]
fn compute_allocation(
    start: usize,
    end: usize,
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    intensity: &mut usize,
    dual_stereo: &mut bool,
    mut total: i32,
    balance: &mut i32,
    pulses: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    c: usize,
    lm: usize,
    ec: &mut EcCtx<'_, '_>,
    prev: usize,
) -> usize {
    total = total.max(0);
    let mut skip_start = start;
    let skip_rsv = if total >= (1 << BITRES) {
        1 << BITRES
    } else {
        0
    };
    total -= skip_rsv;

    let mut intensity_rsv = 0i32;
    let mut dual_stereo_rsv = 0i32;
    if c == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start];
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1 << BITRES) {
                1 << BITRES
            } else {
                0
            };
            total -= dual_stereo_rsv;
        }
    }

    let mut bits1 = [0i32; NB_EBANDS];
    let mut bits2 = [0i32; NB_EBANDS];
    let mut thresh = [0i32; NB_EBANDS];
    let mut trim_offset = [0i32; NB_EBANDS];

    for j in start..end {
        let width = (EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32;
        thresh[j] = ((c as i32) << BITRES).max((3 * width << lm << BITRES) >> 4);
        trim_offset[j] = ((c as i32)
            * width
            * (alloc_trim - 5 - lm as i32)
            * ((end - j - 1) as i32)
            * (1 << (lm as i32 + BITRES)))
            >> 6;
        if (width << lm) == 1 {
            trim_offset[j] -= (c as i32) << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = (NB_ALLOC_VECTORS - 1) as i32;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n = (EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32;
            let mut bitsj =
                ((c as i32) * n * BAND_ALLOCATION[mid as usize * NB_EBANDS + j] << lm) >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= ((c as i32) << BITRES) {
                psum += (c as i32) << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_idx = lo as usize;
    let lo_idx = (lo - 1) as usize;

    for j in start..end {
        let n = (EBANDS_5MS[j + 1] - EBANDS_5MS[j]) as i32;
        let mut bits1j = ((c as i32) * n * BAND_ALLOCATION[lo_idx * NB_EBANDS + j] << lm) >> 2;
        let mut bits2j = if hi_idx >= NB_ALLOC_VECTORS {
            cap[j]
        } else {
            ((c as i32) * n * BAND_ALLOCATION[hi_idx * NB_EBANDS + j] << lm) >> 2
        };
        if bits1j > 0 {
            bits1j = (bits1j + trim_offset[j]).max(0);
        }
        if bits2j > 0 {
            bits2j = (bits2j + trim_offset[j]).max(0);
        }
        if lo_idx > 0 {
            bits1j += offsets[j];
        }
        bits2j += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits2j = (bits2j - bits1j).max(0);
        bits1[j] = bits1j;
        bits2[j] = bits2j;
    }

    interp_bits2pulses(
        start,
        end,
        skip_start,
        &bits1,
        &bits2,
        &thresh,
        cap,
        total,
        balance,
        skip_rsv,
        intensity,
        intensity_rsv,
        dual_stereo,
        dual_stereo_rsv,
        pulses,
        ebits,
        fine_priority,
        c,
        lm,
        ec,
        prev,
    )
}

// ---------------------------------------------------------------------------
// Band Energy Quantization (RFC 6716 Section 4.3.2)
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn quant_coarse_energy(
    start: usize,
    end: usize,
    e_bands: &[f64],
    old_e_bands: &mut [f64],
    budget: i32,
    error: &mut [f64],
    enc: &mut EcEnc,
    c: usize,
    lm: usize,
    nb_available_bytes: usize,
    intra: bool,
) {
    let tell = enc.tell();
    let intra_flag = if tell + 3 <= budget {
        enc.enc_bit_logp(i32::from(intra), 3);
        intra
    } else {
        false
    };
    let (coef, beta) = if intra_flag {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let prob_base = (lm * 2 + usize::from(intra_flag)) * 42;
    let max_decay = (0.125 * nb_available_bytes as f64).min(16.0);
    let mut prev = [0.0f64; 2];

    for i in start..end {
        for ch in 0..c {
            let idx = i + ch * NB_EBANDS;
            let x = e_bands[idx];
            let old_e = old_e_bands[idx].max(-9.0);
            let f = x - coef * old_e - prev[ch];
            let mut qi = (f + 0.5).floor() as i32;
            let decay_bound = old_e_bands[idx].max(-28.0) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let tell_now = enc.tell();
            let bits_left = budget - tell_now - 3 * (c as i32) * ((end - i) as i32);
            if i != start && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell_now >= 15 {
                let pi = prob_base + 2 * i.min(20);
                ec_laplace_encode(
                    enc,
                    &mut qi,
                    u32::from(E_PROB_MODEL[pi]) << 7,
                    i32::from(E_PROB_MODEL[pi + 1]) << 6,
                );
            } else if budget - tell_now >= 2 {
                qi = qi.clamp(-1, 1);
                let sym = ((2 * qi) ^ -i32::from(qi < 0)) as usize;
                enc.enc_icdf(sym, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell_now >= 1 {
                qi = qi.min(0);
                enc.enc_bit_logp(-qi, 1);
            } else {
                qi = -1;
            }
            let q = f64::from(qi);
            error[idx] = f - q;
            old_e_bands[idx] = coef * old_e + prev[ch] + q;
            prev[ch] = prev[ch] + q - beta * q;
        }
    }
}

fn unquant_coarse_energy(
    start: usize,
    end: usize,
    old_e_bands: &mut [f64],
    intra: bool,
    dec: &mut EcDec<'_>,
    c: usize,
    lm: usize,
) {
    let prob_base = (lm * 2 + usize::from(intra)) * 42;
    let (coef, beta) = if intra {
        (0.0, BETA_INTRA)
    } else {
        (PRED_COEF[lm], BETA_COEF[lm])
    };
    let budget = (dec.storage * 8) as i32;
    let mut prev = [0.0f64; 2];

    for i in start..end {
        for ch in 0..c {
            let idx = i + ch * NB_EBANDS;
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = prob_base + 2 * i.min(20);
                ec_laplace_decode(
                    dec,
                    u32::from(E_PROB_MODEL[pi]) << 7,
                    i32::from(E_PROB_MODEL[pi + 1]) << 6,
                )
            } else if budget - tell >= 2 {
                let sym = dec.dec_icdf(&SMALL_ENERGY_ICDF, 2) as i32;
                (sym >> 1) ^ -(sym & 1)
            } else if budget - tell >= 1 {
                -dec.dec_bit_logp(1)
            } else {
                -1
            };
            let q = f64::from(qi);
            let old_e = old_e_bands[idx].max(-9.0);
            old_e_bands[idx] = coef * old_e + prev[ch] + q;
            prev[ch] = prev[ch] + q - beta * q;
        }
    }
}

fn quant_fine_energy(
    start: usize,
    end: usize,
    old_e_bands: &mut [f64],
    error: &mut [f64],
    fine_quant: &[i32; NB_EBANDS],
    enc: &mut EcEnc,
    c: usize,
) {
    for i in start..end {
        let fq = fine_quant[i];
        if fq <= 0 {
            continue;
        }
        let frac = 1i32 << fq;
        for ch in 0..c {
            let idx = i + ch * NB_EBANDS;
            let q2 = (((error[idx] + 0.5) * f64::from(frac)).floor() as i32).clamp(0, frac - 1);
            enc.enc_bits(q2 as u32, fq as u32);
            let offset = (f64::from(q2) + 0.5) * f64::from(1i32 << (14 - fq)) / 16384.0 - 0.5;
            old_e_bands[idx] += offset;
            error[idx] -= offset;
        }
    }
}

fn unquant_fine_energy(
    start: usize,
    end: usize,
    old_e_bands: &mut [f64],
    fine_quant: &[i32; NB_EBANDS],
    dec: &mut EcDec<'_>,
    c: usize,
) {
    for i in start..end {
        let fq = fine_quant[i];
        if fq <= 0 {
            continue;
        }
        for ch in 0..c {
            let idx = i + ch * NB_EBANDS;
            let q2 = dec.dec_bits(fq as u32) as i32;
            let offset = (f64::from(q2) + 0.5) * f64::from(1i32 << (14 - fq)) / 16384.0 - 0.5;
            old_e_bands[idx] += offset;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_energy_finalise(
    start: usize,
    end: usize,
    old_e_bands: &mut [f64],
    error: &[f64],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    enc: &mut EcEnc,
    c: usize,
) {
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c as i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for ch in 0..c {
                let idx = i + ch * NB_EBANDS;
                let q2 = i32::from(error[idx] >= 0.0);
                enc.enc_bits(q2 as u32, 1);
                let offset =
                    (f64::from(q2) - 0.5) * f64::from(1i32 << (14 - fine_quant[i] - 1)) / 16384.0;
                old_e_bands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn unquant_energy_finalise(
    start: usize,
    end: usize,
    old_e_bands: &mut [f64],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    dec: &mut EcDec<'_>,
    c: usize,
) {
    for prio in 0..2 {
        for i in start..end {
            if bits_left < c as i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for ch in 0..c {
                let idx = i + ch * NB_EBANDS;
                let q2 = dec.dec_bits(1) as i32;
                let offset =
                    (f64::from(q2) - 0.5) * f64::from(1i32 << (14 - fine_quant[i] - 1)) / 16384.0;
                old_e_bands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

fn log2_amp(start: usize, end: usize, e_bands: &mut [f64], old_e_bands: &[f64], c: usize) {
    for ch in 0..c {
        let base = ch * NB_EBANDS;
        for i in 0..start {
            e_bands[base + i] = 0.0;
        }
        for i in start..end {
            let lg = old_e_bands[base + i] + f64::from(E_MEANS[i]) / 16.0;
            e_bands[base + i] = 2.0f64.powf(lg);
        }
        for i in end..NB_EBANDS {
            e_bands[base + i] = 0.0;
        }
    }
}

fn amp2_log2(eff_end: usize, end: usize, band_e: &[f64], band_log_e: &mut [f64], c: usize) {
    for ch in 0..c {
        let base = ch * NB_EBANDS;
        for i in 0..eff_end {
            band_log_e[base + i] =
                band_e[base + i].max(1e-27).log2() - f64::from(E_MEANS[i]) / 16.0;
        }
        for i in eff_end..end {
            band_log_e[base + i] = -14.0;
        }
    }
}

// ---------------------------------------------------------------------------
// PVQ / Band Shape Quantization (RFC 6716 Section 4.3.4)
// ---------------------------------------------------------------------------

#[inline]
fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

#[inline]
fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + a * b) >> 15
}

fn bitexact_cos(x: i32) -> i32 {
    let tmp = (4096 + x * x) >> 13;
    let x2 = tmp;
    let r = (32767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    1 + r
}

fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ec_ilog(icos as u32);
    let ls = ec_ilog(isin as u32);
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    ((ls - lc) << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = 2 * n as i32 - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < (1 << BITRES >> 1) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 7) as usize] >> (14 - (qb >> BITRES));
        ((qn + 1) >> 1) << 1
    }
}

fn exp_rotation1(x: &mut [f64], len: usize, stride: usize, c: f64, s: f64) {
    if len <= stride {
        return;
    }
    for i in 0..(len - stride) {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 - s * x2;
    }
    if len >= 2 * stride + 1 {
        for i in (0..=(len - 2 * stride - 1)).rev() {
            let x1 = x[i];
            let x2 = x[i + stride];
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 - s * x2;
        }
    }
}

fn exp_rotation(x: &mut [f64], len: usize, dir: i32, stride: usize, k: usize, spread: i32) {
    const SPREAD_FACTOR: [usize; 3] = [15, 10, 5];
    if 2 * k >= len || spread == SPREAD_NONE {
        return;
    }
    let factor = SPREAD_FACTOR[(spread - 1).clamp(0, 2) as usize];
    let gain = (len as f64) / ((len + factor * k) as f64);
    let theta = 0.5 * gain * gain;
    let c = (0.5 * PI * theta).cos();
    let s = (0.5 * PI * theta).sin();

    let mut stride2 = 0usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let sub_len = len / stride;
    for i in 0..stride {
        let slice = &mut x[i * sub_len..(i + 1) * sub_len];
        if dir < 0 {
            if stride2 != 0 {
                exp_rotation1(slice, sub_len, stride2, s, c);
            }
            exp_rotation1(slice, sub_len, 1, c, s);
        } else {
            exp_rotation1(slice, sub_len, 1, c, -s);
            if stride2 != 0 {
                exp_rotation1(slice, sub_len, stride2, s, -c);
            }
        }
    }
}

fn normalise_residual(iy: &[i32], x: &mut [f64], ryy: f64, gain: f64) {
    let g = if ryy > 0.0 { gain / ryy.sqrt() } else { 0.0 };
    for (dst, &val) in x.iter_mut().zip(iy.iter()) {
        *dst = g * f64::from(val);
    }
}

fn renormalise_vector(x: &mut [f64], gain: f64) {
    let e: f64 = 1e-15 + x.iter().map(|&v| v * v).sum::<f64>();
    let g = gain / e.sqrt();
    for v in x.iter_mut() {
        *v *= g;
    }
}

fn extract_collapse_mask(iy: &[i32], n: usize, b: usize) -> u32 {
    if b <= 1 {
        return 1;
    }
    let n0 = n / b;
    let mut mask = 0u32;
    for i in 0..b {
        for j in 0..n0 {
            if iy[i * n0 + j] != 0 {
                mask |= 1u32 << i;
            }
        }
    }
    mask
}

fn alg_quant(
    x: &mut [f64],
    n: usize,
    k: usize,
    spread: i32,
    b: usize,
    enc: &mut EcEnc,
    gain: f64,
) -> u32 {
    exp_rotation(x, n, 1, b, k, spread);
    let mut signx = vec![1.0f64; n];
    let mut iy = vec![0i32; n];
    let mut y = vec![0.0f64; n];
    for j in 0..n {
        if x[j] < 0.0 {
            signx[j] = -1.0;
            x[j] = -x[j];
        }
    }
    let mut xy = 0.0f64;
    let mut yy = 0.0f64;
    let mut pulses_left = k as i32;

    if k > (n >> 1) {
        let mut sum: f64 = x[..n].iter().sum();
        if !(sum > 1e-15 && sum < 64.0) {
            x[0] = 1.0;
            for v in &mut x[1..n] {
                *v = 0.0;
            }
            sum = 1.0;
        }
        let rcp = ((k - 1) as f64) / sum;
        for j in 0..n {
            iy[j] = (rcp * x[j]).floor() as i32;
            y[j] = f64::from(iy[j]);
            yy += y[j] * y[j];
            xy += x[j] * y[j];
            y[j] *= 2.0;
            pulses_left -= iy[j];
        }
    }
    if pulses_left > (n as i32) + 3 {
        let tmp = f64::from(pulses_left);
        yy += tmp * tmp + tmp * y[0];
        iy[0] += pulses_left;
        pulses_left = 0;
    }

    for _ in 0..pulses_left {
        let mut best_id = 0usize;
        let mut best_num = -1e15f64;
        let mut best_den = 0.0f64;
        yy += 1.0;
        for j in 0..n {
            let rxy = xy + x[j];
            let ryy = yy + y[j];
            let rxy2 = rxy * rxy;
            if best_den * rxy2 > ryy * best_num {
                best_den = ryy;
                best_num = rxy2;
                best_id = j;
            }
        }
        xy += x[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    for j in 0..n {
        x[j] *= signx[j];
        if signx[j] < 0.0 {
            iy[j] = -iy[j];
        }
    }
    encode_pulses(&iy, n, k, enc);
    normalise_residual(&iy, x, yy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(&iy, n, b)
}

fn alg_unquant(
    x: &mut [f64],
    n: usize,
    k: usize,
    spread: i32,
    b: usize,
    dec: &mut EcDec<'_>,
    gain: f64,
) -> u32 {
    let mut iy = vec![0i32; n];
    decode_pulses(&mut iy, n, k, dec);
    let ryy: f64 = iy.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    normalise_residual(&iy, x, ryy, gain);
    exp_rotation(x, n, -1, b, k, spread);
    extract_collapse_mask(&iy, n, b)
}

fn stereo_itheta(x: &[f64], y: &[f64], stereo: bool, n: usize) -> i32 {
    let mut e_mid = 1e-15f64;
    let mut e_side = 1e-15f64;
    if stereo {
        for i in 0..n {
            let m = 0.5 * (x[i] + y[i]);
            let s = 0.5 * (x[i] - y[i]);
            e_mid += m * m;
            e_side += s * s;
        }
    } else {
        for i in 0..n {
            e_mid += x[i] * x[i];
            e_side += y[i] * y[i];
        }
    }
    let mid = e_mid.sqrt();
    let side = e_side.sqrt();
    (0.5 + 16384.0 * 0.63662 * side.atan2(mid)).floor() as i32
}

fn stereo_split(x: &mut [f64], y: &mut [f64], n: usize) {
    let c = std::f64::consts::FRAC_1_SQRT_2;
    for j in 0..n {
        let l = c * x[j];
        let r = c * y[j];
        x[j] = l + r;
        y[j] = r - l;
    }
}

fn stereo_merge(x: &mut [f64], y: &mut [f64], mid: f64, n: usize) {
    let mut xp = 0.0f64;
    let mut side = 0.0f64;
    for j in 0..n {
        xp += x[j] * y[j];
        side += y[j] * y[j];
    }
    xp *= mid;
    let el = mid * mid + side - 2.0 * xp;
    let er = mid * mid + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y[..n].copy_from_slice(&x[..n]);
        return;
    }
    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();
    for j in 0..n {
        let l = mid * x[j];
        let r = y[j];
        x[j] = lgain * (l - r);
        y[j] = rgain * (l + r);
    }
}

fn intensity_stereo(x: &mut [f64], y: &[f64], band_e: &[f64], band_id: usize, n: usize) {
    let left = band_e[band_id];
    let right = band_e[band_id + NB_EBANDS];
    let norm = 1e-15 + (1e-15 + left * left + right * right).sqrt();
    let a1 = left / norm;
    let a2 = right / norm;
    for j in 0..n {
        x[j] = a1 * x[j] + a2 * y[j];
    }
}

const ORDERY_TABLE: [usize; 30] = [
    1, 0, 3, 0, 2, 1, 7, 0, 4, 3, 6, 1, 5, 2, 15, 0, 8, 7, 12, 3, 11, 4, 14, 1, 9, 6, 13, 2, 10, 5,
];

fn deinterleave_hadamard(x: &mut [f64], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = vec![0.0f64; n];
    if hadamard && stride >= 2 {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[ordery[i] * n0 + j] = x[j * stride + i];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[i * n0 + j] = x[j * stride + i];
            }
        }
    }
    x[..n].copy_from_slice(&tmp);
}

fn interleave_hadamard(x: &mut [f64], n0: usize, stride: usize, hadamard: bool) {
    let n = n0 * stride;
    let mut tmp = vec![0.0f64; n];
    if hadamard && stride >= 2 {
        let ordery = &ORDERY_TABLE[stride - 2..];
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[ordery[i] * n0 + j];
            }
        }
    } else {
        for i in 0..stride {
            for j in 0..n0 {
                tmp[j * stride + i] = x[i * n0 + j];
            }
        }
    }
    x[..n].copy_from_slice(&tmp);
}

fn haar1(x: &mut [f64], mut n0: usize, stride: usize) {
    n0 >>= 1;
    let c = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..stride {
        for j in 0..n0 {
            let a = c * x[stride * 2 * j + i];
            let b = c * x[stride * (2 * j + 1) + i];
            x[stride * 2 * j + i] = a + b;
            x[stride * (2 * j + 1) + i] = a - b;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band(
    i: usize,
    x: &mut [f64],
    mut y: Option<&mut [f64]>,
    mut n: usize,
    mut b: i32,
    spread: i32,
    mut b_blocks: usize,
    intensity: usize,
    mut tf_change: i32,
    lowband: Option<&[f64]>,
    ec: &mut EcCtx<'_, '_>,
    remaining_bits: &mut i32,
    mut lm: i32,
    mut lowband_out: Option<&mut [f64]>,
    band_e: Option<&[f64]>,
    level: usize,
    seed: &mut u32,
    gain: f64,
    mut fill: u32,
) -> u32 {
    let encode = ec.is_enc();
    let n0 = n;
    let mut n_b = n / b_blocks;
    let mut b0 = b_blocks;
    let long_blocks = b0 == 1;
    let stereo = y.is_some();
    let mut split = stereo;
    let mut time_divide = 0usize;
    let mut recombine = 0usize;
    let mut inv = false;
    let mut mid = 0.0f64;
    let mut cm = 0u32;

    if n == 1 {
        let process_one = |val: &mut f64, ec: &mut EcCtx<'_, '_>, rem: &mut i32, bits: &mut i32| {
            let mut sign = 0u32;
            if *rem >= (1 << BITRES) {
                match ec {
                    EcCtx::Enc(e) => {
                        sign = u32::from(*val < 0.0);
                        e.enc_bits(sign, 1);
                    }
                    EcCtx::Dec(d) => {
                        sign = d.dec_bits(1);
                    }
                }
                *rem -= 1 << BITRES;
                *bits -= 1 << BITRES;
            }
            *val = if sign != 0 { -1.0 } else { 1.0 };
        };
        process_one(&mut x[0], ec, remaining_bits, &mut b);
        if let Some(ref mut y_slice) = y {
            process_one(&mut y_slice[0], ec, remaining_bits, &mut b);
        }
        if let Some(out) = lowband_out {
            out[0] = x[0];
        }
        return 1;
    }

    let mut lb_copy: Vec<f64> = Vec::new();
    let mut n_b0 = n_b;
    if !stereo && level == 0 {
        if tf_change > 0 {
            recombine = tf_change as usize;
        }
        if let Some(lb) = lowband {
            if recombine > 0 || ((n_b & 1) == 0 && tf_change < 0) || b0 > 1 {
                lb_copy = lb[..n].to_vec();
            }
        }
        const BIT_INTERLEAVE: [u32; 16] = [0, 1, 1, 1, 2, 3, 3, 3, 2, 3, 3, 3, 2, 3, 3, 3];
        for k in 0..recombine {
            if encode {
                haar1(x, n >> k, 1 << k);
            }
            if !lb_copy.is_empty() {
                haar1(&mut lb_copy, n >> k, 1 << k);
            }
            fill = BIT_INTERLEAVE[(fill & 0xF) as usize]
                | (BIT_INTERLEAVE[((fill >> 4) & 0xF) as usize] << 2);
        }
        b_blocks >>= recombine;
        n_b <<= recombine;

        while (n_b & 1) == 0 && tf_change < 0 {
            if encode {
                haar1(x, n_b, b_blocks);
            }
            if !lb_copy.is_empty() {
                haar1(&mut lb_copy, n_b, b_blocks);
            }
            fill |= fill << b_blocks;
            b_blocks <<= 1;
            n_b >>= 1;
            time_divide += 1;
            tf_change += 1;
        }
        b0 = b_blocks;
        n_b0 = n_b;

        if b0 > 1 {
            if encode {
                deinterleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks);
            }
            if !lb_copy.is_empty() {
                deinterleave_hadamard(&mut lb_copy, n_b >> recombine, b0 << recombine, long_blocks);
            }
        }
    }
    let lb_ref: Option<&[f64]> = if !lb_copy.is_empty() {
        Some(&lb_copy)
    } else {
        lowband
    };

    let mut internal_split = false;
    if !stereo && lm != -1 && n > 2 {
        let cidx = CACHE_INDEX50[((lm + 1) as usize) * NB_EBANDS + i];
        if cidx >= 0 {
            let cache = &CACHE_BITS50[cidx as usize..];
            let max_bits = i32::from(cache[usize::from(cache[0])]);
            if b > max_bits + 12 {
                n >>= 1;
                split = true;
                internal_split = true;
                lm -= 1;
                if b_blocks == 1 {
                    fill = (fill & 1) | (fill << 1);
                }
                b_blocks = (b_blocks + 1) >> 1;
            }
        }
    }

    if split {
        let pulse_cap = LOG_N400[i] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1)
            - if stereo && n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            };
        let mut qn = compute_qn(n, b, offset, pulse_cap, stereo);
        if stereo && i >= intensity {
            qn = 1;
        }
        let mut itheta = if encode {
            if internal_split {
                let (x_lo, x_hi) = x.split_at(n);
                stereo_itheta(x_lo, x_hi, false, n)
            } else {
                stereo_itheta(x, y.as_deref().unwrap(), true, n)
            }
        } else {
            0
        };
        let tell = ec.tell_frac();
        if qn != 1 {
            if encode {
                itheta = (itheta * qn + 8192) >> 14;
            }
            if stereo && n > 2 {
                let p0 = 3u32;
                let x0 = (qn / 2) as u32;
                let ft = p0 * (x0 + 1) + x0;
                match ec {
                    EcCtx::Enc(e) => {
                        let xu = itheta as u32;
                        let fl = if xu <= x0 {
                            p0 * xu
                        } else {
                            (xu - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if xu <= x0 {
                            p0 * (xu + 1)
                        } else {
                            (xu - x0) + (x0 + 1) * p0
                        };
                        e.encode(fl, fh, ft);
                    }
                    EcCtx::Dec(d) => {
                        let fs = d.decode(ft);
                        let xu = if fs < (x0 + 1) * p0 {
                            fs / p0
                        } else {
                            x0 + 1 + (fs - (x0 + 1) * p0)
                        };
                        let fl = if xu <= x0 {
                            p0 * xu
                        } else {
                            (xu - 1 - x0) + (x0 + 1) * p0
                        };
                        let fh = if xu <= x0 {
                            p0 * (xu + 1)
                        } else {
                            (xu - x0) + (x0 + 1) * p0
                        };
                        d.update(fl, fh, ft);
                        itheta = xu as i32;
                    }
                }
            } else if b0 > 1 || stereo {
                match ec {
                    EcCtx::Enc(e) => e.enc_uint(itheta as u32, (qn + 1) as u32),
                    EcCtx::Dec(d) => itheta = d.dec_uint((qn + 1) as u32) as i32,
                }
            } else {
                let half = (qn >> 1) as u32;
                let ft = (half + 1) * (half + 1);
                match ec {
                    EcCtx::Enc(e) => {
                        let th = itheta as u32;
                        let qnu = qn as u32;
                        let fs = if th <= half { th + 1 } else { qnu + 1 - th };
                        let fl = if th <= half {
                            (th * (th + 1)) >> 1
                        } else {
                            ft - (((qnu + 1 - th) * (qnu + 2 - th)) >> 1)
                        };
                        e.encode(fl, fl + fs, ft);
                    }
                    EcCtx::Dec(d) => {
                        let fm = d.decode(ft);
                        let qnu = qn as u32;
                        let (th, fs, fl) = if fm < ((half * (half + 1)) >> 1) {
                            let th = (isqrt32(8 * fm + 1) - 1) >> 1;
                            (th, th + 1, (th * (th + 1)) >> 1)
                        } else {
                            let th = (2 * (qnu + 1) - isqrt32(8 * (ft - fm - 1) + 1)) >> 1;
                            (
                                th,
                                qnu + 1 - th,
                                ft - (((qnu + 1 - th) * (qnu + 2 - th)) >> 1),
                            )
                        };
                        d.update(fl, fl + fs, ft);
                        itheta = th as i32;
                    }
                }
            }
            itheta = (itheta * 16384) / qn;
            if encode && stereo {
                if itheta == 0 {
                    intensity_stereo(x, y.as_deref().unwrap(), band_e.unwrap(), i, n);
                } else {
                    stereo_split(x, y.as_deref_mut().unwrap(), n);
                }
            }
        } else if stereo {
            if encode {
                inv = itheta > 8192;
                if inv {
                    let y_mut = y.as_deref_mut().unwrap();
                    for v in &mut y_mut[..n] {
                        *v = -*v;
                    }
                }
                intensity_stereo(x, y.as_deref().unwrap(), band_e.unwrap(), i, n);
            }
            if b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                match ec {
                    EcCtx::Enc(e) => e.enc_bit_logp(i32::from(inv), 2),
                    EcCtx::Dec(d) => inv = d.dec_bit_logp(2) != 0,
                }
            } else {
                inv = false;
            }
            itheta = 0;
        }

        let qalloc = ec.tell_frac() - tell;
        b -= qalloc;

        let orig_fill = fill;
        let (imid, iside, mut delta) = if itheta == 0 {
            fill &= (1u32 << b_blocks) - 1;
            (32767, 0, -16384)
        } else if itheta == 16384 {
            fill &= ((1u32 << b_blocks) - 1) << b_blocks;
            (0, 32767, 16384)
        } else {
            let im = bitexact_cos(itheta);
            let is = bitexact_cos(16384 - itheta);
            let d = frac_mul16(((n - 1) as i32) << 7, bitexact_log2tan(is, im));
            (im, is, d)
        };
        mid = f64::from(imid) / 32768.0;
        let side = f64::from(iside) / 32768.0;

        if n == 2 && stereo {
            let sbits = if itheta != 0 && itheta != 16384 {
                1 << BITRES
            } else {
                0
            };
            let mbits = b - sbits;
            let swap = itheta > 8192;
            *remaining_bits -= qalloc + sbits;
            let y_mut = y.as_deref_mut().unwrap();
            let mut sign = 0u32;
            if sbits != 0 {
                match ec {
                    EcCtx::Enc(e) => {
                        let cross = if swap {
                            y_mut[0] * x[1] - y_mut[1] * x[0]
                        } else {
                            x[0] * y_mut[1] - x[1] * y_mut[0]
                        };
                        sign = u32::from(cross < 0.0);
                        e.enc_bits(sign, 1);
                    }
                    EcCtx::Dec(d) => sign = d.dec_bits(1),
                }
            }
            let sgn = if sign != 0 { -1.0 } else { 1.0 };
            if swap {
                cm = quant_band(
                    i,
                    y_mut,
                    None,
                    n,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb_ref,
                    ec,
                    remaining_bits,
                    lm,
                    lowband_out.as_deref_mut(),
                    None,
                    level,
                    seed,
                    gain,
                    orig_fill,
                );
                x[0] = -sgn * y_mut[1];
                x[1] = sgn * y_mut[0];
            } else {
                cm = quant_band(
                    i,
                    x,
                    None,
                    n,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    tf_change,
                    lb_ref,
                    ec,
                    remaining_bits,
                    lm,
                    lowband_out.as_deref_mut(),
                    None,
                    level,
                    seed,
                    gain,
                    orig_fill,
                );
                y_mut[0] = -sgn * x[1];
                y_mut[1] = sgn * x[0];
            }
            x[0] *= mid;
            x[1] *= mid;
            y_mut[0] *= side;
            y_mut[1] *= side;
            let t0 = x[0];
            x[0] = t0 - y_mut[0];
            y_mut[0] = t0 + y_mut[0];
            let t1 = x[1];
            x[1] = t1 - y_mut[1];
            y_mut[1] = t1 + y_mut[1];
        } else {
            if b0 > 1 && !stereo && (itheta & 0x3FFF) != 0 {
                if itheta > 8192 {
                    delta -= delta >> (4 - lm);
                } else {
                    delta = (delta + (((n as i32) << BITRES) >> (5 - lm))).min(0);
                }
            }
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            *remaining_bits -= qalloc;

            let next_lowband2 = if !stereo {
                lb_ref.map(|lb| &lb[n..])
            } else {
                None
            };
            let next_level = if stereo { 0 } else { level + 1 };
            let cm_shift = if stereo { 0 } else { b0 >> 1 };
            let mid_gain = if stereo { 1.0 } else { gain * mid };
            let side_gain = gain * side;

            let mut run_sub = |x_sub: &mut [f64], y_sub: &mut [f64], lb_out: Option<&mut [f64]>| {
                let mut rebalance = *remaining_bits;
                if mbits >= sbits {
                    let cm1 = quant_band(
                        i,
                        x_sub,
                        None,
                        n,
                        mbits,
                        spread,
                        b_blocks,
                        intensity,
                        tf_change,
                        lb_ref,
                        ec,
                        remaining_bits,
                        lm,
                        lb_out,
                        None,
                        next_level,
                        seed,
                        mid_gain,
                        fill,
                    );
                    rebalance = mbits - (rebalance - *remaining_bits);
                    if rebalance > (3 << BITRES) && itheta != 0 {
                        sbits += rebalance - (3 << BITRES);
                    }
                    let cm2 = quant_band(
                        i,
                        y_sub,
                        None,
                        n,
                        sbits,
                        spread,
                        b_blocks,
                        intensity,
                        tf_change,
                        next_lowband2,
                        ec,
                        remaining_bits,
                        lm,
                        None,
                        None,
                        next_level,
                        seed,
                        side_gain,
                        fill >> b_blocks,
                    );
                    cm1 | (cm2 << cm_shift)
                } else {
                    let cm2 = quant_band(
                        i,
                        y_sub,
                        None,
                        n,
                        sbits,
                        spread,
                        b_blocks,
                        intensity,
                        tf_change,
                        next_lowband2,
                        ec,
                        remaining_bits,
                        lm,
                        None,
                        None,
                        next_level,
                        seed,
                        side_gain,
                        fill >> b_blocks,
                    );
                    rebalance = sbits - (rebalance - *remaining_bits);
                    if rebalance > (3 << BITRES) && itheta != 16384 {
                        mbits += rebalance - (3 << BITRES);
                    }
                    let cm1 = quant_band(
                        i,
                        x_sub,
                        None,
                        n,
                        mbits,
                        spread,
                        b_blocks,
                        intensity,
                        tf_change,
                        lb_ref,
                        ec,
                        remaining_bits,
                        lm,
                        lb_out,
                        None,
                        next_level,
                        seed,
                        mid_gain,
                        fill,
                    );
                    (cm2 << cm_shift) | cm1
                }
            };

            if internal_split {
                let (x_lo, x_hi) = x.split_at_mut(n);
                cm = run_sub(x_lo, x_hi, None);
            } else {
                let lb_out_pass = if stereo {
                    lowband_out.as_deref_mut()
                } else {
                    None
                };
                cm = run_sub(x, y.as_deref_mut().unwrap(), lb_out_pass);
            }
        }
    } else {
        let mut q = bits2pulses(i, lm, b);
        let mut curr_bits = pulses2bits(i, lm, q);
        *remaining_bits -= curr_bits;
        while *remaining_bits < 0 && q > 0 {
            *remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(i, lm, q);
            *remaining_bits -= curr_bits;
        }
        if q != 0 {
            let k = get_pulses(q) as usize;
            cm = match ec {
                EcCtx::Enc(e) => alg_quant(x, n, k, spread, b_blocks, e, gain),
                EcCtx::Dec(d) => alg_unquant(x, n, k, spread, b_blocks, d, gain),
            };
        } else {
            let cm_mask = (1u32 << b_blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                for v in &mut x[..n] {
                    *v = 0.0;
                }
            } else {
                if let Some(lb) = lb_ref {
                    for j in 0..n {
                        *seed = celt_lcg_rand(*seed);
                        let tmp = if (*seed & 0x8000) != 0 {
                            1.0 / 256.0
                        } else {
                            -1.0 / 256.0
                        };
                        x[j] = lb[j] + tmp;
                    }
                    cm = fill;
                } else {
                    for v in &mut x[..n] {
                        *seed = celt_lcg_rand(*seed);
                        *v = f64::from((*seed as i32) >> 20);
                    }
                    cm = cm_mask;
                }
                renormalise_vector(&mut x[..n], gain);
            }
        }
    }

    if stereo {
        let y_mut = y.as_deref_mut().unwrap();
        if n != 2 {
            stereo_merge(x, y_mut, mid, n);
        }
        if inv {
            for v in &mut y_mut[..n] {
                *v = -*v;
            }
        }
    } else if level == 0 {
        if b0 > 1 {
            interleave_hadamard(x, n_b >> recombine, b0 << recombine, long_blocks);
        }
        let mut nb_cur = n_b0;
        let mut b_cur = b0;
        for _ in 0..time_divide {
            b_cur >>= 1;
            nb_cur <<= 1;
            cm |= cm >> b_cur;
            haar1(x, nb_cur, b_cur);
        }
        const BIT_DEINTERLEAVE: [u32; 16] = [
            0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F, 0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3,
            0xFC, 0xFF,
        ];
        for k in 0..recombine {
            cm = BIT_DEINTERLEAVE[(cm & 0xF) as usize];
            haar1(x, n0 >> k, 1 << k);
        }
        b_cur <<= recombine;
        if let Some(out) = lowband_out {
            let scale = (n0 as f64).sqrt();
            for j in 0..n0 {
                out[j] = scale * x[j];
            }
        }
        cm &= (1u32 << b_cur) - 1;
    }

    cm
}

#[allow(clippy::too_many_arguments)]
fn quant_all_bands(
    start: usize,
    end: usize,
    x_all: &mut [f64],
    mut y_all: Option<&mut [f64]>,
    collapse_masks: &mut [u8],
    band_e: Option<&[f64]>,
    pulses: &[i32; NB_EBANDS],
    short_blocks: usize,
    spread: i32,
    mut dual_stereo: bool,
    intensity: usize,
    tf_res: &[i32; NB_EBANDS],
    total_bits: i32,
    mut balance: i32,
    ec: &mut EcCtx<'_, '_>,
    lm: usize,
    coded_bands: usize,
    seed: &mut u32,
) {
    let m = 1usize << lm;
    let b_blocks = if short_blocks != 0 { m } else { 1 };
    let c = if y_all.is_some() { 2 } else { 1 };
    let stride = m * EBANDS_5MS[NB_EBANDS];
    let mut norm = vec![0.0f64; stride];
    let mut norm2 = vec![0.0f64; stride];
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;

    for i in start..end {
        let lo = m * EBANDS_5MS[i];
        let hi = m * EBANDS_5MS[i + 1];
        let n = hi - lo;
        let tell = ec.tell_frac();
        if i != start {
            balance -= tell;
        }
        let mut remaining_bits = total_bits - tell - 1;
        let b = if i < coded_bands {
            let curr_balance = balance / 3.min((coded_bands - i) as i32);
            (pulses[i] + curr_balance)
                .min(remaining_bits + 1)
                .clamp(0, 16383)
        } else {
            0
        };

        if m * EBANDS_5MS[i] >= m * EBANDS_5MS[start] + n && (update_lowband || lowband_offset == 0)
        {
            lowband_offset = i;
        }

        let tf_change = tf_res[i];
        let mut effective_lowband: Option<usize> = None;
        let (mut x_cm, mut y_cm);

        if lowband_offset != 0 && (spread != SPREAD_AGGRESSIVE || b_blocks > 1 || tf_change < 0) {
            let eff =
                (m * EBANDS_5MS[start]).max((m * EBANDS_5MS[lowband_offset]).saturating_sub(n));
            effective_lowband = Some(eff);
            let mut fold_start = lowband_offset;
            while fold_start > 0 && m * EBANDS_5MS[fold_start - 1] > eff {
                fold_start -= 1;
            }
            if fold_start > 0 {
                fold_start -= 1;
            }
            let mut fold_end = lowband_offset - 1;
            while fold_end + 1 < NB_EBANDS && m * EBANDS_5MS[fold_end + 1] < eff + n {
                fold_end += 1;
            }
            fold_end += 1;
            x_cm = 0u32;
            y_cm = 0u32;
            for fi in fold_start..fold_end.min(NB_EBANDS) {
                x_cm |= u32::from(collapse_masks[fi * c]);
                y_cm |= u32::from(collapse_masks[fi * c + c - 1]);
            }
        } else {
            x_cm = (1u32 << b_blocks) - 1;
            y_cm = x_cm;
        }

        if dual_stereo && i == intensity {
            dual_stereo = false;
            for j in (m * EBANDS_5MS[start])..(m * EBANDS_5MS[i]) {
                norm[j] = 0.5 * (norm[j] + norm2[j]);
            }
        }

        if dual_stereo {
            let lb1 = effective_lowband.map(|eff| norm[eff..eff + n].to_vec());
            let lb2 = effective_lowband.map(|eff| norm2[eff..eff + n].to_vec());
            x_cm = quant_band(
                i,
                &mut x_all[lo..hi],
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1.as_deref(),
                ec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut norm[lo..hi]),
                band_e,
                0,
                seed,
                1.0,
                x_cm,
            );
            y_cm = quant_band(
                i,
                &mut y_all.as_deref_mut().unwrap()[lo..hi],
                None,
                n,
                b / 2,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb2.as_deref(),
                ec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut norm2[lo..hi]),
                band_e,
                0,
                seed,
                1.0,
                y_cm,
            );
        } else {
            let lb1 = effective_lowband.map(|eff| norm[eff..eff + n].to_vec());
            let y_slice = y_all.as_deref_mut().map(|ys| &mut ys[lo..hi]);
            x_cm = quant_band(
                i,
                &mut x_all[lo..hi],
                y_slice,
                n,
                b,
                spread,
                b_blocks,
                intensity,
                tf_change,
                lb1.as_deref(),
                ec,
                &mut remaining_bits,
                lm as i32,
                Some(&mut norm[lo..hi]),
                band_e,
                0,
                seed,
                1.0,
                x_cm | y_cm,
            );
            y_cm = x_cm;
        }

        collapse_masks[i * c] = x_cm as u8;
        collapse_masks[i * c + c - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
    }
}

#[allow(clippy::too_many_arguments)]
fn anti_collapse(
    x_all: &mut [f64],
    collapse_masks: &[u8],
    lm: usize,
    c: usize,
    size: usize,
    start: usize,
    end: usize,
    log_e: &[f64],
    prev1_log_e: &[f64],
    prev2_log_e: &[f64],
    pulses: &[i32; NB_EBANDS],
    mut seed: u32,
) {
    for i in start..end {
        let n0 = EBANDS_5MS[i + 1] - EBANDS_5MS[i];
        let depth = (1 + pulses[i]) / ((n0 << lm) as i32);
        let thresh = 0.5 * 2.0f64.powf(-0.125 * f64::from(depth));
        let sqrt_1 = 1.0 / ((n0 << lm) as f64).sqrt();
        for ch in 0..c {
            let mut prev1 = prev1_log_e[ch * NB_EBANDS + i];
            let mut prev2 = prev2_log_e[ch * NB_EBANDS + i];
            if c == 1 {
                prev1 = prev1.max(prev1_log_e[NB_EBANDS + i]);
                prev2 = prev2.max(prev2_log_e[NB_EBANDS + i]);
            }
            let ediff = (log_e[ch * NB_EBANDS + i] - prev1.min(prev2)).max(0.0);
            let mut r = 2.0 * 2.0f64.powf(-ediff);
            if lm == 3 {
                r *= std::f64::consts::SQRT_2;
            }
            r = thresh.min(r) * sqrt_1;
            let base = ch * size + (EBANDS_5MS[i] << lm);
            let mut renorm = false;
            for k in 0..(1usize << lm) {
                if (collapse_masks[i * c + ch] & (1u8 << k)) == 0 {
                    for j in 0..n0 {
                        seed = celt_lcg_rand(seed);
                        x_all[base + (j << lm) + k] = if (seed & 0x8000) != 0 { r } else { -r };
                    }
                    renorm = true;
                }
            }
            if renorm {
                renormalise_vector(&mut x_all[base..base + (n0 << lm)], 1.0);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Mixed-Radix FFT (2, 3, 5) & Exact CELT MDCT / IMDCT (RFC 6716 Section 4.3.6)
// ---------------------------------------------------------------------------

fn mixed_radix_fft(input: &[(f64, f64)], inverse: bool) -> Vec<(f64, f64)> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let radix = if n % 2 == 0 {
        2
    } else if n % 3 == 0 {
        3
    } else if n % 5 == 0 {
        5
    } else {
        // Direct DFT fallback for any unexpected prime length
        let mut out = vec![(0.0, 0.0); n];
        for (k, slot) in out.iter_mut().enumerate() {
            let mut sr = 0.0;
            let mut si = 0.0;
            for (j, &(xr, xi)) in input.iter().enumerate() {
                let ang = sign * 2.0 * PI * (k * j) as f64 / n as f64;
                let (s, c) = ang.sin_cos();
                sr += xr * c - xi * s;
                si += xr * s + xi * c;
            }
            *slot = (sr, si);
        }
        return out;
    };

    let m = n / radix;
    let mut sub_out = Vec::with_capacity(radix);
    for r in 0..radix {
        let sub: Vec<(f64, f64)> = (0..m).map(|j| input[j * radix + r]).collect();
        sub_out.push(mixed_radix_fft(&sub, inverse));
    }

    let mut out = vec![(0.0, 0.0); n];
    let step = sign * 2.0 * PI / n as f64;
    let rad_step = sign * 2.0 * PI / radix as f64;
    for k in 0..m {
        // Twiddle-multiply sub_out[r][k]
        let mut tw = [(0.0f64, 0.0f64); 5];
        tw[0] = sub_out[0][k];
        for r in 1..radix {
            let ang = step * (r * k) as f64;
            let (s, c) = ang.sin_cos();
            let (xr, xi) = sub_out[r][k];
            tw[r] = (xr * c - xi * s, xr * s + xi * c);
        }
        for q in 0..radix {
            let mut sr = tw[0].0;
            let mut si = tw[0].1;
            for r in 1..radix {
                let ang = rad_step * (q * r) as f64;
                let (s, c) = ang.sin_cos();
                sr += tw[r].0 * c - tw[r].1 * s;
                si += tw[r].0 * s + tw[r].1 * c;
            }
            out[k + q * m] = (sr, si);
        }
    }
    out
}

fn celt_mdct_forward(input: &[f64], out: &mut [f64], n: usize, stride: usize) {
    let n2 = n >> 1;
    let n4 = n >> 2;
    let sine = 2.0 * PI * 0.125 / n as f64;

    let mut f = vec![(0.0f64, 0.0f64); n4];
    let mut xp1 = OVERLAP / 2;
    let mut xp2 = n2 - 1 + OVERLAP / 2;
    let mut wp1 = OVERLAP / 2;
    let mut wp2 = OVERLAP / 2 - 1;
    let mut i = 0usize;
    while i < OVERLAP / 4 {
        let re = WINDOW120[wp2] * input[xp1 + n2] + WINDOW120[wp1] * input[xp2];
        let im = WINDOW120[wp1] * input[xp1] - WINDOW120[wp2] * input[xp2 - n2];
        f[i] = (re, im);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.saturating_sub(2);
        i += 1;
    }
    wp1 = 0;
    wp2 = OVERLAP - 1;
    while i < n4 - OVERLAP / 4 {
        f[i] = (input[xp2], input[xp1]);
        xp1 += 2;
        xp2 -= 2;
        i += 1;
    }
    while i < n4 {
        let re = -WINDOW120[wp1] * input[xp1 - n2] + WINDOW120[wp2] * input[xp2];
        let im = WINDOW120[wp2] * input[xp1] + WINDOW120[wp1] * input[xp2 + n2];
        f[i] = (re, im);
        xp1 += 2;
        xp2 -= 2;
        wp1 += 2;
        wp2 = wp2.saturating_sub(2);
        i += 1;
    }

    let trig: Vec<f64> = (0..=n4)
        .map(|k| (2.0 * PI * k as f64 / n as f64).cos())
        .collect();
    for k in 0..n4 {
        let (re, im) = f[k];
        let t0 = trig[k];
        let t1 = trig[n4 - k];
        let yr = -re * t0 - im * t1;
        let yi = -im * t0 + re * t1;
        f[k] = (yr + yi * sine, yi - yr * sine);
    }

    let spec = mixed_radix_fft(&f, false);
    let scale = 1.0 / n4 as f64;
    for k in 0..n4 {
        let fp0 = spec[k].0 * scale;
        let fp1 = spec[k].1 * scale;
        let t0 = trig[k];
        let t1 = trig[n4 - k];
        let yr = fp1 * t1 + fp0 * t0;
        let yi = fp0 * t1 - fp1 * t0;
        out[2 * k * stride] = yr - yi * sine;
        out[(n2 - 1 - 2 * k) * stride] = yi + yr * sine;
    }
}

fn celt_mdct_backward(input: &[f64], out: &mut [f64], out_offset: usize, n: usize, stride: usize) {
    let n2 = n >> 1;
    let n4 = n >> 2;
    let sine = 2.0 * PI * 0.125 / n as f64;
    let trig: Vec<f64> = (0..=n4)
        .map(|k| (2.0 * PI * k as f64 / n as f64).cos())
        .collect();

    let mut f2 = vec![(0.0f64, 0.0f64); n4];
    for k in 0..n4 {
        let xp1 = input[2 * k * stride];
        let xp2 = input[(n2 - 1 - 2 * k) * stride];
        let t0 = trig[k];
        let t1 = trig[n4 - k];
        let yr = -xp2 * t0 + xp1 * t1;
        let yi = -xp2 * t1 - xp1 * t0;
        f2[k] = (yr - yi * sine, yi + yr * sine);
    }

    let spec = mixed_radix_fft(&f2, true);
    let mut f = vec![0.0f64; n2];
    for k in 0..n4 {
        let (re, im) = spec[k];
        let t0 = trig[k];
        let t1 = trig[n4 - k];
        let yr = re * t0 - im * t1;
        let yi = im * t0 + re * t1;
        f[2 * k] = yr - yi * sine;
        f[2 * k + 1] = yi + yr * sine;
    }

    let mut deshuf = vec![0.0f64; n2];
    for k in 0..n4 {
        deshuf[2 * k] = -f[2 * k];
        deshuf[2 * k + 1] = f[n2 - 1 - 2 * k];
    }

    // Mirror on both sides for TDAC. `base = out_offset - (n2 - OVERLAP) / 2` in signed coords;
    // since `out_offset >= 0` and we only touch indices >= `(n2 - OVERLAP) / 2`, adjust indices directly.
    let shift = (n2 - OVERLAP) / 2;
    let mut fp1 = n4 as isize - 1;
    let mut xp1 = (out_offset + n2 - 1 - shift) as isize;
    let mut yp1 = (out_offset + n4 - OVERLAP / 2 - shift) as isize;
    let mut wp1 = 0usize;
    let mut wp2 = OVERLAP - 1;
    let mut i = 0usize;
    while i < n4 - OVERLAP / 2 {
        out[xp1 as usize] = deshuf[fp1 as usize];
        xp1 -= 1;
        fp1 -= 1;
        i += 1;
    }
    while i < n4 {
        let x1 = deshuf[fp1 as usize];
        fp1 -= 1;
        out[yp1 as usize] += -WINDOW120[wp1] * x1;
        out[xp1 as usize] += WINDOW120[wp2] * x1;
        yp1 += 1;
        xp1 -= 1;
        wp1 += 1;
        wp2 = wp2.saturating_sub(1);
        i += 1;
    }

    let mut fp2 = n4;
    let mut xp2 = out_offset + n2 - shift;
    let mut yp2 = out_offset + n - 1 - (n4 - OVERLAP / 2) - shift;
    wp1 = 0;
    wp2 = OVERLAP - 1;
    i = 0;
    while i < n4 - OVERLAP / 2 {
        out[xp2] = deshuf[fp2];
        xp2 += 1;
        fp2 += 1;
        i += 1;
    }
    while i < n4 {
        let x2 = deshuf[fp2];
        fp2 += 1;
        out[yp2] = WINDOW120[wp1] * x2;
        out[xp2] = WINDOW120[wp2] * x2;
        yp2 = yp2.saturating_sub(1);
        xp2 += 1;
        wp1 += 1;
        wp2 = wp2.saturating_sub(1);
        i += 1;
    }
}

fn comb_filter(
    y: &mut [f64],
    x: &[f64],
    x_origin: usize,
    t0: usize,
    t1: usize,
    n: usize,
    g0: f64,
    g1: f64,
    tapset0: usize,
    tapset1: usize,
    overlap: usize,
) {
    const GAINS: [[f64; 3]; 3] = [
        [0.3066406250, 0.2170410156, 0.1296386719],
        [0.4638671875, 0.2680664062, 0.0],
        [0.7998046875, 0.1000976562, 0.0],
    ];
    let g00 = g0 * GAINS[tapset0][0];
    let g01 = g0 * GAINS[tapset0][1];
    let g02 = g0 * GAINS[tapset0][2];
    let g10 = g1 * GAINS[tapset1][0];
    let g11 = g1 * GAINS[tapset1][1];
    let g12 = g1 * GAINS[tapset1][2];

    for i in 0..overlap.min(n) {
        let f = WINDOW120[i] * WINDOW120[i];
        let idx = x_origin + i;
        y[i] = x[idx]
            + (1.0 - f) * g00 * x[idx - t0]
            + (1.0 - f) * g01 * (x[idx - t0 - 1] + x[idx - t0 + 1])
            + (1.0 - f) * g02 * (x[idx - t0 - 2] + x[idx - t0 + 2])
            + f * g10 * x[idx - t1]
            + f * g11 * (x[idx - t1 - 1] + x[idx - t1 + 1])
            + f * g12 * (x[idx - t1 - 2] + x[idx - t1 + 2]);
    }
    for i in overlap.min(n)..n {
        let idx = x_origin + i;
        y[i] = x[idx]
            + g10 * x[idx - t1]
            + g11 * (x[idx - t1 - 1] + x[idx - t1 + 1])
            + g12 * (x[idx - t1 - 2] + x[idx - t1 + 2]);
    }
}

// ---------------------------------------------------------------------------
// Single-Stream CELT Encoder & Decoder State
// ---------------------------------------------------------------------------

struct CeltStreamEncoder {
    channels: usize,
    old_band_e: [f64; 2 * NB_EBANDS],
    preemph_mem: [f64; 2],
    in_overlap: [Vec<f64>; 2],
    rng: u32,
}

impl CeltStreamEncoder {
    fn new(channels: usize) -> Self {
        Self {
            channels,
            old_band_e: [0.0; 2 * NB_EBANDS],
            preemph_mem: [0.0; 2],
            in_overlap: [vec![0.0; OVERLAP], vec![0.0; OVERLAP]],
            rng: 0,
        }
    }

    fn encode_frame(&mut self, pcm: &[f32], target_bytes: usize) -> Vec<u8> {
        let c = self.channels;
        let lm = MAX_LM; // 20 ms, 960 samples
        let m = 1usize << lm;
        let n = SHORT_MDCT_SIZE << lm; // 960
        let nb_bytes = target_bytes.clamp(16, 1275);
        let total_bits_i = (nb_bytes * 8) as i32;

        // Pre-emphasis + overlap buffer
        let mut in_buf = vec![0.0f64; c * (n + OVERLAP)];
        let mut all_zero = true;
        for ch in 0..c {
            let base = ch * (n + OVERLAP);
            in_buf[base..base + OVERLAP].copy_from_slice(&self.in_overlap[ch]);
            for s in 0..n {
                let x = f64::from(pcm[s * c + ch]) * CELT_SIG_SCALE;
                let inp = x + self.preemph_mem[ch];
                self.preemph_mem[ch] = -PREEMPH_A * x;
                if inp != 0.0 {
                    all_zero = false;
                }
                in_buf[base + OVERLAP + s] = inp;
            }
            self.in_overlap[ch].copy_from_slice(&in_buf[base + n..base + n + OVERLAP]);
        }

        let mut enc = EcEnc::new(nb_bytes);
        let silence = all_zero;
        enc.enc_bit_logp(i32::from(silence), 15);
        if silence {
            for v in &mut self.old_band_e {
                *v = -28.0;
            }
            return enc.done();
        }

        // Postfilter disabled (flag = 0)
        if enc.tell() + 16 <= total_bits_i {
            enc.enc_bit_logp(0, 1);
        }
        // Transient disabled (flag = 0)
        if enc.tell() + 3 <= total_bits_i {
            enc.enc_bit_logp(0, 3);
        }

        // Compute long-block MDCT (960 bins per channel)
        let mut freq = vec![0.0f64; c * n];
        for ch in 0..c {
            let in_slice = &in_buf[ch * (n + OVERLAP)..(ch + 1) * (n + OVERLAP)];
            let out_slice = &mut freq[ch * n..(ch + 1) * n];
            celt_mdct_forward(in_slice, out_slice, 2 * n, 1);
        }

        // Band energies & normalization
        let mut band_e = [0.0f64; 2 * NB_EBANDS];
        let mut band_log_e = [0.0f64; 2 * NB_EBANDS];
        for ch in 0..c {
            for i in 0..NB_EBANDS {
                let lo = m * EBANDS_5MS[i];
                let hi = m * EBANDS_5MS[i + 1];
                let mut sum = 1e-27f64;
                for j in lo..hi {
                    let v = freq[ch * n + j];
                    sum += v * v;
                }
                band_e[i + ch * NB_EBANDS] = sum.sqrt();
            }
        }
        amp2_log2(NB_EBANDS, NB_EBANDS, &band_e, &mut band_log_e, c);

        let mut x_norm = vec![0.0f64; c * n];
        for ch in 0..c {
            for i in 0..NB_EBANDS {
                let g = 1.0 / (1e-27 + band_e[i + ch * NB_EBANDS]);
                let lo = m * EBANDS_5MS[i];
                let hi = m * EBANDS_5MS[i + 1];
                for j in lo..hi {
                    x_norm[ch * n + j] = freq[ch * n + j] * g;
                }
            }
        }

        // Coarse energy quantization
        let mut error = [0.0f64; 2 * NB_EBANDS];
        quant_coarse_energy(
            0,
            NB_EBANDS,
            &band_log_e,
            &mut self.old_band_e,
            total_bits_i,
            &mut error,
            &mut enc,
            c,
            lm,
            nb_bytes,
            false,
        );

        // TF resolution: keep 0 (long blocks) for all bands
        let mut tf_res = [0i32; NB_EBANDS];
        {
            let mut budget = total_bits_i;
            let mut tell = enc.tell();
            let mut logp = 4u32;
            let tf_select_rsv = i32::from(tell + logp as i32 + 1 <= budget);
            budget -= tf_select_rsv;
            for i in 0..NB_EBANDS {
                if tell + logp as i32 <= budget {
                    enc.enc_bit_logp(0, logp);
                    tell = enc.tell();
                }
                logp = 5;
                tf_res[i] = TF_SELECT_TABLE[lm][0];
            }
            if tf_select_rsv != 0 && TF_SELECT_TABLE[lm][0] != TF_SELECT_TABLE[lm][2] {
                enc.enc_bit_logp(0, 1);
            }
        }

        // Spread decision
        let spread = SPREAD_NORMAL;
        if enc.tell() + 4 <= total_bits_i {
            enc.enc_icdf(spread as usize, &SPREAD_ICDF, 5);
        }

        let mut cap = [0i32; NB_EBANDS];
        init_caps(&mut cap, lm, c);

        // Dynalloc flags (all 0)
        let offsets = [0i32; NB_EBANDS];
        let total_bits_frac = total_bits_i << BITRES;
        let mut tell_frac = enc.tell_frac();
        for _ in 0..NB_EBANDS {
            if tell_frac + (6 << BITRES) < total_bits_frac {
                enc.enc_bit_logp(0, 6);
                tell_frac = enc.tell_frac();
            }
        }

        // Alloc trim = 5 (neutral)
        let alloc_trim = 5i32;
        if tell_frac + (6 << BITRES) <= total_bits_frac {
            enc.enc_icdf(alloc_trim as usize, &TRIM_ICDF, 7);
        }

        let bits = total_bits_frac - enc.tell_frac() - 1;
        let mut intensity = NB_EBANDS;
        let mut dual_stereo = c == 2;
        let mut balance = 0i32;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];

        let coded_bands = {
            let mut ctx = EcCtx::Enc(&mut enc);
            compute_allocation(
                0,
                NB_EBANDS,
                &offsets,
                &cap,
                alloc_trim,
                &mut intensity,
                &mut dual_stereo,
                bits,
                &mut balance,
                &mut pulses,
                &mut fine_quant,
                &mut fine_priority,
                c,
                lm,
                &mut ctx,
                0,
            )
        };

        quant_fine_energy(
            0,
            NB_EBANDS,
            &mut self.old_band_e,
            &mut error,
            &fine_quant,
            &mut enc,
            c,
        );

        let mut collapse_masks = [0u8; 2 * NB_EBANDS];
        {
            let mut ctx = EcCtx::Enc(&mut enc);
            if c == 2 {
                let (x_l, x_r) = x_norm.split_at_mut(n);
                quant_all_bands(
                    0,
                    NB_EBANDS,
                    x_l,
                    Some(x_r),
                    &mut collapse_masks,
                    Some(&band_e),
                    &pulses,
                    0,
                    spread,
                    dual_stereo,
                    intensity,
                    &tf_res,
                    total_bits_frac,
                    balance,
                    &mut ctx,
                    lm,
                    coded_bands,
                    &mut self.rng,
                );
            } else {
                quant_all_bands(
                    0,
                    NB_EBANDS,
                    &mut x_norm,
                    None,
                    &mut collapse_masks,
                    Some(&band_e),
                    &pulses,
                    0,
                    spread,
                    false,
                    intensity,
                    &tf_res,
                    total_bits_frac,
                    balance,
                    &mut ctx,
                    lm,
                    coded_bands,
                    &mut self.rng,
                );
            }
        }

        let bits_left = total_bits_i - enc.tell();
        quant_energy_finalise(
            0,
            NB_EBANDS,
            &mut self.old_band_e,
            &error,
            &fine_quant,
            &fine_priority,
            bits_left,
            &mut enc,
            c,
        );

        enc.done()
    }
}

const MAX_PERIOD: usize = 1024;
const DECODE_BUF_SIZE: usize = 2048;

struct CeltStreamDecoder {
    channels: usize,
    decode_mem: [Vec<f64>; 2],
    overlap_mem: [Vec<f64>; 2],
    old_band_e: [f64; 2 * NB_EBANDS],
    old_log_e: [f64; 2 * NB_EBANDS],
    old_log_e2: [f64; 2 * NB_EBANDS],
    preemph_mem: [f64; 2],
    postfilter_period: usize,
    postfilter_period_old: usize,
    postfilter_gain: f64,
    postfilter_gain_old: f64,
    postfilter_tapset: usize,
    postfilter_tapset_old: usize,
    rng: u32,
}

impl CeltStreamDecoder {
    fn new(channels: usize) -> Self {
        Self {
            channels,
            decode_mem: [vec![0.0; DECODE_BUF_SIZE], vec![0.0; DECODE_BUF_SIZE]],
            overlap_mem: [vec![0.0; OVERLAP], vec![0.0; OVERLAP]],
            old_band_e: [0.0; 2 * NB_EBANDS],
            old_log_e: [-28.0; 2 * NB_EBANDS],
            old_log_e2: [-28.0; 2 * NB_EBANDS],
            preemph_mem: [0.0; 2],
            postfilter_period: 15,
            postfilter_period_old: 15,
            postfilter_gain: 0.0,
            postfilter_gain_old: 0.0,
            postfilter_tapset: 0,
            postfilter_tapset_old: 0,
            rng: 0,
        }
    }

    fn decode_frame(
        &mut self,
        data: &[u8],
        start_band: usize,
        end_band: usize,
        stream_channels: usize,
        lm: usize,
    ) -> Result<Vec<f32>, String> {
        let cc = self.channels;
        let c = stream_channels;
        let m = 1usize << lm;
        let n = SHORT_MDCT_SIZE << lm;
        let eff_end = end_band.min(NB_EBANDS);

        if data.is_empty() {
            return Ok(vec![0.0f32; n * cc]);
        }

        let mut dec = EcDec::new(data);
        if c == 1 {
            for i in 0..NB_EBANDS {
                self.old_band_e[i] = self.old_band_e[i].max(self.old_band_e[NB_EBANDS + i]);
            }
        }

        let total_bits_i = (data.len() * 8) as i32;
        let mut tell = dec.tell();
        let silence = if tell >= total_bits_i {
            true
        } else if tell == 1 {
            dec.dec_bit_logp(15) != 0
        } else {
            false
        };
        if silence {
            dec.nbits_total += total_bits_i - dec.tell();
            tell = total_bits_i;
        }

        let mut postfilter_gain = 0.0f64;
        let mut postfilter_pitch = 0usize;
        let mut postfilter_tapset = 0usize;
        if start_band == 0 && tell + 16 <= total_bits_i {
            if dec.dec_bit_logp(1) != 0 {
                let octave = dec.dec_uint(6);
                postfilter_pitch =
                    ((16usize << octave) + dec.dec_bits(4 + octave) as usize).saturating_sub(1);
                let qg = dec.dec_bits(3);
                if dec.tell() + 2 <= total_bits_i {
                    postfilter_tapset = dec.dec_icdf(&TAPSET_ICDF, 2);
                }
                postfilter_gain = 0.09375 * f64::from(qg + 1);
            }
            tell = dec.tell();
        }

        let is_transient = if lm > 0 && tell + 3 <= total_bits_i {
            let v = dec.dec_bit_logp(3) != 0;
            tell = dec.tell();
            v
        } else {
            false
        };
        let short_blocks = if is_transient { m } else { 0 };

        let intra_ener = tell + 3 <= total_bits_i && dec.dec_bit_logp(3) != 0;
        unquant_coarse_energy(
            start_band,
            end_band,
            &mut self.old_band_e,
            intra_ener,
            &mut dec,
            c,
            lm,
        );

        // TF decode
        let mut tf_res = [0i32; NB_EBANDS];
        {
            let mut budget = total_bits_i;
            let mut t = dec.tell();
            let mut logp = if is_transient { 2u32 } else { 4u32 };
            let tf_select_rsv = i32::from(lm > 0 && t + logp as i32 + 1 <= budget);
            budget -= tf_select_rsv;
            let mut curr = 0i32;
            let mut tf_changed = 0i32;
            for i in start_band..end_band {
                if t + logp as i32 <= budget {
                    curr ^= dec.dec_bit_logp(logp);
                    t = dec.tell();
                    tf_changed |= curr;
                }
                tf_res[i] = curr;
                logp = if is_transient { 4 } else { 5 };
            }
            let base_idx = 4 * usize::from(is_transient);
            let tf_select = if tf_select_rsv != 0
                && TF_SELECT_TABLE[lm][base_idx + tf_changed as usize]
                    != TF_SELECT_TABLE[lm][base_idx + 2 + tf_changed as usize]
            {
                dec.dec_bit_logp(1) as usize
            } else {
                0
            };
            for i in start_band..end_band {
                tf_res[i] = TF_SELECT_TABLE[lm][base_idx + 2 * tf_select + tf_res[i] as usize];
            }
        }

        tell = dec.tell();
        let spread = if tell + 4 <= total_bits_i {
            dec.dec_icdf(&SPREAD_ICDF, 5) as i32
        } else {
            SPREAD_NORMAL
        };

        let mut cap = [0i32; NB_EBANDS];
        init_caps(&mut cap, lm, c);

        let mut offsets = [0i32; NB_EBANDS];
        let mut dynalloc_logp = 6u32;
        let mut total_bits_frac = total_bits_i << BITRES;
        let mut tell_frac = dec.tell_frac();
        for i in start_band..end_band {
            let width = ((c * (EBANDS_5MS[i + 1] - EBANDS_5MS[i])) << lm) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < total_bits_frac && boost < cap[i] {
                let flag = dec.dec_bit_logp(loop_logp);
                tell_frac = dec.tell_frac();
                if flag == 0 {
                    break;
                }
                boost += quanta;
                total_bits_frac -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
            }
        }

        let alloc_trim = if tell_frac + (6 << BITRES) <= total_bits_frac {
            dec.dec_icdf(&TRIM_ICDF, 7) as i32
        } else {
            5
        };

        let mut bits = (total_bits_i << BITRES) - dec.tell_frac() - 1;
        let anti_collapse_rsv = if is_transient && lm >= 2 && bits >= (((lm + 2) as i32) << BITRES)
        {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let mut intensity = 0usize;
        let mut dual_stereo = false;
        let mut balance = 0i32;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];

        let coded_bands = {
            let mut ctx = EcCtx::Dec(&mut dec);
            compute_allocation(
                start_band,
                end_band,
                &offsets,
                &cap,
                alloc_trim,
                &mut intensity,
                &mut dual_stereo,
                bits,
                &mut balance,
                &mut pulses,
                &mut fine_quant,
                &mut fine_priority,
                c,
                lm,
                &mut ctx,
                0,
            )
        };

        unquant_fine_energy(
            start_band,
            end_band,
            &mut self.old_band_e,
            &fine_quant,
            &mut dec,
            c,
        );

        let mut x_norm = vec![0.0f64; c * n];
        let mut collapse_masks = [0u8; 2 * NB_EBANDS];
        {
            let mut ctx = EcCtx::Dec(&mut dec);
            if c == 2 {
                let (x_l, x_r) = x_norm.split_at_mut(n);
                quant_all_bands(
                    start_band,
                    end_band,
                    x_l,
                    Some(x_r),
                    &mut collapse_masks,
                    None,
                    &pulses,
                    short_blocks,
                    spread,
                    dual_stereo,
                    intensity,
                    &tf_res,
                    (total_bits_i << BITRES) - anti_collapse_rsv,
                    balance,
                    &mut ctx,
                    lm,
                    coded_bands,
                    &mut self.rng,
                );
            } else {
                quant_all_bands(
                    start_band,
                    end_band,
                    &mut x_norm,
                    None,
                    &mut collapse_masks,
                    None,
                    &pulses,
                    short_blocks,
                    spread,
                    false,
                    intensity,
                    &tf_res,
                    (total_bits_i << BITRES) - anti_collapse_rsv,
                    balance,
                    &mut ctx,
                    lm,
                    coded_bands,
                    &mut self.rng,
                );
            }
        }

        let anti_collapse_on = if anti_collapse_rsv > 0 {
            dec.dec_bits(1) != 0
        } else {
            false
        };

        unquant_energy_finalise(
            start_band,
            end_band,
            &mut self.old_band_e,
            &fine_quant,
            &fine_priority,
            total_bits_i - dec.tell(),
            &mut dec,
            c,
        );

        if anti_collapse_on {
            anti_collapse(
                &mut x_norm,
                &collapse_masks,
                lm,
                c,
                n,
                start_band,
                end_band,
                &self.old_band_e,
                &self.old_log_e,
                &self.old_log_e2,
                &pulses,
                self.rng,
            );
        }

        let mut band_e = [0.0f64; 2 * NB_EBANDS];
        log2_amp(start_band, end_band, &mut band_e, &self.old_band_e, c);
        if silence {
            for i in 0..(c * NB_EBANDS) {
                band_e[i] = 0.0;
                self.old_band_e[i] = -28.0;
            }
        }

        // Update energy history for anti-collapse
        self.old_log_e2 = self.old_log_e;
        self.old_log_e = self.old_band_e;

        // Denormalize
        let mut freq = vec![0.0f64; cc.max(c) * n];
        for ch in 0..c {
            for i in start_band..eff_end {
                let g = band_e[i + ch * NB_EBANDS];
                let lo = m * EBANDS_5MS[i];
                let hi = m * EBANDS_5MS[i + 1];
                for j in lo..hi {
                    freq[ch * n + j] = x_norm[ch * n + j] * g;
                }
            }
        }
        if cc == 2 && c == 1 {
            let (f0, f1) = freq.split_at_mut(n);
            f1[..n].copy_from_slice(&f0[..n]);
        } else if cc == 1 && c == 2 {
            for i in 0..n {
                freq[i] = 0.5 * (freq[i] + freq[n + i]);
            }
        }

        // Shift decode memory and run inverse MDCT + overlap-add
        let out_start = DECODE_BUF_SIZE - n;
        for ch in 0..cc {
            self.decode_mem[ch].copy_within(n..DECODE_BUF_SIZE, 0);
            let mut x_time = vec![0.0f64; n + OVERLAP];
            let (n2, blocks) = if short_blocks != 0 {
                (SHORT_MDCT_SIZE, short_blocks)
            } else {
                (n, 1)
            };
            for b_idx in 0..blocks {
                let in_slice = &freq[ch * n + b_idx..];
                celt_mdct_backward(in_slice, &mut x_time, n2 * b_idx, 2 * n2, blocks);
            }
            for j in 0..OVERLAP {
                self.decode_mem[ch][out_start + j] = x_time[j] + self.overlap_mem[ch][j];
            }
            for j in OVERLAP..n {
                self.decode_mem[ch][out_start + j] = x_time[j];
            }
            self.overlap_mem[ch].copy_from_slice(&x_time[n..n + OVERLAP]);
        }

        // Comb postfilter
        let pitch_cur = postfilter_pitch.clamp(15, MAX_PERIOD);
        let pitch_old = self.postfilter_period.clamp(15, MAX_PERIOD);
        if self.postfilter_gain != 0.0 || postfilter_gain != 0.0 {
            for ch in 0..cc {
                let snapshot = self.decode_mem[ch].clone();
                let mut filtered = vec![0.0f64; n];
                comb_filter(
                    &mut filtered[..SHORT_MDCT_SIZE],
                    &snapshot,
                    out_start,
                    pitch_old,
                    pitch_cur,
                    SHORT_MDCT_SIZE,
                    self.postfilter_gain,
                    postfilter_gain,
                    self.postfilter_tapset,
                    postfilter_tapset,
                    OVERLAP,
                );
                if lm != 0 {
                    comb_filter(
                        &mut filtered[SHORT_MDCT_SIZE..n],
                        &snapshot,
                        out_start + SHORT_MDCT_SIZE,
                        pitch_cur,
                        pitch_cur,
                        n - SHORT_MDCT_SIZE,
                        postfilter_gain,
                        postfilter_gain,
                        postfilter_tapset,
                        postfilter_tapset,
                        OVERLAP,
                    );
                }
                self.decode_mem[ch][out_start..out_start + n].copy_from_slice(&filtered);
            }
        }
        self.postfilter_period_old = self.postfilter_period;
        self.postfilter_gain_old = self.postfilter_gain;
        self.postfilter_tapset_old = self.postfilter_tapset;
        self.postfilter_period = pitch_cur;
        self.postfilter_gain = postfilter_gain;
        self.postfilter_tapset = postfilter_tapset;

        // De-emphasis + output scaling
        let mut pcm = vec![0.0f32; n * cc];
        for ch in 0..cc {
            let mut mem = self.preemph_mem[ch];
            for j in 0..n {
                let tmp = self.decode_mem[ch][out_start + j] + mem;
                mem = PREEMPH_A * tmp;
                pcm[j * cc + ch] = (tmp / CELT_SIG_SCALE) as f32;
            }
            self.preemph_mem[ch] = mem;
        }
        Ok(pcm)
    }
}

// ---------------------------------------------------------------------------
// RFC 7845 Channel Mapping & Opus Packet Framing
// ---------------------------------------------------------------------------

struct ChannelMapping {
    streams: usize,
    coupled: usize,
    mapping: Vec<u8>,
    family: u8,
}

fn build_channel_mapping(channels: usize) -> Result<ChannelMapping, String> {
    match channels {
        1 => Ok(ChannelMapping {
            streams: 1,
            coupled: 0,
            mapping: vec![0],
            family: 0,
        }),
        2 => Ok(ChannelMapping {
            streams: 1,
            coupled: 1,
            mapping: vec![0, 1],
            family: 0,
        }),
        3 => Ok(ChannelMapping {
            streams: 2,
            coupled: 1,
            mapping: vec![0, 2, 1],
            family: 1,
        }),
        4 => Ok(ChannelMapping {
            streams: 2,
            coupled: 2,
            mapping: vec![0, 1, 2, 3],
            family: 1,
        }),
        5 => Ok(ChannelMapping {
            streams: 3,
            coupled: 2,
            mapping: vec![0, 4, 1, 2, 3],
            family: 1,
        }),
        6 => Ok(ChannelMapping {
            streams: 4,
            coupled: 2,
            mapping: vec![0, 4, 1, 2, 3, 5],
            family: 1,
        }),
        7 => Ok(ChannelMapping {
            streams: 5,
            coupled: 2,
            mapping: vec![0, 4, 1, 2, 3, 5, 6],
            family: 1,
        }),
        8 => Ok(ChannelMapping {
            streams: 5,
            coupled: 3,
            mapping: vec![0, 6, 1, 2, 3, 4, 5, 7],
            family: 1,
        }),
        _ => Err(format!("Opus supports 1..=8 channels, got {channels}")),
    }
}

/// Build an RFC 7845 `OpusHead` identification packet.
pub fn build_opus_head(channels: usize, orig_sample_rate: u32) -> Result<Vec<u8>, String> {
    let cm = build_channel_mapping(channels)?;
    let mut head = Vec::with_capacity(19 + if cm.family != 0 { 2 + channels } else { 0 });
    head.extend_from_slice(b"OpusHead");
    head.push(1); // version
    head.push(channels as u8);
    head.extend_from_slice(&PRE_SKIP.to_le_bytes());
    head.extend_from_slice(&orig_sample_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // output gain
    head.push(cm.family);
    if cm.family != 0 {
        head.push(cm.streams as u8);
        head.push(cm.coupled as u8);
        head.extend_from_slice(&cm.mapping);
    }
    Ok(head)
}

fn build_opus_tags(language: [u8; 3], name: &str, extra: &[(String, String)]) -> Vec<u8> {
    let mut comments = Vec::new();
    let has_language = extra
        .iter()
        .any(|(key, _)| key.eq_ignore_ascii_case("language"));
    if language != *b"und" && !has_language {
        if let Ok(s) = std::str::from_utf8(&language) {
            comments.push(format!("LANGUAGE={}", s.to_ascii_lowercase()));
        }
    }
    let has_title = extra
        .iter()
        .any(|(key, _)| key.eq_ignore_ascii_case("title"));
    if !name.is_empty() && name != "Sound" && !has_title {
        comments.push(format!("TITLE={name}"));
    }
    for (key, value) in extra {
        if key.trim().is_empty() || value.trim().is_empty() {
            continue;
        }
        let upper = key.to_ascii_uppercase();
        comments.push(format!("{upper}={value}"));
    }
    let mut pkt = Vec::new();
    pkt.extend_from_slice(b"OpusTags");
    pkt.extend_from_slice(&0u32.to_le_bytes()); // empty vendor string (zero provenance)
    pkt.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for c in comments {
        pkt.extend_from_slice(&(c.len() as u32).to_le_bytes());
        pkt.extend_from_slice(c.as_bytes());
    }
    pkt
}

struct OpusHead {
    channels: usize,
    pre_skip: usize,
    orig_sample_rate: u32,
    output_gain: f64,
    streams: usize,
    coupled: usize,
    mapping: Vec<u8>,
}

fn parse_opus_head(head: &[u8]) -> Result<OpusHead, String> {
    if head.len() < 19 || &head[..8] != b"OpusHead" {
        return Err("Invalid OpusHead packet".into());
    }
    if (head[8] & 0xF0) != 0 {
        return Err(format!("Unsupported OpusHead version {}", head[8]));
    }
    let channels = usize::from(head[9]);
    if channels == 0 || channels > 255 {
        return Err("OpusHead specifies zero channels".into());
    }
    let pre_skip = usize::from(u16::from_le_bytes([head[10], head[11]]));
    let orig_sample_rate = u32::from_le_bytes([head[12], head[13], head[14], head[15]]);
    let gain_q8 = i16::from_le_bytes([head[16], head[17]]);
    let output_gain = 10.0f64.powf(f64::from(gain_q8) / (20.0 * 256.0));
    let family = head[18];

    let (streams, coupled, mapping) = if family == 0 {
        if channels > 2 {
            return Err("OpusHead family 0 supports at most 2 channels".into());
        }
        (1, usize::from(channels == 2), (0..channels as u8).collect())
    } else {
        if head.len() < 21 + channels {
            return Err("OpusHead channel mapping table is truncated".into());
        }
        let streams = usize::from(head[19]);
        let coupled = usize::from(head[20]);
        if streams == 0 || coupled > streams {
            return Err("Invalid OpusHead stream/coupled counts".into());
        }
        (streams, coupled, head[21..21 + channels].to_vec())
    };

    Ok(OpusHead {
        channels,
        pre_skip,
        orig_sample_rate: if orig_sample_rate == 0 {
            48_000
        } else {
            orig_sample_rate
        },
        output_gain,
        streams,
        coupled,
        mapping,
    })
}

fn parse_opus_tags(tags: &[u8]) -> ([u8; 3], String) {
    let mut language = *b"und";
    let mut name = "Sound".to_owned();
    if tags.len() < 16 || &tags[..8] != b"OpusTags" {
        return (language, name);
    }
    let vlen = u32::from_le_bytes([tags[8], tags[9], tags[10], tags[11]]) as usize;
    let mut pos = 12usize.saturating_add(vlen);
    if pos + 4 > tags.len() {
        return (language, name);
    }
    let count =
        u32::from_le_bytes([tags[pos], tags[pos + 1], tags[pos + 2], tags[pos + 3]]) as usize;
    pos += 4;
    for _ in 0..count {
        if pos + 4 > tags.len() {
            break;
        }
        let clen =
            u32::from_le_bytes([tags[pos], tags[pos + 1], tags[pos + 2], tags[pos + 3]]) as usize;
        pos += 4;
        if pos + clen > tags.len() {
            break;
        }
        if let Ok(entry) = std::str::from_utf8(&tags[pos..pos + clen]) {
            if let Some((k, v)) = entry.split_once('=') {
                if k.eq_ignore_ascii_case("LANGUAGE") {
                    language = normalize_language_code(v);
                } else if k.eq_ignore_ascii_case("TITLE") && !v.trim().is_empty() {
                    name = v.trim().to_owned();
                }
            }
        }
        pos += clen;
    }
    (language, name)
}

fn write_opus_frame_len(out: &mut Vec<u8>, len: usize) {
    if len < 252 {
        out.push(len as u8);
    } else {
        out.push((252 + (len & 3)) as u8);
        out.push(((len - 252) >> 2) as u8);
    }
}

fn read_opus_frame_len(data: &[u8], pos: &mut usize) -> Result<usize, String> {
    if *pos >= data.len() {
        return Err("Truncated Opus frame length".into());
    }
    let b0 = usize::from(data[*pos]);
    *pos += 1;
    if b0 < 252 {
        Ok(b0)
    } else {
        if *pos >= data.len() {
            return Err("Truncated 2-byte Opus frame length".into());
        }
        let b1 = usize::from(data[*pos]);
        *pos += 1;
        Ok(4 * b1 + b0)
    }
}

struct ParsedSubpacket<'a> {
    config: u8,
    stereo: bool,
    frames: Vec<&'a [u8]>,
}

fn parse_opus_subpacket<'a>(
    packet: &'a [u8],
    pos: &mut usize,
    self_delimited: bool,
) -> Result<ParsedSubpacket<'a>, String> {
    if *pos >= packet.len() {
        return Err("Empty Opus packet".into());
    }
    let toc = packet[*pos];
    *pos += 1;
    let config = toc >> 3;
    let stereo = ((toc >> 2) & 1) != 0;
    let code = toc & 3;
    let mut frames = Vec::new();

    match code {
        0 => {
            let len = if self_delimited {
                read_opus_frame_len(packet, pos)?
            } else {
                packet.len() - *pos
            };
            if *pos + len > packet.len() {
                return Err("Opus code-0 frame truncated".into());
            }
            frames.push(&packet[*pos..*pos + len]);
            *pos += len;
        }
        1 => {
            let len = if self_delimited {
                read_opus_frame_len(packet, pos)?
            } else {
                let rem = packet.len() - *pos;
                if rem % 2 != 0 {
                    return Err("Opus code-1 packet has odd byte length".into());
                }
                rem / 2
            };
            if *pos + 2 * len > packet.len() {
                return Err("Opus code-1 frames truncated".into());
            }
            frames.push(&packet[*pos..*pos + len]);
            *pos += len;
            frames.push(&packet[*pos..*pos + len]);
            *pos += len;
        }
        2 => {
            let l1 = read_opus_frame_len(packet, pos)?;
            let l2 = if self_delimited {
                read_opus_frame_len(packet, pos)?
            } else {
                packet
                    .len()
                    .checked_sub(*pos + l1)
                    .ok_or("Opus code-2 frame truncated")?
            };
            if *pos + l1 + l2 > packet.len() {
                return Err("Opus code-2 frames truncated".into());
            }
            frames.push(&packet[*pos..*pos + l1]);
            *pos += l1;
            frames.push(&packet[*pos..*pos + l2]);
            *pos += l2;
        }
        3 => {
            if *pos >= packet.len() {
                return Err("Opus code-3 frame count missing".into());
            }
            let fc = packet[*pos];
            *pos += 1;
            let vbr = (fc & 0x80) != 0;
            let padded = (fc & 0x40) != 0;
            let count = usize::from(fc & 0x3F);
            if count == 0 {
                return Err("Opus code-3 frame count is zero".into());
            }
            let mut pad = 0usize;
            if padded {
                loop {
                    if *pos >= packet.len() {
                        return Err("Opus code-3 padding truncated".into());
                    }
                    let b = usize::from(packet[*pos]);
                    *pos += 1;
                    pad += if b == 255 { 254 } else { b };
                    if b < 255 {
                        break;
                    }
                }
            }
            if vbr {
                let mut lens = Vec::with_capacity(count);
                for _ in 0..(count - 1) {
                    lens.push(read_opus_frame_len(packet, pos)?);
                }
                let last_len = if self_delimited {
                    read_opus_frame_len(packet, pos)?
                } else {
                    let sum_prev: usize = lens.iter().sum();
                    packet
                        .len()
                        .checked_sub(*pos + sum_prev + pad)
                        .ok_or("Opus code-3 VBR frame truncated")?
                };
                lens.push(last_len);
                for l in lens {
                    if *pos + l > packet.len() {
                        return Err("Opus code-3 VBR payload truncated".into());
                    }
                    frames.push(&packet[*pos..*pos + l]);
                    *pos += l;
                }
            } else {
                let len = if self_delimited {
                    read_opus_frame_len(packet, pos)?
                } else {
                    let rem = packet
                        .len()
                        .checked_sub(*pos + pad)
                        .ok_or("Opus code-3 padding overflow")?;
                    if rem % count != 0 {
                        return Err("Opus code-3 CBR length not divisible by frame count".into());
                    }
                    rem / count
                };
                for _ in 0..count {
                    if *pos + len > packet.len() {
                        return Err("Opus code-3 CBR payload truncated".into());
                    }
                    frames.push(&packet[*pos..*pos + len]);
                    *pos += len;
                }
            }
            if *pos + pad > packet.len() {
                return Err("Opus code-3 trailing padding truncated".into());
            }
            *pos += pad;
        }
        _ => unreachable!(),
    }

    Ok(ParsedSubpacket {
        config,
        stereo,
        frames,
    })
}

fn celt_config_params(config: u8) -> Result<(usize, usize, usize), String> {
    if config < 16 {
        return Err(format!(
            "Opus packet config {config} uses SILK/Hybrid mode; CELT-only configs (16..=31) are supported"
        ));
    }
    let band_group = (config - 16) / 4;
    let lm = usize::from((config - 16) % 4);
    let end_band = match band_group {
        0 => 13, // Narrowband (4 kHz)
        1 => 17, // Wideband (8 kHz)
        2 => 19, // Super-wideband (12 kHz)
        _ => 21, // Fullband (20 kHz)
    };
    Ok((0, end_band, lm))
}

// ---------------------------------------------------------------------------
// Public API: Ogg Opus & Matroska A_OPUS
// ---------------------------------------------------------------------------

/// Encode one `PcmTrack` into RFC 7845 `OpusHead` + raw Opus packets + total
/// 48 kHz granule count (including `PRE_SKIP`), reusable for both Ogg Opus and
/// Matroska `A_OPUS`.
pub fn encode_opus_packets(
    track: &PcmTrack,
    bitrate_kbps: u32,
) -> Result<(Vec<u8>, Vec<Vec<u8>>, u64), String> {
    if track.samples.is_empty() {
        return Err("Cannot encode empty Opus track".into());
    }
    let ch = track.channels;
    let cm = build_channel_mapping(ch)?;
    let head = build_opus_head(ch, track.sample_rate)?;

    let pcm48 = if track.sample_rate == 48_000 {
        track.samples.clone()
    } else {
        resample_f32(&track.samples, ch, track.sample_rate, 48_000)
    };
    let total_48k_frames = pcm48.len() / ch;

    // Total bytes per 20ms packet distributed across streams proportionally to channels
    let kbps = bitrate_kbps.clamp(32, 510);
    let total_pkt_bytes = ((kbps as usize * 1000) / (8 * 50)).max(24 * cm.streams);

    let mut encoders: Vec<CeltStreamEncoder> = (0..cm.streams)
        .map(|s| CeltStreamEncoder::new(if s < cm.coupled { 2 } else { 1 }))
        .collect();

    // Reverse map from stream channel index -> source channel index
    let total_stream_ch = cm.coupled * 2 + (cm.streams - cm.coupled);
    let mut rev_map: Vec<Option<usize>> = vec![None; total_stream_ch];
    for (out_ch, &mapped) in cm.mapping.iter().enumerate() {
        if usize::from(mapped) < total_stream_ch {
            rev_map[usize::from(mapped)] = Some(out_ch);
        }
    }

    // Pad trailing samples by PRE_SKIP + round up to 960-sample frames so overlap flushes cleanly
    let frame_len = SHORT_MDCT_SIZE << MAX_LM; // 960
    let padded_frames = total_48k_frames + usize::from(PRE_SKIP);
    let num_packets = padded_frames.div_ceil(frame_len);
    let mut packets = Vec::with_capacity(num_packets);

    for pkt_idx in 0..num_packets {
        let start_frame = pkt_idx * frame_len;
        let mut packet = Vec::with_capacity(total_pkt_bytes + 4 * cm.streams);

        for s in 0..cm.streams {
            let sc = if s < cm.coupled { 2 } else { 1 };
            let mut stream_pcm = vec![0.0f32; frame_len * sc];
            for f in 0..frame_len {
                let src_f = start_frame + f;
                if src_f < total_48k_frames {
                    for local_c in 0..sc {
                        let stream_ch_idx = if s < cm.coupled {
                            2 * s + local_c
                        } else {
                            cm.coupled * 2 + (s - cm.coupled)
                        };
                        if let Some(src_ch) = rev_map[stream_ch_idx] {
                            stream_pcm[f * sc + local_c] = pcm48[src_f * ch + src_ch];
                        }
                    }
                }
            }

            let stream_bytes = ((total_pkt_bytes * sc) / ch.max(1)).clamp(20, 1275);
            let celt_frame = encoders[s].encode_frame(&stream_pcm, stream_bytes);
            // TOC: config=31 (FB 20ms CELT), stereo bit, code=0
            let toc = (31u8 << 3) | (u8::from(sc == 2) << 2);
            packet.push(toc);
            if s + 1 < cm.streams {
                write_opus_frame_len(&mut packet, celt_frame.len());
            }
            packet.extend_from_slice(&celt_frame);
        }
        packets.push(packet);
    }

    let final_granule = u64::from(PRE_SKIP) + total_48k_frames as u64;
    Ok((head, packets, final_granule))
}

/// Encode one or more `PcmTrack`s into an RFC 7845 / RFC 3533 Ogg Opus container.
///
/// `comments` are the Vorbis comment fields the tag packet carries; the
/// first track's language and name supply the stream's own LANGUAGE and
/// TITLE unless an explicit field replaces them.
pub fn encode_ogg_opus(
    tracks: &[PcmTrack],
    bitrate_kbps: u32,
    comments: &[(String, String)],
) -> Result<Vec<u8>, String> {
    if tracks.is_empty() {
        return Err("Cannot encode Ogg Opus with zero audio tracks".into());
    }
    let mut encoded = Vec::with_capacity(tracks.len());
    for (idx, track) in tracks.iter().enumerate() {
        let (head, packets, final_granule) = encode_opus_packets(track, bitrate_kbps)?;
        let tags = build_opus_tags(track.language, &track.name, comments);
        encoded.push(((idx + 1) as u32, head, tags, packets, final_granule));
    }

    let mut out = Vec::new();
    let mut seqs = vec![0u32; encoded.len()];

    // RFC 3533: all BOS pages first
    for (i, (serial, head, _, _, _)) in encoded.iter().enumerate() {
        write_packet_pages(&mut out, *serial, &mut seqs[i], head, 0, true, false);
    }
    // Then OpusTags comment header pages
    for (i, (serial, _, tags, _, _)) in encoded.iter().enumerate() {
        write_packet_pages(&mut out, *serial, &mut seqs[i], tags, 0, false, false);
    }
    // Then audio data packets
    let frame_len = (SHORT_MDCT_SIZE << MAX_LM) as u64;
    for (i, (serial, _, _, packets, final_granule)) in encoded.iter().enumerate() {
        let count = packets.len();
        for (pidx, pkt) in packets.iter().enumerate() {
            let is_last = pidx + 1 == count;
            let granule = if is_last {
                *final_granule
            } else {
                ((pidx + 1) as u64) * frame_len
            };
            write_packet_pages(
                &mut out,
                *serial,
                &mut seqs[i],
                pkt,
                granule,
                false,
                is_last,
            );
        }
    }
    Ok(out)
}

/// Stateful per-packet Opus decoder that decodes one Matroska `A_OPUS` packet
/// at a time under the R16 memory budget without retaining full-track PCM.
pub struct OpusStreamDecoder {
    head: OpusHead,
    decoders: Vec<CeltStreamDecoder>,
    remaining_pre_skip: u64,
    _lease: crate::memory_budget::BudgetLease,
}

impl OpusStreamDecoder {
    pub fn new(head_bytes: &[u8]) -> Result<Self, String> {
        Self::from_head(head_bytes)
    }

    /// Decode one Opus packet into interleaved 48 kHz `f32` PCM samples
    /// appended to `out`, trimming any remaining `pre_skip` samples.
    pub fn decode_packet(&mut self, pkt: &[u8], out: &mut Vec<f32>) -> Result<(), String> {
        if pkt.is_empty() {
            return Ok(());
        }
        let mut pos = 0usize;
        let mut stream_outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(self.head.streams);
        let mut pkt_frames = 0usize;
        let mut leases = Vec::with_capacity(self.head.streams);

        for s in 0..self.head.streams {
            let self_delim = s + 1 < self.head.streams;
            let sub = parse_opus_subpacket(pkt, &mut pos, self_delim)?;
            let (start_b, end_b, lm) = celt_config_params(sub.config)?;
            let stream_ch = usize::from(sub.stereo) + 1;
            let out_ch = self.decoders[s].channels;
            let frame_est = (120u64 << lm)
                .checked_mul(sub.frames.len() as u64)
                .and_then(|v| v.checked_mul(out_ch as u64))
                .and_then(|v| v.checked_mul(std::mem::size_of::<f32>() as u64))
                .ok_or("Opus frame buffer byte count overflow")?;
            let _pkt_lease = crate::memory_budget::BudgetLease::reserve(
                "mkv-audio-opus-frame",
                frame_est,
                false,
            )?;
            leases.push(_pkt_lease);
            let mut stream_pcm = Vec::new();
            for frame_bytes in sub.frames {
                let decoded =
                    self.decoders[s].decode_frame(frame_bytes, start_b, end_b, stream_ch, lm)?;
                stream_pcm.extend_from_slice(&decoded);
            }
            let frames = stream_pcm.len() / out_ch;
            if s == 0 {
                pkt_frames = frames;
            }
            stream_outputs.push((out_ch, stream_pcm));
        }

        let start_len = out.len();
        out.resize(start_len + pkt_frames * self.head.channels, 0.0);
        for f in 0..pkt_frames {
            for out_c in 0..self.head.channels {
                let mapped = usize::from(self.head.mapping[out_c]);
                let sample = if mapped == 255 {
                    0.0
                } else if mapped < self.head.coupled * 2 {
                    let s = mapped / 2;
                    let lc = mapped % 2;
                    let (sc, ref buf) = stream_outputs[s];
                    buf.get(f * sc + lc).copied().unwrap_or(0.0)
                } else {
                    let s = self.head.coupled + (mapped - self.head.coupled * 2);
                    if s < stream_outputs.len() {
                        let (sc, ref buf) = stream_outputs[s];
                        buf.get(f * sc).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    }
                };
                out[start_len + f * self.head.channels + out_c] =
                    (f64::from(sample) * self.head.output_gain) as f32;
            }
        }

        let skip = self.remaining_pre_skip.min(pkt_frames as u64);
        out.drain(start_len..start_len + skip as usize * self.head.channels);
        self.remaining_pre_skip -= skip;
        Ok(())
    }

    pub fn from_head(head_bytes: &[u8]) -> Result<Self, String> {
        let head = parse_opus_head(head_bytes)?;
        let state_bytes = (head.streams as u64)
            .checked_mul(std::mem::size_of::<CeltStreamDecoder>() as u64)
            .ok_or("Opus decoder state byte count overflow")?;
        let lease = crate::memory_budget::BudgetLease::reserve(
            "mkv-audio-opus-decoder",
            state_bytes,
            false,
        )?;
        let mut decoders = Vec::new();
        decoders
            .try_reserve_exact(head.streams)
            .map_err(|_| "Unable to allocate Opus stream decoders")?;
        for s in 0..head.streams {
            decoders.push(CeltStreamDecoder::new(if s < head.coupled { 2 } else { 1 }));
        }
        Ok(Self {
            remaining_pre_skip: head.pre_skip as u64,
            head,
            decoders,
            _lease: lease,
        })
    }

    pub fn sample_rate(&self) -> u32 {
        48_000
    }

    pub fn channels(&self) -> usize {
        self.head.channels
    }

    /// Decode one Opus packet and return the number of playable 48 kHz PCM
    /// sample frames after accounting for `OpusHead.pre_skip`, releasing the
    /// packet's decoded PCM immediately.
    pub fn decode_packet_frame_count(&mut self, pkt: &[u8]) -> Result<u64, String> {
        let mut pos = 0usize;
        let mut pkt_frames = 0u64;
        for s in 0..self.head.streams {
            let self_delim = s + 1 < self.head.streams;
            let sub = parse_opus_subpacket(pkt, &mut pos, self_delim)?;
            let (start_b, end_b, lm) = celt_config_params(sub.config)?;
            let stream_ch = usize::from(sub.stereo) + 1;
            let out_ch = self.decoders[s].channels.max(1);
            let frame_est = (120u64 << lm)
                .checked_mul(sub.frames.len() as u64)
                .and_then(|v| v.checked_mul(out_ch as u64))
                .and_then(|v| v.checked_mul(std::mem::size_of::<f32>() as u64))
                .ok_or("Opus frame buffer byte count overflow")?;
            let _pkt_lease = crate::memory_budget::BudgetLease::reserve(
                "mkv-audio-opus-frame",
                frame_est,
                false,
            )?;
            let mut stream_frames = 0u64;
            for frame_bytes in sub.frames {
                let decoded =
                    self.decoders[s].decode_frame(frame_bytes, start_b, end_b, stream_ch, lm)?;
                let frames = (decoded.len() / out_ch) as u64;
                stream_frames = stream_frames
                    .checked_add(frames)
                    .ok_or("Opus packet frame count overflow")?;
            }
            if s == 0 {
                pkt_frames = stream_frames;
            }
        }
        let skipped = self.remaining_pre_skip.min(pkt_frames);
        self.remaining_pre_skip -= skipped;
        Ok(pkt_frames - skipped)
    }
}

/// Decode raw Opus packets using an `OpusHead` header (used for Matroska `A_OPUS`
/// and Ogg Opus).
pub fn decode_opus_packets(
    head_bytes: &[u8],
    packets: &[Vec<u8>],
    granule_limit: Option<u64>,
) -> Result<PcmTrack, String> {
    let head = parse_opus_head(head_bytes)?;
    let mut decoders: Vec<CeltStreamDecoder> = (0..head.streams)
        .map(|s| CeltStreamDecoder::new(if s < head.coupled { 2 } else { 1 }))
        .collect();

    let mut pcm48 = Vec::<f32>::new();
    for pkt in packets {
        let mut pos = 0usize;
        let mut stream_outputs: Vec<(usize, Vec<f32>)> = Vec::with_capacity(head.streams);
        let mut pkt_frames = 0usize;

        for s in 0..head.streams {
            let self_delim = s + 1 < head.streams;
            let sub = parse_opus_subpacket(pkt, &mut pos, self_delim)?;
            let (start_b, end_b, lm) = celt_config_params(sub.config)?;
            let stream_ch = usize::from(sub.stereo) + 1;
            let out_ch = decoders[s].channels;
            let mut stream_pcm = Vec::new();
            for frame_bytes in sub.frames {
                let decoded =
                    decoders[s].decode_frame(frame_bytes, start_b, end_b, stream_ch, lm)?;
                stream_pcm.extend_from_slice(&decoded);
            }
            let frames = stream_pcm.len() / out_ch;
            if s == 0 {
                pkt_frames = frames;
            }
            stream_outputs.push((out_ch, stream_pcm));
        }

        // Assemble multi-channel interleaved frame according to OpusHead channel mapping
        let base = pcm48.len();
        pcm48.resize(base + pkt_frames * head.channels, 0.0);
        for f in 0..pkt_frames {
            for out_c in 0..head.channels {
                let mapped = usize::from(head.mapping[out_c]);
                let sample = if mapped == 255 {
                    0.0
                } else if mapped < head.coupled * 2 {
                    let s = mapped / 2;
                    let lc = mapped % 2;
                    let (sc, ref buf) = stream_outputs[s];
                    buf.get(f * sc + lc).copied().unwrap_or(0.0)
                } else {
                    let s = head.coupled + (mapped - head.coupled * 2);
                    if s < stream_outputs.len() {
                        let (sc, ref buf) = stream_outputs[s];
                        buf.get(f * sc).copied().unwrap_or(0.0)
                    } else {
                        0.0
                    }
                };
                pcm48[base + f * head.channels + out_c] =
                    (f64::from(sample) * head.output_gain) as f32;
            }
        }
    }

    // Apply granule truncation first (at 48 kHz including pre_skip), then trim pre_skip
    if let Some(limit) = granule_limit {
        if limit > 0 {
            let max_samples = (limit as usize).saturating_mul(head.channels);
            if pcm48.len() > max_samples {
                pcm48.truncate(max_samples);
            }
        }
    }
    let skip_samples = head.pre_skip.saturating_mul(head.channels);
    if skip_samples < pcm48.len() {
        pcm48.drain(..skip_samples);
    }
    if pcm48.is_empty() {
        return Err("Opus stream decoded zero audio frames".into());
    }

    // Resample back to original input sample rate if non-48kHz was recorded in OpusHead?
    // RFC 7845 specifies decoding at 48 kHz (native Opus rate); keep 48 kHz precision directly.
    let _ = head.orig_sample_rate;
    Ok(PcmTrack::new(48_000, head.channels, pcm48))
}

/// Decode one Ogg Opus logical bitstream from its `OpusHead`, `OpusTags`, and
/// audio packets.
pub fn decode_opus_stream(
    head: &[u8],
    tags: &[u8],
    audio_packets: &[Vec<u8>],
    granule_limit: Option<u64>,
) -> Result<PcmTrack, String> {
    let mut track = decode_opus_packets(head, audio_packets, granule_limit)?;
    let (language, name) = parse_opus_tags(tags);
    track.language = language;
    track.name = name;
    Ok(track)
}

/// Verify an Ogg Opus file's `OggS` CRC-32, `OpusHead`/`OpusTags` headers, and
/// real audio decodability.
pub fn verify_ogg_opus(bytes: &[u8]) -> Result<(), String> {
    let streams = demux_ogg(bytes)?;
    let mut found = false;
    for s in &streams {
        let Some(bos) = s.packets.first() else {
            continue;
        };
        if bos.len() >= 19 && &bos[..8] == b"OpusHead" {
            if s.packets.len() < 3 || !s.packets[1].starts_with(b"OpusTags") {
                return Err(
                    "Ogg Opus verification failed: missing OpusTags or audio packets".into(),
                );
            }
            let track = decode_opus_stream(
                &s.packets[0],
                &s.packets[1],
                &s.packets[2..],
                (s.last_granule > 0).then_some(s.last_granule),
            )?;
            if track.frames() == 0 {
                return Err("Ogg Opus verification failed: decoded zero frames".into());
            }
            found = true;
        }
    }
    if !found {
        return Err("Ogg Opus verification failed: missing OpusHead identification header".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_stereo_and_multitrack_roundtrip_preserves_signal_and_metadata() {
        let rate = 48_000u32;
        let frames = 48_000usize;
        let make = |freq: f64, amp: f32, lang: [u8; 3], name: &str| {
            let samples: Vec<f32> = (0..frames)
                .flat_map(|i| {
                    let t = i as f64 / f64::from(rate);
                    let v = (2.0 * PI * freq * t).sin() as f32 * amp;
                    [v, v * 0.75]
                })
                .collect();
            let mut tr = PcmTrack::new(rate, 2, samples);
            tr.language = lang;
            tr.name = name.to_owned();
            tr
        };
        let eng = make(440.0, 0.45, *b"eng", "English");
        let spa = make(660.0, 0.35, *b"spa", "Spanish");

        let bytes = encode_ogg_opus(&[eng.clone(), spa.clone()], 192, &[]).unwrap();
        assert_eq!(&bytes[..4], b"OggS");
        verify_ogg_opus(&bytes).unwrap();

        let decoded = super::super::ogg::decode_ogg(&bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].language, *b"eng");
        assert_eq!(decoded[0].name, "English");
        assert_eq!(decoded[1].language, *b"spa");
        assert_eq!(decoded[1].name, "Spanish");
        assert_eq!(decoded[0].frames(), frames);

        let rms = |s: &[f32]| {
            (s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / s.len() as f64).sqrt()
        };
        let db_diff =
            (20.0 * (rms(&decoded[0].samples[2000..]) / rms(&eng.samples[2000..])).log10()).abs();
        assert!(db_diff < 0.4, "Opus stereo RMS drift {db_diff} dB");
    }

    #[test]
    fn opus_5_1_multistream_roundtrip_preserves_six_channels() {
        let rate = 48_000u32;
        let frames = 9_600usize;
        let mut samples = Vec::with_capacity(frames * 6);
        for i in 0..frames {
            let t = i as f64 / f64::from(rate);
            for ch in 0..6 {
                let freq = 220.0 + 110.0 * ch as f64;
                samples.push(((2.0 * PI * freq * t).sin() * 0.35) as f32);
            }
        }
        let mut tr = PcmTrack::new(rate, 6, samples.clone());
        tr.language = *b"eng";
        tr.name = "Surround".to_owned();
        let bytes = encode_ogg_opus(&[tr], 320, &[]).unwrap();
        verify_ogg_opus(&bytes).unwrap();
        let decoded = super::super::ogg::decode_ogg(&bytes).unwrap();
        assert_eq!(decoded[0].channels, 6);
        assert_eq!(decoded[0].frames(), frames);
        let rms = |s: &[f32]| {
            (s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / s.len() as f64).sqrt()
        };
        let db_diff =
            (20.0 * (rms(&decoded[0].samples[1200..]) / rms(&samples[1200..])).log10()).abs();
        assert!(db_diff < 0.6, "Opus 5.1 RMS drift {db_diff} dB");
    }
}
