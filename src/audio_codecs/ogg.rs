//! Pure-Rust RFC 3533 Ogg container muxer/demuxer and Xiph Vorbis I audio
//! encoder and decoder.
//!
//! Supports multiplexed multi-logical-bitstream Ogg streams so multi-track
//! audio preserves every track with English first plus `LANGUAGE` and `TITLE`
//! playback-only comments (empty vendor string, zero provenance).
//!
//! Decodes Ogg Vorbis I (`\x01vorbis`), Ogg Opus (`OpusHead`), and Ogg FLAC
//! (`\x7fFLAC`). Encodes genuine Xiph Vorbis I (`\x01vorbis`, `\x03vorbis`,
//! `\x05vorbis`, Floor 1, Residue 1, radix-2 FFT MDCT/IMDCT) for `.ogg`/`.oga`
//! and delegates `.opus` to `super::opus`.

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::OnceLock;

use super::{normalize_language_code, PcmTrack};

// ---------------------------------------------------------------------------
// RFC 3533 Ogg Container (OggS)
// ---------------------------------------------------------------------------

fn ogg_crc_table() -> &'static [u32; 256] {
    static TABLE: OnceLock<[u32; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256 {
            let mut r = (i as u32) << 24;
            for _ in 0..8 {
                r = if (r & 0x8000_0000) != 0 {
                    (r << 1) ^ 0x04C1_1DB7
                } else {
                    r << 1
                };
            }
            t[i] = r;
        }
        t
    })
}

pub(crate) fn ogg_crc32(data: &[u8]) -> u32 {
    let table = ogg_crc_table();
    let mut crc = 0u32;
    for &b in data {
        crc = (crc << 8) ^ table[(((crc >> 24) as u8) ^ b) as usize];
    }
    crc
}

/// Build one RFC 3533 OggS page with valid CRC-32.
pub(crate) fn build_ogg_page(
    header_type: u8,
    granule_position: u64,
    serial: u32,
    sequence: u32,
    segments: &[&[u8]],
) -> Vec<u8> {
    let payload_len: usize = segments.iter().map(|s| s.len()).sum();
    let mut page = Vec::with_capacity(27 + segments.len() + payload_len);
    page.extend_from_slice(b"OggS");
    page.push(0); // stream_structure_version
    page.push(header_type);
    page.extend_from_slice(&granule_position.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&sequence.to_le_bytes());
    page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
    page.push(segments.len() as u8);
    for seg in segments {
        page.push(seg.len() as u8);
    }
    for seg in segments {
        page.extend_from_slice(seg);
    }
    let crc = ogg_crc32(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

/// Split one logical packet into one or more OggS pages (handling packets > 255*255 bytes).
pub(crate) fn write_packet_pages(
    out: &mut Vec<u8>,
    serial: u32,
    seq: &mut u32,
    packet: &[u8],
    granule: u64,
    is_bos: bool,
    is_eos: bool,
) {
    let mut lacing: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    loop {
        let take = 255.min(packet.len() - pos);
        lacing.push(&packet[pos..pos + take]);
        pos += take;
        if take < 255 {
            break;
        }
    }
    let mut idx = 0usize;
    let mut continued = false;
    while idx < lacing.len() {
        let take = 255.min(lacing.len() - idx);
        let is_last = idx + take == lacing.len();
        let mut flags = 0u8;
        if continued {
            flags |= 0x01;
        }
        if is_bos && !continued {
            flags |= 0x02;
        }
        if is_eos && is_last {
            flags |= 0x04;
        }
        let page_granule = if is_last { granule } else { u64::MAX };
        let page = build_ogg_page(flags, page_granule, serial, *seq, &lacing[idx..idx + take]);
        out.extend_from_slice(&page);
        *seq += 1;
        idx += take;
        continued = true;
    }
}

/// Pack a batch of completed audio packets into as few OggS pages as the
/// 255-lacing-segment and 4096-byte page limits allow. Every page completes at
/// least one packet, so its granule position is that last packet's granule, and
/// the final page of the batch carries the end-of-stream flag. A packet larger
/// than a whole page falls back to continuation pages via `write_packet_pages`.
pub(crate) fn write_packed_audio_pages<P: AsRef<[u8]>>(
    out: &mut Vec<u8>,
    serial: u32,
    seq: &mut u32,
    packets: &[(P, u64)],
) {
    let count = packets.len();
    let mut idx = 0usize;
    while idx < count {
        let (first_pkt, first_gran) = &packets[idx];
        let first_pkt = first_pkt.as_ref();
        let first_segs = first_pkt.len() / 255 + 1;
        if first_segs > 255 || (*first_gran == 0 && idx == 0 && count > 1) {
            write_packet_pages(out, serial, seq, first_pkt, *first_gran, false, idx + 1 == count);
            idx += 1;
            continue;
        }
        let mut lacing: Vec<&[u8]> = Vec::with_capacity(255);
        let mut payload_bytes = 0usize;
        let mut page_granule = *first_gran;
        while idx < count {
            let (pkt, gran) = &packets[idx];
            let pkt = pkt.as_ref();
            let pkt_segs = pkt.len() / 255 + 1;
            if !lacing.is_empty()
                && (lacing.len() + pkt_segs > 255 || payload_bytes + pkt.len() > 4096)
            {
                break;
            }
            let mut pos = 0usize;
            loop {
                let take = 255.min(pkt.len() - pos);
                lacing.push(&pkt[pos..pos + take]);
                pos += take;
                if take < 255 {
                    break;
                }
            }
            payload_bytes += pkt.len();
            page_granule = *gran;
            idx += 1;
        }
        let flags = if idx == count { 0x04 } else { 0x00 };
        let page = build_ogg_page(flags, page_granule, serial, *seq, &lacing);
        out.extend_from_slice(&page);
        *seq += 1;
    }
}

/// One demuxed Ogg logical bitstream: serial number, packets in order, and final granule position.
pub(crate) struct OggStream {
    pub packets: Vec<Vec<u8>>,
    pub last_granule: u64,
}

/// Demux an Ogg container into its logical bitstreams in BOS appearance order,
/// verifying every page's `OggS` magic and CRC-32 checksum.
pub(crate) fn demux_ogg(bytes: &[u8]) -> Result<Vec<OggStream>, String> {
    if bytes.len() < 27 || &bytes[..4] != b"OggS" {
        return Err("File is not an Ogg container".into());
    }
    let mut pos = 0usize;
    let mut order: Vec<u32> = Vec::new();
    let mut streams: BTreeMap<u32, (Vec<Vec<u8>>, Vec<u8>, u64)> = BTreeMap::new();
    let mut page_count = 0usize;

    while pos < bytes.len() {
        if pos + 27 > bytes.len() || &bytes[pos..pos + 4] != b"OggS" {
            return Err(format!("Invalid OggS page header at byte {pos}"));
        }
        if bytes[pos + 4] != 0 {
            return Err("Unsupported Ogg page version".into());
        }
        let header_type = bytes[pos + 5];
        let granule = u64::from_le_bytes(bytes[pos + 6..pos + 14].try_into().unwrap());
        let serial = u32::from_le_bytes(bytes[pos + 14..pos + 18].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(bytes[pos + 22..pos + 26].try_into().unwrap());
        let page_segments = usize::from(bytes[pos + 26]);
        let table_start = pos + 27;
        let payload_start = table_start + page_segments;
        if payload_start > bytes.len() {
            return Err("Ogg segment table is truncated".into());
        }
        let lacing = &bytes[table_start..payload_start];
        let payload_len: usize = lacing.iter().map(|&v| usize::from(v)).sum();
        let page_end = payload_start + payload_len;
        if page_end > bytes.len() {
            return Err("Ogg page payload is truncated".into());
        }
        // Verify CRC-32 with CRC field zeroed
        let mut page_copy = bytes[pos..page_end].to_vec();
        page_copy[22..26].copy_from_slice(&[0, 0, 0, 0]);
        if ogg_crc32(&page_copy) != expected_crc {
            return Err(format!("Ogg page CRC-32 mismatch at byte {pos}"));
        }

        if !streams.contains_key(&serial) {
            order.push(serial);
            streams.insert(serial, (Vec::new(), Vec::new(), 0));
        }
        let entry = streams.get_mut(&serial).unwrap();
        if (header_type & 0x01) == 0 && !entry.1.is_empty() {
            let finished = std::mem::take(&mut entry.1);
            entry.0.push(finished);
        }
        let mut p = payload_start;
        for &seg_len in lacing {
            let len = usize::from(seg_len);
            entry.1.extend_from_slice(&bytes[p..p + len]);
            p += len;
            if seg_len < 255 {
                let finished = std::mem::take(&mut entry.1);
                entry.0.push(finished);
            }
        }
        if granule != u64::MAX {
            entry.2 = granule;
        }
        pos = page_end;
        page_count += 1;
    }

    if page_count == 0 || order.is_empty() {
        return Err("Ogg container has no logical streams".into());
    }
    let mut out = Vec::with_capacity(order.len());
    for serial in order {
        let (mut packets, pending, last_granule) = streams.remove(&serial).unwrap();
        if !pending.is_empty() {
            packets.push(pending);
        }
        out.push(OggStream {
            packets,
            last_granule,
        });
    }
    Ok(out)
}

/// Build an Ogg container carrying one or more logical bitstreams.
/// Each logical bitstream is `(headers, data_packets_with_granule)`.
/// All BOS pages are written first, followed by secondary header pages, then
/// data pages in interleaved order per RFC 3533 §4.
pub(crate) fn mux_ogg_streams(
    streams: &[(Vec<Vec<u8>>, Vec<(Vec<u8>, u64)>)],
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut seqs = vec![0u32; streams.len()];
    let serials: Vec<u32> = (0..streams.len())
        .map(|i| 0x444C_0001u32.wrapping_add(i as u32))
        .collect();

    // 1. All BOS pages first (RFC 3533 §4)
    for (i, (headers, _)) in streams.iter().enumerate() {
        if let Some(bos) = headers.first() {
            write_packet_pages(&mut out, serials[i], &mut seqs[i], bos, 0, true, false);
        }
    }
    // 2. Remaining header pages for each stream
    for (i, (headers, _)) in streams.iter().enumerate() {
        for hdr in headers.iter().skip(1) {
            write_packet_pages(&mut out, serials[i], &mut seqs[i], hdr, 0, false, false);
        }
    }
    // 3. Audio data pages (pack packets up to 4096 bytes / 255 lacing segments per RFC 3533)
    for (i, (_, packets)) in streams.iter().enumerate() {
        write_packed_audio_pages(&mut out, serials[i], &mut seqs[i], packets);
    }
    out
}

// ---------------------------------------------------------------------------
// Vorbis I LSB-first bit I/O and radix-2 FFT MDCT/IMDCT
// ---------------------------------------------------------------------------

struct LsbWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl LsbWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(512),
            cur: 0,
            bits: 0,
        }
    }

    fn write(&mut self, value: u32, count: u8) {
        for i in 0..count {
            let b = ((value >> i) & 1) as u8;
            self.cur |= b << self.bits;
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn write_bytes(&mut self, data: &[u8]) {
        for &b in data {
            self.write(u32::from(b), 8);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits != 0 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
        self.bytes
    }
}

struct LsbReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> LsbReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn remaining_bits(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    fn read(&mut self, count: u8) -> Result<u32, String> {
        if count == 0 {
            return Ok(0);
        }
        if self.bit_pos + usize::from(count) > self.data.len() * 8 {
            return Err("Vorbis bitstream ended unexpectedly".into());
        }
        let mut out = 0u32;
        for i in 0..count {
            let b = (self.data[self.bit_pos / 8] >> (self.bit_pos % 8)) & 1;
            out |= u32::from(b) << i;
            self.bit_pos += 1;
        }
        Ok(out)
    }
}

fn ilog(v: i32) -> u8 {
    if v <= 0 {
        0
    } else {
        (32 - (v as u32).leading_zeros()) as u8
    }
}

fn vorbis_float32_pack(val: f64) -> u32 {
    if val == 0.0 {
        return 0;
    }
    let sign = if val < 0.0 { 1u32 << 31 } else { 0 };
    let abs = val.abs();
    // mantissa * 2^(exp - 788) with mantissa in [1 .. 0x1fffff]
    let log2 = abs.log2().floor() as i32;
    let shift = 20 - log2;
    let mant = (abs * 2.0f64.powi(shift)).round() as u32;
    let (mant, exp) = if mant > 0x1F_FFFF {
        (mant >> 1, (788 - shift + 1) as u32)
    } else {
        (mant, (788 - shift) as u32)
    };
    sign | ((exp & 0x3FF) << 21) | (mant & 0x1F_FFFF)
}

fn vorbis_float32_unpack(x: u32) -> f64 {
    let mant = (x & 0x1F_FFFF) as f64;
    let sign = (x & 0x8000_0000) != 0;
    let exp = ((x & 0x7FE0_0000) >> 21) as i32;
    let val = mant * 2.0f64.powi(exp - 788);
    if sign { -val } else { val }
}

fn floor1_from_db() -> &'static [f64; 256] {
    static TAB: OnceLock<[f64; 256]> = OnceLock::new();
    TAB.get_or_init(|| {
        let mut t = [0.0f64; 256];
        for i in 0..256 {
            t[i] = 10.0f64.powf((i as f64 - 255.0) * (140.0 / 256.0) / 20.0);
        }
        t[255] = 1.0;
        t
    })
}

fn fft_radix2(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f64);
        let (w_im, w_re) = ang.sin_cos();
        let mut i = 0;
        while i < n {
            let mut ur = 1.0;
            let mut ui = 0.0;
            for k in 0..half {
                let a = i + k;
                let b = a + half;
                let tr = re[b] * ur - im[b] * ui;
                let ti = re[b] * ui + im[b] * ur;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
                let nr = ur * w_re - ui * w_im;
                let ni = ur * w_im + ui * w_re;
                ur = nr;
                ui = ni;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv = 1.0 / (n as f64);
        for i in 0..n {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

fn vorbis_window(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let s = (PI * (i as f64 + 0.5) / (n as f64)).sin();
            (0.5 * PI * s * s).sin()
        })
        .collect()
}

/// Fast O(N log N) forward MDCT of length `n` (power of 2) matching Xiph Vorbis I scaling:
/// `X[k] = (4/N) * sum_{t=0..N-1} x[t] * cos(pi/(2N) * (2t + 1 + N/2) * (2k + 1))`.
fn vorbis_mdct_forward(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let n2 = n / 2;
    let n4 = n / 4;
    let mut f_re = vec![0.0f64; n];
    let mut f_im = vec![0.0f64; n];
    let step = PI / (n as f64);
    for t in 0..n {
        let (s, c) = (-(t as f64 + 0.5 + (n4 as f64)) * step).sin_cos();
        f_re[t] = x[t] * c;
        f_im[t] = x[t] * s;
    }
    fft_radix2(&mut f_re, &mut f_im, false);
    let scale = 4.0 / (n as f64);
    let mut out = vec![0.0f64; n2];
    for k in 0..n2 {
        let phi = -2.0 * PI * (k as f64) * (0.5 + n4 as f64) / (n as f64);
        let (s, c) = phi.sin_cos();
        out[k] = (f_re[k] * c - f_im[k] * s) * scale;
    }
    out
}

/// Fast O(N log N) inverse MDCT matching Xiph Vorbis I scaling:
/// `y[t] = sum_{k=0..N/2-1} X[k] * cos(pi/(2N) * (2t + 1 + N/2) * (2k + 1))`.
fn vorbis_imdct(spec: &[f64]) -> Vec<f64> {
    let n2 = spec.len();
    let n = n2 * 2;
    let n4 = n / 4;
    let mut f_re = vec![0.0f64; n];
    let mut f_im = vec![0.0f64; n];
    for k in 0..n2 {
        let phi = 2.0 * PI * (k as f64 + 0.5) * (0.5 + n4 as f64) / (n as f64);
        let (s, c) = phi.sin_cos();
        f_re[k] = spec[k] * c;
        f_im[k] = spec[k] * s;
    }
    fft_radix2(&mut f_re, &mut f_im, true);
    let mut out = vec![0.0f64; n];
    for t in 0..n {
        let phi = PI * (t as f64) / (n as f64);
        let (s, c) = phi.sin_cos();
        // Undo 1/N from inverse FFT (want raw sum, not divided by N)
        out[t] = (f_re[t] * c - f_im[t] * s) * (n as f64);
    }
    out
}

// ---------------------------------------------------------------------------
// Vorbis I Codebooks, Floor 1, Residue 0/1/2
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct VorbisCodebook {
    dimensions: usize,
    lengths: Vec<u8>,
    /// Bit-reversed (LSB-first transmit order) codewords for encoding.
    codes: Vec<u32>,
    /// Binary trie `(left, right, symbol)` for decoding.
    tree: Vec<(usize, usize, i32)>,
    /// Decoded value vectors (`entries * dimensions`), if lookup_type > 0.
    vq: Vec<f64>,
}

impl VorbisCodebook {
    fn from_lengths(dimensions: usize, lengths: Vec<u8>, vq: Vec<f64>) -> Result<Self, String> {
        let entries = lengths.len();
        // Assign Vorbis I §3.2.1 canonical binary tree codewords
        let mut tree = vec![(0usize, 0usize, -1i32)];
        let mut codes = vec![0u32; entries];
        // Track leftmost available prefix per depth via recursive tree insertion
        let mut used = vec![false; 1];

        fn insert(
            tree: &mut Vec<(usize, usize, i32)>,
            used: &mut Vec<bool>,
            node: usize,
            depth: u8,
            target_depth: u8,
            sym: i32,
            path: u32,
        ) -> Option<u32> {
            if used[node] {
                return None;
            }
            if depth == target_depth {
                if tree[node].0 != 0 || tree[node].1 != 0 {
                    return None;
                }
                tree[node].2 = sym;
                used[node] = true;
                return Some(path);
            }
            // Try left (bit 0) then right (bit 1)
            if tree[node].0 == 0 {
                let child = tree.len();
                tree.push((0, 0, -1));
                used.push(false);
                tree[node].0 = child;
            }
            if let Some(p) = insert(tree, used, tree[node].0, depth + 1, target_depth, sym, path) {
                if tree[node].0 != 0 && tree[node].1 != 0 && used[tree[node].0] && used[tree[node].1]
                {
                    used[node] = true;
                }
                return Some(p);
            }
            if tree[node].1 == 0 {
                let child = tree.len();
                tree.push((0, 0, -1));
                used.push(false);
                tree[node].1 = child;
            }
            if let Some(p) = insert(
                tree,
                used,
                tree[node].1,
                depth + 1,
                target_depth,
                sym,
                path | (1u32 << depth),
            ) {
                if tree[node].0 != 0 && tree[node].1 != 0 && used[tree[node].0] && used[tree[node].1]
                {
                    used[node] = true;
                }
                return Some(p);
            }
            None
        }

        let active_count = lengths.iter().filter(|&&l| l > 0).count();
        if active_count == 1 {
            // Single-entry codebook (length 1)
            for (sym, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    codes[sym] = 0;
                    let child = tree.len();
                    tree.push((0, 0, sym as i32));
                    tree[0].0 = child;
                }
            }
        } else {
            for (sym, &len) in lengths.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let path = insert(&mut tree, &mut used, 0, 0, len, sym as i32, 0)
                    .ok_or("Vorbis codebook is overspecified")?;
                codes[sym] = path;
            }
        }

        Ok(Self {
            dimensions,
            lengths,
            codes,
            tree,
            vq,
        })
    }

    fn write_symbol(&self, bw: &mut LsbWriter, sym: usize) {
        let len = self.lengths[sym];
        bw.write(self.codes[sym], len);
    }

    fn decode_scalar(&self, br: &mut LsbReader<'_>) -> Result<usize, String> {
        let mut cur = 0usize;
        loop {
            let sym = self.tree[cur].2;
            if sym >= 0 {
                return Ok(sym as usize);
            }
            let bit = br.read(1)?;
            let next = if bit == 0 {
                self.tree[cur].0
            } else {
                self.tree[cur].1
            };
            if next == 0 {
                return Err("Invalid Vorbis Huffman codeword".into());
            }
            cur = next;
        }
    }

    fn decode_vq(&self, br: &mut LsbReader<'_>) -> Result<&[f64], String> {
        let sym = self.decode_scalar(br)?;
        let start = sym * self.dimensions;
        self.vq
            .get(start..start + self.dimensions)
            .ok_or_else(|| "Vorbis codebook has no VQ lookup table".into())
    }
}

fn write_codebook(
    bw: &mut LsbWriter,
    dimensions: usize,
    lengths: &[u8],
    lookup_1: Option<(f64, f64, u8, &[u32])>,
) {
    bw.write(0x564342, 24);
    bw.write(dimensions as u32, 16);
    bw.write(lengths.len() as u32, 24);
    bw.write(0, 1); // ordered = 0
    bw.write(0, 1); // sparse = 0
    for &len in lengths {
        bw.write(u32::from(len.saturating_sub(1)), 5);
    }
    match lookup_1 {
        None => bw.write(0, 4),
        Some((min_val, delta, value_bits, mults)) => {
            bw.write(1, 4); // lookup_type = 1
            bw.write(vorbis_float32_pack(min_val), 32);
            bw.write(vorbis_float32_pack(delta), 32);
            bw.write(u32::from(value_bits.saturating_sub(1)), 4);
            bw.write(0, 1); // sequence_p = 0
            for &m in mults {
                bw.write(m, value_bits);
            }
        }
    }
}

fn lookup1_values(entries: usize, dimensions: usize) -> usize {
    if dimensions == 0 {
        return 0;
    }
    let mut r = (entries as f64).powf(1.0 / (dimensions as f64)).floor() as usize;
    while (r + 1).saturating_pow(dimensions as u32) <= entries {
        r += 1;
    }
    while r > 0 && r.saturating_pow(dimensions as u32) > entries {
        r -= 1;
    }
    r
}

fn read_codebook(br: &mut LsbReader<'_>) -> Result<VorbisCodebook, String> {
    if br.read(24)? != 0x564342 {
        return Err("Invalid Vorbis codebook sync pattern".into());
    }
    let dimensions = br.read(16)? as usize;
    let entries = br.read(24)? as usize;
    if entries == 0 || entries > 65_536 {
        return Err("Invalid Vorbis codebook entry count".into());
    }
    let ordered = br.read(1)? != 0;
    let mut lengths = vec![0u8; entries];
    if !ordered {
        let sparse = br.read(1)? != 0;
        for len in &mut lengths {
            if sparse {
                if br.read(1)? != 0 {
                    *len = (br.read(5)? as u8) + 1;
                }
            } else {
                *len = (br.read(5)? as u8) + 1;
            }
        }
    } else {
        let mut cur_entry = 0usize;
        let mut cur_len = (br.read(5)? as u8) + 1;
        while cur_entry < entries {
            let num = br.read(ilog((entries - cur_entry) as i32))? as usize;
            if cur_entry + num > entries {
                return Err("Ordered Vorbis codebook overflows entry count".into());
            }
            for i in 0..num {
                lengths[cur_entry + i] = cur_len;
            }
            cur_entry += num;
            cur_len += 1;
        }
    }
    let lookup_type = br.read(4)?;
    let mut vq = Vec::new();
    if lookup_type == 1 || lookup_type == 2 {
        let min_val = vorbis_float32_unpack(br.read(32)?);
        let delta = vorbis_float32_unpack(br.read(32)?);
        let value_bits = (br.read(4)? as u8) + 1;
        let seq_p = br.read(1)? != 0;
        let lookup_vals = if lookup_type == 1 {
            lookup1_values(entries, dimensions)
        } else {
            entries * dimensions
        };
        let mut mults = Vec::with_capacity(lookup_vals);
        for _ in 0..lookup_vals {
            mults.push(br.read(value_bits)?);
        }
        vq.resize(entries * dimensions, 0.0);
        if lookup_type == 1 && lookup_vals > 0 {
            for e in 0..entries {
                let mut last = 0.0;
                let mut div = 1usize;
                for d in 0..dimensions {
                    let off = (e / div) % lookup_vals;
                    let val = f64::from(mults[off]) * delta + min_val + last;
                    vq[e * dimensions + d] = val;
                    if seq_p {
                        last = val;
                    }
                    div *= lookup_vals;
                }
            }
        } else if lookup_type == 2 {
            for e in 0..entries {
                let mut last = 0.0;
                for d in 0..dimensions {
                    let val = f64::from(mults[e * dimensions + d]) * delta + min_val + last;
                    vq[e * dimensions + d] = val;
                    if seq_p {
                        last = val;
                    }
                }
            }
        }
    } else if lookup_type != 0 {
        return Err(format!("Unsupported Vorbis codebook lookup type {lookup_type}"));
    }
    VorbisCodebook::from_lengths(dimensions, lengths, vq)
}

#[derive(Clone)]
struct Floor1Config {
    partition_classes: Vec<usize>,
    class_dims: Vec<usize>,
    class_subclasses: Vec<usize>,
    class_masterbooks: Vec<usize>,
    subclass_books: Vec<Vec<i16>>,
    multiplier: i32,
    x_list: Vec<i32>,
    low_neighbor: Vec<usize>,
    high_neighbor: Vec<usize>,
    sorted_order: Vec<usize>,
}

impl Floor1Config {
    fn compute_neighbors(&mut self) {
        let n = self.x_list.len();
        self.low_neighbor = vec![0; n];
        self.high_neighbor = vec![0; n];
        for i in 2..n {
            let x = self.x_list[i];
            let mut best_low = 0usize;
            let mut best_low_x = -1i32;
            let mut best_high = 1usize;
            let mut best_high_x = i32::MAX;
            for j in 0..i {
                let xj = self.x_list[j];
                if xj < x && xj > best_low_x {
                    best_low_x = xj;
                    best_low = j;
                }
                if xj > x && xj < best_high_x {
                    best_high_x = xj;
                    best_high = j;
                }
            }
            self.low_neighbor[i] = best_low;
            self.high_neighbor[i] = best_high;
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| self.x_list[i]);
        self.sorted_order = order;
    }
}

fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let ady = dy.abs();
    let err = ady * (x - x0);
    let off = if adx != 0 { err / adx } else { 0 };
    if dy < 0 { y0 - off } else { y0 + off }
}

fn render_line(x0: i32, y0: i32, x1: i32, y1: i32, out: &mut [i32]) {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let ady = dy.abs();
    let base = if adx != 0 { dy / adx } else { 0 };
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let mut y = y0;
    let mut err = 0i32;
    let ady_rem = ady - base.abs() * adx;
    if x0 >= 0 && (x0 as usize) < out.len() {
        out[x0 as usize] = y;
    }
    for x in (x0 + 1)..x1 {
        err += ady_rem;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        if x >= 0 && (x as usize) < out.len() {
            out[x as usize] = y;
        }
    }
}

#[derive(Clone)]
struct ResidueConfig {
    kind: u16,
    begin: usize,
    end: usize,
    partition_size: usize,
    classifications: usize,
    classbook: usize,
    books: Vec<[i16; 8]>,
}

#[derive(Clone)]
struct MappingConfig {
    submaps: usize,
    coupling_mag: Vec<usize>,
    coupling_ang: Vec<usize>,
    ch_mux: Vec<usize>,
    submap_floor: Vec<usize>,
    submap_residue: Vec<usize>,
}

#[derive(Clone, Copy)]
struct ModeConfig {
    blockflag: bool,
    mapping: usize,
}

/// Vorbis I encoder codebook & setup configuration.
/// Block size = 2048 (`n/2 = 1024`), Floor 1 with 18 anchor points, Residue 1
/// with 32-bin partitions and 3 additive refinement passes (`delta = 8.0, 1.0, 0.125`).
const ENC_BLOCK_SIZE: usize = 2048;
const ENC_HALF_BLOCK: usize = ENC_BLOCK_SIZE / 2;
const ENC_FLOOR_X: [i32; 16] = [
    4, 10, 18, 30, 48, 72, 104, 148, 204, 276, 368, 480, 608, 736, 864, 960,
];
const ENC_PART_SIZE: usize = 32;
const ENC_NUM_PARTS: usize = ENC_HALF_BLOCK / ENC_PART_SIZE; // 32

struct EncSetup {
    cb_floor: VorbisCodebook,     // cb 0: 256 entries, 8-bit uniform (dim 1)
    cb_class: VorbisCodebook,     // cb 1: 4 entries, 2-bit uniform (dim 1, class 0..3)
    cb_pass0: VorbisCodebook,     // cb 2: 16 entries, dim 1, min=-7.0, delta=1.0 -> [-7..+8] (scaled *8)
    cb_pass1: VorbisCodebook,     // cb 3: 16 entries, dim 1, min=-7.0, delta=1.0 -> [-7..+8]
    cb_pass2: VorbisCodebook,     // cb 4: 16 entries, dim 1, min=-0.875, delta=0.125 -> [-0.875..+1.0]
    floor_cfg: Floor1Config,
}

fn enc_setup() -> &'static EncSetup {
    static SETUP: OnceLock<EncSetup> = OnceLock::new();
    SETUP.get_or_init(|| {
        let cb_floor = VorbisCodebook::from_lengths(1, vec![8u8; 256], Vec::new()).unwrap();
        let cb_class = VorbisCodebook::from_lengths(1, vec![2u8; 4], Vec::new()).unwrap();
        let vq_p0: Vec<f64> = (0..16).map(|i| -56.0 + (i as f64) * 8.0).collect();
        let cb_pass0 = VorbisCodebook::from_lengths(1, vec![4u8; 16], vq_p0).unwrap();
        let vq_p1: Vec<f64> = (0..16).map(|i| -7.0 + (i as f64) * 1.0).collect();
        let cb_pass1 = VorbisCodebook::from_lengths(1, vec![4u8; 16], vq_p1).unwrap();
        let vq_p2: Vec<f64> = (0..16).map(|i| -0.875 + (i as f64) * 0.125).collect();
        let cb_pass2 = VorbisCodebook::from_lengths(1, vec![4u8; 16], vq_p2).unwrap();

        let mut x_list = Vec::with_capacity(18);
        x_list.push(0);
        x_list.push(ENC_HALF_BLOCK as i32);
        x_list.extend_from_slice(&ENC_FLOOR_X);
        let mut floor_cfg = Floor1Config {
            partition_classes: vec![0, 0],
            class_dims: vec![8],
            class_subclasses: vec![0],
            class_masterbooks: vec![0],
            subclass_books: vec![vec![0]],
            multiplier: 1,
            x_list,
            low_neighbor: Vec::new(),
            high_neighbor: Vec::new(),
            sorted_order: Vec::new(),
        };
        floor_cfg.compute_neighbors();
        EncSetup {
            cb_floor,
            cb_class,
            cb_pass0,
            cb_pass1,
            cb_pass2,
            floor_cfg,
        }
    })
}

fn build_vorbis_id_header(channels: u8, sample_rate: u32, bitrate_bps: i32) -> Vec<u8> {
    let mut out = Vec::with_capacity(30);
    out.push(1); // identification header
    out.extend_from_slice(b"vorbis");
    out.extend_from_slice(&0u32.to_le_bytes()); // version = 0
    out.push(channels);
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&0i32.to_le_bytes()); // max
    out.extend_from_slice(&bitrate_bps.to_le_bytes()); // nominal
    out.extend_from_slice(&0i32.to_le_bytes()); // min
    // blocksize_0 = 2^11 = 2048, blocksize_1 = 2^11 = 2048
    out.push((11 << 4) | 11);
    out.push(1); // framing
    out
}

fn build_vorbis_comment_header(language: [u8; 3], name: &str) -> Vec<u8> {
    let mut comments = Vec::new();
    let lang = std::str::from_utf8(&language).unwrap_or("und");
    if lang != "und" {
        comments.push(format!("LANGUAGE={lang}"));
    }
    if !name.is_empty() && name != "Sound" {
        comments.push(format!("TITLE={name}"));
    }
    let mut out = Vec::new();
    out.push(3); // comment header
    out.extend_from_slice(b"vorbis");
    out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor string (zero provenance)
    out.extend_from_slice(&(comments.len() as u32).to_le_bytes());
    for c in comments {
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
        out.extend_from_slice(c.as_bytes());
    }
    out.push(1); // framing
    out
}

fn build_vorbis_setup_header() -> Vec<u8> {
    let mut bw = LsbWriter::new();
    bw.write(5, 8);
    bw.write_bytes(b"vorbis");
    // 5 codebooks
    bw.write(4, 8); // count - 1 = 4 -> 5 codebooks
    let mult16: Vec<u32> = (0..16).collect();
    write_codebook(&mut bw, 1, &vec![8u8; 256], None); // cb 0: floor values
    write_codebook(&mut bw, 1, &vec![2u8; 4], None); // cb 1: residue classes
    write_codebook(&mut bw, 1, &vec![4u8; 16], Some((-56.0, 8.0, 4, &mult16))); // cb 2
    write_codebook(&mut bw, 1, &vec![4u8; 16], Some((-7.0, 1.0, 4, &mult16))); // cb 3
    write_codebook(&mut bw, 1, &vec![4u8; 16], Some((-0.875, 0.125, 4, &mult16))); // cb 4

    // Time domain transforms: 1 placeholder
    bw.write(0, 6);
    bw.write(0, 16);

    // Floors: 1 Floor type 1
    bw.write(0, 6); // count - 1
    bw.write(1, 16); // floor_type = 1
    bw.write(2, 5); // 2 partitions (each 8 points = 16 points total)
    bw.write(0, 4); // partition 0 -> class 0
    bw.write(0, 4); // partition 1 -> class 0
    // Class 0: dim=8 (7+1), subclasses=0, book=0 (stored as book + 1)
    bw.write(7, 3); // class_dimensions - 1
    bw.write(0, 2); // class_subclasses = 0
    bw.write(1, 8); // subclass_books[0] = cb 0 (1 - 1 = 0)
    bw.write(0, 2); // floor1_multiplier - 1 = 0 (mult=1, range=256)
    bw.write(10, 4); // rangebits = 10
    for &x in &ENC_FLOOR_X {
        bw.write(x as u32, 10);
    }

    // Residues: 1 Residue type 1
    bw.write(0, 6); // count - 1
    bw.write(1, 16); // residue_type = 1
    bw.write(0, 24); // begin
    bw.write(ENC_HALF_BLOCK as u32, 24); // end
    bw.write((ENC_PART_SIZE - 1) as u32, 24); // partition_size - 1
    bw.write(3, 6); // classifications - 1 = 3 -> 4 classes (0..=3)
    bw.write(1, 8); // classbook = cb 1
    // Cascades for classes 0..=3:
    // class 0: 0b000 (empty/zero)
    // class 1: 0b100 (pass 2 fine only: [-0.875..+1.0])
    // class 2: 0b110 (pass 1 + pass 2: [-7.875..+9.0])
    // class 3: 0b111 (pass 0 + pass 1 + pass 2: [-63.875..+73.0])
    for &mask in &[0u32, 0b100, 0b110, 0b111] {
        bw.write(mask & 7, 3);
        bw.write(0, 1); // high_bits flag = 0
    }
    // Books for each active bit in cascades:
    // class 1 -> pass 2 = cb 4
    bw.write(4, 8);
    // class 2 -> pass 1 = cb 3, pass 2 = cb 4
    bw.write(3, 8);
    bw.write(4, 8);
    // class 3 -> pass 0 = cb 2, pass 1 = cb 3, pass 2 = cb 4
    bw.write(2, 8);
    bw.write(3, 8);
    bw.write(4, 8);

    // Mappings: 1 Mapping type 0
    bw.write(0, 6); // count - 1
    bw.write(0, 16); // mapping_type = 0
    bw.write(0, 1); // submaps = 1
    bw.write(0, 1); // coupling_steps = 0
    bw.write(0, 2); // reserved
    bw.write(0, 8); // submap_time[0]
    bw.write(0, 8); // submap_floor[0]
    bw.write(0, 8); // submap_residue[0]

    // Modes: 1 Mode (blockflag = 0)
    bw.write(0, 6); // count - 1
    bw.write(0, 1); // blockflag = 0
    bw.write(0, 16); // windowtype = 0
    bw.write(0, 16); // transformtype = 0
    bw.write(0, 8); // mapping = 0

    // Framing bit = 1
    bw.write(1, 1);
    bw.finish()
}

fn encode_vorbis_audio_packet(specs: &[Vec<f64>], target_bits: usize) -> Vec<u8> {
    let setup = enc_setup();
    let db_table = floor1_from_db();
    let channels = specs.len();
    let mut bw = LsbWriter::new();
    bw.write(0, 1); // audio packet type = 0
    // mode_number: ilog(1 - 1) = 0 bits!

    let mut active_channels = vec![false; channels];
    for (ch, spec) in specs.iter().enumerate() {
        let max_mag = spec.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
        if max_mag >= 1e-9 {
            active_channels[ch] = true;
        }
    }
    let active_list: Vec<usize> = (0..channels).filter(|&c| active_channels[c]).collect();
    let active_count = active_list.len();

    // Decide residue partition classes (0..=3) across active channels from target_bits
    // BEFORE Floor 1 quantization so each anchor's Floor 1 level matches its partition class
    // without clipping.
    let n_pts = setup.floor_cfg.x_list.len();
    let floor_and_class_bits_per_active = 1 + 16 + (n_pts - 2) * 8 + ENC_NUM_PARTS * 2;
    let fixed_bits = 1 + (channels - active_count) + active_count * floor_and_class_bits_per_active;
    let pass_bits = ENC_PART_SIZE * 4; // 128 bits per residue pass on one 32-bin partition
    let max_passes = active_count * ENC_NUM_PARTS * 3;
    let desired_passes = if active_count == 0 || target_bits <= fixed_bits {
        0
    } else {
        ((target_bits - fixed_bits + pass_bits / 2) / pass_bits).min(max_passes)
    };

    let mut classes = vec![vec![0usize; ENC_NUM_PARTS]; active_count];
    if active_count > 0 && desired_passes > 0 {
        let mut base_scores = vec![vec![0.0f64; ENC_NUM_PARTS]; active_count];
        for (c_idx, &ch) in active_list.iter().enumerate() {
            for p in 0..ENC_NUM_PARTS {
                let start = p * ENC_PART_SIZE;
                let slice = &specs[ch][start..start + ENC_PART_SIZE];
                let mut energy = 0.0f64;
                let mut peak = 0.0f64;
                for &v in slice {
                    let a = v.abs();
                    peak = peak.max(a);
                    energy += a * a;
                }
                let rms = (energy / ENC_PART_SIZE as f64).sqrt();
                let band_weight = 1.0 / (1.0 + 0.035 * p as f64);
                let tie_break = 1e-15 * ((ENC_NUM_PARTS - p) as f64);
                base_scores[c_idx][p] = (0.65 * rms + 0.35 * peak) * band_weight + tie_break;
            }
        }
        // Rate-distortion water-filling: each added residue pass reduces a partition's
        // quantization step by 8x (18 dB), so dominant spectral peaks reach 10-bit
        // precision (class 3) before leftover budget pads silent partitions.
        for _ in 0..desired_passes {
            let mut best: Option<(usize, usize, f64)> = None;
            for c_idx in 0..active_count {
                for p in 0..ENC_NUM_PARTS {
                    let cls = classes[c_idx][p];
                    if cls >= 3 {
                        continue;
                    }
                    let gain = base_scores[c_idx][p] / 8.0f64.powi(cls as i32);
                    if best.is_none_or(|(_, _, b)| gain > b) {
                        best = Some((c_idx, p, gain));
                    }
                }
            }
            if let Some((c_idx, p, _)) = best {
                classes[c_idx][p] += 1;
            } else {
                break;
            }
        }
    }

    let mut ch_to_active = vec![None; channels];
    for (c_idx, &ch) in active_list.iter().enumerate() {
        ch_to_active[ch] = Some(c_idx);
    }

    let mut floor_curves = Vec::with_capacity(channels);

    // 1. Floor 1 encoding per channel
    for (ch, spec) in specs.iter().enumerate() {
        let Some(c_idx) = ch_to_active[ch] else {
            bw.write(0, 1); // nonzero = 0
            floor_curves.push(vec![0.0; ENC_HALF_BLOCK]);
            continue;
        };
        bw.write(1, 1); // nonzero = 1

        // Minimum linear floor required at each MDCT bin so normalized residual
        // `spec[k] / floor[k]` fits strictly inside the partition's cascade range.
        let mut req_floor = [0.0f64; ENC_HALF_BLOCK];
        for k in 0..ENC_HALF_BLOCK {
            let cls = classes[c_idx][k / ENC_PART_SIZE];
            let mag = spec[k].abs();
            req_floor[k] = match cls {
                0 => 0.0,
                1 => mag / 0.875,
                2 => mag / 7.875,
                _ => mag / 63.875,
            };
        }

        // Cover both adjacent intervals around every sorted Floor 1 anchor so monotone
        // interpolation between neighboring anchors stays >= req_floor[k] at every bin k.
        let sorted = &setup.floor_cfg.sorted_order;
        let mut target_y = vec![0i32; n_pts];
        for (s, &anchor_idx) in sorted.iter().enumerate() {
            let lo = if s == 0 {
                0
            } else {
                (setup.floor_cfg.x_list[sorted[s - 1]] as usize).min(ENC_HALF_BLOCK)
            };
            let hi = if s + 1 == sorted.len() {
                ENC_HALF_BLOCK
            } else {
                (setup.floor_cfg.x_list[sorted[s + 1]] as usize)
                    .max(lo + 1)
                    .min(ENC_HALF_BLOCK)
            };
            let desired = req_floor[lo..hi]
                .iter()
                .copied()
                .fold(db_table[0], f64::max)
                .clamp(db_table[0], 1.0);
            let mut best_y = 255i32;
            for (yi, &val) in db_table.iter().enumerate() {
                if val >= desired {
                    best_y = yi as i32;
                    break;
                }
            }
            target_y[anchor_idx] = best_y;
        }

        // Write Y[0] and Y[1] as 8-bit raw integers (range = 256 -> ilog(255) = 8)
        bw.write(target_y[0] as u32, 8);
        bw.write(target_y[1] as u32, 8);

        // Compute predicted deltas for points 2..n_pts using Vorbis Floor 1 exact prediction
        let mut final_y = target_y.clone();
        let mut step2 = vec![false; n_pts];
        step2[0] = true;
        step2[1] = true;
        for i in 2..n_pts {
            let lo = setup.floor_cfg.low_neighbor[i];
            let hi = setup.floor_cfg.high_neighbor[i];
            let pred = render_point(
                setup.floor_cfg.x_list[lo],
                final_y[lo],
                setup.floor_cfg.x_list[hi],
                final_y[hi],
                setup.floor_cfg.x_list[i],
            );
            let highroom = 256 - pred;
            let lowroom = pred;
            let room = highroom.min(lowroom) * 2;
            let diff = target_y[i] - pred;
            let val = if diff == 0 {
                0
            } else if diff.abs() * 2 <= room {
                if diff > 0 {
                    diff * 2
                } else {
                    (-diff) * 2 - 1
                }
            } else if highroom > lowroom {
                if diff > 0 {
                    diff + lowroom
                } else {
                    (-diff) * 2 - 1
                }
            } else if diff < 0 {
                (-diff) + highroom - 1
            } else {
                diff * 2
            };
            let val_clamped = val.clamp(0, 255) as usize;
            setup.cb_floor.write_symbol(&mut bw, val_clamped);
            // Mirror exact decoder reconstruction so later neighbors predict identically
            let v = val_clamped as i32;
            if v != 0 {
                step2[lo] = true;
                step2[hi] = true;
                step2[i] = true;
                let recon = if v >= room {
                    if highroom > lowroom {
                        v - lowroom + pred
                    } else {
                        pred - v + highroom - 1
                    }
                } else if (v & 1) != 0 {
                    pred - ((v + 1) >> 1)
                } else {
                    pred + (v >> 1)
                };
                final_y[i] = recon.clamp(0, 255);
            } else {
                final_y[i] = pred;
            }
        }

        // Render exact integer curve -> linear floor curve
        let mut y_curve = vec![0i32; ENC_HALF_BLOCK];
        let mut hx = 0i32;
        let mut hy = final_y[0];
        for &idx in &setup.floor_cfg.sorted_order[1..] {
            if step2[idx] {
                let lx = hx;
                let ly = hy;
                hx = setup.floor_cfg.x_list[idx];
                hy = final_y[idx];
                render_line(lx, ly, hx, hy, &mut y_curve);
            }
        }
        if (hx as usize) < ENC_HALF_BLOCK {
            for v in &mut y_curve[hx as usize..ENC_HALF_BLOCK] {
                *v = hy;
            }
        }
        let lin: Vec<f64> = y_curve
            .iter()
            .map(|&y| db_table[y.clamp(0, 255) as usize])
            .collect();
        floor_curves.push(lin);
    }

    // 2. Residue 1 encoding across active channels
    if !active_list.is_empty() {
        let mut residuals: Vec<Vec<f64>> = active_list
            .iter()
            .map(|&ch| {
                (0..ENC_HALF_BLOCK)
                    .map(|k| {
                        let f = floor_curves[ch][k];
                        if f > 1e-12 {
                            (specs[ch][k] / f).clamp(-63.875, 73.0)
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let cascades: [u8; 4] = [0b000, 0b100, 0b110, 0b111];
        for pass in 0..3usize {
            for p in 0..ENC_NUM_PARTS {
                if pass == 0 {
                    for c_idx in 0..active_list.len() {
                        setup.cb_class.write_symbol(&mut bw, classes[c_idx][p]);
                    }
                }
                for c_idx in 0..active_list.len() {
                    let cls = classes[c_idx][p];
                    if (cascades[cls] & (1 << pass)) == 0 {
                        continue;
                    }
                    let (cb, min_v, step) = match pass {
                        0 => (&setup.cb_pass0, -56.0, 8.0),
                        1 => (&setup.cb_pass1, -7.0, 1.0),
                        _ => (&setup.cb_pass2, -0.875, 0.125),
                    };
                    let start = p * ENC_PART_SIZE;
                    for k in start..start + ENC_PART_SIZE {
                        let val = residuals[c_idx][k];
                        let sym = (((val - min_v) / step).round() as i32).clamp(0, 15) as usize;
                        cb.write_symbol(&mut bw, sym);
                        let recon = min_v + (sym as f64) * step;
                        residuals[c_idx][k] -= recon;
                    }
                }
            }
        }
    }

    bw.finish()
}

/// Encode one `PcmTrack` into Vorbis I `(3 header packets, Vec<(audio_packet, granule)>)`.
/// Also reusable directly for Matroska `A_VORBIS` streams.
pub fn encode_vorbis_packets(
    track: &PcmTrack,
    bitrate_kbps: u32,
) -> Result<(Vec<Vec<u8>>, Vec<(Vec<u8>, u64)>), String> {
    if track.frames() == 0 || track.channels == 0 {
        return Err("Vorbis track has no audio frames".into());
    }
    if track.channels > 8 {
        return Err(format!(
            "Vorbis supports 1..=8 channels, got {}",
            track.channels
        ));
    }
    let channels = track.channels;
    let total_frames = track.frames();
    let min_kbps = (16 * channels as u32).max(32);
    let max_kbps = (250 * channels as u32).max(500);
    let bitrate_bps = if bitrate_kbps == 0 {
        (channels as i32) * 96_000
    } else if (min_kbps..=max_kbps).contains(&bitrate_kbps) {
        (bitrate_kbps as i32) * 1000
    } else {
        return Err(format!(
            "Invalid Ogg Vorbis bitrate_kbps {bitrate_kbps} for {channels}-channel audio: must be between {min_kbps} and {max_kbps} kbps"
        ));
    };

    let headers = vec![
        build_vorbis_id_header(channels as u8, track.sample_rate, bitrate_bps),
        build_vorbis_comment_header(track.language, &track.name),
        build_vorbis_setup_header(),
    ];

    let win = vorbis_window(ENC_BLOCK_SIZE);
    let step = ENC_HALF_BLOCK; // 1024 samples per overlap-add hop
    // Frame 0 primes the left half (granule 0); frames 1..=K output 1024 samples each,
    // and final frame sets granule = total_frames so decoder trims to exact duration.
    let num_hops = total_frames.div_ceil(step) + 1;
    let mut packets = Vec::with_capacity(num_hops);
    let mut prev_half = vec![vec![0.0f64; step]; channels];

    // Bit-reservoir rate controller targeting `bitrate_bps` over total duration,
    // accounting for Vorbis identification/comment/setup headers and Ogg page lacing.
    let duration_sec = (total_frames as f64) / f64::from(track.sample_rate.max(1));
    let header_bits: usize = headers
        .iter()
        .map(|h| (h.len() + 28 + h.len() / 255) * 8)
        .sum();
    let total_target_bits = ((bitrate_bps as f64) * duration_sec).max(256.0);
    let audio_budget_bits = (total_target_bits - header_bits as f64)
        .max(total_target_bits * 0.85);
    let hop_target_bits = audio_budget_bits / (num_hops as f64);
    let mut reservoir_bits = 0.0f64;

    for hop in 0..num_hops {
        let mut specs = Vec::with_capacity(channels);
        for ch in 0..channels {
            let mut block = vec![0.0f64; ENC_BLOCK_SIZE];
            block[..step].copy_from_slice(&prev_half[ch]);
            let mut next_half = vec![0.0f64; step];
            let base = hop * step;
            for i in 0..step {
                let idx = base + i;
                if idx < total_frames {
                    next_half[i] = f64::from(track.samples[idx * channels + ch]);
                }
            }
            block[step..].copy_from_slice(&next_half);
            prev_half[ch] = next_half;
            for i in 0..ENC_BLOCK_SIZE {
                block[i] *= win[i];
            }
            specs.push(vorbis_mdct_forward(&block));
        }
        // Account for ~2 bytes amortized Ogg lacing + page header per audio packet.
        let pkt_budget = (hop_target_bits + reservoir_bits - 16.0).max(16.0) as usize;
        let pkt = encode_vorbis_audio_packet(&specs, pkt_budget);
        let actual_framed_bits = (pkt.len() + pkt.len() / 255 + 2) * 8;
        reservoir_bits = (reservoir_bits + hop_target_bits - actual_framed_bits as f64)
            .clamp(-hop_target_bits * 8.0, hop_target_bits * 8.0);
        let granule = if hop == 0 {
            0
        } else if hop + 1 == num_hops {
            total_frames as u64
        } else {
            ((hop * step) as u64).min(total_frames as u64)
        };
        packets.push((pkt, granule));
    }

    Ok((headers, packets))
}

/// Encode one or more `PcmTrack`s into a genuine Ogg Vorbis I (`.ogg`/`.oga`) file.
pub fn encode_ogg_vorbis(tracks: &[PcmTrack], bitrate_kbps: u32) -> Result<Vec<u8>, String> {
    if tracks.is_empty() {
        return Err("Ogg Vorbis requires at least one audio track".into());
    }
    let mut streams = Vec::with_capacity(tracks.len());
    for track in tracks {
        streams.push(encode_vorbis_packets(track, bitrate_kbps)?);
    }
    Ok(mux_ogg_streams(&streams))
}

/// Encode one or more lossless FLAC tracks into Ogg FLAC streams. The FLAC
/// frames remain unchanged; Ogg carries the mapping header, comment block and
/// sample-position granules.
pub fn encode_ogg_flac(tracks: &[PcmTrack]) -> Result<Vec<u8>, String> {
    if tracks.is_empty() {
        return Err("Ogg FLAC requires at least one audio track".into());
    }
    let mut streams = Vec::with_capacity(tracks.len());
    for track in tracks {
        let (mut streaminfo, frames) = super::flac::encode_flac_packets(track)?;
        streaminfo[4] &= 0x7f;
        let mut mapping = b"\x7fFLAC\x01\x00\x00\x01".to_vec();
        mapping.extend_from_slice(&streaminfo);

        let mut comments = Vec::new();
        if let Ok(language) = std::str::from_utf8(&track.language) {
            if language != "und" {
                comments.push(format!("LANGUAGE={}", language.to_ascii_lowercase()));
            }
        }
        if !track.name.is_empty() && track.name != "Sound" {
            comments.push(format!("TITLE={}", track.name));
        }
        let mut body = Vec::new();
        body.extend_from_slice(&0u32.to_le_bytes());
        body.extend_from_slice(&(comments.len() as u32).to_le_bytes());
        for entry in comments {
            let len: u32 = entry
                .len()
                .try_into()
                .map_err(|_| "Ogg FLAC comment exceeds its field length")?;
            body.extend_from_slice(&len.to_le_bytes());
            body.extend_from_slice(entry.as_bytes());
        }
        if body.len() > 0xff_ffff {
            return Err("Ogg FLAC comments exceed the 24-bit block length".into());
        }
        let mut comment_block = vec![0x84];
        comment_block.extend_from_slice(&(body.len() as u32).to_be_bytes()[1..]);
        comment_block.extend_from_slice(&body);

        let mut granule = 0u64;
        let packets = frames
            .into_iter()
            .map(|(frame, samples)| {
                granule += u64::from(samples);
                (frame, granule)
            })
            .collect();
        streams.push((vec![mapping, comment_block], packets));
    }
    Ok(mux_ogg_streams(&streams))
}

// ---------------------------------------------------------------------------
// Vorbis I Decoder (supports all valid Vorbis I streams: Floor 1, Residue 0/1/2,
// short & long windows, polar coupling, and multi-channel layouts)
// ---------------------------------------------------------------------------

struct VorbisDecoder {
    channels: usize,
    sample_rate: u32,
    blocksize_0: usize,
    blocksize_1: usize,
    language: [u8; 3],
    name: String,
    codebooks: Vec<VorbisCodebook>,
    floors: Vec<Floor1Config>,
    residues: Vec<ResidueConfig>,
    mappings: Vec<MappingConfig>,
    modes: Vec<ModeConfig>,
    prev_pcm: Vec<Vec<f64>>,
    prev_blockflag: Option<bool>,
}

impl VorbisDecoder {
    fn from_headers(id_pkt: &[u8], comment_pkt: &[u8], setup_pkt: &[u8]) -> Result<Self, String> {
        // 1. Identification header
        if id_pkt.len() < 30 || id_pkt[0] != 1 || &id_pkt[1..7] != b"vorbis" {
            return Err("Invalid Vorbis identification header".into());
        }
        let version = u32::from_le_bytes(id_pkt[7..11].try_into().unwrap());
        if version != 0 {
            return Err(format!("Unsupported Vorbis version {version}"));
        }
        let channels = usize::from(id_pkt[11]);
        let sample_rate = u32::from_le_bytes(id_pkt[12..16].try_into().unwrap());
        let bs0_exp = id_pkt[28] & 0x0F;
        let bs1_exp = (id_pkt[28] >> 4) & 0x0F;
        if channels == 0 || sample_rate == 0 || bs0_exp < 6 || bs1_exp > 13 || bs0_exp > bs1_exp {
            return Err("Invalid Vorbis identification parameters".into());
        }
        let blocksize_0 = 1usize << bs0_exp;
        let blocksize_1 = 1usize << bs1_exp;

        // 2. Comment header
        let mut language = *b"und";
        let mut name = "Sound".to_owned();
        if comment_pkt.len() >= 15 && comment_pkt[0] == 3 && &comment_pkt[1..7] == b"vorbis" {
            let vendor_len = u32::from_le_bytes(comment_pkt[7..11].try_into().unwrap()) as usize;
            let mut pos = 11usize.saturating_add(vendor_len);
            if pos + 4 <= comment_pkt.len() {
                let count =
                    u32::from_le_bytes(comment_pkt[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                for _ in 0..count {
                    if pos + 4 > comment_pkt.len() {
                        break;
                    }
                    let len =
                        u32::from_le_bytes(comment_pkt[pos..pos + 4].try_into().unwrap()) as usize;
                    pos += 4;
                    if pos + len > comment_pkt.len() {
                        break;
                    }
                    if let Ok(entry) = std::str::from_utf8(&comment_pkt[pos..pos + len]) {
                        if let Some((k, v)) = entry.split_once('=') {
                            if k.eq_ignore_ascii_case("language") {
                                language = normalize_language_code(v);
                            } else if k.eq_ignore_ascii_case("title") && !v.trim().is_empty() {
                                name = v.trim().to_owned();
                            }
                        }
                    }
                    pos += len;
                }
            }
        }

        // 3. Setup header
        if setup_pkt.len() < 8 || setup_pkt[0] != 5 || &setup_pkt[1..7] != b"vorbis" {
            return Err("Invalid Vorbis setup header".into());
        }
        let mut br = LsbReader::new(&setup_pkt[7..]);
        let cb_count = (br.read(8)? as usize) + 1;
        let mut codebooks = Vec::with_capacity(cb_count);
        for _ in 0..cb_count {
            codebooks.push(read_codebook(&mut br)?);
        }
        let time_count = (br.read(6)? as usize) + 1;
        for _ in 0..time_count {
            if br.read(16)? != 0 {
                return Err("Unsupported Vorbis time domain transform".into());
            }
        }
        let floor_count = (br.read(6)? as usize) + 1;
        let mut floors = Vec::with_capacity(floor_count);
        for _ in 0..floor_count {
            let ftype = br.read(16)?;
            if ftype != 1 {
                return Err(format!("Unsupported Vorbis floor type {ftype}"));
            }
            let partitions = br.read(5)? as usize;
            let mut partition_classes = Vec::with_capacity(partitions);
            let mut max_class = 0usize;
            for _ in 0..partitions {
                let c = br.read(4)? as usize;
                max_class = max_class.max(c);
                partition_classes.push(c);
            }
            let num_classes = if partitions == 0 { 0 } else { max_class + 1 };
            let mut class_dims = Vec::with_capacity(num_classes);
            let mut class_subclasses = Vec::with_capacity(num_classes);
            let mut class_masterbooks = Vec::with_capacity(num_classes);
            let mut subclass_books = Vec::with_capacity(num_classes);
            for _ in 0..num_classes {
                let dim = (br.read(3)? as usize) + 1;
                let sub = br.read(2)? as usize;
                let master = if sub != 0 { br.read(8)? as usize } else { 0 };
                let count = 1usize << sub;
                let mut books = Vec::with_capacity(count);
                for _ in 0..count {
                    books.push((br.read(8)? as i16) - 1);
                }
                class_dims.push(dim);
                class_subclasses.push(sub);
                class_masterbooks.push(master);
                subclass_books.push(books);
            }
            let multiplier = (br.read(2)? as i32) + 1;
            let rangebits = br.read(4)? as u8;
            let mut x_list = vec![0i32, 1i32 << rangebits];
            for &cls in &partition_classes {
                for _ in 0..class_dims[cls] {
                    x_list.push(br.read(rangebits)? as i32);
                }
            }
            let mut cfg = Floor1Config {
                partition_classes,
                class_dims,
                class_subclasses,
                class_masterbooks,
                subclass_books,
                multiplier,
                x_list,
                low_neighbor: Vec::new(),
                high_neighbor: Vec::new(),
                sorted_order: Vec::new(),
            };
            cfg.compute_neighbors();
            floors.push(cfg);
        }

        let residue_count = (br.read(6)? as usize) + 1;
        let mut residues = Vec::with_capacity(residue_count);
        for _ in 0..residue_count {
            let kind = br.read(16)? as u16;
            if kind > 2 {
                return Err(format!("Unsupported Vorbis residue type {kind}"));
            }
            let begin = br.read(24)? as usize;
            let end = br.read(24)? as usize;
            let partition_size = (br.read(24)? as usize) + 1;
            let classifications = (br.read(6)? as usize) + 1;
            let classbook = br.read(8)? as usize;
            let mut cascades = vec![0u8; classifications];
            for c in &mut cascades {
                let low = br.read(3)? as u8;
                let high = if br.read(1)? != 0 {
                    br.read(5)? as u8
                } else {
                    0
                };
                *c = (high << 3) | low;
            }
            let mut books = vec![[-1i16; 8]; classifications];
            for (c, &mask) in cascades.iter().enumerate() {
                for bit in 0..8 {
                    if (mask & (1 << bit)) != 0 {
                        books[c][bit] = br.read(8)? as i16;
                    }
                }
            }
            residues.push(ResidueConfig {
                kind,
                begin,
                end,
                partition_size,
                classifications,
                classbook,
                books,
            });
        }

        let mapping_count = (br.read(6)? as usize) + 1;
        let mut mappings = Vec::with_capacity(mapping_count);
        for _ in 0..mapping_count {
            if br.read(16)? != 0 {
                return Err("Unsupported Vorbis mapping type".into());
            }
            let submaps = if br.read(1)? != 0 {
                (br.read(4)? as usize) + 1
            } else {
                1
            };
            let mut coupling_mag = Vec::new();
            let mut coupling_ang = Vec::new();
            if br.read(1)? != 0 {
                let steps = (br.read(8)? as usize) + 1;
                let ch_bits = ilog((channels as i32) - 1);
                for _ in 0..steps {
                    coupling_mag.push(br.read(ch_bits)? as usize);
                    coupling_ang.push(br.read(ch_bits)? as usize);
                }
            }
            if br.read(2)? != 0 {
                return Err("Invalid Vorbis mapping reserved bits".into());
            }
            let mut ch_mux = vec![0usize; channels];
            if submaps > 1 {
                for m in &mut ch_mux {
                    *m = br.read(4)? as usize;
                }
            }
            let mut submap_floor = Vec::with_capacity(submaps);
            let mut submap_residue = Vec::with_capacity(submaps);
            for _ in 0..submaps {
                let _time = br.read(8)?;
                submap_floor.push(br.read(8)? as usize);
                submap_residue.push(br.read(8)? as usize);
            }
            mappings.push(MappingConfig {
                submaps,
                coupling_mag,
                coupling_ang,
                ch_mux,
                submap_floor,
                submap_residue,
            });
        }

        let mode_count = (br.read(6)? as usize) + 1;
        let mut modes = Vec::with_capacity(mode_count);
        for _ in 0..mode_count {
            let blockflag = br.read(1)? != 0;
            let _win = br.read(16)?;
            let _trans = br.read(16)?;
            let mapping = br.read(8)? as usize;
            modes.push(ModeConfig { blockflag, mapping });
        }
        if br.read(1)? != 1 {
            return Err("Missing Vorbis setup header framing bit".into());
        }

        Ok(Self {
            channels,
            sample_rate,
            blocksize_0,
            blocksize_1,
            language,
            name,
            codebooks,
            floors,
            residues,
            mappings,
            modes,
            prev_pcm: Vec::new(),
            prev_blockflag: None,
        })
    }

    fn decode_floor1(
        &self,
        br: &mut LsbReader<'_>,
        floor_idx: usize,
        n2: usize,
    ) -> Result<Option<Vec<f64>>, String> {
        let cfg = self.floors.get(floor_idx).ok_or("Invalid Vorbis floor index")?;
        if br.read(1)? == 0 {
            return Ok(None);
        }
        let range = [256i32, 128, 86, 64][(cfg.multiplier - 1).clamp(0, 3) as usize];
        let range_bits = ilog(range - 1);
        let n_pts = cfg.x_list.len();
        let mut y = vec![0i32; n_pts];
        y[0] = br.read(range_bits)? as i32;
        y[1] = br.read(range_bits)? as i32;
        let mut offset = 2usize;
        for &cls in &cfg.partition_classes {
            let cdim = cfg.class_dims[cls];
            let cbits = cfg.class_subclasses[cls];
            let csub = (1usize << cbits) - 1;
            let mut cval = if cbits > 0 {
                self.codebooks[cfg.class_masterbooks[cls]].decode_scalar(br)?
            } else {
                0
            };
            for _ in 0..cdim {
                let book = cfg.subclass_books[cls][cval & csub];
                cval >>= cbits;
                if book >= 0 {
                    y[offset] = self.codebooks[book as usize].decode_scalar(br)? as i32;
                } else {
                    y[offset] = 0;
                }
                offset += 1;
            }
        }

        // Step 2: amplitude prediction
        let mut step2 = vec![false; n_pts];
        step2[0] = true;
        step2[1] = true;
        let mut final_y = vec![0i32; n_pts];
        final_y[0] = y[0];
        final_y[1] = y[1];
        for i in 2..n_pts {
            let lo = cfg.low_neighbor[i];
            let hi = cfg.high_neighbor[i];
            let pred = render_point(
                cfg.x_list[lo],
                final_y[lo],
                cfg.x_list[hi],
                final_y[hi],
                cfg.x_list[i],
            );
            let val = y[i];
            let highroom = range - pred;
            let lowroom = pred;
            let room = highroom.min(lowroom) * 2;
            if val != 0 {
                step2[lo] = true;
                step2[hi] = true;
                step2[i] = true;
                let recon = if val >= room {
                    if highroom > lowroom {
                        val - lowroom + pred
                    } else {
                        pred - val + highroom - 1
                    }
                } else if (val & 1) != 0 {
                    pred - ((val + 1) >> 1)
                } else {
                    pred + (val >> 1)
                };
                final_y[i] = recon;
            } else {
                final_y[i] = pred;
            }
        }

        // Step 3: curve synthesis
        let mut curve = vec![0i32; n2];
        let mut hx = 0i32;
        let mut hy = final_y[0] * cfg.multiplier;
        for &idx in &cfg.sorted_order[1..] {
            if step2[idx] {
                let lx = hx;
                let ly = hy;
                hx = cfg.x_list[idx];
                hy = final_y[idx] * cfg.multiplier;
                if (lx as usize) < n2 {
                    render_line(lx, ly, hx.min(n2 as i32), hy, &mut curve);
                }
            }
        }
        if (hx as usize) < n2 {
            for v in &mut curve[hx as usize..n2] {
                *v = hy;
            }
        }
        let db = floor1_from_db();
        Ok(Some(
            curve
                .into_iter()
                .map(|v| db[v.clamp(0, 255) as usize])
                .collect(),
        ))
    }

    fn decode_residue(
        &self,
        br: &mut LsbReader<'_>,
        res_idx: usize,
        n2: usize,
        do_not_decode: &[bool],
    ) -> Result<Vec<Vec<f64>>, String> {
        let res = self
            .residues
            .get(res_idx)
            .ok_or("Invalid Vorbis residue index")?;
        let ch = do_not_decode.len();
        let mut out = vec![vec![0.0f64; n2]; ch];
        if do_not_decode.iter().all(|&skip| skip) {
            return Ok(out);
        }
        let classbook = &self.codebooks[res.classbook];
        let classwords = classbook.dimensions.max(1);
        let max_end = if res.kind == 2 { n2 * ch } else { n2 };
        let begin = res.begin.min(max_end);
        let end = res.end.min(max_end);
        if end <= begin || res.partition_size == 0 {
            return Ok(out);
        }
        let n_parts = (end - begin) / res.partition_size;
        let mut flat = if res.kind == 2 {
            vec![0.0f64; n2 * ch]
        } else {
            Vec::new()
        };
        let eff_ch = if res.kind == 2 { 1 } else { ch };
        let mut classes = vec![vec![0usize; n_parts + classwords]; eff_ch];

        for pass in 0..8usize {
            let mut p = 0usize;
            while p < n_parts {
                if pass == 0 {
                    for c in 0..eff_ch {
                        if res.kind != 2 && do_not_decode[c] {
                            continue;
                        }
                        if br.remaining_bits() == 0 {
                            break;
                        }
                        let mut temp = classbook.decode_scalar(br)?;
                        for i in (0..classwords).rev() {
                            classes[c][p + i] = temp % res.classifications;
                            temp /= res.classifications;
                        }
                    }
                }
                for _ in 0..classwords {
                    if p >= n_parts {
                        break;
                    }
                    for c in 0..eff_ch {
                        if res.kind != 2 && do_not_decode[c] {
                            continue;
                        }
                        let cls = classes[c][p];
                        let book_id = res.books[cls][pass];
                        if book_id < 0 {
                            continue;
                        }
                        if br.remaining_bits() == 0 {
                            break;
                        }
                        let cb = &self.codebooks[book_id as usize];
                        let offset = begin + p * res.partition_size;
                        match res.kind {
                            0 => {
                                let step = res.partition_size / cb.dimensions.max(1);
                                for i in 0..step {
                                    let vec_vals = cb.decode_vq(br)?;
                                    for (d, &val) in vec_vals.iter().enumerate() {
                                        let idx = offset + i + d * step;
                                        if idx < n2 {
                                            out[c][idx] += val;
                                        }
                                    }
                                }
                            }
                            1 => {
                                let mut i = 0;
                                while i < res.partition_size {
                                    let vec_vals = cb.decode_vq(br)?;
                                    for &val in vec_vals {
                                        if offset + i < n2 {
                                            out[c][offset + i] += val;
                                        }
                                        i += 1;
                                    }
                                }
                            }
                            _ => {
                                let mut i = 0;
                                while i < res.partition_size {
                                    let vec_vals = cb.decode_vq(br)?;
                                    for &val in vec_vals {
                                        if offset + i < flat.len() {
                                            flat[offset + i] += val;
                                        }
                                        i += 1;
                                    }
                                }
                            }
                        }
                    }
                    p += 1;
                }
            }
        }
        if res.kind == 2 {
            for k in 0..n2 {
                for c in 0..ch {
                    out[c][k] = flat[k * ch + c];
                }
            }
        }
        Ok(out)
    }

    fn decode_packet(&mut self, pkt: &[u8], pcm_out: &mut Vec<f32>) -> Result<(), String> {
        if pkt.is_empty() {
            return Ok(());
        }
        let mut br = LsbReader::new(pkt);
        if br.read(1)? != 0 {
            return Err("Unexpected non-audio packet in Vorbis stream".into());
        }
        let mode_bits = ilog((self.modes.len() as i32) - 1);
        let mode_idx = br.read(mode_bits)? as usize;
        let mode = *self.modes.get(mode_idx).ok_or("Invalid Vorbis mode index")?;
        let n = if mode.blockflag {
            self.blocksize_1
        } else {
            self.blocksize_0
        };
        let n2 = n / 2;
        let (prev_win_flag, next_win_flag) = if mode.blockflag {
            (br.read(1)? != 0, br.read(1)? != 0)
        } else {
            (false, false)
        };
        let mapping = self.mappings[mode.mapping].clone();

        // Decode floor per channel
        let mut floors = Vec::with_capacity(self.channels);
        let mut no_residue = vec![false; self.channels];
        for ch in 0..self.channels {
            let sub = mapping.ch_mux[ch];
            match self.decode_floor1(&mut br, mapping.submap_floor[sub], n2)? {
                Some(f) => floors.push(f),
                None => {
                    no_residue[ch] = true;
                    floors.push(vec![0.0; n2]);
                }
            }
        }
        for i in 0..mapping.coupling_mag.len() {
            let m = mapping.coupling_mag[i];
            let a = mapping.coupling_ang[i];
            if !no_residue[m] || !no_residue[a] {
                no_residue[m] = false;
                no_residue[a] = false;
            }
        }

        // Decode residue per submap
        let mut spectrum = vec![vec![0.0f64; n2]; self.channels];
        for sub in 0..mapping.submaps {
            let mut ch_indices = Vec::new();
            let mut skip = Vec::new();
            for ch in 0..self.channels {
                if mapping.ch_mux[ch] == sub {
                    ch_indices.push(ch);
                    skip.push(no_residue[ch]);
                }
            }
            let res_vecs =
                self.decode_residue(&mut br, mapping.submap_residue[sub], n2, &skip)?;
            for (local_c, &ch) in ch_indices.iter().enumerate() {
                spectrum[ch] = res_vecs[local_c].clone();
            }
        }

        // Inverse polar coupling (reverse order)
        for i in (0..mapping.coupling_mag.len()).rev() {
            let m_ch = mapping.coupling_mag[i];
            let a_ch = mapping.coupling_ang[i];
            for k in 0..n2 {
                let m = spectrum[m_ch][k];
                let a = spectrum[a_ch][k];
                let (nm, na) = if m > 0.0 {
                    if a > 0.0 { (m, m - a) } else { (m + a, m) }
                } else if a > 0.0 {
                    (m, m + a)
                } else {
                    (m - a, m)
                };
                spectrum[m_ch][k] = nm;
                spectrum[a_ch][k] = na;
            }
        }

        // Dot product with floor & IMDCT & windowing
        let win = build_vorbis_window(n, self.blocksize_0, mode.blockflag, prev_win_flag, next_win_flag);
        let mut cur_pcm = Vec::with_capacity(self.channels);
        for ch in 0..self.channels {
            for k in 0..n2 {
                spectrum[ch][k] *= floors[ch][k];
            }
            let mut time = vorbis_imdct(&spectrum[ch]);
            for i in 0..n {
                time[i] *= win[i];
            }
            cur_pcm.push(time);
        }

        // Overlap-add with previous window
        if let Some(prev_flag) = self.prev_blockflag {
            let prev_n = if prev_flag {
                self.blocksize_1
            } else {
                self.blocksize_0
            };
            let prev_center = prev_n / 2;
            let cur_center = n / 2;
            let left_start = if mode.blockflag && !prev_flag {
                n / 4 - self.blocksize_0 / 4
            } else {
                0
            };
            let prev_right_end = if prev_flag && !mode.blockflag {
                3 * prev_n / 4 + self.blocksize_0 / 4
            } else {
                prev_n
            };
            let overlap = (prev_right_end - prev_center).min(cur_center - left_start);
            let pre_copy = if prev_flag && !mode.blockflag {
                prev_n / 4 - self.blocksize_0 / 4
            } else {
                0
            };
            let post_copy = if mode.blockflag && !prev_flag {
                n / 4 - self.blocksize_0 / 4
            } else {
                0
            };
            // Pre-overlap unwindowed tail of previous long block
            for i in 0..pre_copy {
                for ch in 0..self.channels {
                    pcm_out.push(self.prev_pcm[ch][prev_center + i] as f32);
                }
            }
            // Overlapped region
            for i in 0..overlap {
                for ch in 0..self.channels {
                    let s = self.prev_pcm[ch][prev_center + pre_copy + i]
                        + cur_pcm[ch][left_start + i];
                    pcm_out.push(s as f32);
                }
            }
            // Post-overlap unwindowed head of current long block
            for i in 0..post_copy {
                for ch in 0..self.channels {
                    pcm_out.push(cur_pcm[ch][left_start + overlap + i] as f32);
                }
            }
        }
        self.prev_pcm = cur_pcm;
        self.prev_blockflag = Some(mode.blockflag);
        Ok(())
    }
}

fn build_vorbis_window(
    n: usize,
    bs0: usize,
    long: bool,
    prev_long: bool,
    next_long: bool,
) -> Vec<f64> {
    if !long || (prev_long && next_long) {
        return vorbis_window(n);
    }
    let mut w = vec![0.0f64; n];
    let left_n = if prev_long { n / 2 } else { bs0 / 2 };
    let left_start = n / 4 - left_n / 2;
    let right_n = if next_long { n / 2 } else { bs0 / 2 };
    let right_start = 3 * n / 4 - right_n / 2;
    for i in 0..left_n {
        let s = (PI * (i as f64 + 0.5) / (2.0 * left_n as f64)).sin();
        w[left_start + i] = (0.5 * PI * s * s).sin();
    }
    for i in (left_start + left_n)..right_start {
        w[i] = 1.0;
    }
    for i in 0..right_n {
        let s = (PI * (i as f64 + 0.5) / (2.0 * right_n as f64) + 0.5 * PI).sin();
        w[right_start + i] = (0.5 * PI * s * s).sin();
    }
    w
}

/// Decode Vorbis packets given the 3 setup headers and raw audio packets
/// (reusable for both Ogg Vorbis and Matroska `A_VORBIS`).
pub fn decode_vorbis_packets(
    id_pkt: &[u8],
    comment_pkt: &[u8],
    setup_pkt: &[u8],
    audio_packets: &[Vec<u8>],
    granule_limit: Option<u64>,
) -> Result<PcmTrack, String> {
    let mut dec = VorbisDecoder::from_headers(id_pkt, comment_pkt, setup_pkt)?;
    let mut samples = Vec::new();
    for pkt in audio_packets {
        dec.decode_packet(pkt, &mut samples)?;
    }
    if let Some(limit) = granule_limit {
        if limit > 0 {
            let max_samples = (limit as usize).saturating_mul(dec.channels);
            if samples.len() > max_samples {
                samples.truncate(max_samples);
            }
        }
    }
    if samples.is_empty() {
        return Err("Vorbis stream decoded zero audio frames".into());
    }
    let mut track = PcmTrack::new(dec.sample_rate, dec.channels, samples);
    track.language = dec.language;
    track.name = dec.name;
    Ok(track)
}

/// Decode all audio logical bitstreams in an Ogg container (Vorbis, Opus, or Ogg FLAC).
pub fn decode_ogg(bytes: &[u8]) -> Result<Vec<PcmTrack>, String> {
    let streams = demux_ogg(bytes)?;
    let mut tracks = Vec::new();
    for stream in streams {
        let Some(bos) = stream.packets.first() else {
            continue;
        };
        if bos.len() >= 7 && bos[0] == 1 && &bos[1..7] == b"vorbis" {
            if stream.packets.len() < 4 {
                return Err("Ogg Vorbis stream is missing required header or audio packets".into());
            }
            let track = decode_vorbis_packets(
                &stream.packets[0],
                &stream.packets[1],
                &stream.packets[2],
                &stream.packets[3..],
                (stream.last_granule > 0).then_some(stream.last_granule),
            )?;
            tracks.push(track);
        } else if bos.len() >= 8 && &bos[..8] == b"OpusHead" {
            if stream.packets.len() < 3 {
                return Err("Ogg Opus stream is missing OpusTags or audio packets".into());
            }
            let track = super::opus::decode_opus_stream(
                &stream.packets[0],
                &stream.packets[1],
                &stream.packets[2..],
                (stream.last_granule > 0).then_some(stream.last_granule),
            )?;
            tracks.push(track);
        } else if bos.len() >= 9 && &bos[..5] == b"\x7fFLAC" {
            // Ogg FLAC mapping: BOS carries 9-byte mapping header + 4-byte fLaC + STREAMINFO
            let header = bos
                .get(9..)
                .ok_or("Ogg FLAC BOS header is truncated")?;
            let audio_start = stream
                .packets
                .iter()
                .enumerate()
                .skip(1)
                .find(|(_, p)| p.len() >= 2 && p[0] == 0xFF && (p[1] & 0xFC) == 0xF8)
                .map(|(i, _)| i)
                .ok_or("Ogg FLAC stream has no audio frames")?;
            let track = super::flac::decode_flac_packets(header, &stream.packets[audio_start..])?;
            tracks.push(track);
        }
    }
    if tracks.is_empty() {
        return Err("Ogg container carries no decodable audio stream".into());
    }
    Ok(tracks)
}

/// Stream OggS pages directly from disk and decode at most `max_frames` PCM
/// frames from the first audio logical bitstream (Vorbis, Opus, or Ogg FLAC)
/// without reading the entire file or allocating full-clip decoded samples.
/// Returns `(track, total_bytes_read_from_disk)`.
pub fn decode_ogg_prefix_from_file(
    path: &std::path::Path,
    max_frames: usize,
) -> Result<(PcmTrack, u64), String> {
    use std::io::Read;

    if max_frames == 0 {
        return Err("Bounded Ogg decode requires max_frames > 0".into());
    }
    let mut file = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut bytes_read = 0u64;

    enum StreamCodec {
        VorbisHeaders(Vec<Vec<u8>>),
        Vorbis(VorbisDecoder),
        OpusNeedTags {
            dec: super::opus::OpusPacketDecoder,
        },
        Opus {
            dec: super::opus::OpusPacketDecoder,
            language: [u8; 3],
            name: String,
        },
        Flac(super::flac::FlacPacketDecoder),
    }

    let mut target_serial: Option<u32> = None;
    let mut pending_bos: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
    let mut pending_pkt: Vec<u8> = Vec::new();
    let mut codec: Option<StreamCodec> = None;
    let mut samples: Vec<f32> = Vec::new();
    let mut frame_scratch: Vec<f32> = Vec::new();
    let mut decoded_frames = 0usize;
    let mut eos_granule: Option<u64> = None;

    let process_packet = |pkt: Vec<u8>,
                              codec: &mut Option<StreamCodec>,
                              samples: &mut Vec<f32>,
                              frame_scratch: &mut Vec<f32>,
                              decoded_frames: &mut usize|
     -> Result<(), String> {
        if *decoded_frames >= max_frames {
            return Ok(());
        }
        match codec {
            None => {
                if pkt.len() >= 7 && pkt[0] == 1 && &pkt[1..7] == b"vorbis" {
                    *codec = Some(StreamCodec::VorbisHeaders(vec![pkt]));
                } else if pkt.len() >= 8 && &pkt[..8] == b"OpusHead" {
                    let dec = super::opus::OpusPacketDecoder::new(&pkt)?;
                    *codec = Some(StreamCodec::OpusNeedTags { dec });
                } else if pkt.len() >= 9 && &pkt[..5] == b"\x7fFLAC" {
                    let dec = super::flac::FlacPacketDecoder::from_header(&pkt[9..])?;
                    *codec = Some(StreamCodec::Flac(dec));
                }
            }
            Some(StreamCodec::VorbisHeaders(hdrs)) => {
                hdrs.push(pkt);
                if hdrs.len() == 3 {
                    let dec = VorbisDecoder::from_headers(&hdrs[0], &hdrs[1], &hdrs[2])?;
                    *codec = Some(StreamCodec::Vorbis(dec));
                }
            }
            Some(StreamCodec::Vorbis(dec)) => {
                frame_scratch.clear();
                dec.decode_packet(&pkt, frame_scratch)?;
                let ch = dec.channels.max(1);
                let avail = frame_scratch.len() / ch;
                let take = avail.min(max_frames - *decoded_frames);
                samples.extend_from_slice(&frame_scratch[..take * ch]);
                *decoded_frames += take;
            }
            Some(StreamCodec::OpusNeedTags { .. }) => {
                let Some(StreamCodec::OpusNeedTags { dec }) = codec.take() else {
                    unreachable!();
                };
                let (language, name) = super::opus::OpusPacketDecoder::parse_tags(&pkt);
                *codec = Some(StreamCodec::Opus {
                    dec,
                    language,
                    name,
                });
            }
            Some(StreamCodec::Opus { dec, .. }) => {
                let added = dec.decode_packet_bounded(&pkt, samples, max_frames - *decoded_frames)?;
                *decoded_frames += added;
            }
            Some(StreamCodec::Flac(dec)) => {
                if pkt.len() >= 2 && pkt[0] == 0xFF && (pkt[1] & 0xFC) == 0xF8 {
                    let added =
                        dec.decode_packet_bounded(&pkt, samples, max_frames - *decoded_frames)?;
                    *decoded_frames += added;
                }
            }
        }
        Ok(())
    };

    let mut page_buf: Vec<u8> = Vec::with_capacity(65_536);
    while decoded_frames < max_frames {
        let mut hdr = [0u8; 27];
        match file.read_exact(&mut hdr) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(e.to_string()),
        }
        bytes_read += 27;
        if &hdr[..4] != b"OggS" {
            return Err("Invalid OggS page header".into());
        }
        if hdr[4] != 0 {
            return Err("Unsupported Ogg page version".into());
        }
        let header_type = hdr[5];
        let granule = u64::from_le_bytes(hdr[6..14].try_into().unwrap());
        let serial = u32::from_le_bytes(hdr[14..18].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(hdr[22..26].try_into().unwrap());
        let page_segments = usize::from(hdr[26]);

        let mut lacing = [0u8; 255];
        file.read_exact(&mut lacing[..page_segments])
            .map_err(|_| "Ogg segment table is truncated".to_owned())?;
        bytes_read += page_segments as u64;

        let payload_len: usize = lacing[..page_segments]
            .iter()
            .map(|&v| usize::from(v))
            .sum();
        page_buf.clear();
        page_buf.extend_from_slice(&hdr);
        page_buf[22..26].copy_from_slice(&[0, 0, 0, 0]);
        page_buf.extend_from_slice(&lacing[..page_segments]);
        let payload_offset = page_buf.len();
        page_buf.resize(payload_offset + payload_len, 0);
        file.read_exact(&mut page_buf[payload_offset..])
            .map_err(|_| "Ogg page payload is truncated".to_owned())?;
        bytes_read += payload_len as u64;

        if ogg_crc32(&page_buf) != expected_crc {
            return Err("Ogg page CRC-32 mismatch".into());
        }

        let payload = &page_buf[payload_offset..];
        if target_serial.is_none() {
            if (header_type & 0x02) != 0 {
                let buf = pending_bos.entry(serial).or_default();
                let mut p = 0usize;
                for &seg_len in &lacing[..page_segments] {
                    let len = usize::from(seg_len);
                    buf.extend_from_slice(&payload[p..p + len]);
                    p += len;
                    if seg_len < 255 {
                        let pkt = std::mem::take(buf);
                        let is_audio_bos = (pkt.len() >= 7 && pkt[0] == 1 && &pkt[1..7] == b"vorbis")
                            || (pkt.len() >= 8 && &pkt[..8] == b"OpusHead")
                            || (pkt.len() >= 9 && &pkt[..5] == b"\x7fFLAC");
                        if is_audio_bos {
                            target_serial = Some(serial);
                            pending_bos.clear();
                            process_packet(
                                pkt,
                                &mut codec,
                                &mut samples,
                                &mut frame_scratch,
                                &mut decoded_frames,
                            )?;
                            break;
                        }
                    }
                }
            }
            continue;
        }

        if target_serial != Some(serial) {
            continue;
        }

        if (header_type & 0x01) == 0 && !pending_pkt.is_empty() {
            let finished = std::mem::take(&mut pending_pkt);
            process_packet(
                finished,
                &mut codec,
                &mut samples,
                &mut frame_scratch,
                &mut decoded_frames,
            )?;
            if decoded_frames >= max_frames {
                break;
            }
        }
        let mut p = 0usize;
        for &seg_len in &lacing[..page_segments] {
            let len = usize::from(seg_len);
            pending_pkt.extend_from_slice(&payload[p..p + len]);
            p += len;
            if seg_len < 255 {
                let finished = std::mem::take(&mut pending_pkt);
                process_packet(
                    finished,
                    &mut codec,
                    &mut samples,
                    &mut frame_scratch,
                    &mut decoded_frames,
                )?;
                if decoded_frames >= max_frames {
                    break;
                }
            }
        }
        if (header_type & 0x04) != 0 {
            if granule != u64::MAX && granule > 0 {
                eos_granule = Some(granule);
            }
            break;
        }
    }

    if !pending_pkt.is_empty() && decoded_frames < max_frames {
        let finished = std::mem::take(&mut pending_pkt);
        process_packet(
            finished,
            &mut codec,
            &mut samples,
            &mut frame_scratch,
            &mut decoded_frames,
        )?;
    }

    if samples.is_empty() {
        return Err("Ogg stream decoded zero audio frames".into());
    }

    let (sample_rate, channels, language, name) = match codec {
        Some(StreamCodec::Vorbis(dec)) => {
            if let Some(limit) = eos_granule {
                let max_s = (limit as usize).saturating_mul(dec.channels);
                if samples.len() > max_s {
                    samples.truncate(max_s);
                }
            }
            (dec.sample_rate, dec.channels, dec.language, dec.name)
        }
        Some(StreamCodec::Opus {
            dec,
            language,
            name,
        }) => {
            if let Some(limit) = eos_granule {
                let effective = (limit as usize).saturating_sub(dec.pre_skip());
                let max_s = effective.saturating_mul(dec.channels());
                if samples.len() > max_s {
                    samples.truncate(max_s);
                }
            }
            (48_000, dec.channels(), language, name)
        }
        Some(StreamCodec::Flac(dec)) => {
            if dec.total_samples() > 0 {
                let max_s = (dec.total_samples() as usize).saturating_mul(dec.channels());
                if samples.len() > max_s {
                    samples.truncate(max_s);
                }
            }
            (dec.sample_rate(), dec.channels(), dec.language, dec.name)
        }
        _ => return Err("Ogg container carries no decodable audio stream".into()),
    };

    let mut track = PcmTrack::new(sample_rate, channels, samples);
    track.language = language;
    track.name = name;
    Ok((track, bytes_read))
}

/// Verify an Ogg Vorbis file's `OggS` CRC-32, `\x01vorbis` BOS header, and decodability.
pub fn verify_ogg_vorbis(bytes: &[u8]) -> Result<(), String> {
    let streams = demux_ogg(bytes)?;
    let has_vorbis = streams
        .iter()
        .any(|s| s.packets.first().is_some_and(|b| b.len() >= 7 && b[0] == 1 && &b[1..7] == b"vorbis"));
    if !has_vorbis {
        return Err("Ogg Vorbis verification failed: missing Vorbis identification header".into());
    }
    let decoded = decode_ogg(bytes)?;
    if decoded.iter().all(|t| t.frames() == 0) {
        return Err("Ogg Vorbis verification failed: zero decoded frames".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vorbis_mdct_and_ogg_roundtrip_preserve_signal_and_multitrack_metadata() {
        let rate = 48_000u32;
        let frames = 48_000usize;
        let make = |freq: f64, amp: f32, lang: [u8; 3], name: &str| {
            let samples: Vec<f32> = (0..frames)
                .flat_map(|i| {
                    let t = i as f64 / f64::from(rate);
                    let v = (2.0 * PI * freq * t).sin() as f32 * amp;
                    [v, v * 0.8]
                })
                .collect();
            let mut tr = PcmTrack::new(rate, 2, samples);
            tr.language = lang;
            tr.name = name.to_owned();
            tr
        };
        let eng = make(440.0, 0.4, *b"eng", "English");
        let spa = make(660.0, 0.35, *b"spa", "Spanish");

        let bytes = encode_ogg_vorbis(&[eng.clone(), spa.clone()], 192).unwrap();
        assert_eq!(&bytes[..4], b"OggS");
        verify_ogg_vorbis(&bytes).unwrap();

        let decoded = decode_ogg(&bytes).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].language, *b"eng");
        assert_eq!(decoded[0].name, "English");
        assert_eq!(decoded[1].language, *b"spa");
        assert_eq!(decoded[1].name, "Spanish");
        assert_eq!(decoded[0].frames(), frames);

        let rms = |s: &[f32]| {
            (s.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / s.len() as f64).sqrt()
        };
        let db_diff = (20.0 * (rms(&decoded[0].samples[4096..]) / rms(&eng.samples[4096..])).log10()).abs();
        assert!(db_diff < 0.25, "Vorbis RMS drift {db_diff} dB");
    }

    #[test]
    fn vorbis_encoder_tracks_the_requested_bitrate() {
        let rate = 48_000u32;
        let frames = 480_000usize;
        let mut state = 0x2545_F491u64;
        let samples: Vec<f32> = (0..frames * 2)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 11) as f64 / (1u64 << 21) as f64 - 1.0) as f32 * 0.5
            })
            .collect();
        let track = PcmTrack::new(rate, 2, samples);
        let actual_kbps = |request: u32| {
            let bytes = encode_ogg_vorbis(&[track.clone()], request).unwrap();
            bytes.len() as f64 * 8.0 / (frames as f64 / f64::from(rate)) / 1000.0
        };
        let low = actual_kbps(64);
        let high = actual_kbps(192);
        assert!(
            (64.0 * 0.9..64.0 * 1.1).contains(&low),
            "64 kbps request produced {low:.1} kbps"
        );
        assert!(
            (192.0 * 0.9..192.0 * 1.1).contains(&high) && high > low,
            "192 kbps request produced {high:.1} kbps against {low:.1} kbps at 64"
        );
    }
}
