//! MPEG transport packet and program table reader for footage import.
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Video,
    Avc,
    Ac3,
    Aac,
}
pub struct Track {
    pub pid: u16,
    pub codec: Codec,
    pub language: [u8; 3],
    pub bytes: Vec<u8>,
    // Byte ranges in the contiguous elementary stream. A PES may be only
    // part of an access unit, so keep its timestamp without copying payload.
    pub samples: Vec<(Option<u64>, std::ops::Range<usize>)>,
}

pub fn packet_layout(bytes: &[u8]) -> Option<(usize, usize)> {
    for (size, prefix) in [(188, 0), (192, 4)] {
        if bytes.len() >= size * 3 && (0..3).all(|n| bytes[n * size + prefix] == 0x47) {
            return Some((size, prefix));
        }
    }
    None
}

pub fn annexb_nals(bytes: &[u8]) -> Result<Vec<&[u8]>, String> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= bytes.len() {
        if bytes[i..].starts_with(&[0, 0, 1]) {
            starts.push((i, i + 3));
            i += 3;
        } else if bytes[i..].starts_with(&[0, 0, 0, 1]) {
            starts.push((i, i + 4));
            i += 4;
        } else {
            i += 1;
        }
    }
    if starts.is_empty() {
        return Err("AVC transport stream has no Annex B start code".into());
    }
    let mut nals = Vec::new();
    for (index, &(_, begin)) in starts.iter().enumerate() {
        let mut end = starts.get(index + 1).map_or(bytes.len(), |next| next.0);
        while end > begin && bytes[end - 1] == 0 {
            end -= 1;
        }
        if begin < end {
            nals.push(&bytes[begin..end]);
        }
    }
    Ok(nals)
}

struct Bits<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl Bits<'_> {
    fn bit(&mut self) -> Result<u32, String> {
        let byte = *self.bytes.get(self.pos / 8).ok_or("Truncated AVC SPS")?;
        let value = u32::from((byte >> (7 - self.pos % 8)) & 1);
        self.pos += 1;
        Ok(value)
    }
    fn bits(&mut self, count: usize) -> Result<u32, String> {
        let mut value = 0;
        for _ in 0..count {
            value = (value << 1) | self.bit()?;
        }
        Ok(value)
    }
    fn ue(&mut self) -> Result<u32, String> {
        let mut zeros = 0;
        while self.bit()? == 0 {
            zeros += 1;
            if zeros > 30 {
                return Err("Invalid AVC SPS integer".into());
            }
        }
        Ok((1u32 << zeros) - 1 + self.bits(zeros)?)
    }
}

fn sequence(bytes: &[u8]) -> Result<((u32, u32), Option<(u32, u32)>), String> {
    let nals = annexb_nals(bytes)?;
    let sps = nals
        .iter()
        .find(|nal| nal[0] & 31 == 7)
        .ok_or("AVC stream has no SPS")?;
    let mut rbsp = Vec::with_capacity(sps.len());
    let mut zeroes = 0;
    for &byte in &sps[1..] {
        if zeroes == 2 && byte == 3 {
            zeroes = 0;
            continue;
        }
        rbsp.push(byte);
        zeroes = if byte == 0 { zeroes + 1 } else { 0 };
    }
    let mut bits = Bits {
        bytes: &rbsp,
        pos: 0,
    };
    let profile = bits.bits(8)?;
    bits.bits(16)?;
    bits.ue()?;
    let mut chroma = 1;
    if matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128) {
        chroma = bits.ue()?;
        if chroma == 3 {
            bits.bit()?;
        }
        bits.ue()?;
        bits.ue()?;
        bits.bit()?;
        if bits.bit()? != 0 {
            return Err("AVC scaling list SPS is unsupported".into());
        }
    }
    bits.ue()?;
    let poc = bits.ue()?;
    if poc == 0 {
        bits.ue()?;
    } else if poc == 1 {
        bits.bit()?;
        bits.ue()?;
        bits.ue()?;
        let count = bits.ue()?;
        if count > 255 {
            return Err("Invalid AVC picture order cycle".into());
        }
        for _ in 0..count {
            bits.ue()?;
        }
    }
    bits.ue()?;
    bits.bit()?;
    let width = (bits.ue()? + 1)
        .checked_mul(16)
        .ok_or("AVC width overflow")?;
    let map_height = bits.ue()? + 1;
    let frame_only = bits.bit()?;
    if frame_only == 0 {
        bits.bit()?;
    }
    bits.bit()?;
    let height = map_height
        .checked_mul(16 * (2 - frame_only))
        .ok_or("AVC height overflow")?;
    let (mut crop_l, mut crop_r, mut crop_t, mut crop_b) = (0, 0, 0, 0);
    if bits.bit()? != 0 {
        crop_l = bits.ue()?;
        crop_r = bits.ue()?;
        crop_t = bits.ue()?;
        crop_b = bits.ue()?;
    }
    let crop_x = if chroma == 0 || chroma == 3 { 1 } else { 2 };
    let crop_y = if chroma == 1 {
        2 * (2 - frame_only)
    } else {
        2 - frame_only
    };
    let crop_width = (crop_l + crop_r)
        .checked_mul(crop_x)
        .ok_or("Invalid AVC crop")?;
    let crop_height = (crop_t + crop_b)
        .checked_mul(crop_y)
        .ok_or("Invalid AVC crop")?;
    let width = width.checked_sub(crop_width).ok_or("Invalid AVC crop")?;
    let height = height.checked_sub(crop_height).ok_or("Invalid AVC crop")?;
    if width == 0 || height == 0 {
        return Err("Empty AVC picture".into());
    }
    let timing = if bits.bit()? != 0 {
        if bits.bit()? != 0 && bits.bits(8)? == 255 {
            bits.bits(32)?;
        }
        if bits.bit()? != 0 {
            bits.bit()?;
        }
        if bits.bit()? != 0 {
            bits.bits(4)?;
            if bits.bit()? != 0 {
                bits.bits(24)?;
            }
        }
        if bits.bit()? != 0 {
            bits.ue()?;
            bits.ue()?;
        }
        if bits.bit()? != 0 {
            let units = bits.bits(32)?;
            let scale = bits.bits(32)?;
            bits.bit()?;
            if scale == 0 || units == 0 {
                return Err("Invalid AVC timing information".into());
            }
            Some(reduced_rate(scale.into(), 2 * u64::from(units))?)
        } else {
            None
        }
    } else {
        None
    };
    Ok(((width, height), timing))
}

pub fn avc_dimensions(bytes: &[u8]) -> Result<(u32, u32), String> {
    Ok(sequence(bytes)?.0)
}

pub(crate) fn avc_picture_rate(bytes: &[u8]) -> Result<Option<(u32, u32)>, String> {
    Ok(sequence(bytes)?.1)
}

pub fn picture_rate(track: &Track) -> Result<(u32, u32), String> {
    let mut timestamps: Vec<_> = track.samples.iter().filter_map(|(pts, _)| *pts).collect();
    timestamps.sort_unstable();
    if timestamps.len() < 2 {
        return sequence(&track.bytes)?
            .1
            .ok_or("Transport picture clock is unavailable".into());
    }
    if timestamps.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err("Duplicate transport picture presentation timestamp".into());
    }
    // Use the whole presentation interval. Fractional frame rates can
    // alternate between adjacent integer durations in the transport clock.
    let span = timestamps[timestamps.len() - 1] - timestamps[0];
    let ticks = 90_000u64
        .checked_mul((timestamps.len() - 1) as u64)
        .ok_or("Transport picture duration overflow")?;
    reduced_rate(ticks, span)
}

fn reduced_rate(ticks: u64, span: u64) -> Result<(u32, u32), String> {
    let mut a = ticks;
    let mut b = span;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    Ok((
        u32::try_from(ticks / a).map_err(|_| "Picture rate overflow")?,
        u32::try_from(span / a).map_err(|_| "Picture rate overflow")?,
    ))
}

fn sections(buffer: &mut Vec<u8>, data: &[u8], result: &mut Vec<Vec<u8>>) -> Result<(), String> {
    buffer.extend_from_slice(data);
    let mut pos = 0;
    while pos < buffer.len() {
        if buffer[pos] == 0xff {
            pos = buffer.len();
            break;
        }
        let section = &buffer[pos..];
        if section.len() < 3 {
            break;
        }
        let length = (usize::from(section[1] & 15) << 8) | usize::from(section[2]);
        if !(4..=1021).contains(&length) {
            return Err("Invalid program table section length".into());
        }
        let total = 3 + length;
        if section.len() < total {
            break;
        }
        result.push(section[..total].to_vec());
        pos += total;
    }
    buffer.drain(..pos);
    Ok(())
}

fn table_packet(
    pid: u16,
    start: bool,
    payload: &[u8],
    buffers: &mut BTreeMap<u16, Vec<u8>>,
) -> Result<Vec<Vec<u8>>, String> {
    let buffer = buffers.entry(pid).or_default();
    let mut result = Vec::new();
    if start {
        let pointer = usize::from(*payload.first().ok_or("Missing program table pointer")?);
        let body = payload
            .get(1 + pointer..)
            .ok_or("Invalid program table pointer")?;
        // A new section may share its packet with the end of the previous one.
        if !buffer.is_empty() {
            sections(buffer, &payload[1..1 + pointer], &mut result)?;
            if !buffer.is_empty() {
                return Err("Incomplete program table section".into());
            }
        }
        sections(buffer, body, &mut result)?;
    } else if !buffer.is_empty() {
        sections(buffer, payload, &mut result)?;
    }
    Ok(result)
}

fn pes_payload(bytes: &[u8]) -> Result<(Option<u64>, &[u8]), String> {
    if bytes.len() < 9 || bytes[..3] != [0, 0, 1] {
        return Err("Invalid transport PES header".into());
    }
    let length = usize::from(u16::from_be_bytes([bytes[4], bytes[5]]));
    let end = if length == 0 { bytes.len() } else { 6 + length };
    let offset = 9 + usize::from(bytes[8]);
    let pts = if bytes[7] & 0x80 != 0 {
        if offset < 14 {
            return Err("Missing transport timestamp field".into());
        }
        let stamp = bytes.get(9..14).ok_or("Truncated transport timestamp")?;
        if stamp[0] >> 4 != bytes[7] >> 6
            || stamp[0] & 1 == 0
            || stamp[2] & 1 == 0
            || stamp[4] & 1 == 0
        {
            return Err("Invalid transport timestamp".into());
        }
        Some(
            (u64::from(stamp[0] & 0x0e) << 29)
                | (u64::from(stamp[1]) << 22)
                | (u64::from(stamp[2] & 0xfe) << 14)
                | (u64::from(stamp[3]) << 7)
                | u64::from(stamp[4] >> 1),
        )
    } else {
        None
    };
    let payload = bytes
        .get(offset..end)
        .ok_or_else(|| "Truncated transport PES packet".to_string())?;
    Ok((pts, payload))
}

fn append_pes(track: &mut Track, pes: &[u8]) -> Result<(), String> {
    let (pts, payload) = pes_payload(pes)?;
    let start = track.bytes.len();
    track.bytes.extend_from_slice(payload);
    if track.codec == Codec::Avc && pts.is_none() {
        let (_, range) = track
            .samples
            .last_mut()
            .ok_or("Missing first AVC timestamp")?;
        range.end = track.bytes.len();
    } else {
        track.samples.push((pts, start..track.bytes.len()));
    }
    Ok(())
}

pub fn demux(bytes: &[u8]) -> Result<Vec<Track>, String> {
    let (size, prefix) = packet_layout(bytes).ok_or("Invalid MPEG transport packet sync")?;
    if bytes.len() % size != 0 {
        return Err("Incomplete transport packet".into());
    }
    let mut pmt_pid = None;
    let mut tracks = BTreeMap::<u16, Track>::new();
    let mut continuity = BTreeMap::<u16, u8>::new();
    let mut pending = BTreeMap::<u16, Vec<u8>>::new();
    let mut tables = BTreeMap::<u16, Vec<u8>>::new();
    for packet in bytes.chunks_exact(size) {
        let p = &packet[prefix..prefix + 188];
        if p[0] != 0x47 {
            return Err("Lost transport packet sync".into());
        }
        if p[1] & 0x80 != 0 {
            return Err("Transport packet has a transmission error".into());
        }
        let pid = (u16::from(p[1] & 0x1f) << 8) | u16::from(p[2]);
        let start = p[1] & 0x40 != 0;
        let control = (p[3] >> 4) & 3;
        if control == 0 {
            return Err("Invalid transport adaptation control".into());
        }
        if control & 2 != 0 && p[4] != 0 && p[5] & 0x80 != 0 {
            continuity.remove(&pid);
            pending.remove(&pid);
            tables.remove(&pid);
        }
        if control & 1 == 0 {
            continue;
        }
        let offset = if control & 2 != 0 {
            5 + usize::from(p[4])
        } else {
            4
        };
        let payload = p
            .get(offset..)
            .ok_or("Invalid transport adaptation length")?;
        if payload.is_empty() {
            continue;
        }
        let counter = p[3] & 15;
        if let Some(old) = continuity.insert(pid, counter) {
            if counter != (old + 1) & 15 && tracks.contains_key(&pid) {
                return Err(format!("Transport packet loss on stream {pid}"));
            }
        }
        if pid == 0 {
            for table in table_packet(pid, start, payload, &mut tables)? {
                if table[0] == 0 && table.len() >= 12 && table[5] & 1 != 0 && pmt_pid.is_none() {
                    for entry in table[8..table.len() - 4].chunks_exact(4) {
                        let program = u16::from_be_bytes([entry[0], entry[1]]);
                        if program != 0 {
                            pmt_pid = Some((u16::from(entry[2] & 0x1f) << 8) | u16::from(entry[3]));
                            break;
                        }
                    }
                }
            }
        } else if Some(pid) == pmt_pid {
            for table in table_packet(pid, start, payload, &mut tables)? {
                if table[0] != 2 || table.len() < 16 || table[5] & 1 == 0 {
                    continue;
                }
                let info_len = (usize::from(table[10] & 15) << 8) | usize::from(table[11]);
                let mut pos = 12 + info_len;
                while pos + 5 <= table.len() - 4 {
                    let kind = table[pos];
                    let stream_pid =
                        (u16::from(table[pos + 1] & 31) << 8) | u16::from(table[pos + 2]);
                    let descriptor_len =
                        (usize::from(table[pos + 3] & 15) << 8) | usize::from(table[pos + 4]);
                    let end = pos + 5 + descriptor_len;
                    if end > table.len() - 4 {
                        return Err("Invalid transport descriptor length".into());
                    }
                    let mut codec = match kind {
                        2 => Some(Codec::Video),
                        0x1b => Some(Codec::Avc),
                        0x81 => Some(Codec::Ac3),
                        0x0f => Some(Codec::Aac),
                        _ => None,
                    };
                    let mut language = *b"und";
                    let mut d = pos + 5;
                    while d + 2 <= end {
                        let next = d + 2 + usize::from(table[d + 1]);
                        if next > end {
                            return Err("Invalid transport descriptor".into());
                        }
                        if table[d] == 0x0a && next >= d + 5 {
                            language.copy_from_slice(&table[d + 2..d + 5]);
                        }
                        if kind == 6 && table[d] == 0x6a {
                            codec = Some(Codec::Ac3);
                        }
                        d = next;
                    }
                    if let Some(codec) = codec {
                        tracks.entry(stream_pid).or_insert(Track {
                            pid: stream_pid,
                            codec,
                            language,
                            bytes: Vec::new(),
                            samples: Vec::new(),
                        });
                    } else if matches!(kind, 3 | 4 | 0x11 | 0x80 | 0x82..=0x87) {
                        return Err(format!(
                            "Unsupported transport audio stream type {kind:#x} on PID {stream_pid}"
                        ));
                    }
                    pos = end;
                }
            }
        } else if let Some(track) = tracks.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    append_pes(track, &previous)?;
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(current) = pending.get_mut(&pid) {
                current.extend_from_slice(payload);
            }
        }
    }
    for (pid, previous) in pending {
        if let Some(track) = tracks.get_mut(&pid) {
            append_pes(track, &previous)?;
        }
    }
    if let Some(missing) = tracks.values().find(|track| track.bytes.is_empty()) {
        return Err(format!("No payload for transport stream {}", missing.pid));
    }
    // PTS is a wrapping 33-bit clock. Match all streams to the same era,
    // then use signed shortest differences in decode order. B pictures
    // legitimately have earlier timestamps than the preceding reference.
    let mut result: Vec<_> = tracks.into_values().collect();
    const PERIOD: u64 = 1 << 33;
    if let Some(first) = result.iter().flat_map(|t| &t.samples).find_map(|s| s.0) {
        for track in &mut result {
            let mut previous = PERIOD + first;
            for stamp in track.samples.iter_mut().filter_map(|s| s.0.as_mut()) {
                let advance = (*stamp + PERIOD + PERIOD / 2 - previous % PERIOD) % PERIOD;
                previous = previous
                    .checked_add(advance)
                    .and_then(|v| v.checked_sub(PERIOD / 2))
                    .ok_or("Transport presentation clock overflow")?;
                *stamp = previous;
            }
        }
    }
    if !result
        .iter()
        .any(|track| matches!(track.codec, Codec::Video | Codec::Avc))
    {
        return Err("Transport stream has no supported picture track".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(pid: u16, start: bool, count: u8, data: &[u8]) -> [u8; 188] {
        let mut packet = [0xff; 188];
        packet[0] = 0x47;
        packet[1] = ((pid >> 8) as u8 & 0x1f) | if start { 0x40 } else { 0 };
        packet[2] = pid as u8;
        packet[3] = 0x30 | count;
        packet[4] = (183 - data.len()) as u8;
        if packet[4] != 0 {
            packet[5] = 0;
        }
        let offset = 5 + usize::from(packet[4]);
        packet[offset..].copy_from_slice(data);
        packet
    }

    #[test]
    fn pointer_completes_previous_section_before_a_new_one() {
        let mut buffers = BTreeMap::new();
        let first = [0, 0xb0, 9, 0, 1, 0xc1, 0, 0, 0, 0, 0, 0];
        let mut head = vec![0];
        head.extend_from_slice(&first[..9]);
        assert!(table_packet(0, true, &head, &mut buffers)
            .unwrap()
            .is_empty());
        let mut next = vec![3];
        next.extend_from_slice(&first[9..]);
        next.extend_from_slice(&first);
        next.push(0xff);
        assert_eq!(
            table_packet(0, true, &next, &mut buffers).unwrap(),
            [first, first]
        );
        assert!(table_packet(0, true, &[2, 0], &mut buffers).is_err());
    }

    #[test]
    fn split_tables_and_pes_preserve_languages_and_payload() {
        let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
        let pmt = [
            0, 2, 0xb0, 40, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 2, 0xe1, 1, 0xf0, 0, 0x0f, 0xe1, 2,
            0xf0, 6, 0x0a, 4, b'e', b'n', b'g', 0, 0x81, 0xe1, 3, 0xf0, 6, 0x0a, 4, b'f', b'r',
            b'a', 0, 0, 0, 0, 0,
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&packet(0, true, 0, &pat[..7]));
        bytes.extend_from_slice(&packet(0, false, 1, &pat[7..]));
        bytes.extend_from_slice(&packet(256, true, 0, &pmt[..15]));
        bytes.extend_from_slice(&packet(256, false, 1, &pmt[15..]));
        for (pid, sample) in [
            (257, b"video".as_slice()),
            (258, b"english".as_slice()),
            (259, b"french".as_slice()),
        ] {
            let mut pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0];
            pes.extend_from_slice(sample);
            bytes.extend_from_slice(&packet(pid, true, 0, &pes[..11]));
            bytes.extend_from_slice(&packet(pid, false, 1, &pes[11..]));
        }
        let tracks = demux(&bytes).expect("split tables and streams");
        assert_eq!(tracks.len(), 3);
        assert_eq!(tracks[0].bytes, b"video");
        assert_eq!(tracks[1].language, *b"eng");
        assert_eq!(tracks[1].bytes, b"english");
        assert_eq!(tracks[2].language, *b"fra");
        let mut prefixed = Vec::new();
        for packet in bytes.chunks_exact(188) {
            prefixed.extend_from_slice(&[0; 4]);
            prefixed.extend_from_slice(packet);
        }
        assert_eq!(packet_layout(&prefixed), Some((192, 4)));
        assert_eq!(
            demux(&prefixed).expect("prefixed transport")[1].bytes,
            b"english"
        );
    }

    #[test]
    fn sync_layout_rejects_short_or_misaligned_input() {
        assert_eq!(packet_layout(&[0x47; 188]), None);
        let mut data = vec![0; 188 * 3];
        for offset in [0, 188, 376] {
            data[offset] = 0x47;
        }
        assert_eq!(packet_layout(&data), Some((188, 0)));
        data[376] = 0;
        assert_eq!(packet_layout(&data), None);
    }
}
