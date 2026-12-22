//! MPEG transport packet and program table reader for footage import.
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    Video,
    H264,
    Hevc,
    Vc1,
    Ac3,
    Eac3,
    Dts,
    TrueHd,
    Lpcm,
    Aac,
    MpegAudio,
    Pgs,
}
pub struct Track {
    pub pid: u16,
    pub codec: Codec,
    pub language: [u8; 3],
    pub bytes: Vec<u8>,
}

pub fn packet_layout(bytes: &[u8]) -> Option<(usize, usize)> {
    for (size, prefix) in [(188, 0), (192, 4)] {
        if bytes.len() >= size * 3 && (0..3).all(|n| bytes[n * size + prefix] == 0x47) {
            return Some((size, prefix));
        }
    }
    None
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
        let body = payload.get(1 + pointer..).ok_or("Invalid program table pointer")?;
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

fn pes_payload(bytes: &[u8]) -> Result<&[u8], String> {
    if bytes.len() < 9 || bytes[..3] != [0, 0, 1] {
        return Err("Invalid transport PES header".into());
    }
    let length = usize::from(u16::from_be_bytes([bytes[4], bytes[5]]));
    let end = if length == 0 { bytes.len() } else { 6 + length };
    let offset = 9 + usize::from(bytes[8]);
    bytes
        .get(offset..end)
        .ok_or_else(|| "Truncated transport PES packet".into())
}

/// Classify the payload of a private stream: ADTS frames carry AAC, the
/// syncword names AC-3, and a strict MPEG audio scan names MP2. A payload
/// none of the built-in decoders recognises carries no classification.
fn private_payload(bytes: &[u8]) -> Option<Codec> {
    if bytes.len() >= 7 && bytes[0] == 0xff && bytes[1] & 0xf0 == 0xf0 && bytes[1] & 0x06 == 0 {
        return Some(Codec::Aac);
    }
    if bytes.len() >= 4 && bytes[0] == 0x0b && bytes[1] == 0x77 {
        return Some(Codec::Ac3);
    }
    if super::mp2::looks_like_mpeg_audio(bytes) {
        return Some(Codec::MpegAudio);
    }
    None
}

pub fn demux(bytes: &[u8]) -> Result<Vec<Track>, String> {
    demux_inner(bytes, false)
}

/// Demuxes a bounded prefix of a transport stream (tolerating a truncated final
/// PES packet or tracks that have not yet emitted a sample in the prefix window).
pub fn demux_prefix(bytes: &[u8]) -> Result<Vec<Track>, String> {
    demux_inner(bytes, true)
}

fn demux_inner(bytes: &[u8], prefix_only: bool) -> Result<Vec<Track>, String> {
    let (size, prefix) = packet_layout(bytes).ok_or("Invalid MPEG transport packet sync")?;
    let aligned_len = if prefix_only {
        (bytes.len() / size) * size
    } else {
        if bytes.len() % size != 0 {
            return Err("Incomplete transport packet".into());
        }
        bytes.len()
    };
    let bytes = &bytes[..aligned_len];
    let mut pmt_pid = None;
    let mut tracks = BTreeMap::<u16, Track>::new();
    let mut private_streams = BTreeMap::<u16, ([u8; 3], Vec<u8>)>::new();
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
                        1 | 2 => Some(Codec::Video),
                        0x1b => Some(Codec::H264),
                        0x24 => Some(Codec::Hevc),
                        0xea => Some(Codec::Vc1),
                        3 | 4 => Some(Codec::MpegAudio),
                        0x80 => Some(Codec::Lpcm),
                        0x81 => Some(Codec::Ac3),
                        0x82 | 0x85 | 0x86 => Some(Codec::Dts),
                        0x83 => Some(Codec::TrueHd),
                        0x84 | 0x87 => Some(Codec::Eac3),
                        0x0f | 0x11 => Some(Codec::Aac),
                        0x90 => Some(Codec::Pgs),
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
                        if kind == 6 && matches!(table[d], 0x6a | 0x81) {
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
                        });
                    } else if kind == 6 {
                        // BDAV M2TS muxers place private-data audio streams
                        // (such as ADTS AAC or AC-3 without a descriptor)
                        // under stream type 0x06; probe their PES payload so
                        // no audio track is silently dropped.
                        private_streams
                            .entry(stream_pid)
                            .or_insert_with(|| (language, Vec::new()));
                    }
                    pos = end;
                }
            }
        } else if let Some(track) = tracks.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    track.bytes.extend_from_slice(pes_payload(&previous)?);
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(current) = pending.get_mut(&pid) {
                current.extend_from_slice(payload);
            }
        } else if let Some((_, buf)) = private_streams.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    if let Ok(pes) = pes_payload(&previous) {
                        buf.extend_from_slice(pes);
                    }
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(current) = pending.get_mut(&pid) {
                current.extend_from_slice(payload);
            }
        }
    }
    for (pid, previous) in pending {
        if let Some(track) = tracks.get_mut(&pid) {
            if prefix_only {
                if let Ok(p) = pes_payload(&previous) {
                    track.bytes.extend_from_slice(p);
                }
            } else {
                track.bytes.extend_from_slice(pes_payload(&previous)?);
            }
        } else if let Some((_, buf)) = private_streams.get_mut(&pid) {
            if let Ok(pes) = pes_payload(&previous) {
                buf.extend_from_slice(pes);
            }
        }
    }
    for (pid, (language, bytes)) in private_streams {
        if bytes.is_empty() || tracks.contains_key(&pid) {
            continue;
        }
        if let Some(codec) = private_payload(&bytes) {
            tracks.insert(
                pid,
                Track {
                    pid,
                    codec,
                    language,
                    bytes,
                },
            );
        }
    }
    if !prefix_only {
        if let Some(missing) =
            tracks.values().find(|track| track.bytes.is_empty() && track.codec != Codec::Pgs)
        {
            return Err(format!("No payload for transport stream {}", missing.pid));
        }
    }
    let result: Vec<_> = tracks.into_values().collect();
    if result.is_empty() {
        return Err("Transport stream has no media tracks".into());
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
        assert!(table_packet(0, true, &head, &mut buffers).unwrap().is_empty());
        let mut next = vec![3];
        next.extend_from_slice(&first[9..]);
        next.extend_from_slice(&first);
        next.push(0xff);
        assert_eq!(table_packet(0, true, &next, &mut buffers).unwrap(), [first, first]);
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
    fn private_streams_yield_a_track_the_payload_classifies() {
        let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
        // Three private sections carry what the program table does not name:
        // ADTS frames, an AC-3 syncword, and bytes no decoder knows.
        let pmt = [
            0, 2, 0xb0, 33, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0x06, 0xe1,
            2, 0xf0, 0, 0x06, 0xe1, 3, 0xf0, 0, 0x06, 0xe1, 4, 0xf0, 0, 0, 0, 0, 0,
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&packet(0, true, 0, &pat[..7]));
        bytes.extend_from_slice(&packet(0, false, 1, &pat[7..]));
        bytes.extend_from_slice(&packet(256, true, 0, &pmt));
        let mut pes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0, 0];
        pes.extend_from_slice(&[1, 2, 3, 4]);
        bytes.extend_from_slice(&packet(257, true, 0, &pes));
        let adts = [
            0xffu8, 0xf1, 0x50, 0x80, 0x01, 0x27, 0xff, 1, 2, 0xff, 0xf1, 0x50, 0x80, 0x01, 0x27,
            0xff, 3, 4,
        ];
        let mut pes = vec![0, 0, 1, 0xbd, 0, 0, 0x80, 0, 0];
        pes.extend_from_slice(&adts);
        bytes.extend_from_slice(&packet(258, true, 0, &pes));
        let mut pes = vec![0, 0, 1, 0xbd, 0, 0, 0x80, 0, 0];
        pes.extend_from_slice(&[0x0b, 0x77, 0x2f, 0x60]);
        bytes.extend_from_slice(&packet(259, true, 0, &pes));
        let mut pes = vec![0, 0, 1, 0xbd, 0, 0, 0x80, 0, 0];
        pes.extend_from_slice(&[0x7f, 0xfe, 0x80, 0x01, 0, 0, 0, 0]);
        bytes.extend_from_slice(&packet(260, true, 0, &pes));
        let tracks = demux(&bytes).expect("private streams");
        assert_eq!(tracks.len(), 3);
        assert_eq!(tracks[0].codec, Codec::H264);
        assert_eq!(tracks[1].codec, Codec::Aac);
        assert_eq!(tracks[1].bytes, adts);
        assert_eq!(tracks[2].codec, Codec::Ac3);
        assert_eq!(tracks[2].bytes, [0x0b, 0x77, 0x2f, 0x60]);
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
