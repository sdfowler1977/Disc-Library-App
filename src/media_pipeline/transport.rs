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
/// One reassembled PES payload unit inside an MPEG transport track, carrying its
/// byte range within `Track::bytes` and any 90 kHz PTS/DTS from the PES header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PesPacket {
    /// Starting byte offset of this PES payload inside `Track::bytes`.
    pub offset: usize,
    /// Payload length in bytes inside `Track::bytes`.
    pub size: usize,
    /// 33-bit Presentation Time Stamp in 90 kHz clock ticks, when present.
    pub pts: Option<u64>,
    /// 33-bit Decode Time Stamp in 90 kHz clock ticks, when present.
    pub dts: Option<u64>,
}

pub struct Track {
    pub pid: u16,
    pub codec: Codec,
    pub language: [u8; 3],
    pub bytes: Vec<u8>,
    pub packets: Vec<PesPacket>,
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

fn parse_pes_timestamp(data: &[u8], marker: u8) -> Option<u64> {
    if data.len() < 5
        || (data[0] >> 4) != marker
        || (data[0] & 1) == 0
        || (data[2] & 1) == 0
        || (data[4] & 1) == 0
    {
        return None;
    }
    Some(
        (u64::from((data[0] >> 1) & 0x07) << 30)
            | (u64::from(u16::from_be_bytes([data[1], data[2]]) >> 1) << 15)
            | u64::from(u16::from_be_bytes([data[3], data[4]]) >> 1),
    )
}

fn pes_packet(bytes: &[u8]) -> Result<(&[u8], Option<u64>, Option<u64>), String> {
    if bytes.len() < 9 || bytes[..3] != [0, 0, 1] {
        return Err("Invalid transport PES header".into());
    }
    let length = usize::from(u16::from_be_bytes([bytes[4], bytes[5]]));
    let end = if length == 0 { bytes.len() } else { 6 + length };
    let header_data_len = usize::from(bytes[8]);
    let offset = 9 + header_data_len;
    let payload = bytes
        .get(offset..end)
        .ok_or_else(|| "Truncated transport PES packet".to_string())?;
    let (pts, dts) = if bytes[6] & 0xC0 == 0x80 {
        let flags = (bytes[7] >> 6) & 3;
        match flags {
            0 => (None, None),
            1 => return Err("Invalid transport PES timestamp flags".into()),
            2 => {
                if header_data_len == 0 {
                    (None, None)
                } else {
                    let p = bytes
                        .get(9..14)
                        .and_then(|s| parse_pes_timestamp(s, 2))
                        .ok_or("Invalid or truncated transport PES PTS")?;
                    (Some(p), None)
                }
            }
            3 => {
                let p = bytes
                    .get(9..14)
                    .and_then(|s| parse_pes_timestamp(s, 3))
                    .ok_or("Invalid or truncated transport PES PTS")?;
                let d = bytes
                    .get(14..19)
                    .and_then(|s| parse_pes_timestamp(s, 1))
                    .ok_or("Invalid or truncated transport PES DTS")?;
                (Some(p), Some(d))
            }
            _ => unreachable!(),
        }
    } else {
        (None, None)
    };
    Ok((payload, pts, dts))
}

fn push_pes(
    bytes_out: &mut Vec<u8>,
    packets_out: &mut Vec<PesPacket>,
    payload: &[u8],
    pts: Option<u64>,
    dts: Option<u64>,
) {
    if payload.is_empty() {
        return;
    }
    let offset = bytes_out.len();
    bytes_out.extend_from_slice(payload);
    packets_out.push(PesPacket {
        offset,
        size: payload.len(),
        pts,
        dts,
    });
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
    let mut private_streams = BTreeMap::<u16, ([u8; 3], Vec<u8>, Vec<PesPacket>)>::new();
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
                            packets: Vec::new(),
                        });
                    } else if kind == 6 {
                        // BDAV M2TS muxers place private-data audio streams
                        // (such as ADTS AAC or AC-3 without a descriptor)
                        // under stream type 0x06; probe their PES payload so
                        // no audio track is silently dropped.
                        private_streams
                            .entry(stream_pid)
                            .or_insert_with(|| (language, Vec::new(), Vec::new()));
                    }
                    pos = end;
                }
            }
        } else if let Some(track) = tracks.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    let (pes, pts, dts) = pes_packet(&previous)?;
                    push_pes(&mut track.bytes, &mut track.packets, pes, pts, dts);
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(current) = pending.get_mut(&pid) {
                current.extend_from_slice(payload);
            }
        } else if let Some((_, buf, pkts)) = private_streams.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    if let Ok((pes, pts, dts)) = pes_packet(&previous) {
                        push_pes(buf, pkts, pes, pts, dts);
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
                if let Ok((p, pts, dts)) = pes_packet(&previous) {
                    push_pes(&mut track.bytes, &mut track.packets, p, pts, dts);
                }
            } else {
                let (p, pts, dts) = pes_packet(&previous)?;
                push_pes(&mut track.bytes, &mut track.packets, p, pts, dts);
            }
        } else if let Some((_, buf, pkts)) = private_streams.get_mut(&pid) {
            if let Ok((pes, pts, dts)) = pes_packet(&previous) {
                push_pes(buf, pkts, pes, pts, dts);
            }
        }
    }
    for (pid, (language, bytes, packets)) in private_streams {
        if bytes.is_empty() || tracks.contains_key(&pid) {
            continue;
        }
        let detected = if bytes.len() >= 2 && bytes[0] == 0x0B && bytes[1] == 0x77 {
            Some(Codec::Ac3)
        } else if bytes.len() >= 7 && bytes[0] == 0xFF && (bytes[1] & 0xF6) == 0xF0 {
            Some(Codec::Aac)
        } else if bytes.len() >= 4
            && bytes[0] == 0xFF
            && (bytes[1] & 0xE0) == 0xE0
            && (bytes[1] & 0x06) != 0
        {
            Some(Codec::MpegAudio)
        } else {
            None
        };
        if let Some(codec) = detected {
            tracks.insert(
                pid,
                Track {
                    pid,
                    codec,
                    language,
                    bytes,
                    packets,
                },
            );
        }
    }
    if !prefix_only {
        if let Some(missing) = tracks.values().find(|track| track.bytes.is_empty() && track.codec != Codec::Pgs) {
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

    fn encode_pes_ts(ts: u64, marker: u8) -> [u8; 5] {
        let t = ts & ((1u64 << 33) - 1);
        [
            (marker << 4) | (((t >> 30) as u8 & 0x07) << 1) | 1,
            ((t >> 22) & 0xFF) as u8,
            ((((t >> 15) & 0x7F) as u8) << 1) | 1,
            ((t >> 7) & 0xFF) as u8,
            (((t & 0x7F) as u8) << 1) | 1,
        ]
    }

    #[test]
    fn transport_demux_preserves_pes_pts_and_dts_packets() {
        let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
        let pmt = [
            0, 2, 0xb0, 18, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0, 0, 0, 0,
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&packet(0, true, 0, &pat));
        bytes.extend_from_slice(&packet(256, true, 0, &pmt));

        // Packet 0: PTS + DTS (B-frame reordered I-frame: DTS=90000, PTS=96006)
        let mut pes0 = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0xC0, 10];
        pes0.extend_from_slice(&encode_pes_ts(96_006, 3));
        pes0.extend_from_slice(&encode_pes_ts(90_000, 1));
        pes0.extend_from_slice(b"frame0");
        bytes.extend_from_slice(&packet(257, true, 0, &pes0));

        // Packet 1: PTS-only (B-frame: PTS=93003, DTS=None -> equals PTS)
        let mut pes1 = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0x80, 5];
        pes1.extend_from_slice(&encode_pes_ts(93_003, 2));
        pes1.extend_from_slice(b"frame1!");
        bytes.extend_from_slice(&packet(257, true, 1, &pes1));

        let tracks = demux(&bytes).expect("demux timed transport");
        assert_eq!(tracks.len(), 1);
        assert_eq!(tracks[0].codec, Codec::H264);
        assert_eq!(tracks[0].bytes, b"frame0frame1!");
        assert_eq!(tracks[0].packets.len(), 2);
        assert_eq!(
            tracks[0].packets[0],
            PesPacket {
                offset: 0,
                size: 6,
                pts: Some(96_006),
                dts: Some(90_000),
            }
        );
        assert_eq!(
            tracks[0].packets[1],
            PesPacket {
                offset: 6,
                size: 7,
                pts: Some(93_003),
                dts: None,
            }
        );
    }
}
