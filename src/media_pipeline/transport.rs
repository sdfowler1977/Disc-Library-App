//! MPEG transport packet and program table reader for footage import.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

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
    pub first_pts: Option<u64>,
    pub first_dts: Option<u64>,
    pub bytes: Vec<u8>,
    pub packets: Vec<PesPacket>,
}

/// One elementary-stream chunk emitted by the streaming [`TsDemuxer`].
#[derive(Debug, Clone)]
pub struct TsEsChunk {
    pub pid: u16,
    pub codec: Codec,
    pub language: [u8; 3],
    pub pes_start: bool,
    pub pts: Option<u64>,
    pub dts: Option<u64>,
    pub data: Vec<u8>,
}

fn parse_mpeg_timestamp(b: &[u8]) -> Option<u64> {
    if b.len() < 5 {
        return None;
    }
    let p0 = u64::from((b[0] >> 1) & 0x07) << 30;
    let p1 = u64::from(b[1]) << 22;
    let p2 = u64::from((b[2] >> 1) & 0x7F) << 15;
    let p3 = u64::from(b[3]) << 7;
    let p4 = u64::from((b[4] >> 1) & 0x7F);
    Some(p0 | p1 | p2 | p3 | p4)
}

fn parse_pes_pts_dts(header: &[u8]) -> (Option<u64>, Option<u64>) {
    if header.len() < 9 {
        return (None, None);
    }
    let flags = (header[7] >> 6) & 0x03;
    let opt_len = usize::from(header[8]);
    let opt = match header.get(9..9 + opt_len) {
        Some(s) => s,
        None => return (None, None),
    };
    match flags {
        0b10 if opt.len() >= 5 => (parse_mpeg_timestamp(&opt[0..5]), None),
        0b11 if opt.len() >= 10 => (
            parse_mpeg_timestamp(&opt[0..5]),
            parse_mpeg_timestamp(&opt[5..10]),
        ),
        _ => (None, None),
    }
}

fn detect_private_audio_codec(bytes: &[u8]) -> Option<Codec> {
    if bytes.len() >= 2 && bytes[0] == 0x0B && bytes[1] == 0x77 {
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
    }
}

#[derive(Default)]
struct StreamPesState {
    header_buf: Vec<u8>,
    in_payload: bool,
    remaining: Option<usize>,
    pending_pts: Option<u64>,
    pending_dts: Option<u64>,
    pes_start_emitted: bool,
    invalid_private: bool,
}

/// File-backed streaming MPEG-TS (188-byte) / M2TS (192-byte) demuxer.
///
/// Reads transport packets sequentially from disk in bounded memory without
/// materializing full files or elementary streams into RAM, and preserves
/// per-PES 90 kHz PTS/DTS timestamps.
pub struct TsDemuxer {
    reader: BufReader<File>,
    pkt_size: usize,
    pkt_prefix: usize,
    only_pid: Option<u16>,
    pmt_pid: Option<u16>,
    tracks: BTreeMap<u16, (Codec, [u8; 3])>,
    private_streams: BTreeMap<u16, ([u8; 3], Vec<u8>)>,
    continuity: BTreeMap<u16, u8>,
    tables: BTreeMap<u16, Vec<u8>>,
    pes: BTreeMap<u16, StreamPesState>,
    eof: bool,
}

impl TsDemuxer {
    /// Open a transport stream file and detect its 188-byte or 192-byte layout.
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Cannot open transport stream {}: {e}", path.display()))?;
        let mut head = [0u8; 192 * 3];
        let mut filled = 0usize;
        while filled < head.len() {
            match file.read(&mut head[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(format!(
                        "Cannot read transport stream {}: {e}",
                        path.display()
                    ))
                }
            }
        }
        let (pkt_size, pkt_prefix) = packet_layout(&head[..filled])
            .ok_or_else(|| format!("Invalid MPEG transport packet sync in {}", path.display()))?;
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Cannot rewind transport stream {}: {e}", path.display()))?;
        Ok(Self {
            reader: BufReader::with_capacity(256 * 1024, file),
            pkt_size,
            pkt_prefix,
            only_pid: None,
            pmt_pid: None,
            tracks: BTreeMap::new(),
            private_streams: BTreeMap::new(),
            continuity: BTreeMap::new(),
            tables: BTreeMap::new(),
            pes: BTreeMap::new(),
            eof: false,
        })
    }

    /// Transport packet size in bytes (`188` for TS, `192` for M2TS).
    pub fn packet_size(&self) -> usize {
        self.pkt_size
    }

    /// Filter output chunks to a single elementary stream PID (tables are still
    /// parsed so PAT/PMT changes and private-stream probing remain intact).
    pub fn only_pid(mut self, pid: u16) -> Self {
        self.only_pid = Some(pid);
        self
    }

    /// Read the next elementary-stream chunk from disk in O(1) memory.
    pub fn next_chunk(&mut self) -> Result<Option<TsEsChunk>, String> {
        if self.eof {
            return Ok(None);
        }
        let mut raw = [0u8; 192];
        loop {
            let pkt_buf = &mut raw[..self.pkt_size];
            let mut got = 0usize;
            while got < self.pkt_size {
                match self.reader.read(&mut pkt_buf[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(format!("Cannot read transport packet: {e}")),
                }
            }
            if got == 0 {
                self.eof = true;
                return Ok(None);
            }
            if got < self.pkt_size {
                self.eof = true;
                return Err("Incomplete transport packet".into());
            }
            let p = &pkt_buf[self.pkt_prefix..self.pkt_prefix + 188];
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
                self.continuity.remove(&pid);
                self.pes.remove(&pid);
                self.tables.remove(&pid);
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
            if let Some(old) = self.continuity.insert(pid, counter) {
                if counter != (old + 1) & 15 && self.tracks.contains_key(&pid) {
                    return Err(format!("Transport packet loss on stream {pid}"));
                }
            }
            if pid == 0 {
                for table in table_packet(pid, start, payload, &mut self.tables)? {
                    if table[0] == 0
                        && table.len() >= 12
                        && table[5] & 1 != 0
                        && self.pmt_pid.is_none()
                    {
                        for entry in table[8..table.len() - 4].chunks_exact(4) {
                            let program = u16::from_be_bytes([entry[0], entry[1]]);
                            if program != 0 {
                                self.pmt_pid =
                                    Some((u16::from(entry[2] & 0x1f) << 8) | u16::from(entry[3]));
                                break;
                            }
                        }
                    }
                }
                continue;
            }
            if Some(pid) == self.pmt_pid {
                for table in table_packet(pid, start, payload, &mut self.tables)? {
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
                            self.tracks.entry(stream_pid).or_insert((codec, language));
                        } else if kind == 6 {
                            self.private_streams
                                .entry(stream_pid)
                                .or_insert_with(|| (language, Vec::new()));
                        }
                        pos = end;
                    }
                }
                continue;
            }

            if self.only_pid.is_some_and(|wanted| wanted != pid) {
                continue;
            }
            let is_known = self.tracks.contains_key(&pid);
            let is_private = !is_known && self.private_streams.contains_key(&pid);
            if !is_known && !is_private {
                continue;
            }

            let state = self.pes.entry(pid).or_default();
            if start {
                state.header_buf.clear();
                state.in_payload = false;
                state.remaining = None;
                state.pending_pts = None;
                state.pending_dts = None;
                state.pes_start_emitted = false;
                state.invalid_private = false;
            } else if state.invalid_private || (!state.in_payload && state.header_buf.is_empty()) {
                continue;
            }

            let slice_to_emit: Vec<u8> = if !state.in_payload {
                state.header_buf.extend_from_slice(payload);
                if state.header_buf.len() < 9 {
                    continue;
                }
                if state.header_buf[..3] != [0, 0, 1] {
                    if is_private {
                        state.invalid_private = true;
                        state.header_buf.clear();
                        continue;
                    }
                    return Err("Invalid transport PES header".into());
                }
                let hdr_len = 9 + usize::from(state.header_buf[8]);
                if state.header_buf.len() < hdr_len {
                    continue;
                }
                let pes_len = usize::from(u16::from_be_bytes([
                    state.header_buf[4],
                    state.header_buf[5],
                ]));
                let remaining = if pes_len == 0 {
                    None
                } else {
                    let end = 6 + pes_len;
                    if end < hdr_len {
                        if is_private {
                            state.invalid_private = true;
                            state.header_buf.clear();
                            continue;
                        }
                        return Err("Truncated transport PES packet".into());
                    }
                    Some(end - hdr_len)
                };
                let (pts, dts) = parse_pes_pts_dts(&state.header_buf[..hdr_len]);
                let avail = &state.header_buf[hdr_len..];
                let take = remaining.map_or(avail.len(), |rem| avail.len().min(rem));
                let data = avail[..take].to_vec();
                state.remaining = remaining.map(|rem| rem - take);
                state.in_payload = true;
                state.pending_pts = pts;
                state.pending_dts = dts;
                state.header_buf.clear();
                data
            } else {
                let take = state
                    .remaining
                    .map_or(payload.len(), |rem| payload.len().min(rem));
                if let Some(rem) = state.remaining.as_mut() {
                    *rem -= take;
                }
                payload[..take].to_vec()
            };

            if slice_to_emit.is_empty() {
                continue;
            }

            if is_private {
                if let Some((lang, probe)) = self.private_streams.get_mut(&pid) {
                    probe.extend_from_slice(&slice_to_emit);
                    if let Some(detected) = detect_private_audio_codec(probe) {
                        let lang = *lang;
                        let promoted = std::mem::take(probe);
                        self.private_streams.remove(&pid);
                        self.tracks.insert(pid, (detected, lang));
                        let pes_start = !state.pes_start_emitted;
                        state.pes_start_emitted = true;
                        return Ok(Some(TsEsChunk {
                            pid,
                            codec: detected,
                            language: lang,
                            pes_start,
                            pts: state.pending_pts.take(),
                            dts: state.pending_dts.take(),
                            data: promoted,
                        }));
                    } else if probe.len() >= 16 {
                        self.private_streams.remove(&pid);
                    }
                }
                continue;
            }

            let &(codec, language) = self.tracks.get(&pid).unwrap();
            let pes_start = !state.pes_start_emitted;
            state.pes_start_emitted = true;
            return Ok(Some(TsEsChunk {
                pid,
                codec,
                language,
                pes_start,
                pts: state.pending_pts.take(),
                dts: state.pending_dts.take(),
                data: slice_to_emit,
            }));
        }
    }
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

pub fn table_packet(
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
    let mut private_streams =
        BTreeMap::<u16, ([u8; 3], Option<u64>, Option<u64>, Vec<u8>, Vec<PesPacket>)>::new();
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
                            first_pts: None,
                            first_dts: None,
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
                            .or_insert_with(|| (language, None, None, Vec::new(), Vec::new()));
                    }
                    pos = end;
                }
            }
        } else if let Some(track) = tracks.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    let (pes, pts, dts) = pes_packet(&previous)?;
                    if track.first_pts.is_none() {
                        track.first_pts = pts;
                    }
                    if track.first_dts.is_none() {
                        track.first_dts = dts;
                    }
                    push_pes(&mut track.bytes, &mut track.packets, pes, pts, dts);
                }
                pending.insert(pid, payload.to_vec());
            } else if let Some(current) = pending.get_mut(&pid) {
                current.extend_from_slice(payload);
            }
        } else if let Some((_, first_pts, first_dts, buf, pkts)) = private_streams.get_mut(&pid) {
            if start {
                if let Some(previous) = pending.remove(&pid) {
                    if let Ok((pes, pts, dts)) = pes_packet(&previous) {
                        if first_pts.is_none() {
                            *first_pts = pts;
                        }
                        if first_dts.is_none() {
                            *first_dts = dts;
                        }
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
                    if track.first_pts.is_none() {
                        track.first_pts = pts;
                    }
                    if track.first_dts.is_none() {
                        track.first_dts = dts;
                    }
                    push_pes(&mut track.bytes, &mut track.packets, p, pts, dts);
                }
            } else {
                let (p, pts, dts) = pes_packet(&previous)?;
                if track.first_pts.is_none() {
                    track.first_pts = pts;
                }
                if track.first_dts.is_none() {
                    track.first_dts = dts;
                }
                push_pes(&mut track.bytes, &mut track.packets, p, pts, dts);
            }
        } else if let Some((_, first_pts, first_dts, buf, pkts)) = private_streams.get_mut(&pid) {
            if let Ok((pes, pts, dts)) = pes_packet(&previous) {
                if first_pts.is_none() {
                    *first_pts = pts;
                }
                if first_dts.is_none() {
                    *first_dts = dts;
                }
                push_pes(buf, pkts, pes, pts, dts);
            }
        }
    }
    for (pid, (language, first_pts, first_dts, bytes, packets)) in private_streams {
        if bytes.is_empty() || tracks.contains_key(&pid) {
            continue;
        }
        let detected = detect_private_audio_codec(&bytes);
        if let Some(codec) = detected {
            tracks.insert(
                pid,
                Track {
                    pid,
                    codec,
                    language,
                    first_pts,
                    first_dts,
                    bytes,
                    packets,
                },
            );
        }
    }
    if !prefix_only {
        if let Some(missing) = tracks
            .values()
            .find(|track| track.bytes.is_empty() && track.codec != Codec::Pgs)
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

    #[test]
    fn streaming_ts_demuxer_preserves_pes_pts_dts_and_filters_pid() {
        let pat = [0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0];
        let pmt = [
            0, 2, 0xb0, 23, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x1b, 0xe1, 1, 0xf0, 0, 0x0f, 0xe1,
            2, 0xf0, 0, 0, 0, 0, 0,
        ];
        let encode_ts = |prefix: u8, v: u64| -> [u8; 5] {
            [
                prefix | (((v >> 30) as u8 & 0x07) << 1) | 1,
                ((v >> 22) & 0xFF) as u8,
                (((v >> 15) as u8 & 0x7F) << 1) | 1,
                ((v >> 7) & 0xFF) as u8,
                (((v as u8) & 0x7F) << 1) | 1,
            ]
        };
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&packet(0, true, 0, &pat));
        bytes.extend_from_slice(&packet(256, true, 0, &pmt));

        // Video PES with PTS=90_000 and DTS=87_000
        let mut vpes = vec![0, 0, 1, 0xe0, 0, 0, 0x80, 0xC0, 10];
        vpes.extend_from_slice(&encode_ts(0x30, 90_000));
        vpes.extend_from_slice(&encode_ts(0x10, 87_000));
        vpes.extend_from_slice(b"h264data");
        bytes.extend_from_slice(&packet(257, true, 0, &vpes));

        // Audio PES with PTS=99_000
        let mut apes = vec![0, 0, 1, 0xc0, 0, 15, 0x80, 0x80, 5];
        apes.extend_from_slice(&encode_ts(0x20, 99_000));
        apes.extend_from_slice(b"aacdata");
        bytes.extend_from_slice(&packet(258, true, 0, &apes));

        let tracks = demux(&bytes).expect("in-memory demux preserves pts");
        assert_eq!(tracks[0].first_pts, Some(90_000));
        assert_eq!(tracks[0].first_dts, Some(87_000));
        assert_eq!(tracks[1].first_pts, Some(99_000));

        let tmp = std::env::temp_dir().join(format!("ts-demux-test-{}.ts", std::process::id()));
        std::fs::write(&tmp, &bytes).expect("write temp ts");
        let mut stream = TsDemuxer::open(&tmp).expect("open stream");
        let c0 = stream.next_chunk().unwrap().expect("video chunk");
        assert_eq!(c0.pid, 257);
        assert_eq!(c0.codec, Codec::H264);
        assert_eq!(c0.pts, Some(90_000));
        assert_eq!(c0.dts, Some(87_000));
        assert_eq!(c0.data, b"h264data");
        let c1 = stream.next_chunk().unwrap().expect("audio chunk");
        assert_eq!(c1.pid, 258);
        assert_eq!(c1.codec, Codec::Aac);
        assert_eq!(c1.pts, Some(99_000));
        assert_eq!(c1.data, b"aacdata");
        assert!(stream.next_chunk().unwrap().is_none());

        let mut filtered = TsDemuxer::open(&tmp).expect("open filtered").only_pid(258);
        let only = filtered.next_chunk().unwrap().expect("only audio");
        assert_eq!(only.pid, 258);
        assert_eq!(only.pts, Some(99_000));
        assert!(filtered.next_chunk().unwrap().is_none());
        let _ = std::fs::remove_file(&tmp);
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
