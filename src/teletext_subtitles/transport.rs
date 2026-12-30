//! Streaming program discovery, private PES reassembly and 33-bit clock recovery.
use super::{
    check_cancel,
    decoder::{self, Decoder, Unit},
    Config, Result,
};
use crate::media_pipeline::transport::{parse_pes_timestamp, table_packet};
use crate::memory_budget::AccountedVec;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{Read, Seek},
    sync::atomic::AtomicBool,
};

pub(super) const PERIOD: i64 = 1 << 33;

pub(super) fn nearest(pts: i64, reference: i64) -> i64 {
    reference + (pts - reference + PERIOD / 2).rem_euclid(PERIOD) - PERIOD / 2
}

#[derive(Clone, Copy)]
pub(super) struct Layout {
    pub stride: usize,
    prefix: usize,
}

impl Layout {
    pub fn probe(file: &mut File) -> Result<Self> {
        let len = file.metadata().map_err(|e| e.to_string())?.len();
        let mut head = [0; 208 * 3];
        let size = len.min(head.len() as u64) as usize;
        file.read_exact(&mut head[..size])
            .map_err(|e| format!("Transport header: {e}"))?;
        file.rewind().map_err(|e| e.to_string())?;
        for (stride, prefix) in [(188, 0), (192, 4), (204, 0), (208, 0)] {
            if len % stride as u64 == 0
                && size >= stride
                && (0..(size / stride).min(3)).all(|n| head[prefix + n * stride] == 0x47)
            {
                return Ok(Self { stride, prefix });
            }
        }
        Err("Invalid or truncated MPEG transport stream".into())
    }

    pub fn read(
        &self,
        file: &mut File,
        io: usize,
        cancel: &AtomicBool,
        mut visit: impl FnMut(Packet<'_>) -> Result<()>,
    ) -> Result<()> {
        file.rewind().map_err(|e| e.to_string())?;
        let mut remaining = file.metadata().map_err(|e| e.to_string())?.len();
        let block = (io / self.stride).max(1) * self.stride;
        let mut data = AccountedVec::new("teletext_subtitles", false);
        data.resize_filled(block, 0u8, "transport buffer")?;
        while remaining > 0 {
            check_cancel(cancel)?;
            let size = remaining.min(block as u64) as usize;
            if size % self.stride != 0 {
                return Err("Truncated transport packet".into());
            }
            file.read_exact(&mut data[..size])
                .map_err(|e| format!("Truncated transport packet: {e}"))?;
            for bytes in data[..size].chunks_exact(self.stride) {
                check_cancel(cancel)?;
                visit(Packet::parse(&bytes[self.prefix..self.prefix + 188])?)?;
            }
            remaining -= size as u64;
        }
        Ok(())
    }
}

pub(super) struct Packet<'a> {
    pub bytes: &'a [u8],
    pub pid: u16,
    pub start: bool,
    pub payload: &'a [u8],
    pub pcr: Option<i64>,
    discontinuity: bool,
    pub damaged: bool,
}

fn pid_at(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0] & 31, b[1]])
}

fn length_at(b: &[u8]) -> usize {
    usize::from(u16::from_be_bytes([b[0] & 15, b[1]]))
}

impl<'a> Packet<'a> {
    fn parse(b: &'a [u8]) -> Result<Self> {
        if b[0] != 0x47 || b[3] & 0x30 == 0 {
            return Err("Invalid transport packet header".into());
        }
        let off = if b[3] & 0x20 != 0 {
            5 + b[4] as usize
        } else {
            4
        };
        let data = b.get(off..).ok_or("Invalid transport adaptation length")?;
        let flags = if off > 5 { b[5] } else { 0 };
        let pcr = if flags & 16 != 0 && off >= 12 {
            Some(
                (i64::from(u32::from_be_bytes(b[6..10].try_into().unwrap())) << 1)
                    | i64::from(b[10] >> 7),
            )
        } else {
            None
        };
        Ok(Self {
            bytes: b,
            pid: pid_at(&b[1..]),
            start: b[1] & 64 != 0,
            payload: if b[3] & 16 != 0 { data } else { &[] },
            pcr,
            discontinuity: flags & 128 != 0,
            damaged: b[1] & 128 != 0 || b[3] & 192 != 0,
        })
    }
}

#[derive(Default)]
pub(super) struct Program {
    pub number: u16,
    pub pmt: u16,
    pub pcr: u16,
    pub streams: BTreeSet<u16>,
}

#[derive(Default)]
struct Clock {
    first: Option<i64>,
    last: Option<i64>,
}
impl Clock {
    fn update(&mut self, pts: i64) -> i64 {
        let t = nearest(pts, self.last.unwrap_or(pts));
        self.first.get_or_insert(t);
        self.last = Some(t);
        t
    }
}

#[derive(Default)]
pub(super) struct Scan {
    pub decoder: Decoder,
    pub programs: BTreeMap<u16, Program>,
    pub taken: BTreeSet<u16>,
    pub packets: u64,
    pub pcr_fallbacks: u64,
    pub losses: u64,
    media: BTreeMap<u16, Clock>,
    pcr: BTreeMap<u16, Clock>,
    clocks: BTreeMap<u16, Clock>,
}

impl Scan {
    pub fn program(&self, pid: u16) -> Option<&Program> {
        self.programs.values().find(|p| p.streams.contains(&pid))
    }

    // Keep the first media PTS in the selected service as the origin.
    // Subtitle-only captures use the PCR, or retain their original PTS.
    pub fn bounds(&self, pid: u16) -> (Option<i64>, Option<i64>) {
        let program = self.program(pid);
        let mut first = None::<i64>;
        let mut end = None::<i64>;
        for (&stream, clock) in &self.media {
            if program.is_some_and(|p| !p.streams.contains(&stream)) {
                continue;
            }
            if let (Some(a), Some(b)) = (clock.first, clock.last) {
                let start = nearest(a, first.unwrap_or(a));
                first = Some(first.map_or(start, |v| v.min(start)));
                let stop = start + (b - a);
                end = Some(end.map_or(stop, |v| v.max(stop)));
            }
        }
        if first.is_none() {
            if let Some(clock) = self.pcr_clock(pid) {
                return (clock.first, clock.last);
            }
        }
        (first, end)
    }

    fn pcr_clock(&self, pid: u16) -> Option<&Clock> {
        match self.program(pid) {
            Some(p) => self.pcr.get(&p.pcr),
            None if self.pcr.len() == 1 => self.pcr.values().next(),
            _ => None,
        }
    }

    fn section(&mut self, pid: u16, sec: &[u8]) -> Result<()> {
        if sec.len() < 12 || sec[5] & 1 == 0 {
            return Ok(());
        }
        if crate::disc_mastering::bdmv_author::mpeg2_crc32(sec) != 0 {
            // A later repetition can still supply valid signalling.
            self.losses += 1;
            return Ok(());
        }
        let end = sec.len() - 4;
        if pid == 0 && sec[0] == 0 {
            for e in sec[8..end].chunks_exact(4) {
                let number = u16::from_be_bytes([e[0], e[1]]);
                if number == 0 {
                    continue;
                }
                let pmt = pid_at(&e[2..]);
                self.taken.insert(pmt);
                self.programs.entry(pmt).or_insert_with(|| Program {
                    pmt,
                    number,
                    ..Program::default()
                });
            }
        } else if sec[0] == 2 && end >= 12 {
            let Some(program) = self.programs.get_mut(&pid) else {
                return Ok(());
            };
            if program.number != u16::from_be_bytes([sec[3], sec[4]]) {
                return Ok(());
            }
            program.pcr = pid_at(&sec[8..]);
            self.taken.insert(program.pcr);
            let mut pos = 12 + length_at(&sec[10..]);
            if pos > end {
                return Err("Invalid program descriptor length".into());
            }
            while pos < end {
                if pos + 5 > end {
                    return Err("Incomplete program map entry".into());
                }
                let stream = pid_at(&sec[pos + 1..]);
                self.taken.insert(stream);
                program.streams.insert(stream);
                let next = pos + 5 + length_at(&sec[pos + 3..]);
                if next > end {
                    return Err("Invalid stream descriptor length".into());
                }
                let mut d = pos + 5;
                while d < next {
                    if d + 2 > next {
                        return Err("Truncated stream descriptor".into());
                    }
                    let tag = sec[d];
                    let limit = d + 2 + usize::from(sec[d + 1]);
                    if limit > next {
                        return Err("Truncated stream descriptor body".into());
                    }
                    if matches!(tag, 0x56 | 0x46) {
                        for desc in sec[d + 2..limit].chunks_exact(5) {
                            let kind = desc[3] >> 3;
                            if !matches!(kind, 2 | 5) {
                                continue;
                            }
                            if let Some(number) = decoder::page_number(desc[3] & 7, desc[4]) {
                                let page = self.decoder.pages.entry((stream, number)).or_default();
                                page.kind = kind;
                                if desc[..3].iter().all(u8::is_ascii_alphabetic) {
                                    page.language =
                                        String::from_utf8_lossy(&desc[..3]).to_ascii_lowercase();
                                }
                            }
                        }
                    }
                    d = limit;
                }
                pos = next;
            }
        }
        Ok(())
    }

    fn private(&mut self, pid: u16, pes: &[u8], units: &mut AccountedVec<Unit>) -> Result<()> {
        if pes.len() < 10 || pes[6] & 0xc0 != 0x80 {
            return Ok(());
        }
        let Some(body) = pes.get(9 + usize::from(pes[8])..) else {
            return Ok(());
        };
        if !matches!(body.first(), Some(0x10..=0x1f)) {
            return Ok(());
        }
        let mut pos = 1;
        let mut pts = None;
        while pos + 2 <= body.len() {
            let id = body[pos];
            let len = usize::from(body[pos + 1]);
            pos += 2;
            let Some(data) = body.get(pos..pos + len) else {
                if id != 0xff {
                    self.decoder.damaged += 1;
                }
                break;
            };
            pos += len;
            if !matches!(id, 2 | 3) || len != 44 {
                continue;
            }
            if pts.is_none() {
                let stamp = if pes[7] & 0x80 != 0 {
                    pes_time(pes)
                } else {
                    let clock = self.pcr_clock(pid).and_then(|c| c.last);
                    self.pcr_fallbacks += u64::from(clock.is_some());
                    clock
                };
                pts = stamp.map(|t| self.clocks.entry(pid).or_default().update(t));
            }
            units.push(Unit {
                pid,
                pts,
                subtitle: id == 3,
                bytes: data.try_into().unwrap(),
            })?;
        }
        Ok(())
    }
}

pub(super) fn pes_time(pes: &[u8]) -> Option<i64> {
    if pes.len() < 14 || !pes.starts_with(&[0, 0, 1]) || pes[8] < 5 || pes[7] & 0x80 == 0 {
        return None;
    }
    parse_pes_timestamp(&pes[9..], pes[7] >> 6).map(|t| t as i64)
}

pub(super) fn scan(
    file: &mut File,
    layout: Layout,
    cfg: &Config,
    workers: usize,
    io: usize,
    cancel: &AtomicBool,
) -> Result<Scan> {
    let mut scan = Scan::default();
    let mut tables = BTreeMap::new();
    let mut pending: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut continuity = BTreeMap::new();
    let mut units = AccountedVec::new("teletext_subtitles", false);
    let batch_size = io.div_ceil(std::mem::size_of::<Unit>()).max(workers);
    layout.read(file, io, cancel, |pkt| {
        scan.packets += 1;
        let pid = pkt.pid;
        scan.taken.insert(pid);
        if pid == 0x1fff {
            return Ok(());
        }
        if let Some(stamp) = pkt.pcr {
            scan.pcr.entry(pid).or_default().update(stamp);
        }
        let count = pkt.bytes[3] & 15;
        if pkt.discontinuity {
            continuity.remove(&pid);
        }
        let previous = if pkt.payload.is_empty() {
            None
        } else {
            continuity.insert(pid, count)
        };
        if !pkt.damaged && previous == Some(count) {
            return Ok(());
        }
        if pkt.damaged || pkt.discontinuity || previous.is_some_and(|n| (n + 1) & 15 != count) {
            pending.remove(&pid);
            tables.remove(&pid);
            if scan.clocks.contains_key(&pid) {
                scan.decoder.batch(&mut units, workers, cfg, cancel)?;
                scan.decoder.close(pid, None, cfg)?;
                scan.losses += 1;
            }
            if pkt.damaged {
                return Ok(());
            }
        }
        if pkt.payload.is_empty() {
            return Ok(());
        }
        if pid == 0 || scan.programs.contains_key(&pid) {
            for section in table_packet(pid, pkt.start, pkt.payload, &mut tables)? {
                scan.section(pid, &section)?;
            }
            return Ok(());
        }

        if pkt.start {
            if let Some(previous) = pending.remove(&pid) {
                if previous.len() >= 6 && previous[4..6] == [0, 0] {
                    scan.private(pid, &previous, &mut units)?;
                } else if scan.clocks.contains_key(&pid) {
                    scan.losses += 1;
                }
            }
            // Only retain PES headers for A/V. Complete private-stream
            // packets have a protocol-defined maximum of 65535 + 6 bytes.
            if pkt.payload.len() >= 3 && !pkt.payload.starts_with(&[0, 0, 1]) {
                return Ok(());
            }
            pending.insert(pid, Vec::new());
        }
        let Some(buf) = pending.get_mut(&pid) else {
            return Ok(());
        };
        buf.extend_from_slice(pkt.payload);
        if buf.len() < 6 {
            return Ok(());
        }
        if !buf.starts_with(&[0, 0, 1]) {
            pending.remove(&pid);
            return Ok(());
        }
        if buf[3] != 0xbd {
            if buf.len() < 14 {
                return Ok(());
            }
            if matches!(buf[3], 0xc0..=0xef) {
                if let Some(t) = pes_time(buf) {
                    scan.media.entry(pid).or_default().update(t);
                }
            }
            pending.remove(&pid);
            return Ok(());
        }
        let len = usize::from(u16::from_be_bytes([buf[4], buf[5]]));
        if len != 0 && buf.len() >= 6 + len {
            scan.private(pid, &buf[..6 + len], &mut units)?;
            pending.remove(&pid);
        } else if buf.len() > 65541 {
            pending.remove(&pid);
            scan.losses += 1;
        }
        if units.len() >= batch_size {
            scan.decoder.batch(&mut units, workers, cfg, cancel)?;
        }
        Ok(())
    })?;
    for (pid, buf) in pending {
        if buf.len() >= 6 && buf[3..6] == [0xbd, 0, 0] {
            scan.private(pid, &buf, &mut units)?;
        } else if scan.clocks.contains_key(&pid) {
            return Err(format!("Truncated teletext PES on PID {pid}"));
        }
    }
    scan.decoder.batch(&mut units, workers, cfg, cancel)?;
    scan.decoder.finish(cfg)?;
    Ok(scan)
}
