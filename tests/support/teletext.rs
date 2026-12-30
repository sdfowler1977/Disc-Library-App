//! A broadcast-style recording with recorded speech and two interleaved magazines.
use disc_library::disc_mastering::bdmv_author::mpeg2_crc32;
use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

pub const VIDEO: u16 = 256;
pub const AUDIO: u16 = 257;
pub const TEXT: u16 = 258;
pub const PMT: u16 = 100;

fn hamming(data: u8) -> u8 {
    let [a, b, c, d] = [data & 1, (data >> 1) & 1, (data >> 2) & 1, (data >> 3) & 1];
    let word = (1 ^ a ^ c ^ d)
        | a << 1
        | (1 ^ a ^ b ^ d) << 2
        | b << 3
        | (1 ^ a ^ b ^ c) << 4
        | c << 5
        | d << 7;
    word | ((word.count_ones() as u8 & 1) ^ 1) << 6
}
fn line(mag: u8, row: u8) -> [u8; 46] {
    let mut unit = [0x20u8.reverse_bits(); 46];
    unit[..4].copy_from_slice(&[3, 44, 0xe7, 0xe4]);
    let address = row << 3 | mag;
    unit[4] = hamming(address & 15).reverse_bits();
    unit[5] = hamming(address >> 4).reverse_bits();
    unit
}
fn header(mag: u8, digit: u8, option: u8) -> [u8; 46] {
    let mut unit = line(mag, 0);
    for (i, n) in [digit, digit, 0, 8, 0, 8, 1, option.reverse_bits() >> 4]
        .into_iter()
        .enumerate()
    {
        unit[6 + i] = hamming(n).reverse_bits();
    }
    unit
}
fn row(mag: u8, number: u8, text: &[u8]) -> [u8; 46] {
    let mut unit = line(mag, number);
    for (i, &ch) in text.iter().enumerate() {
        unit[6 + i] = (ch | if ch.count_ones() % 2 == 0 { 128 } else { 0 }).reverse_bits();
    }
    unit
}

fn pes(id: u8, pts: u64, body: &[u8]) -> Vec<u8> {
    let header_len = if id == 0xbd { 36 } else { 5 };
    let length = (3 + header_len + body.len()) as u16;
    let mut bytes = vec![
        0,
        0,
        1,
        id,
        (length >> 8) as u8,
        length as u8,
        0x84,
        0x80,
        header_len as u8,
    ];
    for part in [(pts >> 30) & 7, (pts >> 15) & 32767, pts & 32767]
        .into_iter()
        .enumerate()
    {
        if part.0 == 0 {
            bytes.push(0x21 | (part.1 as u8) << 1);
        } else {
            bytes.extend_from_slice(&((part.1 as u16) * 2 + 1).to_be_bytes());
        }
    }
    bytes.resize(9 + header_len, 0xff);
    bytes.extend_from_slice(body);
    bytes
}

fn subtitles(pts: u64, units: &[[u8; 46]]) -> Vec<u8> {
    let mut bytes = vec![0x10];
    for (i, unit) in units.iter().enumerate() {
        bytes.extend_from_slice(unit);
        bytes[3 + 46 * i] += i as u8;
    }
    while (45 + bytes.len()) % 184 != 0 {
        bytes.extend_from_slice(&[0xff, 44]);
        bytes.extend_from_slice(&[0xff; 44]);
    }
    pes(0xbd, pts, &bytes)
}

struct Stream {
    bytes: Vec<u8>,
    counters: [u8; 8192],
}
impl Stream {
    fn push(&mut self, pid: u16, mut data: &[u8], mut clock: Option<u64>) {
        let mut first = true;
        while !data.is_empty() {
            let mut p = [0xff; 188];
            p[0] = 0x47;
            p[1] = (pid >> 8) as u8 | if first { 64 } else { 0 };
            p[2] = pid as u8;
            let counter = &mut self.counters[pid as usize];
            p[3] = 0x10 | *counter;
            *counter = (*counter + 1) % 16;
            let take = data.len().min(if clock.is_some() { 176 } else { 184 });
            if take < 184 {
                p[3] |= 0x20;
                p[4] = (183 - take) as u8;
                if take < 183 {
                    p[5] = 0;
                }
                if let Some(pcr) = clock.take() {
                    p[5] = 0x10;
                    p[6..12].copy_from_slice(&((pcr << 15) | 0x7e00).to_be_bytes()[2..]);
                }
            }
            p[188 - take..].copy_from_slice(&data[..take]);
            self.bytes.extend_from_slice(&p);
            data = &data[take..];
            first = false;
        }
    }
    fn table(&mut self, pid: u16, mut section: Vec<u8>) {
        let size = section.len() + 1;
        section[1] = 0xb0 | (size >> 8) as u8;
        section[2] = size as u8;
        section.extend_from_slice(&mpeg2_crc32(&section).to_be_bytes());
        section.insert(0, 0);
        self.push(pid, &section, None);
    }
    fn programs(&mut self) {
        self.table(0, vec![0, 0, 0, 0, 1, 0xc1, 0, 0, 0, 1, 0xe0, PMT as u8]);
        // A private program descriptor forces a PMT split across two packets.
        let mut map = vec![2, 0, 0, 0, 1, 0xc1, 0, 0, 0xe1, 0, 0xf0, 146, 0x80, 144];
        map.extend_from_slice(&[0x33; 144]);
        map.extend_from_slice(&[
            2, 0xe1, 0, 0xf0, 0, 4, 0xe1, 1, 0xf0, 6, 0x0a, 4, b'e', b'n', b'g', 0,
        ]);
        map.extend_from_slice(&[
            6, 0xe1, 2, 0xf0, 12, 0x56, 10, b'e', b'n', b'g', 0x10, 0x88, b'd', b'e', b'u', 0x2f,
            0x77,
        ]);
        self.table(PMT, map);
    }
}

pub fn recording(origin: u64) -> Vec<u8> {
    let mut stream = Stream {
        bytes: vec![],
        counters: [0; 8192],
    };
    let video = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 160,
        height: 96,
        aspect: VideoAspect::Ratio16x9,
        frame_count: 96,
        telecined: false,
        letterboxed: false,
        luma_level: 142,
    });
    let mut frames = vec![0];
    let mut sequence = None;
    for (offset, code) in video.windows(4).enumerate() {
        if code == [0, 0, 1, 0xb3] {
            sequence = Some(offset);
        }
        if code == [0, 0, 1, 0] {
            let start = sequence.take().unwrap_or(offset);
            if start != 0 {
                frames.push(start);
            }
        }
    }
    frames.push(video.len());
    assert_eq!(frames.len(), 97);
    // 16 kHz mono MPEG-2 Layer III, 48 kbit/s. Skip the tag and Info frame.
    let speech = include_bytes!("../fixtures/spoken_language/english_speech.mp3");
    let start = speech
        .windows(3)
        .position(|b| b == [0xff, 0xf3, 0x68])
        .unwrap()
        + 216;
    let mut audio = speech[start..].chunks_exact(216);
    let mut audio_time = 0;
    let first = row(0, 20, b"TICKER\x0b\x0bFirst & <text>\x0a\x0a");
    let mut events = vec![
        (
            22500,
            vec![
                header(0, 8, 0),
                header(7, 7, 1),
                row(0, 21, b"\x0b\x0bToday\x0a"),
                row(7, 22, b"\x0b\x0bGr}~e\x0a"),
                first,
            ],
        ),
        (
            67500,
            vec![header(0, 8, 0), first, row(0, 21, b"\x0b\x0bToday\x0a")],
        ),
        (
            112500,
            vec![header(0, 8, 0), row(0, 22, b"\x0b\x0bSecond\x0a")],
        ),
        (157500, vec![header(7, 7, 1)]),
        (202500, vec![header(0, 8, 0)]),
    ]
    .into_iter()
    .peekable();
    for (i, pair) in frames.windows(2).enumerate() {
        let t = i as u64 * 3003;
        if i % 12 == 0 {
            stream.programs();
        }
        if events.peek().is_some_and(|(when, _)| *when <= t) {
            let (when, units) = events.next().unwrap();
            stream.push(TEXT, &subtitles(origin + when, &units), None);
        }
        stream.push(
            VIDEO,
            &pes(0xe0, origin + t, &video[pair[0]..pair[1]]),
            Some((origin + t).wrapping_sub(9000)),
        );
        if audio_time <= t {
            let frame = audio.next().unwrap();
            assert_eq!(&frame[..3], &[0xff, 0xf3, 0x68]);
            stream.push(AUDIO, &pes(0xc0, origin + audio_time, frame), None);
            audio_time += 3240;
        }
    }
    stream.bytes
}
