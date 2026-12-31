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
fn codeword24(value: u32) -> [u8; 3] {
    let mut word = 0u32;
    let mut bit = 0;
    for i in 1u32..24 {
        if !i.is_power_of_two() {
            word |= ((value >> bit) & 1) << (i - 1);
            bit += 1;
        }
    }
    for mask in [1, 2, 4, 8, 16] {
        let count = (1..24)
            .filter(|i| i & mask != 0 && word & (1 << (i - 1)) != 0)
            .count();
        if count % 2 == 0 {
            word |= 1 << (mask - 1);
        }
    }
    if word.count_ones() % 2 == 0 {
        word |= 1 << 23;
    }
    let bytes = word.to_le_bytes();
    [
        bytes[0].reverse_bits(),
        bytes[1].reverse_bits(),
        bytes[2].reverse_bits(),
    ]
}
fn enhancement(mag: u8, designation: u8, triplets: &[u32]) -> [u8; 46] {
    let mut unit = line(mag, 26);
    unit[6] = hamming(designation).reverse_bits();
    for i in 0..13 {
        let val = triplets.get(i).copied().unwrap_or(0x3ffff);
        unit[7 + 3 * i..10 + 3 * i].copy_from_slice(&codeword24(val));
    }
    unit
}
fn packet28_0(
    mag: u8,
    primary: u8,
    second: u8,
    clut23: [u16; 16],
    default_screen: u8,
    default_row: u8,
    black_bg_sub: bool,
    remap: u8,
) -> [u8; 46] {
    let mut triplets = [0u32; 13];
    triplets[0] = (u32::from(primary & 0x7f) << 7) | (u32::from(second & 0x0f) << 14);
    let mut bits = [0u8; 234];
    for i in 0..3 {
        bits[i] = (second >> (4 + i)) & 1;
    }
    let mut pos = 10;
    for &word in &clut23 {
        for b in 0..12 {
            bits[pos] = ((word >> b) & 1) as u8;
            pos += 1;
        }
    }
    for i in 0..5 {
        bits[pos + i] = (default_screen >> i) & 1;
    }
    pos += 5;
    for i in 0..5 {
        bits[pos + i] = (default_row >> i) & 1;
    }
    pos += 5;
    bits[pos] = u8::from(black_bg_sub);
    pos += 1;
    for i in 0..3 {
        bits[pos + i] = (remap >> i) & 1;
    }
    for t in 0..12 {
        let mut val = 0u32;
        for b in 0..18 {
            val |= u32::from(bits[t * 18 + b]) << b;
        }
        triplets[t + 1] = val;
    }
    let mut unit = line(mag, 28);
    unit[6] = hamming(0).reverse_bits();
    for (i, &t) in triplets.iter().enumerate() {
        unit[7 + 3 * i..10 + 3 * i].copy_from_slice(&codeword24(t));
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

/// A real MPEG-2 + MP3 transport recording carrying Level 1, 2.5, and 3.5 styled
/// teletext subtitles: custom X/28/0 CLUT2/3 entry, top-positioned banner with
/// Full Row Colour, multi-span foreground/background colors, Double Height,
/// Underline, and Level 3.5 Bold + Italic + Proportional font styling.
#[allow(dead_code)]
pub fn styled_recording(origin: u64) -> Vec<u8> {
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
    let speech = include_bytes!("../fixtures/spoken_language/english_speech.mp3");
    let start = speech
        .windows(3)
        .position(|b| b == [0xff, 0xf3, 0x68])
        .unwrap()
        + 216;
    let mut audio = speech[start..].chunks_exact(216);
    let mut audio_time = 0;

    let mut clut23 = [0u16; 16];
    // Custom CLUT 2 entry 2 (index 18): R=2, G=14, B=11 -> #22EEBB
    clut23[2] = 2 | (14 << 4) | (11 << 8);
    // Custom CLUT 3 entry 1 (index 25): R=13, G=4, B=8 -> #DD4488
    clut23[9] = 13 | (4 << 4) | (8 << 8);
    let p28 = packet28_0(0, 0, 127, clut23, 0, 0, false, 0);

    // X/26:
    // - Row 2 (addr 42): Full Row Colour CLUT 3 entry 1 (index 25, #DD4488), S1S0=00
    // - Col 15: Foreground Colour CLUT 2 entry 2 (index 18, #22EEBB), Font Style proportional+bold (0x03)
    // - Row 20 (addr 60): Set Active Position
    // - Col 5: Display Attributes Boxing|Underline (0x22), Font Style proportional|italic (0x05)
    let x26 = enhancement(
        0,
        0,
        &[
            42 | (1 << 6) | (25 << 11),
            15 | (0 << 6) | (18 << 11),
            15 | (14 << 6) | (0x03 << 11),
            60 | (4 << 6),
            5 | (12 << 6) | (0x22 << 11),
            5 | (14 << 6) | (0x05 << 11),
        ],
    );

    // Row 2: centered top caption (cols 15..24)
    let top_row = row(0, 2, b"             \x0b\x0bTOP TITLE\x0a");
    // Row 20: bottom multi-span: yellow on blue "Alert", then double-height cyan "Live"
    let bottom_row = row(0, 20, b"\x0b\x0b\x04\x1d\x03Alert\x0d\x06Live\x0a");

    let mut events = vec![
        (22500, vec![header(0, 8, 0), p28, x26, top_row, bottom_row]),
        (157500, vec![header(0, 8, 0)]),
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
            stream.push(AUDIO, &pes(0xc0, origin + audio_time, frame), None);
            audio_time += 3240;
        }
    }
    stream.bytes
}
