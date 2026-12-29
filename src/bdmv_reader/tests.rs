//! Tests for the Blu-ray structure reader.
//!
//! Every fixture here is built byte by byte from the layout the disc format
//! describes, so the tests state what the reader has to find rather than
//! what a reader happens to produce.

use super::*;

/// A scratch folder for a test, named so that no two runs share it.
fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("disc-bdmv-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("scratch");
    dir
}

/// A byte buffer under construction.
struct Bytes {
    data: Vec<u8>,
}

impl Bytes {
    fn new() -> Bytes {
        Bytes { data: Vec::new() }
    }

    fn u8(&mut self, value: u8) -> &mut Bytes {
        self.data.push(value);
        self
    }

    fn u16(&mut self, value: u16) -> &mut Bytes {
        self.data.extend_from_slice(&value.to_be_bytes());
        self
    }

    fn u32(&mut self, value: u32) -> &mut Bytes {
        self.data.extend_from_slice(&value.to_be_bytes());
        self
    }

    fn bytes(&mut self, value: &[u8]) -> &mut Bytes {
        self.data.extend_from_slice(value);
        self
    }

    fn zeros(&mut self, count: usize) -> &mut Bytes {
        self.data.resize(self.data.len() + count, 0);
        self
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    fn out(&self) -> Vec<u8> {
        self.data.clone()
    }
}

/// A bit buffer under construction, for the fields that are not byte aligned.
struct Bits {
    data: Vec<u8>,
    bit: usize,
}

impl Bits {
    fn new() -> Bits {
        Bits {
            data: Vec::new(),
            bit: 0,
        }
    }

    fn bits(&mut self, count: usize, value: u64) -> &mut Bits {
        for index in (0..count).rev() {
            let bit = ((value >> index) & 1) as u8;
            if self.bit % 8 == 0 {
                self.data.push(0);
            }
            let last = self.data.len() - 1;
            self.data[last] |= bit << (7 - (self.bit % 8));
            self.bit += 1;
        }
        self
    }

    fn u8(&mut self, value: u8) -> &mut Bits {
        self.bits(8, u64::from(value))
    }

    fn u16(&mut self, value: u16) -> &mut Bits {
        self.bits(16, u64::from(value))
    }

    fn u32(&mut self, value: u32) -> &mut Bits {
        self.bits(32, u64::from(value))
    }

    fn out(&self) -> Vec<u8> {
        self.data.clone()
    }
}

/// The elementary streams a fixture clip carries.
pub(crate) struct FixtureStreams {
    pub(crate) video: Vec<(u8, u16)>,
    pub(crate) audio: Vec<(u8, u16)>,
    pub(crate) graphics: Vec<(u8, u16, &'static str)>,
}

/// The fixture streams used by several tests.
pub(crate) fn fixture_streams() -> FixtureStreams {
    FixtureStreams {
        video: vec![(0x1b, 0x1011)],
        audio: vec![(0x81, 0x1100)],
        graphics: vec![(0x90, 0x1200, "eng")],
    }
}

/// Build one entry of an elementary stream table of a playlist.
fn stream_entry(coding_type: u8, pid: u16, language: &str) -> Vec<u8> {
    let mut attributes = Bytes::new();
    attributes.u8(coding_type);
    match coding_type {
        0x1b | 0x20 => {
            attributes.u8(0x11);
        }
        0x24 => {
            attributes.u8(0x11);
            attributes.u8(0x00);
        }
        0x81 | 0x82 => {
            attributes.u8(0x00);
            attributes.bytes(language.as_bytes());
        }
        0x90 | 0x91 => {
            attributes.bytes(language.as_bytes());
        }
        _ => {}
    }
    let mut out = Bytes::new();
    out.u8(3).u8(1).u16(pid);
    out.u8(attributes.len() as u8);
    out.bytes(&attributes.out());
    out.out()
}

/// Build the elementary stream table of a fixture clip.
pub(crate) fn stream_table(streams: &FixtureStreams) -> Vec<u8> {
    let mut content = Bytes::new();
    content.zeros(2);
    content.u8(streams.video.len() as u8);
    content.u8(streams.audio.len() as u8);
    content.u8(streams.graphics.len() as u8);
    content.u8(0);
    content.u8(0);
    content.u8(0);
    content.u8(0);
    content.u8(0);
    content.zeros(4);
    for (coding_type, pid) in &streams.video {
        content.bytes(&stream_entry(*coding_type, *pid, "eng"));
    }
    for (coding_type, pid) in &streams.audio {
        content.bytes(&stream_entry(*coding_type, *pid, "eng"));
    }
    for (coding_type, pid, language) in &streams.graphics {
        content.bytes(&stream_entry(*coding_type, *pid, language));
    }
    let mut out = Bytes::new();
    out.u16(content.len() as u16);
    out.bytes(&content.out());
    out.out()
}

/// Build one clip of a fixture playlist.
pub(crate) fn play_item(
    clip_id: &str,
    extra_angles: &[&str],
    in_time: u32,
    out_time: u32,
    still_mode: u8,
    still_time: u16,
    table: &[u8],
) -> Vec<u8> {
    let mut content = Bytes::new();
    content.bytes(clip_id.as_bytes());
    content.bytes(b"M2TS");
    let mut flags = 0x01u16;
    if !extra_angles.is_empty() {
        flags |= 1 << 4;
    }
    content.u16(flags);
    content.u8(0);
    content.u32(in_time);
    content.u32(out_time);
    content.zeros(8);
    content.u8(0x80);
    content.u8(still_mode);
    content.u16(still_time);
    if !extra_angles.is_empty() {
        content.u8((extra_angles.len() + 1) as u8);
        content.u8(0);
        for angle in extra_angles {
            content.bytes(angle.as_bytes());
            content.bytes(b"M2TS");
            content.u8(0);
        }
    }
    content.bytes(table);
    let mut out = Bytes::new();
    out.u16(content.len() as u16);
    out.bytes(&content.out());
    out.out()
}

/// Build one chapter mark of a fixture playlist.
pub(crate) fn chapter_mark(
    mark_type: u8,
    play_item_ref: u16,
    time: u32,
    entry_es_pid: u16,
) -> Vec<u8> {
    let mut out = Bytes::new();
    out.u8(0);
    out.u8(mark_type);
    out.u16(play_item_ref);
    out.u32(time);
    out.u16(entry_es_pid);
    out.u32(45000);
    out.out()
}

/// Build one path beside the main path of a fixture playlist.
fn sub_path(kind: u8, clip_id: &str) -> Vec<u8> {
    let mut item = Bytes::new();
    item.bytes(clip_id.as_bytes());
    item.bytes(b"M2TS");
    item.u32(0);
    item.u8(0);
    item.u32(0);
    item.u32(90_000);
    item.u16(0);
    item.u32(0);
    let mut content = Bytes::new();
    content.u8(0);
    content.u8(kind);
    content.u16(0);
    content.u8(0);
    content.u8(1);
    content.u16(item.len() as u16);
    content.bytes(&item.out());
    let mut out = Bytes::new();
    out.u32(content.len() as u32);
    out.bytes(&content.out());
    out.out()
}

/// Build a whole fixture playlist.
pub(crate) fn playlist_bytes(items: &[Vec<u8>], paths: &[Vec<u8>], marks: &[Vec<u8>]) -> Vec<u8> {
    let mut list = Bytes::new();
    list.zeros(2);
    list.u16(items.len() as u16);
    list.u16(paths.len() as u16);
    for item in items {
        list.bytes(item);
    }
    for path in paths {
        list.bytes(path);
    }

    let mut mark_section = Bytes::new();
    mark_section.u16(marks.len() as u16);
    for mark in marks {
        mark_section.bytes(mark);
    }

    let mut out = Bytes::new();
    out.bytes(b"MPLS");
    out.bytes(b"0200");
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.zeros(20);
    let mut application = Bytes::new();
    application.u8(0);
    application.u8(1);
    application.u16(0);
    application.zeros(8);
    application.u8(0x80);
    application.u8(0);
    out.u32(application.len() as u32);
    out.bytes(&application.out());
    while out.len() % 4 != 0 {
        out.u8(0);
    }
    let list_pos = out.len() as u32;
    out.u32(list.len() as u32);
    out.bytes(&list.out());
    let mark_pos = out.len() as u32;
    out.u32(mark_section.len() as u32);
    out.bytes(&mark_section.out());
    let mut data = out.out();
    data[8..12].copy_from_slice(&list_pos.to_be_bytes());
    data[12..16].copy_from_slice(&mark_pos.to_be_bytes());
    data
}

/// Build one stream entry of a fixture program.
fn program_stream(pid: u16, coding_type: u8, language: &str) -> Vec<u8> {
    let mut attributes = Bytes::new();
    attributes.u8(coding_type);
    match coding_type {
        0x1b | 0x20 | 0x24 => {
            attributes.u8(0x11);
            attributes.zeros(3);
        }
        0x81 | 0x82 => {
            attributes.u8(0x00);
            attributes.bytes(language.as_bytes());
        }
        0x90 | 0x91 | 0xa0 => {
            attributes.bytes(language.as_bytes());
            attributes.u8(0);
        }
        0x92 => {
            attributes.u8(0);
            attributes.bytes(language.as_bytes());
        }
        _ => {}
    }
    // The international standard recording code follows the coding fields.
    attributes.zeros(12);
    let mut out = Bytes::new();
    out.u16(pid);
    out.u8(attributes.len() as u8);
    out.bytes(&attributes.out());
    out.out()
}

/// Build the entry point index of a fixture clip.
fn clip_index_bytes() -> Vec<u8> {
    // The entry point map of the picture stream.
    let mut map = Bits::new();
    map.u32(4 + 2 * 8);
    map.bits(18, 0);
    map.bits(14, 100);
    map.u32(20);
    map.bits(18, 2);
    map.bits(14, 200);
    map.u32(40);
    map.bits(1, 1);
    map.bits(3, 5);
    map.bits(11, 100);
    map.bits(17, 20);
    map.bits(1, 0);
    map.bits(3, 2);
    map.bits(11, 150);
    map.bits(17, 30);
    map.bits(1, 0);
    map.bits(3, 0);
    map.bits(11, 200);
    map.bits(17, 40);
    let map_bytes = map.out();

    // The entry that names the map.
    let mut entry = Bits::new();
    entry.u16(0x1011);
    entry.bits(10, 0);
    entry.bits(4, 1);
    entry.u16(2);
    entry.bits(18, 3);
    entry.u32(14);
    let entry_bytes = entry.out();

    let mut body = Bits::new();
    body.bits(12, 0);
    body.bits(4, 1);
    body.u8(0);
    body.u8(1);
    let mut content = body.out();
    content.extend_from_slice(&entry_bytes);
    content.extend_from_slice(&map_bytes);

    let mut out = Bytes::new();
    out.u32(content.len() as u32);
    out.bytes(&content);
    out.out()
}

/// Build a whole fixture clip information file.
pub(crate) fn clip_info_bytes(
    streams: &[(u16, u8, &str)],
    marks: &[(u8, u16, u32, u32)],
) -> Vec<u8> {
    let mut sequence = Bytes::new();
    sequence.u8(0);
    sequence.u8(1);
    sequence.u32(0);
    sequence.u8(2);
    sequence.u8(0);
    sequence.u16(0x1001);
    sequence.u32(0);
    sequence.u32(0);
    sequence.u32(90_000);
    sequence.u16(0x1001);
    sequence.u32(90_000);
    sequence.u32(90_000);
    sequence.u32(180_000);

    let mut program = Bytes::new();
    program.u8(0);
    program.u8(1);
    program.u32(0);
    program.u16(0x1000);
    program.u8(streams.len() as u8);
    program.u8(0);
    for (pid, coding_type, language) in streams {
        program.bytes(&program_stream(*pid, *coding_type, language));
    }

    let mut mark_section = Bytes::new();
    mark_section.u8(0);
    mark_section.u16(marks.len() as u16);
    for (mark_type, entry_es_pid, mark_time, duration) in marks {
        mark_section.u8(14);
        mark_section.u8(*mark_type);
        mark_section.u16(0);
        mark_section.u32(*mark_time);
        mark_section.u16(*entry_es_pid);
        mark_section.u32(*duration);
    }

    let mut clip = Bytes::new();
    clip.u16(0);
    clip.u8(1);
    clip.u8(1);
    clip.u32(0);
    clip.u32(48_000_000);
    clip.u32(1200);
    clip.zeros(128);
    let mut type_info = Bytes::new();
    type_info.u8(0x80);
    type_info.bytes(b"HDMV");
    type_info.zeros(25);
    clip.u16(type_info.len() as u16);
    clip.bytes(&type_info.out());

    let index = clip_index_bytes();

    let mut out = Bytes::new();
    out.bytes(b"HDMV");
    out.bytes(b"0200");
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.u32(0);
    out.zeros(12);
    let clip_pos = out.len() as u32;
    let sequence_pos = clip_pos + 4 + clip.len() as u32;
    let program_pos = sequence_pos + 4 + sequence.len() as u32;
    let index_pos = program_pos + 4 + program.len() as u32;
    let mark_pos = index_pos + index.len() as u32;
    out.u32(clip.len() as u32);
    out.bytes(&clip.out());
    out.u32(sequence.len() as u32);
    out.bytes(&sequence.out());
    out.u32(program.len() as u32);
    out.bytes(&program.out());
    out.bytes(&index);
    out.u32(mark_section.len() as u32);
    out.bytes(&mark_section.out());
    let mut data = out.out();
    data[8..12].copy_from_slice(&sequence_pos.to_be_bytes());
    data[12..16].copy_from_slice(&program_pos.to_be_bytes());
    data[16..20].copy_from_slice(&index_pos.to_be_bytes());
    data[20..24].copy_from_slice(&mark_pos.to_be_bytes());
    data
}

/// Build one object of a fixture title index.
fn index_object(object_type: u8, playback_type: u8, playlist_ref: u16, name: &str) -> Vec<u8> {
    let mut out = Bytes::new();
    let header = match object_type {
        1 => 0x4000_0000u32,
        2 => 0x8000_0000u32,
        _ => 0,
    };
    out.u32(header);
    out.u16(((playback_type as u16) & 0x3) << 14);
    if object_type == 1 {
        out.u16(playlist_ref);
        out.u32(0);
    } else {
        out.bytes(name.as_bytes());
        out.u8(0);
    }
    out.out()
}

/// Build a whole fixture title index.
pub(crate) fn title_index_bytes() -> Vec<u8> {
    let mut out = Bytes::new();
    out.bytes(b"INDX");
    out.bytes(b"0200");
    out.u32(0);
    out.u32(0);
    out.zeros(20);
    let index_pos = out.len() as u32;
    let mut content = Bytes::new();
    content.u32(0);
    content.bytes(&index_object(1, 1, 800, ""));
    content.bytes(&index_object(2, 1, 0, "TITLE"));
    content.u16(2);
    content.bytes(&index_object(1, 1, 800, ""));
    content.bytes(&index_object(1, 1, 801, ""));
    let mut body = content.out();
    let length = (body.len() - 4) as u32;
    body[0..4].copy_from_slice(&length.to_be_bytes());
    out.bytes(&body);
    let mut data = out.out();
    data[8..12].copy_from_slice(&index_pos.to_be_bytes());
    data
}

/// Build one transport packet.
fn transport_packet(pid: u16, start: bool, counter: u8, payload: &[u8]) -> Vec<u8> {
    let mut packet = vec![0u8; TRANSPORT_PACKET_SIZE];
    packet[0] = 0x47;
    packet[1] = if start { 0x40 } else { 0 } | ((pid >> 8) & 0x1f) as u8;
    packet[2] = (pid & 0xff) as u8;
    packet[3] = 0x10 | (counter & 0x0f);
    packet[4..4 + payload.len()].copy_from_slice(payload);
    packet
}

/// Build one transport packet that also carries an adaptation field.
fn transport_packet_with_adaptation(
    pid: u16,
    start: bool,
    counter: u8,
    clock_base: u64,
    clock_extension: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut packet = vec![0u8; TRANSPORT_PACKET_SIZE];
    packet[0] = 0x47;
    packet[1] = if start { 0x40 } else { 0 } | ((pid >> 8) & 0x1f) as u8;
    packet[2] = (pid & 0xff) as u8;
    packet[3] = 0x30 | (counter & 0x0f);
    packet[4] = 7;
    packet[5] = 0x10;
    packet[6] = (clock_base >> 25) as u8;
    packet[7] = ((clock_base >> 17) & 0xff) as u8;
    packet[8] = ((clock_base >> 9) & 0xff) as u8;
    packet[9] = ((clock_base >> 1) & 0xff) as u8;
    packet[10] = (((clock_base & 0x01) as u8) << 7) | (((clock_extension >> 2) & 0x7f) as u8);
    packet[11] = (((clock_extension & 0x02) as u8) << 6) | ((clock_extension & 0x01) as u8);
    packet[12..12 + payload.len()].copy_from_slice(payload);
    packet
}

/// Build one transport stream unit.
fn transport_unit(packet: &[u8]) -> Vec<u8> {
    let mut unit = vec![0u8; TRANSPORT_HEADER_SIZE];
    unit.extend_from_slice(packet);
    unit
}

/// Build the payload of a packet that carries a table section.
fn section_payload(section: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8];
    out.extend_from_slice(section);
    out
}

/// Build one packetized elementary stream unit.
fn pes_packet(stream_id: u8, presentation_time: Option<u64>, payload: &[u8]) -> Vec<u8> {
    let mut optional = Vec::new();
    if let Some(value) = presentation_time {
        optional.extend_from_slice(&encode_timestamp(value, 0x20));
    }
    let mut out = Bytes::new();
    out.bytes(&[0x00, 0x00, 0x01]);
    out.u8(stream_id);
    out.u16((3 + optional.len() + payload.len()) as u16);
    out.u8(0x80);
    out.u8(if presentation_time.is_some() {
        0x80
    } else {
        0x00
    });
    out.u8(optional.len() as u8);
    out.bytes(&optional);
    out.bytes(payload);
    out.out()
}

/// Encode a clock tick into the five bytes a packetized unit carries it in.
fn encode_timestamp(value: u64, prefix: u8) -> [u8; 5] {
    [
        prefix | ((value >> 29) & 0x0e) as u8,
        ((value >> 22) & 0xff) as u8,
        (((value >> 14) & 0xfe) as u8) | 0x01,
        ((value >> 7) & 0xff) as u8,
        ((value << 1) & 0xfe) as u8,
    ]
}

/// Build a fixture program association table.
fn program_association(program_number: u16, program_map_pid: u16) -> Vec<u8> {
    let mut entries = Bytes::new();
    entries.u16(program_number);
    entries.u16(0xe000 | (program_map_pid & 0x1fff));
    let section_length = 5 + entries.len() + 4;
    let mut out = Bytes::new();
    out.u8(0x00);
    out.u8(0xb0 | ((section_length >> 8) & 0x0f) as u8);
    out.u8((section_length & 0xff) as u8);
    out.u16(1);
    out.u8(0xc1);
    out.u8(0x00);
    out.u8(0x00);
    out.bytes(&entries.out());
    out.u32(0);
    out.out()
}

/// Build a fixture program map.
fn program_map(pcr_pid: u16, streams: &[(u8, u16, Option<&str>)]) -> Vec<u8> {
    let mut entries = Bytes::new();
    for (stream_type, pid, registration) in streams {
        let mut descriptors = Bytes::new();
        if let Some(name) = registration {
            descriptors.u8(0x05).u8(4).bytes(name.as_bytes()).u8(0);
        }
        entries.u8(*stream_type);
        entries.u16(0xe000 | (pid & 0x1fff));
        entries.u8(0xf0 | ((descriptors.len() >> 8) & 0x0f) as u8);
        entries.u8((descriptors.len() & 0xff) as u8);
        entries.bytes(&descriptors.out());
    }
    let section_length = 9 + entries.len() + 4;
    let mut out = Bytes::new();
    out.u8(0x02);
    out.u8(0xb0 | ((section_length >> 8) & 0x0f) as u8);
    out.u8((section_length & 0xff) as u8);
    out.u16(1);
    out.u8(0xc1);
    out.u8(0x00);
    out.u8(0x00);
    out.u16(0xe000 | (pcr_pid & 0x1fff));
    out.u8(0xf0);
    out.u8(0x00);
    out.bytes(&entries.out());
    out.u32(0);
    out.out()
}

#[test]
fn playlist_reads_the_clips_the_marks_and_the_streams() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let first = play_item("00001", &[], 0, 90_000, 0, 0, &table);
    let second = play_item("00002", &["00003"], 90_000, 180_000, 0, 0, &table);
    let marks = vec![
        chapter_mark(1, 0, 45_000, 0x1011),
        chapter_mark(1, 1, 135_000, 0x1011),
    ];
    let bytes = playlist_bytes(&[first, second], &[], &marks);

    let playlist = parse_playlist(&bytes).expect("playlist");
    assert_eq!(playlist.version, "0200");
    assert_eq!(playlist.playback_type, 1);
    assert!(playlist.random_access_flag);
    assert_eq!(playlist.play_items.len(), 2);

    let opening = &playlist.play_items[0];
    assert_eq!(opening.clip_id, "00001");
    assert_eq!(opening.codec_id, "M2TS");
    assert_eq!(opening.in_time, 0);
    assert_eq!(opening.out_time, 90_000);
    assert_eq!(opening.angles.len(), 1);
    assert_eq!(opening.still_mode, 0);
    assert_eq!(opening.connection_condition, 1);
    assert!(opening.random_access_flag);

    let closing = &playlist.play_items[1];
    assert_eq!(closing.clip_id, "00002");
    assert_eq!(closing.angles.len(), 2);
    assert_eq!(closing.angles[1].clip_id, "00003");

    assert_eq!(playlist.marks.len(), 2);
    assert_eq!(playlist.marks[0].mark_type, 1);
    assert_eq!(playlist.marks[0].time, 45_000);
    assert_eq!(playlist.marks[0].entry_es_pid, 0x1011);
    assert_eq!(playlist.marks[1].play_item_ref, 1);

    let ordered = playlist.chapter_marks();
    assert_eq!(ordered.len(), 2);
    assert_eq!(ordered[0].time, 45_000);
    assert_eq!(ordered[1].time, 135_000);

    assert_eq!(playlist.clip_ids(), vec!["00001", "00002"]);
    assert_eq!(playlist.duration_seconds(), 4);
}

#[test]
fn playlist_reads_the_streams_of_every_clip() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let item = play_item("00001", &[], 0, 90_000, 0, 0, &table);
    let bytes = playlist_bytes(&[item], &[], &[]);

    let playlist = parse_playlist(&bytes).expect("playlist");
    let entries = &playlist.play_items[0].streams;
    assert_eq!(entries.len(), 3);

    let video = &entries[0];
    assert_eq!(video.group, StreamGroup::Video);
    assert_eq!(video.coding_type, Some(0x1b));
    assert_eq!(video.pid, Some(0x1011));

    let audio = &entries[1];
    assert_eq!(audio.group, StreamGroup::Audio);
    assert_eq!(audio.coding_type, Some(0x81));
    assert_eq!(audio.pid, Some(0x1100));
    assert_eq!(audio.language.as_deref(), Some("eng"));

    let graphics = &entries[2];
    assert_eq!(graphics.group, StreamGroup::PresentationGraphic);
    assert_eq!(graphics.coding_type, Some(0x90));
    assert_eq!(graphics.pid, Some(0x1200));
    assert_eq!(graphics.language.as_deref(), Some("eng"));
}

#[test]
fn playlist_reads_a_path_beside_the_main_path() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let item = play_item("00001", &[], 0, 90_000, 0, 0, &table);
    let path = sub_path(3, "00010");
    let bytes = playlist_bytes(&[item], &[path], &[]);

    let playlist = parse_playlist(&bytes).expect("playlist");
    assert_eq!(playlist.sub_paths.len(), 1);
    assert_eq!(playlist.sub_paths[0].kind, 3);
    assert!(!playlist.sub_paths[0].repeat);
    assert_eq!(playlist.sub_paths[0].play_items.len(), 1);
    assert_eq!(playlist.sub_paths[0].play_items[0].clip_id, "00010");
    assert_eq!(playlist.sub_paths[0].play_items[0].out_time, 90_000);
}

#[test]
fn playlist_reads_a_still_with_a_running_time() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let item = play_item("00001", &[], 0, 0, 1, 120, &table);
    let bytes = playlist_bytes(&[item], &[], &[]);

    let playlist = parse_playlist(&bytes).expect("playlist");
    assert_eq!(playlist.play_items[0].still_mode, 1);
    assert_eq!(playlist.play_items[0].still_time, 120);
}

#[test]
fn playlist_rejects_a_file_that_is_not_a_playlist() {
    let mut bytes = b"XXXX0200".to_vec();
    bytes.resize(48, 0);
    let error = parse_playlist(&bytes).expect_err("rejected");
    assert!(error.contains("not a playlist"), "{error}");
}

#[test]
fn playlist_rejects_a_file_that_is_too_short() {
    let error = parse_playlist(b"MPLS").expect_err("rejected");
    assert!(error.contains("forty bytes"), "{error}");
}

#[test]
fn playlist_rejects_a_playlist_whose_clips_run_past_the_end() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let mut item = play_item("00001", &[], 0, 90_000, 0, 0, &table);
    item[0..2].copy_from_slice(&4096u16.to_be_bytes());
    let bytes = playlist_bytes(&[item], &[], &[]);
    let error = parse_playlist(&bytes).expect_err("rejected");
    assert!(error.contains("past the end"), "{error}");
}

#[test]
fn clip_info_reads_the_timing_the_streams_the_marks_and_the_index() {
    let bytes = clip_info_bytes(
        &[
            (0x1011, 0x1b, "eng"),
            (0x1100, 0x81, "eng"),
            (0x1200, 0x90, "eng"),
        ],
        &[(1, 0x1011, 45_000, 45_000), (1, 0x1011, 90_000, 45_000)],
    );

    let clip = parse_clip_info(&bytes).expect("clip information");
    assert_eq!(clip.version, "0200");
    assert_eq!(clip.source_packets, 1200);
    assert_eq!(clip.clip_stream_type, 1);
    assert_eq!(clip.application_type, 1);

    assert_eq!(clip.sequence.atc_sequences.len(), 1);
    let atc = &clip.sequence.atc_sequences[0];
    assert_eq!(atc.stc_sequences.len(), 2);
    assert_eq!(atc.stc_sequences[0].pcr_pid, 0x1001);
    assert_eq!(atc.stc_sequences[0].presentation_start, 0);
    assert_eq!(atc.stc_sequences[0].presentation_end, 90_000);
    assert_eq!(atc.stc_sequences[1].presentation_end, 180_000);

    assert_eq!(clip.programs.len(), 1);
    let program = &clip.programs[0];
    assert_eq!(program.program_map_pid, 0x1000);
    assert_eq!(program.streams.len(), 3);
    assert_eq!(program.streams[0].pid, 0x1011);
    assert_eq!(program.streams[0].coding_type, 0x1b);
    assert_eq!(program.streams[1].coding_type, 0x81);
    assert_eq!(program.streams[1].language.as_deref(), Some("eng"));
    assert_eq!(program.streams[2].coding_type, 0x90);

    assert_eq!(clip.marks.len(), 2);
    assert_eq!(clip.marks[0].mark_time, 45_000);
    assert_eq!(clip.marks[0].entry_es_pid, 0x1011);
    assert_eq!(clip.marks[1].mark_time, 90_000);

    let index = clip.index.expect("entry point index");
    assert_eq!(index.kind, 1);
    assert_eq!(index.maps.len(), 1);
    let map = &index.maps[0];
    assert_eq!(map.pid, 0x1011);
    assert_eq!(map.stream_type, 1);
    assert_eq!(map.coarse.len(), 2);
    assert_eq!(map.coarse[0].fine_index, 0);
    assert_eq!(map.coarse[0].pts, 100);
    assert_eq!(map.coarse[0].source_packet, 20);
    assert_eq!(map.coarse[1].fine_index, 2);
    assert_eq!(map.coarse[1].pts, 200);
    assert_eq!(map.coarse[1].source_packet, 40);
    assert_eq!(map.fine.len(), 3);
    assert!(map.fine[0].angle_change_point);
    assert_eq!(map.fine[0].end_position_offset, 5);
    assert_eq!(map.fine[0].pts, 100);
    assert_eq!(map.fine[0].source_packet, 20);
    assert!(!map.fine[1].angle_change_point);
    assert_eq!(map.fine[1].end_position_offset, 2);
    assert_eq!(map.fine[1].pts, 150);
    assert_eq!(map.fine[2].pts, 200);
    assert_eq!(map.fine[2].source_packet, 40);
}

#[test]
fn clip_info_tells_the_picture_sound_and_subtitle_streams_apart() {
    let bytes = clip_info_bytes(
        &[
            (0x1011, 0x1b, "eng"),
            (0x1100, 0x81, "eng"),
            (0x1200, 0x90, "eng"),
        ],
        &[],
    );
    let clip = parse_clip_info(&bytes).expect("clip information");
    assert_eq!(clip.video_pids(), vec![0x1011]);
    assert_eq!(clip.audio_pids(), vec![0x1100]);
    assert_eq!(clip.subtitle_pids(), vec![0x1200]);
}

#[test]
fn clip_info_rejects_a_file_that_is_not_a_clip_information_file() {
    let mut bytes = b"XXXX0200".to_vec();
    bytes.resize(48, 0);
    let error = parse_clip_info(&bytes).expect_err("rejected");
    assert!(error.contains("not a clip information file"), "{error}");
}

#[test]
fn clip_info_reads_a_clip_that_carries_no_entry_point_index() {
    let mut bytes = clip_info_bytes(&[(0x1011, 0x1b, "eng")], &[]);
    let index_pos = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
    bytes[index_pos as usize..index_pos as usize + 4].copy_from_slice(&0u32.to_be_bytes());
    let clip = parse_clip_info(&bytes).expect("clip information");
    assert!(clip.index.is_none());
}

#[test]
fn title_index_reads_the_titles_of_a_disc() {
    let bytes = title_index_bytes();
    let index = parse_title_index(&bytes).expect("title index");
    assert_eq!(index.version, "0200");
    assert_eq!(index.titles.len(), 2);
    assert_eq!(index.titles[0].playlist_ref, 800);
    assert_eq!(index.titles[1].playlist_ref, 801);
    let first = index.first_play.expect("first play");
    assert_eq!(first.object_type, 1);
    assert_eq!(first.playlist_ref, 800);
    let menu = index.top_menu.expect("top menu");
    assert_eq!(menu.object_type, 2);
    assert_eq!(menu.name, "TITLE");
}

#[test]
fn bdmv_folder_is_found_and_its_files_are_listed() {
    let root = scratch("disc");
    let bdmv = root.join("BDMV");
    std::fs::create_dir_all(bdmv.join("PLAYLIST")).expect("playlist folder");
    std::fs::create_dir_all(bdmv.join("CLIPINF")).expect("clip folder");
    std::fs::create_dir_all(bdmv.join("STREAM")).expect("stream folder");
    std::fs::write(bdmv.join("PLAYLIST").join("00800.mpls"), b"MPLS").expect("playlist");
    std::fs::write(bdmv.join("PLAYLIST").join("00801.mpls"), b"MPLS").expect("playlist");
    std::fs::write(bdmv.join("CLIPINF").join("00800.clpi"), b"HDMV").expect("clip");
    std::fs::write(bdmv.join("STREAM").join("00800.m2ts"), b"M2TS").expect("stream");
    std::fs::write(bdmv.join("index.bdmv"), title_index_bytes()).expect("index");

    let found = BdmvRoot::discover(&root).expect("found");
    assert_eq!(found.path(), bdmv.as_path());
    let playlists = found.playlists().expect("playlists");
    assert_eq!(playlists.len(), 2);
    assert!(playlists[0].ends_with("00800.mpls"));
    let clips = found.clip_infos().expect("clips");
    assert_eq!(clips.len(), 1);
    let streams = found.streams().expect("streams");
    assert_eq!(streams.len(), 1);
    let index = found.index().expect("index").expect("an index");
    assert_eq!(index.titles.len(), 2);

    let direct = BdmvRoot::discover(&bdmv).expect("found directly");
    assert_eq!(direct.path(), bdmv.as_path());

    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn a_folder_without_a_disc_structure_is_reported() {
    let root = scratch("plain");
    std::fs::create_dir_all(&root).expect("folder");
    let error = BdmvRoot::discover(&root).expect_err("rejected");
    assert!(error.contains("PLAYLIST"), "{error}");
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn transport_header_reads_the_packet_identifier_and_the_flags() {
    let packet = transport_packet(0x1011, true, 5, b"payload");
    let header = TransportHeader::parse(&packet).expect("header");
    assert_eq!(header.pid, 0x1011);
    assert!(header.payload_unit_start);
    assert!(!header.transport_error);
    assert!(!header.priority);
    assert_eq!(header.continuity_counter, 5);
    assert!(header.has_payload());
    assert!(!header.has_adaptation());
}

#[test]
fn transport_header_rejects_a_packet_without_a_sync_byte() {
    let mut packet = transport_packet(0x1011, false, 0, b"");
    packet[0] = 0x48;
    let error = TransportHeader::parse(&packet).expect_err("rejected");
    assert!(error.contains("sync byte"), "{error}");
}

#[test]
fn adaptation_field_reads_the_clock_reference() {
    let packet = transport_packet_with_adaptation(0x1001, true, 3, 0x1234_5678_9, 0x1ff, b"");
    let header = TransportHeader::parse(&packet).expect("header");
    assert!(header.has_adaptation());
    let field = parse_adaptation_field(&packet[4..]).expect("adaptation field");
    assert_eq!(field.length, 7);
    assert!(!field.discontinuity);
    let clock = field.program_clock_reference.expect("clock reference");
    assert_eq!(clock.base, 0x1234_5678_9);
    assert_eq!(clock.extension, 0x1ff);
}

#[test]
fn demuxer_finds_the_picture_sound_and_subtitle_streams() {
    let mut stream = Vec::new();
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x0000,
        true,
        0,
        &section_payload(&program_association(1, 0x0100)),
    )));
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x0100,
        true,
        0,
        &section_payload(&program_map(
            0x1011,
            &[
                (0x1b, 0x1011, None),
                (0x81, 0x1100, None),
                (0x06, 0x1200, Some("PGS")),
            ],
        )),
    )));
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1011,
        true,
        0,
        &pes_packet(0xe0, Some(90_000), b"picture"),
    )));
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1100,
        true,
        0,
        &pes_packet(0xc0, Some(90_000), b"sound"),
    )));
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1200,
        true,
        0,
        &pes_packet(0xbd, Some(90_000), b"graphics"),
    )));

    let mut demuxer = TransportStreamDemuxer::new();
    demuxer.push_bytes(&stream).expect("stream");
    let finished = demuxer.finish();

    assert_eq!(demuxer.units_read(), 5);
    assert_eq!(demuxer.packets_read(), 5);
    assert_eq!(demuxer.count_of_kind(StreamKind::Video), 1);
    assert_eq!(demuxer.count_of_kind(StreamKind::Audio), 1);
    assert_eq!(demuxer.count_of_kind(StreamKind::Subtitles), 1);

    let video = demuxer.stream(0x1011).expect("picture stream");
    assert_eq!(video.kind, StreamKind::Video);
    assert_eq!(video.stream_type, 0x1b);
    assert_eq!(video.packets, 1);
    assert_eq!(video.units.len(), 1);
    assert_eq!(video.units[0].payload, b"picture");
    assert_eq!(video.units[0].presentation_time, Some(90_000));

    let audio = demuxer.stream(0x1100).expect("sound stream");
    assert_eq!(audio.kind, StreamKind::Audio);
    assert_eq!(audio.units[0].payload, b"sound");

    let graphics = demuxer.stream(0x1200).expect("subtitle stream");
    assert_eq!(graphics.kind, StreamKind::Subtitles);
    assert_eq!(graphics.units[0].payload, b"graphics");
    assert_eq!(finished.len(), 3);
}

#[test]
fn demuxer_joins_a_unit_that_is_split_over_several_packets() {
    let picture: Vec<u8> = (0..200u16)
        .map(|value| (b'a' + (value % 26) as u8))
        .collect();
    let unit = pes_packet(0xe0, Some(90_000), &picture);
    let mut stream = Vec::new();
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1011,
        true,
        0,
        &unit[..184],
    )));
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1011,
        false,
        1,
        &unit[184..],
    )));

    let mut demuxer = TransportStreamDemuxer::new();
    demuxer.push_bytes(&stream).expect("stream");
    let finished = demuxer.finish();

    let video = demuxer.stream(0x1011).expect("picture stream");
    assert_eq!(video.packets, 2);
    assert_eq!(video.units.len(), 1);
    assert_eq!(video.units[0].payload, picture);
    assert_eq!(video.units[0].presentation_time, Some(90_000));
    assert_eq!(finished.len(), 1);
}

#[test]
fn demuxer_uses_the_clip_information_file_to_name_the_streams() {
    let bytes = clip_info_bytes(
        &[
            (0x1011, 0x1b, "eng"),
            (0x1100, 0x81, "eng"),
            (0x1200, 0x90, "eng"),
        ],
        &[],
    );
    let clip = parse_clip_info(&bytes).expect("clip information");

    let mut stream = Vec::new();
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1200,
        true,
        0,
        &pes_packet(0xbd, Some(90_000), b"graphics"),
    )));

    let mut demuxer = TransportStreamDemuxer::new();
    demuxer.apply_clip_info(&clip);
    demuxer.push_bytes(&stream).expect("stream");
    demuxer.finish();

    assert_eq!(demuxer.count_of_kind(StreamKind::Video), 1);
    assert_eq!(demuxer.count_of_kind(StreamKind::Audio), 1);
    assert_eq!(demuxer.count_of_kind(StreamKind::Subtitles), 1);
    let graphics = demuxer.stream(0x1200).expect("subtitle stream");
    assert_eq!(graphics.kind, StreamKind::Subtitles);
    assert_eq!(graphics.units[0].payload, b"graphics");
}

#[test]
fn demuxer_leaves_a_trailing_partial_unit_alone() {
    let mut stream = Vec::new();
    stream.extend_from_slice(&transport_unit(&transport_packet(
        0x1011,
        true,
        0,
        &pes_packet(0xe0, Some(90_000), b"picture"),
    )));
    stream.extend_from_slice(&[0u8; 100]);
    let mut demuxer = TransportStreamDemuxer::new();
    demuxer.push_bytes(&stream).expect("stream");
    assert_eq!(demuxer.units_read(), 1);
    assert_eq!(demuxer.packets_read(), 1);
    let video = demuxer.stream(0x1011).expect("picture stream");
    assert_eq!(video.units.len(), 0);
}

#[test]
fn demuxer_rejects_a_unit_that_is_too_short() {
    let mut demuxer = TransportStreamDemuxer::new();
    let error = demuxer.push_unit(&[0u8; 10]).expect_err("rejected");
    assert!(error.contains("192"), "{error}");
}

#[test]
fn a_stream_file_opens_with_the_signature_of_the_format() {
    let packet = transport_packet(0x1011, true, 0, &pes_packet(0xe0, Some(90_000), b"picture"));
    let mut stream = TRANSPORT_SIGNATURE.to_vec();
    stream.extend_from_slice(&transport_unit(&packet));
    assert_eq!(&stream[0..4], TRANSPORT_SIGNATURE);
    let mut demuxer = TransportStreamDemuxer::new();
    demuxer.push_bytes(&stream).expect("stream");
    assert_eq!(demuxer.packets_read(), 1);
}

#[test]
fn the_summary_of_a_title_names_every_clip() {
    let streams = fixture_streams();
    let table = stream_table(&streams);
    let first = play_item("00001", &[], 0, 90_000, 0, 0, &table);
    let second = play_item("00002", &["00003"], 90_000, 180_000, 0, 0, &table);
    let bytes = playlist_bytes(&[first, second], &[], &[]);
    let playlist = parse_playlist(&bytes).expect("playlist");

    let clip_bytes = clip_info_bytes(
        &[
            (0x1011, 0x1b, "eng"),
            (0x1100, 0x81, "eng"),
            (0x1200, 0x90, "eng"),
        ],
        &[],
    );
    let clip = parse_clip_info(&clip_bytes).expect("clip information");
    let mut known = BTreeMap::new();
    known.insert("00001".to_string(), clip);

    let summaries = summarize_clips(&playlist, &known);
    assert_eq!(summaries.len(), 2);
    assert_eq!(summaries[0].clip_id, "00001");
    assert_eq!(summaries[0].duration_seconds, 2);
    assert_eq!(summaries[0].angles, 1);
    assert_eq!(summaries[0].video_streams, 1);
    assert_eq!(summaries[0].audio_streams, 1);
    assert_eq!(summaries[0].subtitle_streams, 1);
    assert_eq!(summaries[1].clip_id, "00002");
    assert_eq!(summaries[1].angles, 2);
    assert_eq!(summaries[1].video_streams, 0);
}

#[test]
fn the_kinds_of_stream_are_named_by_their_coding() {
    assert_eq!(classify_coding_type(0x1b), StreamKind::Video);
    assert_eq!(classify_coding_type(0x24), StreamKind::Video);
    assert_eq!(classify_coding_type(0x81), StreamKind::Audio);
    assert_eq!(classify_coding_type(0x90), StreamKind::Subtitles);
    assert_eq!(classify_coding_type(0x92), StreamKind::Subtitles);
    assert_eq!(classify_coding_type(0x77), StreamKind::Unknown);

    assert_eq!(classify_stream_type(0x1b, None), StreamKind::Video);
    assert_eq!(classify_stream_type(0x81, None), StreamKind::Audio);
    assert_eq!(classify_stream_type(0x06, None), StreamKind::Data);
    assert_eq!(
        classify_stream_type(0x06, Some("PGS")),
        StreamKind::Subtitles
    );
}
