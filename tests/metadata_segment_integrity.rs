use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static SEQ: AtomicU64 = AtomicU64::new(0);
const EBML: u32 = 0x1A45DFA3;
const SEGMENT: u32 = 0x18538067;
const INFO: u32 = 0x1549A966;
const TAGS: u32 = 0x1254C367;
const TAG: u32 = 0x7373;
const TARGETS: u32 = 0x63C0;
const SIMPLE: u32 = 0x67C8;
const NAME: u32 = 0x45A3;
const STRING: u32 = 0x4487;
const BINARY: u32 = 0x4485;
const CRC: u32 = 0xBF;

fn elem(id: u32, body: &[u8]) -> Vec<u8> {
    let raw = id.to_be_bytes();
    let first = raw.iter().position(|byte| *byte != 0).unwrap();
    let mut out = raw[first..].to_vec();
    let size = body.len() as u64;
    if size < 127 {
        out.push(0x80 | size as u8);
    } else if size < 16383 {
        out.extend_from_slice(&(0x4000u16 | size as u16).to_be_bytes());
    } else {
        panic!("fixture too large");
    }
    out.extend_from_slice(body);
    out
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in bytes {
        crc ^= *byte as u32;
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB88320 & 0u32.wrapping_sub(crc & 1));
        }
    }
    !crc
}

fn checked(id: u32, body: &[u8]) -> Vec<u8> {
    let mut payload = elem(CRC, &crc32(body).to_le_bytes());
    payload.extend_from_slice(body);
    elem(id, &payload)
}

fn children(bytes: &[u8]) -> Vec<(u32, &[u8], &[u8])> {
    let mut result = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let first = bytes[pos];
        let id_len = (first.leading_zeros() as usize) + 1;
        let id = bytes[pos..pos + id_len]
            .iter()
            .fold(0u32, |acc, byte| (acc << 8) | *byte as u32);
        let size_at = pos + id_len;
        let size_len = bytes[size_at].leading_zeros() as usize + 1;
        let mut size = bytes[size_at] as usize & (0xffusize >> size_len);
        for byte in &bytes[size_at + 1..size_at + size_len] {
            size = (size << 8) | *byte as usize;
        }
        let start = size_at + size_len;
        let end = start + size;
        assert!(end <= bytes.len());
        result.push((id, &bytes[start..end], &bytes[pos..end]));
        pos = end;
    }
    result
}

fn assert_crc(body: &[u8]) {
    let nodes = children(body);
    if let Some((CRC, checksum, raw)) = nodes.first() {
        assert_eq!(checksum.len(), 4);
        assert_eq!(
            u32::from_le_bytes((*checksum).try_into().unwrap()),
            crc32(&body[raw.len()..])
        );
    }
}

fn simple(name: &str, value: &[u8], binary: bool) -> Vec<u8> {
    let mut body = elem(NAME, name.as_bytes());
    body.extend_from_slice(&elem(if binary { BINARY } else { STRING }, value));
    checked(SIMPLE, &body)
}

fn temp_path(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "metadata-segment-{label}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn multiple_tag_masters_keep_binary_and_scopes_and_refresh_crc() {
    let dir = temp_path("crc");
    let source = dir.join("source.mkv");
    let output = dir.join("output.mkv");
    let stripped = dir.join("stripped.mkv");
    let mut global = elem(TARGETS, &[]);
    global.extend_from_slice(&simple("CUSTOMX", b"BinaryPayload", true));
    global.extend_from_slice(&simple("ENCODER", b"PriorOperator", false));
    let first_tags = checked(TAGS, &checked(TAG, &global));
    let mut later = elem(TARGETS, &[]);
    later.extend_from_slice(&simple("ARTIST", b"Old", false));
    let second_tags = checked(TAGS, &checked(TAG, &later));
    let mut scoped = elem(TARGETS, &elem(0x63C5, &[1]));
    scoped.extend_from_slice(&simple("TITLE", b"Chapter", false));
    let scoped_tag = checked(TAGS, &checked(TAG, &scoped));
    let mut info_body = elem(0x7BA9, b"Old");
    info_body.extend_from_slice(&elem(0x5741, b"PriorOperator"));
    info_body.extend_from_slice(&elem(0x4D80, b"PriorOperator"));
    let info = checked(INFO, &info_body);
    let mut segment = info;
    segment.extend_from_slice(&first_tags);
    segment.extend_from_slice(&second_tags);
    segment.extend_from_slice(&scoped_tag);
    segment.extend_from_slice(&elem(0x1F43B675, &[0x81, 0x00]));
    let mut file = elem(EBML, &elem(0x4282, b"matroska"));
    file.extend_from_slice(&checked(SEGMENT, &segment));
    fs::write(&source, file).unwrap();
    operation(&json!({"action":"write", "source":source, "output":output, "title":"Longer title", "artist":"Example"})).unwrap();
    let output_bytes = fs::read(&output).unwrap();
    let inspected = operation(&json!({"action":"inspect", "source":output})).unwrap();
    assert_eq!(inspected["tags"]["artist"], "Example");
    let top = children(&output_bytes);
    let segment = top.iter().find(|(id, _, _)| *id == SEGMENT).unwrap().1;
    assert_crc(segment);
    let parts = children(segment);
    assert_eq!(parts.iter().filter(|(id, _, _)| *id == TAGS).count(), 3);
    for (id, body, _) in &parts {
        if *id == INFO || *id == TAGS {
            assert_crc(body);
            if *id == TAGS {
                for (tag_id, tag_body, _) in
                    children(body).into_iter().filter(|(id, _, _)| *id == TAG)
                {
                    assert_eq!(tag_id, TAG);
                    assert_crc(tag_body);
                    for (simple_id, simple_body, _) in children(tag_body) {
                        if simple_id == SIMPLE {
                            assert_crc(simple_body);
                        }
                    }
                }
            }
        }
    }
    assert!(output_bytes
        .windows(b"BinaryPayload".len())
        .any(|w| w == b"BinaryPayload"));
    assert!(!output_bytes
        .windows(b"PriorOperator".len())
        .any(|w| w == b"PriorOperator"));
    assert!(output_bytes
        .windows(b"Chapter".len())
        .any(|w| w == b"Chapter"));
    operation(&json!({"action":"strip", "source":output, "output":stripped})).unwrap();
    let stripped_bytes = fs::read(stripped).unwrap();
    let stripped_top = children(&stripped_bytes);
    let stripped_segment = stripped_top
        .iter()
        .find(|(id, _, _)| *id == SEGMENT)
        .unwrap()
        .1;
    assert_crc(stripped_segment);
    for (id, payload, _) in children(stripped_segment) {
        if id == INFO || id == TAGS {
            assert_crc(payload);
        }
    }
    assert!(!stripped_bytes
        .windows(b"BinaryPayload".len())
        .any(|w| w == b"BinaryPayload"));
    assert!(!stripped_bytes
        .windows(b"PriorOperator".len())
        .any(|w| w == b"PriorOperator"));
}

#[test]
fn extended_inventory_round_trips_scoped_text_and_binary_without_redirecting_targets() {
    let dir = temp_path("inventory");
    let source = dir.join("source.webm");
    let output = dir.join("output.webm");
    let mut scoped = elem(TARGETS, &elem(0x63C5, &[1]));
    scoped.extend_from_slice(&simple("TITLE", b"Old scope", false));
    scoped.extend_from_slice(&simple("CUSTOMX", &[0, 1, 255], true));
    let mut localized = elem(NAME, b"COMMENT");
    localized.extend_from_slice(&elem(0x447B, b"fr-CA"));
    localized.extend_from_slice(&elem(STRING, b"Bonjour"));
    localized.extend_from_slice(&simple("CUSTOMY", b"Nested", false));
    scoped.extend_from_slice(&checked(SIMPLE, &localized));
    let mut segment = checked(TAGS, &checked(TAG, &scoped));
    segment.extend_from_slice(&elem(0x1654AE6B, &elem(0xAE, &elem(0x73C5, &[1]))));
    segment.extend_from_slice(&elem(0x1F43B675, &[0x81, 0x00]));
    let mut file = elem(EBML, &elem(0x4282, b"webm"));
    file.extend_from_slice(&elem(SEGMENT, &segment));
    fs::write(&source, file).unwrap();
    let inspected =
        operation(&json!({"action":"inspect", "source":source, "extended":true})).unwrap();
    let mut fields = inspected["fields"].clone();
    assert_eq!(fields["container"], "matroska");
    assert_eq!(
        fields["tags_masters"][0]["elements"][0]["children"][1]["children"][1]["text"],
        "Old scope"
    );
    fields["tags_masters"][0]["elements"][0]["children"][1]["children"][1]["text"] =
        json!("New scope");
    operation(&json!({"action":"write", "source":source, "output":output, "fields":fields}))
        .unwrap();
    let bytes = fs::read(&output).unwrap();
    assert!(bytes.windows(b"New scope".len()).any(|w| w == b"New scope"));
    assert!(bytes.windows(3).any(|w| w == [0, 1, 255]));
    assert!(bytes.windows(b"fr-CA".len()).any(|w| w == b"fr-CA"));
    assert!(bytes.windows(b"Nested".len()).any(|w| w == b"Nested"));
    let segment = children(&bytes)
        .into_iter()
        .find(|(id, _, _)| *id == SEGMENT)
        .unwrap()
        .1;
    let tags = children(segment)
        .into_iter()
        .find(|(id, _, _)| *id == TAGS)
        .unwrap()
        .1;
    assert_crc(tags);
    let mut bad = fields;
    bad["tags_masters"][0]["elements"][0]["children"][0]["children"][0]["uint"] = json!(2);
    let error = operation(
        &json!({"action":"write", "source":source, "output":dir.join("bad.webm"), "fields":bad}),
    )
    .unwrap_err();
    assert!(error.contains("target identities"), "{error}");
    let mut identity = inspected["fields"].clone();
    identity["tags_masters"][0]["elements"][0]["children"][1]["children"][0]["text"] =
        json!("ENCODER");
    let error = operation(&json!({"action":"write", "source":source, "output":dir.join("identity.webm"), "fields":identity})).unwrap_err();
    assert!(error.contains("Identity-bearing"), "{error}");
}

#[test]
fn encoded_segment_checksums_cover_all_changed_masters() {
    assert_eq!(crc32(b"123456789"), 0xcbf43926);
    let dir = temp_path("crc");
    let path = dir.join("media.mkv");
    let status = std::process::Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-filter_threads",
            "1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            "-threads",
            "1",
            "-c:a",
            "flac",
            "-write_crc32",
            "1",
            "-metadata",
            "title=Old",
        ])
        .arg(&path)
        .status()
        .unwrap();
    assert!(status.success());
    let check = || {
        let data = fs::read(&path).unwrap();
        let segment = children(&data)
            .into_iter()
            .find(|x| x.0 == SEGMENT)
            .unwrap()
            .1;
        let sections = children(segment);
        for id in [
            0x114D9B74, 0x1549A966, 0x1654AE6B, TAGS, 0x1F43B675, 0x1C53BB6B,
        ] {
            let body = sections.iter().find(|x| x.0 == id).unwrap().1;
            assert_eq!(
                children(body).first().unwrap().0,
                CRC,
                "missing checksum on {id:x}"
            );
            assert_crc(body);
        }
    };
    check();
    operation(&json!({"action":"write","source":path,"title":"A much longer recording title"}))
        .unwrap();
    check();
    let sidecar = dir.join("tags.json");
    let saved = operation(
        &json!({"action":"export_sidecar","source":path,"sidecar":sidecar,"extended":true}),
    )
    .unwrap();
    operation(&json!({"action":"write","source":path,"title":"Short"})).unwrap();
    operation(&json!({"action":"import_sidecar","source":path,"sidecar":sidecar})).unwrap();
    check();
    assert_eq!(
        operation(&json!({"source":path,"extended":true})).unwrap()["fields"],
        saved["fields"]
    );
}
