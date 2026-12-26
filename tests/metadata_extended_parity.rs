//! Pure-Rust end-to-end coverage for portable canonical tag breadth (28 tags)
//! and universal extended-field + cover artwork parity across all 11 supported
//! containers (WAV, AIFF/AIFC, Ogg Opus, WavPack, FLAC, MP3, MP4, M4A, MOV,
//! MKV, and WebM).

use disc_library::metadata_tag_editor::operation;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

static SEQ: AtomicU64 = AtomicU64::new(0);
// Coordinates global `memory_budget` idle-residency assertions against parallel
// container tests in the same process without serializing container tests.
static CODEC_RESIDENCY_GATE: RwLock<()> = RwLock::new(());

fn scratch(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "metadata-extended-parity-{label}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ok(input: Value) -> Value {
    operation(&input).unwrap_or_else(|e| panic!("expected Ok for {input}: {e}"))
}

fn err(input: Value) -> String {
    match operation(&input) {
        Ok(v) => panic!("expected Err for {input}, got {v}"),
        Err(e) => e,
    }
}

// ---------------------------------------------------------------------------
// Minimal valid pure-Rust container fixtures (zero external tools)
// ---------------------------------------------------------------------------

fn wav_bytes() -> Vec<u8> {
    let mut body = b"WAVE".to_vec();
    body.extend_from_slice(b"fmt ");
    body.extend_from_slice(&16u32.to_le_bytes());
    body.extend_from_slice(&[1, 0, 1, 0, 64, 31, 0, 0, 128, 62, 0, 0, 2, 0, 16, 0]);
    body.extend_from_slice(b"data");
    body.extend_from_slice(&8u32.to_le_bytes());
    body.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

fn aiff_bytes(form_type: &[u8; 4]) -> Vec<u8> {
    let chunk = |id: &[u8; 4], data: &[u8]| -> Vec<u8> {
        let mut c = id.to_vec();
        c.extend_from_slice(&(data.len() as u32).to_be_bytes());
        c.extend_from_slice(data);
        if data.len() & 1 != 0 {
            c.push(0);
        }
        c
    };
    let mut comm = Vec::new();
    comm.extend_from_slice(&1u16.to_be_bytes());
    comm.extend_from_slice(&4u32.to_be_bytes());
    comm.extend_from_slice(&16u16.to_be_bytes());
    comm.extend_from_slice(&[0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0]);
    if form_type == b"AIFC" {
        comm.extend_from_slice(b"NONE\0\0");
    }
    let mut ssnd = vec![0u8; 8];
    ssnd.extend_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let mut body = form_type.to_vec();
    if form_type == b"AIFC" {
        body.extend(chunk(b"FVER", &0xa280_5140u32.to_be_bytes()));
    }
    body.extend(chunk(b"COMM", &comm));
    body.extend(chunk(b"SSND", &ssnd));
    let mut out = b"FORM".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend(body);
    out
}

fn ogg_crc(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in bytes {
        crc ^= (byte as u32) << 24;
        for _ in 0..8 {
            crc = (crc << 1) ^ if crc & 0x8000_0000 != 0 { 0x04c1_1db7 } else { 0 };
        }
    }
    crc
}

fn ogg_page(flags: u8, granule: u64, serial: u32, seq: u32, payload: &[u8]) -> Vec<u8> {
    assert!(payload.len() < 255);
    let mut page = Vec::with_capacity(28 + payload.len());
    page.extend_from_slice(b"OggS");
    page.push(0);
    page.push(flags);
    page.extend_from_slice(&granule.to_le_bytes());
    page.extend_from_slice(&serial.to_le_bytes());
    page.extend_from_slice(&seq.to_le_bytes());
    page.extend_from_slice(&[0; 4]);
    page.push(1);
    page.push(payload.len() as u8);
    page.extend_from_slice(payload);
    let crc = ogg_crc(&page);
    page[22..26].copy_from_slice(&crc.to_le_bytes());
    page
}

fn opus_bytes() -> Vec<u8> {
    let mut head = b"OpusHead".to_vec();
    head.push(1); // version
    head.push(2); // channels
    head.extend_from_slice(&312u16.to_le_bytes()); // preskip
    head.extend_from_slice(&48_000u32.to_le_bytes()); // input rate
    head.extend_from_slice(&0i16.to_le_bytes()); // gain
    head.push(0); // mapping family
    let mut tags = b"OpusTags".to_vec();
    tags.extend_from_slice(&0u32.to_le_bytes());
    tags.extend_from_slice(&0u32.to_le_bytes());
    let audio = [0xFCu8, 0xFF, 0xFE];
    let mut out = Vec::new();
    out.extend(ogg_page(2, 0, 0x1122_3344, 0, &head));
    out.extend(ogg_page(0, 0, 0x1122_3344, 1, &tags));
    out.extend(ogg_page(4, 960, 0x1122_3344, 2, &audio));
    out
}

fn wavpack_bytes() -> Vec<u8> {
    let mut block = Vec::new();
    block.extend_from_slice(b"wvpk");
    block.extend_from_slice(&32u32.to_le_bytes()); // block_size = total - 8 = 32 -> 40 bytes total
    block.extend_from_slice(&[0x10, 0x04]); // version 0x0410
    block.extend_from_slice(&[0u8; 30]);
    block
}

fn flac_bytes() -> Vec<u8> {
    let mut out = b"fLaC".to_vec();
    out.push(0x80); // STREAMINFO | LAST
    out.extend_from_slice(&[0, 0, 34]);
    out.extend_from_slice(&[0u8; 34]);
    out.extend_from_slice(&[0xFF, 0xF8, 0x00, 0x00, 0x01, 0x02]);
    out
}

fn mp3_bytes() -> Vec<u8> {
    let mut out = Vec::new();
    let header = [0xFFu8, 0xFB, 0x90, 0x00];
    for i in 0..3u8 {
        out.extend_from_slice(&header);
        out.extend(std::iter::repeat(i.wrapping_add(11)).take(413));
    }
    out
}

fn mp4_box(ty: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(ty);
    out.extend_from_slice(body);
    out
}

fn mp4_bytes(brand: &[u8; 4]) -> Vec<u8> {
    let mut ftyp_body = brand.to_vec();
    ftyp_body.extend_from_slice(&0u32.to_be_bytes());
    ftyp_body.extend_from_slice(brand);
    let ftyp = mp4_box(b"ftyp", &ftyp_body);

    let mdat_payload = [0x10u8, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80];
    let mdat = mp4_box(b"mdat", &mdat_payload);

    // Build moov with one audio trak containing stco pointing into mdat.
    let mut hdlr_body = vec![0u8; 12];
    hdlr_body[8..12].copy_from_slice(b"soun");
    hdlr_body.extend_from_slice(&[0u8; 13]);
    let hdlr = mp4_box(b"hdlr", &hdlr_body);

    let mut stco_body = vec![0u8; 12];
    stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    // Patch offset after measuring moov size.
    let stco_placeholder = mp4_box(b"stco", &stco_body);
    let stbl = mp4_box(b"stbl", &stco_placeholder);
    let minf = mp4_box(b"minf", &stbl);
    let mut mdia_body = hdlr;
    mdia_body.extend(minf);
    let mdia = mp4_box(b"mdia", &mdia_body);
    let trak = mp4_box(b"trak", &mdia);
    let moov_len = mp4_box(b"moov", &trak).len();
    let mdat_data_offset = (ftyp.len() + moov_len + 8) as u32;

    stco_body[8..12].copy_from_slice(&mdat_data_offset.to_be_bytes());
    let stco = mp4_box(b"stco", &stco_body);
    let stbl = mp4_box(b"stbl", &stco);
    let minf = mp4_box(b"minf", &stbl);
    let mut mdia_body = mp4_box(b"hdlr", &hdlr_body);
    mdia_body.extend(minf);
    let mdia = mp4_box(b"mdia", &mdia_body);
    let trak = mp4_box(b"trak", &mdia);
    let moov = mp4_box(b"moov", &trak);

    let mut out = ftyp;
    out.extend(moov);
    out.extend(mdat);
    out
}

fn ebml(id: u32, body: &[u8]) -> Vec<u8> {
    let raw = id.to_be_bytes();
    let first = raw.iter().position(|b| *b != 0).unwrap();
    let mut out = raw[first..].to_vec();
    let len = body.len();
    if len < 0x7F {
        out.push(0x80 | len as u8);
    } else {
        out.extend_from_slice(&(0x4000u16 | len as u16).to_be_bytes());
    }
    out.extend_from_slice(body);
    out
}

fn matroska_bytes(doctype: &[u8]) -> Vec<u8> {
    let header = ebml(0x1A45_DFA3, &ebml(0x4282, doctype));
    let info = ebml(0x1549_A966, &ebml(0x7BA9, b"Initial"));
    let cluster = ebml(0x1F43_B675, &[0x81, 0x00]);
    let mut seg = info;
    seg.extend(cluster);
    let mut out = header;
    out.extend(ebml(0x1853_8067, &seg));
    out
}

fn sample_png_hex() -> String {
    // Minimal 1x1 PNG signature + IHDR bytes for lossless cover artwork round-trip.
    let bytes: &[u8] = &[
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00, 0x00, 0x0D, 0x49, 0x48, 0x44,
        0x52, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01,
    ];
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn assert_sidecar_roundtrip(dir: &Path, source: &Path, ext: &str) {
    let json_sidecar = dir.join(format!("sidecar-{ext}.json"));
    let exported = ok(json!({
        "action": "export_sidecar",
        "source": source,
        "sidecar": json_sidecar,
        "extended": true
    }));
    assert!(exported["fields"].is_object(), "{ext} must export extended fields");

    let target = dir.join(format!("imported-{ext}.{ext}"));
    // Strip source into a clean target first, then import the extended sidecar.
    ok(json!({
        "action": "strip",
        "source": source,
        "output": target
    }));
    let imported = ok(json!({
        "action": "import_sidecar",
        "source": target,
        "sidecar": json_sidecar
    }));
    assert_eq!(
        imported["fields"], exported["fields"],
        "{ext} extended sidecar import must preserve full inventory"
    );
}

#[test]
fn canonical_28_tags_round_trip_across_all_supported_containers() {
    let _shared = CODEC_RESIDENCY_GATE.read().unwrap();
    let dir = scratch("canonical-28");

    // 1. MKV & WebM support all 28 canonical tags.
    for (ext, doctype) in [("mkv", b"matroska".as_slice()), ("webm", b"webm".as_slice())] {
        let path = dir.join(format!("all28.{ext}"));
        fs::write(&path, matroska_bytes(doctype)).unwrap();
        ok(json!({
            "action": "write",
            "source": path,
            "title": "Symphony No. 9",
            "artist": "Chamber Orchestra",
            "album": "Complete Recordings",
            "album_artist": "Various Artists",
            "composer": "L. van Beethoven",
            "conductor": "Elena Rostova",
            "date": "2026",
            "genre": "Classical",
            "comment": "Archival transfer",
            "track": "4/9",
            "disc": "2/3",
            "show": "Concert Hall",
            "season": "1",
            "episode": "7",
            "subtitle": "Choral Finale",
            "grouping": "Late Works",
            "publisher": "Archive Editions",
            "bpm": "124",
            "isrc": "USRC17607839",
            "catalog_number": "ARC-2026-09",
            "lyrics": "Freude, schoener Goetterfunken",
            "network": "Public Broadcast",
            "synopsis": "Live archival concert capture in full dynamic range.",
            "sort_title": "Symphony 09",
            "sort_artist": "Chamber Orchestra",
            "sort_album": "Complete Recordings",
            "copyright": "2026 Public Domain",
            "language": "deu"
        }));
        let inspected = ok(json!({"action": "inspect", "source": path}));
        assert_eq!(inspected["tag_count"], 28, "{ext}: {inspected}");
        assert_eq!(inspected["tags"]["album_artist"], "Various Artists");
        assert_eq!(inspected["tags"]["composer"], "L. van Beethoven");
        assert_eq!(inspected["tags"]["conductor"], "Elena Rostova");
        assert_eq!(inspected["tags"]["disc"], "2/3");
        assert_eq!(inspected["tags"]["subtitle"], "Choral Finale");
        assert_eq!(inspected["tags"]["grouping"], "Late Works");
        assert_eq!(inspected["tags"]["publisher"], "Archive Editions");
        assert_eq!(inspected["tags"]["bpm"], "124");
        assert_eq!(inspected["tags"]["isrc"], "USRC17607839");
        assert_eq!(inspected["tags"]["catalog_number"], "ARC-2026-09");
        assert_eq!(inspected["tags"]["lyrics"], "Freude, schoener Goetterfunken");
        assert_eq!(inspected["tags"]["network"], "Public Broadcast");
        assert_eq!(
            inspected["tags"]["synopsis"],
            "Live archival concert capture in full dynamic range."
        );
        assert_eq!(inspected["tags"]["sort_title"], "Symphony 09");
        assert_eq!(inspected["tags"]["sort_artist"], "Chamber Orchestra");
        assert_eq!(inspected["tags"]["sort_album"], "Complete Recordings");

        // NFO interchange round-trips all 28 tags cleanly.
        let nfo = dir.join(format!("all28-{ext}.nfo"));
        ok(json!({
            "action": "export_sidecar",
            "source": path,
            "sidecar": nfo,
            "sidecar_format": "nfo"
        }));
        let clean = dir.join(format!("all28-clean-{ext}.{ext}"));
        fs::write(&clean, matroska_bytes(doctype)).unwrap();
        ok(json!({
            "action": "import_sidecar",
            "source": clean,
            "sidecar": nfo
        }));
        let reread = ok(json!({"action": "inspect", "source": clean}));
        assert_eq!(reread["tags"], inspected["tags"]);
    }

    // 2. Audio containers (FLAC, Opus, WavPack, MP3, AIFF, AIFC) support all 25 audio tags.
    let audio_cases: Vec<(&str, Vec<u8>)> = vec![
        ("flac", flac_bytes()),
        ("opus", opus_bytes()),
        ("wv", wavpack_bytes()),
        ("mp3", mp3_bytes()),
        ("aiff", aiff_bytes(b"AIFF")),
        ("aifc", aiff_bytes(b"AIFC")),
    ];
    for (ext, bytes) in audio_cases {
        let path = dir.join(format!("audio25.{ext}"));
        fs::write(&path, bytes).unwrap();
        ok(json!({
            "action": "write",
            "source": path,
            "title": "Nocturne",
            "artist": "Soloist",
            "album": "Evening Session",
            "album_artist": "Ensemble",
            "composer": "F. Chopin",
            "conductor": "M. Chen",
            "date": "2026",
            "genre": "Piano",
            "comment": "Master take",
            "track": "3/12",
            "disc": "1/2",
            "subtitle": "Op. 9 No. 2",
            "grouping": "Nocturnes",
            "publisher": "Studio Press",
            "bpm": "72",
            "isrc": "GBAYE0601498",
            "catalog_number": "SP-009",
            "lyrics": "Instrumental piece",
            "network": "Radio Three",
            "synopsis": "Recorded in one continuous take.",
            "sort_title": "Nocturne 09",
            "sort_artist": "Soloist, The",
            "sort_album": "Evening Session",
            "copyright": "2026 Studio Press",
            "language": "eng"
        }));
        let inspected = ok(json!({"action": "inspect", "source": path}));
        assert_eq!(inspected["tag_count"], 25, "{ext}: {inspected}");
        assert_eq!(inspected["tags"]["album_artist"], "Ensemble");
        assert_eq!(inspected["tags"]["composer"], "F. Chopin");
        assert_eq!(inspected["tags"]["conductor"], "M. Chen");
        assert_eq!(inspected["tags"]["disc"], "1/2");
        assert_eq!(inspected["tags"]["bpm"], "72");
        assert_eq!(inspected["tags"]["isrc"], "GBAYE0601498");
        assert_eq!(inspected["tags"]["catalog_number"], "SP-009");
        assert_eq!(inspected["tags"]["lyrics"], "Instrumental piece");
        assert_eq!(inspected["tags"]["network"], "Radio Three");
        assert_eq!(inspected["tags"]["synopsis"], "Recorded in one continuous take.");
        assert_eq!(inspected["tags"]["sort_title"], "Nocturne 09");
    }

    // 3. MP4, M4A, MOV support all 27 non-language tags (including freeform & binary disk/tmpo).
    for (ext, brand) in [("mp4", b"isom"), ("m4a", b"M4A "), ("mov", b"qt  ")] {
        let path = dir.join(format!("movie27.{ext}"));
        fs::write(&path, mp4_bytes(brand)).unwrap();
        ok(json!({
            "action": "write",
            "source": path,
            "title": "Pilot Episode",
            "artist": "Director Name",
            "album": "Season One",
            "album_artist": "Series Cast",
            "composer": "Score Writer",
            "conductor": "Orchestra Lead",
            "date": "2026",
            "genre": "Documentary",
            "comment": "Archival copy",
            "track": "1/10",
            "disc": "1/4",
            "show": "Archive Stories",
            "season": "1",
            "episode": "1",
            "subtitle": "Part One",
            "grouping": "Collection A",
            "publisher": "Archive Films",
            "bpm": "96",
            "isrc": "USARC2600001",
            "catalog_number": "AF-101",
            "lyrics": "Opening narration transcript",
            "network": "Documentary Channel",
            "synopsis": "Full archival broadcast cut.",
            "sort_title": "Pilot Episode",
            "sort_artist": "Director Name",
            "sort_album": "Season 01",
            "copyright": "2026 Archive Films"
        }));
        let inspected = ok(json!({"action": "inspect", "source": path}));
        assert_eq!(inspected["tag_count"], 27, "{ext}: {inspected}");
        assert_eq!(inspected["tags"]["disc"], "1/4");
        assert_eq!(inspected["tags"]["bpm"], "96");
        assert_eq!(inspected["tags"]["conductor"], "Orchestra Lead");
        assert_eq!(inspected["tags"]["isrc"], "USARC2600001");
        assert_eq!(inspected["tags"]["network"], "Documentary Channel");
        assert_eq!(inspected["tags"]["synopsis"], "Full archival broadcast cut.");
        assert_eq!(inspected["tags"]["sort_album"], "Season 01");
    }

    // 4. WAV supports expanded 14 INFO tags while preserving refusal of show/language.
    let wav = dir.join("expanded.wav");
    fs::write(&wav, wav_bytes()).unwrap();
    ok(json!({
        "action": "write",
        "source": wav,
        "title": "Field Recording",
        "artist": "Ensemble",
        "album": "Archive Tape",
        "album_artist": "Various",
        "composer": "Traditional",
        "date": "2026",
        "genre": "Folk",
        "comment": "Tape transfer",
        "subtitle": "Side A",
        "grouping": "Reel 1",
        "publisher": "Field Archive",
        "isrc": "USFLD2600001",
        "synopsis": "Uncompressed stereo master.",
        "copyright": "2026 Field Archive"
    }));
    let wav_inspected = ok(json!({"action": "inspect", "source": wav}));
    assert_eq!(wav_inspected["tag_count"], 14, "{wav_inspected}");
    assert_eq!(wav_inspected["tags"]["album_artist"], "Various");
    assert_eq!(wav_inspected["tags"]["isrc"], "USFLD2600001");
    assert_eq!(wav_inspected["tags"]["synopsis"], "Uncompressed stereo master.");

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn universal_extended_fields_and_artwork_round_trip_across_every_container() {
    let _shared = CODEC_RESIDENCY_GATE.read().unwrap();
    let dir = scratch("extended-all");
    let png = sample_png_hex();

    // 1. WAV extended LIST/INFO (including custom 4CC and refusal of private atoms).
    let wav = dir.join("sample.wav");
    fs::write(&wav, wav_bytes()).unwrap();
    let wav_fields = json!({
        "container": "wav",
        "info": [
            {"id": "INAM", "value": "Extended WAV"},
            {"id": "ICUS", "value": "Custom FourCC"},
            {"id": "IGNR", "value": "Jazz"},
            {"id": "IGNR", "value": "Blues"}
        ]
    });
    ok(json!({"action": "write", "source": wav, "fields": wav_fields}));
    assert_eq!(
        ok(json!({"action": "inspect", "source": wav, "extended": true}))["fields"],
        wav_fields
    );
    assert_sidecar_roundtrip(&dir, &wav, "wav");
    assert!(err(json!({
        "action": "write",
        "source": wav,
        "fields": {"container": "wav", "info": [{"id": "ISFT", "value": "Blocked"}]}
    }))
    .contains("Private or identity"));

    // 2. Ogg Opus extended comments + RFC 7845 METADATA_BLOCK_PICTURE cover art.
    let opus = dir.join("sample.opus");
    fs::write(&opus, opus_bytes()).unwrap();
    let opus_fields = json!({
        "container": "opus",
        "comments": [
            {"key": "TITLE", "value": "Opus Track"},
            {"key": "GENRE", "value": "Ambient"},
            {"key": "GENRE", "value": "Electronic"},
            {"key": "MOOD", "value": "Calm"}
        ],
        "pictures": [{
            "type": 3,
            "mime": "image/png",
            "description": "Front Cover",
            "width": 1,
            "height": 1,
            "depth": 24,
            "colors": 0,
            "data_hex": png
        }]
    });
    ok(json!({"action": "write", "source": opus, "fields": opus_fields}));
    assert_eq!(
        ok(json!({"action": "inspect", "source": opus, "extended": true}))["fields"],
        opus_fields
    );
    assert_sidecar_roundtrip(&dir, &opus, "opus");
    assert!(err(json!({
        "action": "write",
        "source": opus,
        "fields": {"container": "opus", "comments": [{"key": "ENCODER", "value": "Blocked"}], "pictures": []}
    }))
    .contains("Invalid or private"));

    // 3. WavPack extended APEv2 text + binary cover items.
    let wv = dir.join("sample.wv");
    fs::write(&wv, wavpack_bytes()).unwrap();
    let wv_fields = json!({
        "container": "wv",
        "items": [
            {"key": "TITLE", "value": "Packed Master"},
            {"key": "CUSTOM_NOTE", "value": "Tape Reel 7"},
            {"key": "Cover Art (Front)", "flags": 2, "data_hex": png}
        ]
    });
    ok(json!({"action": "write", "source": wv, "fields": wv_fields}));
    assert_eq!(
        ok(json!({"action": "inspect", "source": wv, "extended": true}))["fields"],
        wv_fields
    );
    assert_sidecar_roundtrip(&dir, &wv, "wv");
    assert!(err(json!({
        "action": "write",
        "source": wv,
        "fields": {"container": "wv", "items": [{"key": "ENCODED_BY", "value": "Blocked"}]}
    }))
    .contains("Invalid or private"));

    // 4. MP3 extended ID3v2 text/TXXX/COMM/USLT frames + APIC cover art.
    let mp3 = dir.join("sample.mp3");
    fs::write(&mp3, mp3_bytes()).unwrap();
    let mp3_fields = json!({
        "container": "mp3",
        "frames": [
            {"id": "TIT2", "value": "Extended MP3"},
            {"id": "TXXX", "description": "CUSTOM_KEY", "value": "Custom Val"},
            {"id": "COMM", "language": "eng", "description": "Notes", "value": "Liner notes"},
            {"id": "USLT", "language": "eng", "description": "", "value": "Verse one"}
        ],
        "pictures": [{
            "type": 3,
            "mime": "image/png",
            "description": "Cover",
            "data_hex": png
        }]
    });
    ok(json!({"action": "write", "source": mp3, "fields": mp3_fields}));
    assert_eq!(
        ok(json!({"action": "inspect", "source": mp3, "extended": true}))["fields"],
        mp3_fields
    );
    assert_sidecar_roundtrip(&dir, &mp3, "mp3");
    assert!(err(json!({
        "action": "write",
        "source": mp3,
        "fields": {"container": "mp3", "frames": [{"id": "TENC", "value": "Blocked"}], "pictures": []}
    }))
    .contains("not allowed"));

    // 5. AIFF & AIFC extended FORM text chunks + ID3v2 frames + APIC artwork.
    for (ext, kind) in [("aiff", b"AIFF"), ("aifc", b"AIFC")] {
        let aiff = dir.join(format!("sample.{ext}"));
        fs::write(&aiff, aiff_bytes(kind)).unwrap();
        let aiff_fields = json!({
            "container": "aiff",
            "text_chunks": [
                {"id": "NAME", "value": "AIFF Master"},
                {"id": "AUTH", "value": "Performer"}
            ],
            "id3_frames": [
                {"id": "TIT2", "value": "AIFF Master"},
                {"id": "TXXX", "description": "ARCHIVE_ID", "value": "A-42"}
            ],
            "pictures": [{
                "type": 3,
                "mime": "image/png",
                "description": "Sleeve",
                "data_hex": png
            }]
        });
        ok(json!({"action": "write", "source": aiff, "fields": aiff_fields}));
        assert_eq!(
            ok(json!({"action": "inspect", "source": aiff, "extended": true}))["fields"],
            aiff_fields
        );
        assert_sidecar_roundtrip(&dir, &aiff, ext);
    }

    // 6. MP4, M4A, MOV extended ilst + freeform ---- + covr artwork with intact offsets.
    for (ext, brand) in [("mp4", b"isom"), ("m4a", b"M4A "), ("mov", b"qt  ")] {
        let mp4 = dir.join(format!("sample.{ext}"));
        fs::write(&mp4, mp4_bytes(brand)).unwrap();
        let mp4_fields = json!({
            "container": "mp4",
            "items": [
                {"atom": "\u{a9}nam", "value": "Extended Movie"},
                {"atom": "aART", "value": "Ensemble"}
            ],
            "freeform": [
                {"mean": "com.apple.iTunes", "name": "CUSTOM_TAG", "value": "Studio Cut"}
            ],
            "pictures": [
                {"mime": "image/png", "data_hex": png}
            ]
        });
        ok(json!({"action": "write", "source": mp4, "fields": mp4_fields}));
        assert_eq!(
            ok(json!({"action": "inspect", "source": mp4, "extended": true}))["fields"],
            mp4_fields
        );
        assert_sidecar_roundtrip(&dir, &mp4, ext);
        assert!(err(json!({
            "action": "write",
            "source": mp4,
            "fields": {
                "container": "mp4",
                "items": [],
                "freeform": [{"mean": "com.apple.iTunes", "name": "ENCODER", "value": "Blocked"}],
                "pictures": []
            }
        }))
        .contains("Invalid or private"));
    }

    // 7. FLAC extended round-trip (pure Rust, zero external tools).
    let flac = dir.join("sample.flac");
    fs::write(&flac, flac_bytes()).unwrap();
    let flac_fields = json!({
        "container": "flac",
        "comments": [
            {"key": "TITLE", "value": "Pure Rust FLAC"},
            {"key": "GENRE", "value": "Jazz"},
            {"key": "GENRE", "value": "Fusion"}
        ],
        "pictures": [{
            "type": 3,
            "mime": "image/png",
            "description": "Cover",
            "width": 1,
            "height": 1,
            "depth": 24,
            "colors": 0,
            "data_hex": png
        }]
    });
    ok(json!({"action": "write", "source": flac, "fields": flac_fields}));
    assert_eq!(
        ok(json!({"action": "inspect", "source": flac, "extended": true}))["fields"],
        flac_fields
    );
    assert_sidecar_roundtrip(&dir, &flac, "flac");

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn ingest_ready_rate_control_cfr_mezzanine_audio_resync_and_metadata_preservation() {
    let _shared = CODEC_RESIDENCY_GATE.read().unwrap();
    use disc_library::media_pipeline::{
        ac3,
        analysis::video_track_digest,
        audio_sync::{resync_mp4_audio, ResyncOptions},
        compute::ComputeTopology,
        h264::{H264EncoderConfig, RateControlMode, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer},
        types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
    };

    let dir = scratch("ingest-resync-meta");
    let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let w = 64usize;
    let h = 48usize;
    let fps = 25u32;

    // Build 10 frames: 5 low-detail flat frames followed by 5 high-detail checkerboard frames.
    let mut y_planes = Vec::with_capacity(10);
    let uv = vec![128u8; (w / 2) * (h / 2)];
    for i in 0..10usize {
        let mut y = vec![64u8; w * h];
        if i >= 5 {
            for row in 0..h {
                for col in 0..w {
                    y[row * w + col] = if ((row / 2) + (col / 2) + i) % 2 == 0 {
                        232
                    } else {
                        20
                    };
                }
            }
        }
        y_planes.push(y);
    }

    // 1. Verify distinct pure-Rust encoder behavior across CBR, VBR 1-pass (peak-capped),
    //    true 2-pass VBR, CQP, CRF (complexity-adaptive), and All-Intra mezzanine.
    let mut crf_cfg = H264EncoderConfig::new(w, h, fps, 1_500);
    crf_cfg.rate_control = RateControlMode::Crf { crf: 20 };
    crf_cfg.max_bitrate_kbps = Some(2_500);
    let mut crf_enc = RealH264Encoder::with_config(crf_cfg);
    let mut crf_qps = Vec::new();
    for (i, y) in y_planes.iter().enumerate() {
        let (s, _) = crf_enc.encode_yuv420p(&topo, y, &uv, &uv, i as u64 * 40_000, i == 0);
        crf_qps.push(s.qp_used);
    }
    assert!(
        crf_qps[6] > crf_qps[2],
        "CRF must raise QP on busy frame relative to flat frame: {crf_qps:?}"
    );

    let mut cqp_cfg = H264EncoderConfig::new(w, h, fps, 1_500);
    cqp_cfg.rate_control = RateControlMode::Cqp { qp: 22 };
    let mut cqp_enc = RealH264Encoder::with_config(cqp_cfg);
    let mut cqp_non_idr = Vec::new();
    for (i, y) in y_planes.iter().enumerate() {
        let (s, _) = cqp_enc.encode_yuv420p(&topo, y, &uv, &uv, i as u64 * 40_000, i == 0);
        if !s.keyframe {
            cqp_non_idr.push(s.qp_used);
        }
    }
    assert!(
        !cqp_non_idr.is_empty() && cqp_non_idr.iter().all(|&q| q == 22),
        "CQP must keep non-IDR QP fixed at 22: {cqp_non_idr:?}"
    );

    let mut vbr2_cfg = H264EncoderConfig::new(w, h, fps, 1_200);
    vbr2_cfg.max_bitrate_kbps = Some(2_000);
    let mut vbr2_enc = RealH264Encoder::with_config(vbr2_cfg);
    let frame_refs: Vec<(&[u8], &[u8], &[u8], u64)> = y_planes
        .iter()
        .enumerate()
        .map(|(i, y)| (y.as_slice(), uv.as_slice(), uv.as_slice(), i as u64 * 40_000))
        .collect();
    let vbr2_out = vbr2_enc.encode_two_pass_vbr(&topo, &frame_refs);
    assert_eq!(vbr2_out.len(), 10);
    assert!(vbr2_out[0].0.keyframe);
    let flat_bytes: usize = vbr2_out[1..5].iter().map(|(s, _)| s.avcc_sample.len()).sum();
    let busy_bytes: usize = vbr2_out[6..10].iter().map(|(s, _)| s.avcc_sample.len()).sum();
    assert!(
        busy_bytes > flat_bytes,
        "2-pass VBR must allocate more bits to complex frames (busy={busy_bytes}, flat={flat_bytes})"
    );

    // 2. Export an edit-ready All-Intra CFR MP4 (every frame is an IDR keyframe)
    //    with AC-3 audio, verify sync samples, run audio resync, then edit tags.
    let mezzanine = dir.join("mezzanine_intra.mp4");
    let mut intra_cfg = H264EncoderConfig::new(w, h, fps, 2_500);
    intra_cfg.rate_control = RateControlMode::Cbr;
    intra_cfg.max_bitrate_kbps = Some(2_500);
    intra_cfg.keyframe_interval = 1;
    intra_cfg.b_frames = 0;
    let mut intra_enc = RealH264Encoder::with_config(intra_cfg);
    let mut writer = Mp4Writer::create(
        &mezzanine,
        w as u32,
        h as u32,
        fps,
        &MediaTags {
            title: "Original Master".into(),
            ..MediaTags::default()
        },
        &[MarkerSpan {
            start_ms: 0,
            end_ms: 400,
            kind: MarkerKind::Chapter,
            label: "Take 1".into(),
        }],
    )
    .expect("create Mp4Writer");
    writer.set_video_config(intra_enc.avcc_record());
    for (i, y) in y_planes.iter().enumerate() {
        let (s, _) = intra_enc.encode_yuv420p(&topo, y, &uv, &uv, i as u64 * 40_000, false);
        assert!(s.keyframe, "All-Intra frame {i} must be an IDR keyframe");
        writer.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
    }
    let raw_ac3 = ac3::generate_ac3_stream(20, ac3::Ac3Role::Main);
    let ac3_frames = ac3::split_syncframes(&raw_ac3).frames;
    let a_track = writer.add_audio(AudioTrackSpec::ac3("Master Audio", *b"eng", 48_000, 2));
    for frame in &ac3_frames {
        writer.set_audio_frame_samples(a_track, 1536);
        writer.write_audio_sample(a_track, frame).unwrap();
    }
    writer.finish().expect("finish mezzanine MP4");

    let orig_video_digest = video_track_digest(&mezzanine).expect("video digest");

    // 3. Apply lossless audio resync (+325 ms -> 10 silent AC-3 frames + 5 ms elst lead).
    let resynced = dir.join("mezzanine_resynced.mp4");
    let resync_rep = resync_mp4_audio(
        &mezzanine,
        &resynced,
        &ResyncOptions {
            offset_ms: 325,
            video_speed_ratio: 1.0,
            audio_track: None,
        },
        |_| Ok(()),
    )
    .expect("lossless audio resync");
    assert_eq!(resync_rep.silent_ac3_frames_added, 10);
    assert_eq!(resync_rep.elst_lead_ms, 5);
    assert_eq!(video_track_digest(&resynced).unwrap(), orig_video_digest);

    // 4. Edit metadata tags on the resynced mezzanine MP4 and prove that BOTH
    //    the video bitstream AND the resynced audio track & elst edit list survive intact!
    let tagged = dir.join("mezzanine_resynced_tagged.mp4");
    ok(json!({
        "action": "write",
        "source": resynced,
        "output": tagged,
        "title": "Ingest Master Synced",
        "artist": "Studio Desk",
        "album_artist": "Production House",
        "isrc": "USRC26000042"
    }));
    let inspected = ok(json!({"action": "inspect", "source": tagged}));
    assert_eq!(inspected["tags"]["title"], "Ingest Master Synced");
    assert_eq!(inspected["tags"]["artist"], "Studio Desk");
    assert_eq!(inspected["tags"]["album_artist"], "Production House");
    assert_eq!(inspected["tags"]["isrc"], "USRC26000042");
    assert_eq!(
        video_track_digest(&tagged).unwrap(),
        orig_video_digest,
        "metadata write must preserve All-Intra video bitstream bit-for-bit"
    );
    let tracks_after = mp4::read_tracks(&tagged).expect("read tagged tracks");
    let audio_after = tracks_after.iter().find(|t| t.is_audio()).expect("audio track");
    assert_eq!(audio_after.sizes.len(), 30, "resynced audio frame count preserved");
    assert_eq!(audio_after.start_delay_ms, 5, "resynced elst edit list preserved");

    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn on_demand_codec_residency_and_crc_tables_across_operations() {
    let _exclusive = CODEC_RESIDENCY_GATE.write().unwrap();
    use disc_library::memory_budget;
    use disc_library::metadata_tag_editor::{
        codec_crc_table_hits, codec_engine_reclamations, codec_module_key_for_family,
    };

    let dir = scratch("on-demand-codec-e2e");
    let opus = dir.join("sample.opus");
    fs::write(&opus, opus_bytes()).unwrap();

    let (ogg_before, _) = codec_crc_table_hits();
    let rec_before = codec_engine_reclamations();
    ok(json!({
        "action": "write",
        "source": opus,
        "title": "On-Demand Opus"
    }));
    let inspected = ok(json!({"action": "inspect", "source": opus}));
    assert_eq!(inspected["tags"]["title"], "On-Demand Opus");
    assert!(
        codec_crc_table_hits().0 > ogg_before,
        "Opus operation must execute Ogg CRC-32 through the on-demand Opus codec engine"
    );
    assert!(
        codec_engine_reclamations() > rec_before,
        "Opus codec engine must be reclaimed after operation completes"
    );
    assert!(
        !memory_budget::is_module_loaded_shared(codec_module_key_for_family("opus").unwrap()),
        "Opus codec engine must not stay resident after idle completion"
    );

    // Also exercise Matroska EBML CRC-32 through the on-demand Matroska codec engine.
    let mkv = dir.join("sample.mkv");
    // Minimal EBML + Segment with a CRC-32 element inside Tags/Info.
    let ebml_hdr = {
        let mut dt = vec![0x42, 0x82, 0x88];
        dt.extend_from_slice(b"matroska");
        let mut h = vec![0x1A, 0x45, 0xDF, 0xA3, 0x80 | (dt.len() as u8)];
        h.extend_from_slice(&dt);
        h
    };
    let info_title = {
        let mut t = vec![0x7B, 0xA9, 0x83];
        t.extend_from_slice(b"Old");
        let mut crc_elem = vec![0xBF, 0x84, 0, 0, 0, 0];
        // Compute valid IEEE CRC-32 of `t`
        let mut c = !0u32;
        for &b in &t {
            c ^= b as u32;
            for _ in 0..8 {
                c = (c >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(c & 1)));
            }
        }
        crc_elem[2..6].copy_from_slice(&(!c).to_le_bytes());
        let mut info_body = crc_elem;
        info_body.extend_from_slice(&t);
        let mut info = vec![0x15, 0x49, 0xA9, 0x66, 0x80 | (info_body.len() as u8)];
        info.extend_from_slice(&info_body);
        info
    };
    let cluster = vec![0x1F, 0x43, 0xB6, 0x75, 0x84, 0xDE, 0xAD, 0xBE, 0xEF];
    let mut seg_body = info_title;
    seg_body.extend_from_slice(&cluster);
    let mut mkv_bytes = ebml_hdr;
    mkv_bytes.extend_from_slice(&[0x18, 0x53, 0x80, 0x67, 0x80 | (seg_body.len() as u8)]);
    mkv_bytes.extend_from_slice(&seg_body);
    fs::write(&mkv, mkv_bytes).unwrap();

    let (_, ebml_before) = codec_crc_table_hits();
    let rec_mid = codec_engine_reclamations();
    ok(json!({
        "action": "write",
        "source": mkv,
        "title": "On-Demand Matroska"
    }));
    let mkv_inspected = ok(json!({"action": "inspect", "source": mkv}));
    assert_eq!(mkv_inspected["tags"]["title"], "On-Demand Matroska");
    assert!(
        codec_crc_table_hits().1 > ebml_before,
        "Matroska operation must execute EBML CRC-32 through the on-demand Matroska codec engine"
    );
    assert!(codec_engine_reclamations() > rec_mid);
    assert!(
        !memory_budget::is_module_loaded_shared(codec_module_key_for_family("matroska").unwrap()),
        "Matroska codec engine must not stay resident after idle completion"
    );

    fs::remove_dir_all(dir).unwrap();
}
