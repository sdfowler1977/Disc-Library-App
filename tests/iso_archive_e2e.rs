//! The end-to-end proof of the bit-exact disc archive: a disc is dumped byte
//! for byte, checked against the manifest it wrote, browsed without anything
//! being mounted and extracted into a directory that nothing may escape.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use disc_library::iso_archive;

static SEQ: AtomicU64 = AtomicU64::new(0);

/// The bytes of the file that sits in the root of a disc.
const NOTES: &[u8] = b"The quick brown fox jumps over the lazy dog.\n";

/// The bytes of the file that sits in a directory of a disc.
const HELLO: &[u8] = b"Hello from the archive.\n";

/// A scratch directory that is removed when the test ends.
struct Scratch {
    dir: PathBuf,
}

impl Scratch {
    fn new(label: &str) -> Self {
        let id = SEQ.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir()
            .join("disc-library-iso-archive-e2e")
            .join(format!("{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("the scratch directory is created");
        Self { dir }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Write a number in both byte orders, the way an ISO descriptor does.
fn both_u32(value: u32) -> [u8; 8] {
    let little = value.to_le_bytes();
    let big = value.to_be_bytes();
    [
        little[0],
        little[1],
        little[2],
        little[3],
        big[0],
        big[1],
        big[2],
        big[3],
    ]
}

/// Write a number in both byte orders, the way an ISO descriptor does.
fn both_u16(value: u16) -> [u8; 4] {
    let little = value.to_le_bytes();
    let big = value.to_be_bytes();
    [little[0], little[1], big[0], big[1]]
}

/// Pad text with spaces to the width of a descriptor field.
fn padded(text: &str, width: usize) -> Vec<u8> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize(width, b' ');
    bytes
}

/// Build one directory record.
fn directory_record(name: &[u8], lba: u32, size: u32, flags: u8) -> Vec<u8> {
    let mut length = 33 + name.len();
    if length % 2 == 1 {
        length += 1;
    }
    let mut record = Vec::with_capacity(length);
    record.push(length as u8);
    record.push(0);
    record.extend_from_slice(&both_u32(lba));
    record.extend_from_slice(&both_u32(size));
    record.extend_from_slice(&[0u8; 7]);
    record.push(flags);
    record.push(0);
    record.push(0);
    record.extend_from_slice(&both_u16(1));
    record.push(name.len() as u8);
    record.extend_from_slice(name);
    if record.len() < length {
        record.push(0);
    }
    record
}

/// Fill a block with the bytes it holds and pad it to a whole block.
fn block_of(content: &[u8]) -> Vec<u8> {
    let mut block = vec![0u8; 2048];
    block[..content.len().min(2048)].copy_from_slice(&content[..content.len().min(2048)]);
    block
}

/// Build a small ISO 9660 image with a file in the root and a file in a
/// subdirectory, so the browser and the extractor have something to walk.
fn build_iso_image(path: &Path) {
    let notes = NOTES;
    let hello = HELLO;
    let root_lba = 19u32;
    let notes_lba = 20u32;
    let data_lba = 21u32;
    let hello_lba = 22u32;
    let total_blocks = 23u32;

    let mut root = Vec::new();
    root.extend_from_slice(&directory_record(&[0x00], root_lba, 2048, 0x02));
    root.extend_from_slice(&directory_record(&[0x01], root_lba, 2048, 0x02));
    root.extend_from_slice(&directory_record(
        b"NOTES.TXT;1",
        notes_lba,
        notes.len() as u32,
        0x00,
    ));
    root.extend_from_slice(&directory_record(b"DATA", data_lba, 2048, 0x02));

    let mut sub = Vec::new();
    sub.extend_from_slice(&directory_record(&[0x00], data_lba, 2048, 0x02));
    sub.extend_from_slice(&directory_record(&[0x01], data_lba, 2048, 0x02));
    sub.extend_from_slice(&directory_record(
        b"HELLO.TXT;1",
        hello_lba,
        hello.len() as u32,
        0x00,
    ));

    let mut descriptor = vec![0u8; 2048];
    descriptor[0] = 1;
    descriptor[1..6].copy_from_slice(b"CD001");
    descriptor[6] = 1;
    descriptor[8..40].copy_from_slice(&padded("DISC-LIBRARY", 32));
    descriptor[40..72].copy_from_slice(&padded("ARCHIVE_TEST", 32));
    descriptor[80..88].copy_from_slice(&both_u32(total_blocks));
    descriptor[120..124].copy_from_slice(&both_u16(1));
    descriptor[124..128].copy_from_slice(&both_u16(1));
    descriptor[128..132].copy_from_slice(&both_u16(2048));
    descriptor[132..140].copy_from_slice(&both_u32(34));
    descriptor[140..144].copy_from_slice(&18u32.to_le_bytes());
    descriptor[148..152].copy_from_slice(&18u32.to_be_bytes());
    descriptor[156..190].copy_from_slice(&directory_record(&[0x00], root_lba, 2048, 0x02));

    let mut terminator = vec![0u8; 2048];
    terminator[0] = 255;
    terminator[1..6].copy_from_slice(b"CD001");
    terminator[6] = 1;

    let mut path_table = vec![0u8; 2048];
    path_table[..34].copy_from_slice(&directory_record(&[0x00], root_lba, 2048, 0x02));

    let mut image = Vec::with_capacity(total_blocks as usize * 2048);
    image.extend_from_slice(&vec![0u8; 16 * 2048]);
    image.extend_from_slice(&descriptor);
    image.extend_from_slice(&terminator);
    image.extend_from_slice(&path_table);
    image.extend_from_slice(&block_of(&root));
    image.extend_from_slice(&block_of(notes));
    image.extend_from_slice(&block_of(&sub));
    image.extend_from_slice(&block_of(hello));
    fs::write(path, &image).expect("the image is written");
}

/// Write a plain logical image of a few sectors with known bytes.
fn build_plain_image(path: &Path, sectors: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(sectors as usize * 2048);
    for sector in 0..sectors {
        let mut block = vec![0u8; 2048];
        block[..5].copy_from_slice(format!("S{sector:04}").as_bytes());
        bytes.extend_from_slice(&block);
    }
    fs::write(path, &bytes).expect("the image is written");
    bytes
}

/// Author a pure UDF image with the mastering path of this product, so the
/// archive reads the very bytes the product writes and not a hand-made
/// picture of a UDF volume.
fn build_udf_image(path: &Path) {
    use disc_library::disc_mastering::iso_udf::{
        write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload, IsoImageSpec,
    };
    let spec = IsoImageSpec {
        volume_label: "ARCHIVE_TEST".to_owned(),
        filesystem: DiscFilesystem::Udf250,
        entries: vec![
            ImageInputEntry {
                disc_path: "NOTES.TXT".to_owned(),
                payload: ImagePayload::Bytes(NOTES.to_vec()),
            },
            ImageInputEntry {
                disc_path: "DATA/HELLO.TXT".to_owned(),
                payload: ImagePayload::Bytes(HELLO.to_vec()),
            },
        ],
        finalize: true,
    };
    write_iso_image(&spec, path, &mut |_, _, _| {}).expect("the UDF image is authored");
}

#[test]
fn a_dump_is_byte_exact_and_writes_a_manifest() {
    let scratch = Scratch::new("dump");
    let source = scratch.dir.join("disc.img");
    let bytes = build_plain_image(&source, 8);
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("the output directory is created");

    let result = iso_archive::operation(&json!({
        "action": "dump",
        "source": source.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
        "sector_stride": 4,
    }))
    .expect("the dump runs");

    assert_eq!(result["sector_count"], json!(8));
    assert_eq!(result["layout"], json!("logical2048"));
    let image = out.join("disc.bin");
    assert_eq!(
        fs::read(&image).expect("the dumped image is read back"),
        bytes,
        "the dumped image holds the same bytes as the source"
    );

    let manifest_path = out.join("disc.manifest.json");
    let text = fs::read_to_string(&manifest_path).expect("the manifest is written");
    let document: Value = serde_json::from_str(&text).expect("the manifest is JSON");
    assert_eq!(document["schema"], json!("disc-library-sector-manifest"));
    assert_eq!(document["stride"], json!(4));
    let groups = document["groups"]
        .as_array()
        .expect("the manifest carries groups");
    assert_eq!(groups.len(), 2, "eight sectors of four make two groups");
    assert_eq!(groups[0]["first_lba"], json!(0));
    assert_eq!(groups[1]["first_lba"], json!(4));
    assert_eq!(document["image"]["bytes"], json!(bytes.len()));
}

#[test]
fn a_verification_names_the_group_that_changed() {
    let scratch = Scratch::new("verify");
    let source = scratch.dir.join("disc.img");
    build_plain_image(&source, 8);
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("the output directory is created");
    iso_archive::operation(&json!({
        "action": "dump",
        "source": source.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
        "sector_stride": 4,
    }))
    .expect("the dump runs");

    let image = out.join("disc.bin");
    let manifest = out.join("disc.manifest.json");
    let clean = iso_archive::operation(&json!({
        "action": "verify",
        "source": image.to_string_lossy(),
        "manifest": manifest.to_string_lossy(),
    }))
    .expect("the verification runs");
    assert_eq!(clean["matched"], json!(true));
    assert_eq!(clean["groups_checked"], json!(2));

    let mut bytes = fs::read(&image).expect("the image is read back");
    bytes[2048 * 5] ^= 0xff;
    fs::write(&image, &bytes).expect("the image is written back");

    let dirty = iso_archive::operation(&json!({
        "action": "verify",
        "source": image.to_string_lossy(),
        "manifest": manifest.to_string_lossy(),
    }))
    .expect("the verification runs");
    assert_eq!(dirty["matched"], json!(false));
    let mismatched = dirty["mismatched_groups"]
        .as_array()
        .expect("the mismatched groups are named");
    assert_eq!(mismatched, &vec![json!(4)], "the second group changed");
}

#[test]
fn an_iso_image_is_browsed_and_extracted_without_mounting() {
    let scratch = Scratch::new("browse");
    let image = scratch.dir.join("disc.iso");
    build_iso_image(&image);

    let browsed = iso_archive::operation(&json!({
        "action": "browse",
        "source": image.to_string_lossy(),
    }))
    .expect("the browser runs");
    assert_eq!(browsed["filesystem"], json!("iso9660"));
    let files = browsed["files"].as_array().expect("the files are listed");
    let paths: Vec<&str> = files
        .iter()
        .filter_map(|file| file["path"].as_str())
        .collect();
    assert!(paths.contains(&"/NOTES.TXT"), "the root file is listed: {paths:?}");
    assert!(
        paths.contains(&"/DATA/HELLO.TXT"),
        "the nested file is listed: {paths:?}"
    );

    let destination = scratch.dir.join("out");
    fs::create_dir_all(&destination).expect("the destination is created");
    let extracted = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "paths": ["/NOTES.TXT", "/DATA/HELLO.TXT"],
    }))
    .expect("the extraction runs");
    assert_eq!(extracted["file_count"], json!(2));
    assert_eq!(
        fs::read(destination.join("NOTES.TXT")).expect("the file is written"),
        b"The quick brown fox jumps over the lazy dog.\n"
    );
    assert_eq!(
        fs::read(destination.join("DATA/HELLO.TXT")).expect("the file is written"),
        b"Hello from the archive.\n"
    );
}

#[test]
fn a_udf_image_is_browsed_and_extracted_without_mounting() {
    let scratch = Scratch::new("udf");
    let image = scratch.dir.join("disc.iso");
    build_udf_image(&image);

    let browsed = iso_archive::operation(&json!({
        "action": "browse",
        "source": image.to_string_lossy(),
        "layout": "logical2048",
    }))
    .expect("the browser runs");
    assert_eq!(browsed["filesystem"], json!("udf"));
    let files = browsed["files"].as_array().expect("the files are listed");
    let paths: Vec<&str> = files
        .iter()
        .filter_map(|file| file["path"].as_str())
        .collect();
    assert!(paths.contains(&"/NOTES.TXT"), "the root file is listed: {paths:?}");
    assert!(
        paths.contains(&"/DATA/HELLO.TXT"),
        "the nested file is listed: {paths:?}"
    );

    let destination = scratch.dir.join("out");
    fs::create_dir_all(&destination).expect("the destination is created");
    let extracted = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "layout": "logical2048",
        "paths": ["/NOTES.TXT", "/DATA/HELLO.TXT"],
    }))
    .expect("the extraction runs");
    assert_eq!(extracted["filesystem"], json!("udf"));
    assert_eq!(extracted["file_count"], json!(2));
    assert_eq!(
        fs::read(destination.join("NOTES.TXT")).expect("the file is written"),
        NOTES
    );
    assert_eq!(
        fs::read(destination.join("DATA/HELLO.TXT")).expect("the file is written"),
        HELLO
    );
}

#[test]
fn an_extraction_that_reaches_out_of_the_destination_is_refused() {
    let scratch = Scratch::new("traversal");
    let image = scratch.dir.join("disc.iso");
    build_iso_image(&image);
    let destination = scratch.dir.join("out");
    fs::create_dir_all(&destination).expect("the destination is created");

    let error = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "paths": ["../escape.txt"],
    }))
    .expect_err("a traversal is refused");
    assert!(
        error.contains("traversal"),
        "the refusal names the traversal: {error}"
    );
    assert!(!scratch.dir.join("escape.txt").exists());
}

#[test]
fn an_output_that_already_exists_is_refused_and_never_overwritten() {
    let scratch = Scratch::new("overwrite");
    let source = scratch.dir.join("disc.img");
    build_plain_image(&source, 4);
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("the output directory is created");
    let image = out.join("disc.bin");
    fs::write(&image, b"the older archive").expect("the older archive is written");

    let error = iso_archive::operation(&json!({
        "action": "dump",
        "source": source.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
    }))
    .expect_err("an existing output is refused");
    assert!(error.contains("already exists"), "the refusal is plain: {error}");
    assert_eq!(
        fs::read(&image).expect("the older archive is read back"),
        b"the older archive",
        "the older archive is untouched"
    );
}

#[test]
fn the_command_line_dumps_a_disc_and_reads_the_manifest_back() {
    let scratch = Scratch::new("cli");
    let source = scratch.dir.join("disc.img");
    let bytes = build_plain_image(&source, 4);
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("the output directory is created");

    let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", &scratch.dir);
    let output = command
        .arg("--iso-archive")
        .arg("dump")
        .arg(format!(
            "{{\"source\":{:?},\"output_dir\":{:?}}}",
            source.display().to_string(),
            out.display().to_string()
        ))
        .output()
        .expect("the command line runs");
    assert!(
        output.status.success(),
        "the dump runs: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).expect("the command line answers JSON");
    assert_eq!(result["sector_count"], json!(4));
    assert_eq!(
        fs::read(out.join("disc.bin")).expect("the image is written"),
        bytes,
        "the command line dumped the image byte for byte"
    );
    assert!(out.join("disc.manifest.json").exists());
}

/// Write a number in binary coded decimal, the way a raw sector header does.
fn bcd(value: u32) -> u8 {
    let tens = (value / 10) as u8;
    let ones = (value % 10) as u8;
    (tens << 4) | ones
}

/// Build a small raw CD image of audio sectors.
fn build_raw_audio_image(path: &Path, sectors: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(sectors as usize * 2352);
    for sector in 0..sectors {
        let mut raw = vec![0u8; 2352];
        raw[0] = 0x00;
        raw[1..12].fill(0xFF);
        raw[12] = 0x00;
        raw[13] = bcd(sector / (75 * 60));
        raw[14] = bcd((sector / 75) % 60);
        raw[15] = bcd(sector % 75);
        raw[24..32].copy_from_slice(format!("AUDIO{sector:03}").as_bytes());
        bytes.extend_from_slice(&raw);
    }
    fs::write(path, &bytes).expect("the image is written");
    bytes
}

#[test]
fn a_raw_audio_disc_writes_a_cue_sheet_that_points_back_at_the_image() {
    let scratch = Scratch::new("cue");
    let source = scratch.dir.join("album.bin");
    let bytes = build_raw_audio_image(&source, 3);
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("the output directory is created");

    let result = iso_archive::operation(&json!({
        "action": "dump",
        "source": source.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
    }))
    .expect("the dump runs");
    assert_eq!(result["layout"], json!("raw2352"));
    assert_eq!(result["audio_only"], json!(true));
    assert_eq!(
        fs::read(out.join("album.bin")).expect("the image is written"),
        bytes,
        "the dumped image holds the same bytes as the source"
    );

    let sheet = fs::read_to_string(out.join("album.cue")).expect("the cue sheet is written");
    assert!(sheet.contains("FILE \"album.bin\" BINARY"), "{sheet}");
    assert!(sheet.contains("TRACK 01 AUDIO"), "{sheet}");
    assert!(sheet.contains("INDEX 01 00:00:00"), "{sheet}");
}

#[test]
fn a_cue_sheet_names_the_image_a_run_reads() {
    let scratch = Scratch::new("cuesource");
    let image = scratch.dir.join("album.bin");
    let bytes = build_raw_audio_image(&image, 3);
    let sheet = scratch.dir.join("album.cue");
    fs::write(
        &sheet,
        "FILE \"album.bin\" BINARY\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n",
    )
    .expect("the cue sheet is written");

    let result = iso_archive::operation(&json!({
        "action": "manifest",
        "source": sheet.to_string_lossy(),
        "output_dir": scratch.dir.join("out").to_string_lossy(),
    }))
    .expect("the manifest runs");
    assert_eq!(result["layout"], json!("raw2352"));
    assert_eq!(result["sector_count"], json!(3));
    assert_eq!(result["audio_only"], json!(true));
    let manifest = scratch.dir.join("out/album.manifest.json");
    assert!(manifest.exists(), "the manifest is written beside the image");
    let document: Value =
        serde_json::from_str(&fs::read_to_string(&manifest).expect("the manifest is read"))
            .expect("the manifest is JSON");
    assert_eq!(document["source"]["path"], json!("album.bin"));
    assert_eq!(document["source"]["sector_count"], json!(3));
    assert_eq!(
        fs::read(&image).expect("the image is read back"),
        bytes,
        "reading a disc through its cue sheet leaves the image untouched"
    );
}

#[test]
fn the_request_schema_is_closed() {
    let error = iso_archive::operation(&json!({
        "action": "dump",
        "source": "/tmp/does-not-matter.img",
        "unexpected": true,
    }))
    .expect_err("an unknown field is refused");
    assert!(error.contains("unknown field"), "the refusal names the field: {error}");

    let properties = iso_archive::mcp_input_properties();
    let object = properties
        .as_object()
        .expect("the schema is an object of properties");
    for field in iso_archive::REQUEST_FIELDS {
        assert!(
            object.contains_key(*field),
            "the schema carries the field {field}"
        );
    }
    assert_eq!(object.len(), iso_archive::REQUEST_FIELDS.len());
}
