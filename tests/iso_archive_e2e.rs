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
        little[0], little[1], little[2], little[3], big[0], big[1], big[2], big[3],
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
    assert!(
        paths.contains(&"/NOTES.TXT"),
        "the root file is listed: {paths:?}"
    );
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
    assert!(
        paths.contains(&"/NOTES.TXT"),
        "the root file is listed: {paths:?}"
    );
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
    assert!(
        error.contains("already exists"),
        "the refusal is plain: {error}"
    );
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
    let result: Value =
        serde_json::from_slice(&output.stdout).expect("the command line answers JSON");
    assert_eq!(result["sector_count"], json!(4));
    assert_eq!(
        fs::read(out.join("disc.bin")).expect("the image is written"),
        bytes,
        "the command line dumped the image byte for byte"
    );
    assert!(out.join("disc.manifest.json").exists());
}

/// Build a real Red Book CD-DA raw 2352-byte PCM audio image (588 stereo
/// 16-bit little-endian samples per sector, with no sync pattern or header).
fn build_raw_audio_image(path: &Path, sectors: u32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(sectors as usize * 2352);
    for sector in 0..sectors {
        let mut raw = vec![0u8; 2352];
        for frame in 0..588usize {
            let sample_index = sector as usize * 588 + frame;
            let left = (((sample_index as i32 * 131) % 30000) - 15000) as i16;
            let right = (((sample_index as i32 * 197) % 30000) - 15000) as i16;
            let off = frame * 4;
            raw[off..off + 2].copy_from_slice(&left.to_le_bytes());
            raw[off + 2..off + 4].copy_from_slice(&right.to_le_bytes());
        }
        // Explicitly place non-zero PCM bytes at offsets 12..16 to ensure raw
        // audio is never misclassified as Mode 1/Mode 2 data.
        raw[12] = 0x01;
        raw[15] = 0x01;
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
    assert!(
        manifest.exists(),
        "the manifest is written beside the image"
    );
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
    assert!(
        error.contains("unknown field"),
        "the refusal names the field: {error}"
    );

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

/// Write a tiny 44.1 kHz 16-bit stereo PCM WAV file with deterministic samples.
fn write_pcm_wav(path: &Path, stereo_frames: usize, base_left: i16, base_right: i16) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(stereo_frames * 4);
    for i in 0..stereo_frames {
        let l = base_left.wrapping_add((i as i16).wrapping_mul(17));
        let r = base_right.wrapping_sub((i as i16).wrapping_mul(23));
        pcm.extend_from_slice(&l.to_le_bytes());
        pcm.extend_from_slice(&r.to_le_bytes());
    }
    let data_bytes = pcm.len() as u32;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(data_bytes + 36).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&44_100u32.to_le_bytes());
    wav.extend_from_slice(&(44_100u32 * 4).to_le_bytes());
    wav.extend_from_slice(&4u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    wav.extend_from_slice(&pcm);
    fs::write(path, &wav).expect("source WAV is written");
    pcm
}

#[test]
fn regular_file_extraction_honors_overwrite_policy() {
    let scratch = Scratch::new("extract-overwrite");
    let image = scratch.dir.join("disc.iso");
    build_iso_image(&image);
    let destination = scratch.dir.join("out");
    fs::create_dir_all(&destination).expect("destination dir created");
    let existing = destination.join("NOTES.TXT");
    fs::write(&existing, b"keep my existing file").expect("existing file created");

    // Default overwrite policy is "refuse" and must leave the existing file untouched.
    let err = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "paths": ["/NOTES.TXT"],
    }))
    .expect_err("default refuse overwrite policy refuses existing destination file");
    assert!(err.contains("already exists"), "{err}");
    assert_eq!(
        fs::read(&existing).expect("existing file readable"),
        b"keep my existing file"
    );

    // "unique" writes beside the existing file without replacing it.
    let unique = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "paths": ["/NOTES.TXT"],
        "overwrite": "unique",
    }))
    .expect("unique overwrite writes beside existing file");
    assert_eq!(unique["file_count"], json!(1));
    assert_eq!(
        fs::read(&existing).expect("original file untouched"),
        b"keep my existing file"
    );
    assert_eq!(
        fs::read(destination.join("NOTES-1.TXT")).expect("unique sibling written"),
        NOTES
    );

    // "replace" atomically replaces the existing file.
    let replaced = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "paths": ["/NOTES.TXT"],
        "overwrite": "replace",
    }))
    .expect("replace overwrite replaces existing file");
    assert_eq!(replaced["file_count"], json!(1));
    assert_eq!(fs::read(&existing).expect("replaced file readable"), NOTES);
}

#[test]
fn joliet_iso_image_decodes_ucs2be_names_and_extracts_files() {
    use disc_library::disc_mastering::iso_udf::{
        write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload, IsoImageSpec,
    };

    let scratch = Scratch::new("joliet");
    let image = scratch.dir.join("joliet.iso");
    let long_notes = b"Long mixed-case Joliet file payload.\n";
    let cafe_bytes = b"Unicode Joliet entry payload.\n";
    let spec = IsoImageSpec {
        volume_label: "JOLIET_TEST".to_owned(),
        filesystem: DiscFilesystem::Iso9660,
        entries: vec![
            ImageInputEntry {
                disc_path: "Archive Notes (2026).txt".to_owned(),
                payload: ImagePayload::Bytes(long_notes.to_vec()),
            },
            ImageInputEntry {
                disc_path: "Summer Trips/Caf\u{00e9} Menu.txt".to_owned(),
                payload: ImagePayload::Bytes(cafe_bytes.to_vec()),
            },
        ],
        finalize: true,
    };
    write_iso_image(&spec, &image, &mut |_, _, _| {}).expect("Joliet ISO image authored");

    let browsed = iso_archive::operation(&json!({
        "action": "browse",
        "source": image.to_string_lossy(),
        "layout": "logical2048",
    }))
    .expect("browse Joliet ISO");
    assert_eq!(browsed["filesystem"], json!("iso9660-joliet"));
    let paths: Vec<&str> = browsed["files"]
        .as_array()
        .expect("files array")
        .iter()
        .filter_map(|f| f["path"].as_str())
        .collect();
    assert!(
        paths.contains(&"/Archive Notes (2026).txt"),
        "expected decoded Joliet filename, got {paths:?}"
    );
    assert!(
        paths.contains(&"/Summer Trips/Caf\u{00e9} Menu.txt"),
        "expected decoded Unicode Joliet filename, got {paths:?}"
    );

    let destination = scratch.dir.join("extracted");
    let extracted = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "layout": "logical2048",
        "all": true,
    }))
    .expect("extract Joliet ISO");
    assert_eq!(extracted["file_count"], json!(2));
    assert_eq!(
        fs::read(destination.join("Archive Notes (2026).txt")).expect("long file"),
        long_notes
    );
    assert_eq!(
        fs::read(
            destination
                .join("Summer Trips")
                .join("Caf\u{00e9} Menu.txt")
        )
        .expect("unicode file"),
        cafe_bytes
    );
}

#[test]
fn appended_udf_session_reads_fsd_from_lvd_location() {
    use disc_library::disc_mastering::iso_udf::{
        append_iso_session, write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload,
        IsoImageSpec,
    };

    let scratch = Scratch::new("udf-appended");
    let image = scratch.dir.join("multi_session.iso");
    let session2_payload = b"Appended UDF session 2 file data.\n";

    let spec = IsoImageSpec {
        volume_label: "MULTI_UDF".to_owned(),
        filesystem: DiscFilesystem::Udf250,
        entries: vec![ImageInputEntry {
            disc_path: "NOTES.TXT".to_owned(),
            payload: ImagePayload::Bytes(NOTES.to_vec()),
        }],
        finalize: false,
    };
    write_iso_image(&spec, &image, &mut |_, _, _| {}).expect("session 1 UDF authored");

    append_iso_session(
        &image,
        &[ImageInputEntry {
            disc_path: "SESSION2/APPENDED.TXT".to_owned(),
            payload: ImagePayload::Bytes(session2_payload.to_vec()),
        }],
        None,
        true,
        &mut |_, _, _| {},
    )
    .expect("session 2 appended");

    // Confirm LVD records a non-zero FSD location inside the partition.
    let mut reader = iso_archive::image::ImageReader::open_with_layout(
        &image,
        iso_archive::layout::SectorLayout::Logical2048,
    )
    .expect("open appended UDF image");
    let vol = iso_archive::udf::read_volume(&mut reader).expect("read UDF volume");
    assert!(
        vol.fsd_block > 0,
        "appended UDF session must record non-zero FSD block in LVD, got {}",
        vol.fsd_block
    );

    let browsed = iso_archive::operation(&json!({
        "action": "browse",
        "source": image.to_string_lossy(),
        "layout": "logical2048",
    }))
    .expect("browse appended UDF");
    assert_eq!(browsed["filesystem"], json!("udf"));
    let paths: Vec<&str> = browsed["files"]
        .as_array()
        .expect("files array")
        .iter()
        .filter_map(|f| f["path"].as_str())
        .collect();
    assert!(
        paths.contains(&"/NOTES.TXT"),
        "session 1 file missing: {paths:?}"
    );
    assert!(
        paths.contains(&"/SESSION2/APPENDED.TXT"),
        "session 2 appended file missing: {paths:?}"
    );

    let destination = scratch.dir.join("out");
    let extracted = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "layout": "logical2048",
        "all": true,
    }))
    .expect("extract appended UDF");
    assert_eq!(extracted["file_count"], json!(2));
    assert_eq!(fs::read(destination.join("NOTES.TXT")).unwrap(), NOTES);
    assert_eq!(
        fs::read(destination.join("SESSION2/APPENDED.TXT")).unwrap(),
        session2_payload
    );
}

#[test]
fn udf_reads_long_extended_and_in_icb_allocation_descriptors() {
    use disc_library::disc_mastering::iso_udf::{
        write_iso_image, DiscFilesystem, ImageInputEntry, ImagePayload, IsoImageSpec,
    };

    let scratch = Scratch::new("udf-ad-types");
    let image = scratch.dir.join("udf_ad.iso");
    let long_bytes = b"Payload addressed via ECMA-167 type 1 long_ad.\n";
    let ext_bytes = b"Payload addressed via ECMA-167 type 2 ext_ad.\n";
    let inline_bytes = b"Payload stored inline via ECMA-167 type 3 in-ICB.\n";

    let spec = IsoImageSpec {
        volume_label: "UDF_AD_TEST".to_owned(),
        filesystem: DiscFilesystem::Udf250,
        entries: vec![
            ImageInputEntry {
                disc_path: "LONG.TXT".to_owned(),
                payload: ImagePayload::Bytes(long_bytes.to_vec()),
            },
            ImageInputEntry {
                disc_path: "EXT.TXT".to_owned(),
                payload: ImagePayload::Bytes(ext_bytes.to_vec()),
            },
            ImageInputEntry {
                disc_path: "INLINE.TXT".to_owned(),
                payload: ImagePayload::Bytes(inline_bytes.to_vec()),
            },
        ],
        finalize: true,
    };
    write_iso_image(&spec, &image, &mut |_, _, _| {}).expect("base UDF authored");

    // Rewrite each file's Extended File Entry (Tag 266) from short_ad (type 0)
    // to type 1 (long_ad), type 2 (ext_ad), and type 3 (in-ICB) respectively.
    let mut raw = fs::read(&image).expect("read UDF image");
    let mut reader = iso_archive::image::ImageReader::open_with_layout(
        &image,
        iso_archive::layout::SectorLayout::Logical2048,
    )
    .expect("open image");
    let vol = iso_archive::udf::read_volume(&mut reader).expect("read volume");
    let entries = iso_archive::udf::walk(&mut reader, &vol).expect("walk base entries");
    drop(reader);

    // Find each file's EFE sector by matching its info length and data block.
    let find_efe_sector = |buf: &[u8], info_len: u64, data_rel_block: u32| -> usize {
        for sec in vol.partition_start..(vol.partition_start + vol.partition_blocks) {
            let off = sec as usize * 2048;
            if off + 2048 > buf.len() {
                break;
            }
            let s = &buf[off..off + 2048];
            let tag_id = u16::from_le_bytes([s[0], s[1]]);
            if tag_id == 266 && s[27] == 5 {
                let len = u64::from_le_bytes(s[56..64].try_into().unwrap());
                let l_ad = u32::from_le_bytes(s[212..216].try_into().unwrap());
                let blk = u32::from_le_bytes(s[220..224].try_into().unwrap());
                if len == info_len && l_ad == 8 && blk == data_rel_block {
                    return off;
                }
            }
        }
        panic!("EFE not found for info_len={info_len} block={data_rel_block}");
    };

    for entry in &entries {
        if entry.is_dir {
            continue;
        }
        let rel_block = (entry.lba - vol.partition_start) as u32;
        let off = find_efe_sector(&raw, entry.size, rel_block);
        let s = &mut raw[off..off + 2048];
        match entry.path.as_str() {
            "/LONG.TXT" => {
                // Type 1: long_ad (16 bytes)
                s[34] = (s[34] & !0x07) | 1;
                s[212..216].copy_from_slice(&16u32.to_le_bytes());
                s[216..232].fill(0);
                s[216..220].copy_from_slice(&(entry.size as u32).to_le_bytes());
                s[220..224].copy_from_slice(&rel_block.to_le_bytes());
                s[224..226].copy_from_slice(&0u16.to_le_bytes());
            }
            "/EXT.TXT" => {
                // Type 2: ext_ad (20 bytes)
                s[34] = (s[34] & !0x07) | 2;
                s[212..216].copy_from_slice(&20u32.to_le_bytes());
                s[216..236].fill(0);
                s[216..220].copy_from_slice(&2048u32.to_le_bytes()); // extent length
                s[220..224].copy_from_slice(&2048u32.to_le_bytes()); // recorded length
                s[224..228].copy_from_slice(&(entry.size as u32).to_le_bytes()); // info length
                s[228..232].copy_from_slice(&rel_block.to_le_bytes()); // block
                s[232..234].copy_from_slice(&0u16.to_le_bytes()); // partition
            }
            "/INLINE.TXT" => {
                // Type 3: in-ICB immediate data
                s[34] = (s[34] & !0x07) | 3;
                s[212..216].copy_from_slice(&(inline_bytes.len() as u32).to_le_bytes());
                s[216..216 + inline_bytes.len()].copy_from_slice(inline_bytes);
            }
            _ => {}
        }
    }
    fs::write(&image, &raw).expect("patched UDF image written");

    let destination = scratch.dir.join("out");
    let extracted = iso_archive::operation(&json!({
        "action": "extract",
        "source": image.to_string_lossy(),
        "destination": destination.to_string_lossy(),
        "layout": "logical2048",
        "all": true,
    }))
    .expect("extract UDF with long/ext/in-ICB descriptors");
    assert_eq!(extracted["file_count"], json!(3));
    assert_eq!(fs::read(destination.join("LONG.TXT")).unwrap(), long_bytes);
    assert_eq!(fs::read(destination.join("EXT.TXT")).unwrap(), ext_bytes);
    assert_eq!(
        fs::read(destination.join("INLINE.TXT")).unwrap(),
        inline_bytes
    );
}

#[test]
fn cdda_final_track_extraction_writes_full_2352_byte_sectors_under_destination_and_converts_endianness(
) {
    use disc_library::disc_mastering::cdda::{master_audio_cdda, CddaMasterSpec, CddaTrackSpec};

    let scratch = Scratch::new("cdda-extract");
    let wav1 = scratch.dir.join("t1.wav");
    let wav2 = scratch.dir.join("t2.wav");
    // Exact whole CD-DA frames: 2 frames (1176 stereo samples) and 3 frames (1764 stereo samples).
    let pcm1 = write_pcm_wav(&wav1, 588 * 2, 1000, -1000);
    let pcm2 = write_pcm_wav(&wav2, 588 * 3, 4000, -4000);

    // Master a real Red Book CD-DA CUE/BIN with spaces in the filename.
    let cue_path = scratch.dir.join("My Album (Disc 1).cue");
    let spec = CddaMasterSpec {
        album_title: "My Album".to_owned(),
        album_performer: "The Quartet".to_owned(),
        genre: None,
        date: None,
        catalog: None,
        songwriter: None,
        write_cdtext_binary: false,
        tracks: vec![
            CddaTrackSpec {
                source_path: wav1.clone(),
                title: "Track One".to_owned(),
                performer: "The Quartet".to_owned(),
                songwriter: None,
                isrc: None,
                pregap_frames: 0,
            },
            CddaTrackSpec {
                source_path: wav2.clone(),
                title: "Track Two".to_owned(),
                performer: "The Quartet".to_owned(),
                songwriter: None,
                isrc: None,
                pregap_frames: 0,
            },
        ],
    };
    master_audio_cdda(&spec, &cue_path, &mut |_, _, _| {}).expect("real CD-DA mastered");

    // Extract the FINAL track (Track 2) with ONLY `destination` (no `output`/`output_dir`).
    let dest = scratch.dir.join("wav-out");
    let res = iso_archive::operation(&json!({
        "action": "extract",
        "source": cue_path.to_string_lossy(),
        "destination": dest.to_string_lossy(),
        "track": 2,
    }))
    .expect("final CD-DA track extracts cleanly");

    assert_eq!(res["track"], json!(2));
    assert_eq!(res["start_sector"], json!(2));
    assert_eq!(res["end_sector"], json!(5));
    assert_eq!(res["audio_bytes"], json!(3 * 2352));
    let out_wav = PathBuf::from(res["output"].as_str().expect("output path"));
    assert!(
        out_wav.starts_with(&dest),
        "track WAV {} must be written under destination {}",
        out_wav.display(),
        dest.display()
    );
    let mastered_bin = fs::read(cue_path.with_extension("bin")).expect("mastered BIN readable");
    assert_eq!(mastered_bin.len(), 5 * 2352);
    let wav_bytes = fs::read(&out_wav).expect("extracted WAV readable");
    assert_eq!(&wav_bytes[0..4], b"RIFF");
    assert_eq!(&wav_bytes[8..12], b"WAVE");
    assert_eq!(wav_bytes.len(), 44 + 3 * 2352);
    assert_eq!(&wav_bytes[44..], &mastered_bin[2 * 2352..5 * 2352]);
    // Every 16-bit PCM sample must stay in WAV little-endian order matching the source audio.
    for (got, orig) in wav_bytes[44..].chunks_exact(2).zip(pcm2.chunks_exact(2)) {
        let g = i16::from_le_bytes([got[0], got[1]]) as i32;
        let o = i16::from_le_bytes([orig[0], orig[1]]) as i32;
        assert!(
            (g - o).abs() <= 1,
            "extracted WAV sample {g} diverged from source sample {o}"
        );
    }

    // Extracting the same track again under default refuse policy must refuse.
    let dup_err = iso_archive::operation(&json!({
        "action": "extract",
        "source": cue_path.to_string_lossy(),
        "destination": dest.to_string_lossy(),
        "track": 2,
    }))
    .expect_err("existing extracted track WAV is refused by default");
    assert!(dup_err.contains("already exists"), "{dup_err}");

    // Also test a MOTOROLA (big-endian) CD-DA CUE with spaces: samples must
    // be byte-swapped into WAV little-endian byte order with all 2352 bytes/sector kept.
    let be_bin = scratch.dir.join("Big Endian Disc.bin");
    let mut be_bytes = pcm1.clone();
    for pair in be_bytes.chunks_exact_mut(2) {
        pair.swap(0, 1);
    }
    fs::write(&be_bin, &be_bytes).expect("big-endian bin written");
    let be_cue = scratch.dir.join("Big Endian Disc.cue");
    fs::write(
        &be_cue,
        "FILE \"Big Endian Disc.bin\" MOTOROLA\n  TRACK 01 AUDIO\n    INDEX 01 00:00:00\n",
    )
    .expect("MOTOROLA cue written");

    let be_dest = scratch.dir.join("be-wav-out");
    let be_res = iso_archive::operation(&json!({
        "action": "extract",
        "source": be_cue.to_string_lossy(),
        "destination": be_dest.to_string_lossy(),
        "track": 1,
    }))
    .expect("MOTOROLA CD-DA track extracts and swaps byte order to WAV LE");
    assert_eq!(be_res["audio_bytes"], json!(2 * 2352));
    let be_wav = PathBuf::from(be_res["output"].as_str().expect("be output path"));
    assert!(be_wav.starts_with(&be_dest));
    let be_wav_bytes = fs::read(&be_wav).expect("be WAV readable");
    assert_eq!(be_wav_bytes.len(), 44 + pcm1.len());
    assert_eq!(&be_wav_bytes[44..], pcm1.as_slice());
}

#[test]
fn generated_cue_sheet_with_spaces_round_trips_through_dump_manifest_and_verify() {
    let scratch = Scratch::new("cue-spaces");
    let source = scratch.dir.join("My Live Album (1999).bin");
    let bytes = build_raw_audio_image(&source, 4);
    let out = scratch.dir.join("archive");
    fs::create_dir_all(&out).expect("archive dir created");

    let dumped = iso_archive::operation(&json!({
        "action": "dump",
        "source": source.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
    }))
    .expect("dump image with spaces");
    assert_eq!(dumped["audio_only"], json!(true));
    assert_eq!(dumped["sector_count"], json!(4));

    let generated_cue = out.join("My Live Album (1999).cue");
    let cue_text = fs::read_to_string(&generated_cue).expect("generated cue readable");
    assert!(
        cue_text.contains("FILE \"My Live Album (1999).bin\" BINARY"),
        "{cue_text}"
    );

    let verified = iso_archive::operation(&json!({
        "action": "verify",
        "source": generated_cue.to_string_lossy(),
        "manifest": out.join("My Live Album (1999).manifest.json").to_string_lossy(),
    }))
    .expect("verify generated CUE with spaces");
    assert_eq!(verified["matched"], json!(true));
    assert_eq!(verified["sector_count"], json!(4));
    assert_eq!(
        fs::read(out.join("My Live Album (1999).bin")).unwrap(),
        bytes
    );
}

#[test]
fn empty_source_never_reports_a_successful_empty_dump() {
    let scratch = Scratch::new("empty-dump");
    let empty = scratch.dir.join("empty.img");
    fs::write(&empty, b"").expect("empty file created");
    let out = scratch.dir.join("out");
    fs::create_dir_all(&out).expect("out dir created");

    let err = iso_archive::operation(&json!({
        "action": "dump",
        "source": empty.to_string_lossy(),
        "output_dir": out.to_string_lossy(),
        "layout": "logical2048",
    }))
    .expect_err("zero-sector source must never report a successful empty dump");
    assert!(err.contains("zero readable sectors"), "{err}");
}
