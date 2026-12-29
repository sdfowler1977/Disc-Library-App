//! Bonus extras end to end: real disc structure through the real command
//! line. A synthetic DVD-Video tree — VMG and VTS IFOs, VOB sectors packed
//! from a generated MPEG-2 clip, and a DVD-Text table naming every title —
//! is scanned, its extras are exported beside the movie under
//! media-library names, and the failure paths are proven: a collision steps
//! aside, a duplicate is recognised, one unreadable title fails only itself,
//! and the settings that steer the feature describe, save and refuse alike.
//!
//! Every fixture is generated in-process, so the suite needs nothing but the
//! binary under test.

use disc_library::disc_optical::ifo::{
    build_vmg_ifo, build_vts_ifo, AspectRatio, CellSpec, PgcSpec, VtsSpec,
};
use disc_library::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

/// A fresh isolated data home, disc fixture and output folder for one test.
/// The queue, the settings store and every delivered file live under it, so
/// no run ever shares state with another.
struct Scratch {
    root: PathBuf,
    data: PathBuf,
    disc: PathBuf,
    out: PathBuf,
}

impl Scratch {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let seq = {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            NEXT.fetch_add(1, Ordering::Relaxed)
        };
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "bonus-extras-e2e-{tag}-{}-{seq}-{stamp}",
                std::process::id()
            ));
        let data = root.join("data");
        let disc = root.join("disc");
        let out = root.join("out");
        fs::create_dir_all(&data).expect("create the data home");
        fs::create_dir_all(&disc).expect("create the disc folder");
        fs::create_dir_all(&out).expect("create the output folder");
        Self {
            root,
            data,
            disc,
            out,
        }
    }

    /// A command for this scratch's data home. The CUDA mask keeps every
    /// conversion on the CPU path so runs are comparable across machines.
    fn command(&self) -> Command {
        let mut command = Command::new(binary());
        command.env("DISC_LIBRARY_DATA", &self.data);
        command.env("XDG_DATA_HOME", &self.data);
        command.env("CUDA_VISIBLE_DEVICES", "");
        command
    }

    /// One request through the command line, as a single JSON document.
    fn operation(&self, request: &Value) -> Value {
        let output = self
            .command()
            .arg("--bonus-extras")
            .arg(request.to_string())
            .output()
            .unwrap_or_else(|err| panic!("run the binary: {err}"));
        assert!(
            output.status.success(),
            "bonus extras {}: {}",
            request,
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout)
            .unwrap_or_else(|err| panic!("read the receipt: {err}"))
    }

    /// A request the command line must refuse, and the refusal it must name.
    fn operation_refusal(&self, request: &Value, expected: &str) {
        let output = self
            .command()
            .arg("--bonus-extras")
            .arg(request.to_string())
            .output()
            .unwrap_or_else(|err| panic!("run the binary: {err}"));
        assert!(
            !output.status.success(),
            "the command line accepted what should have been refused: {}",
            String::from_utf8_lossy(&output.stdout)
        );
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            stderr.contains(expected),
            "the refusal {stderr:?} does not name {expected:?}"
        );
    }

    /// The product's own MP4 reader accepts the delivered file.
    fn probe(&self, path: &Path) {
        let output = self.command().arg("--probe").arg(path).output().unwrap();
        assert!(
            output.status.success(),
            "probe {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            fs::metadata(path).unwrap().len() > 100,
            "the delivered {} is empty",
            path.display()
        );
    }

    /// Decode a delivered MP4 back through the product's filters and report
    /// the frames it carries.
    fn readback(&self, source: &Path, readback: &Path) -> (u64, u64, u64) {
        let output = self
            .command()
            .arg("--video-filters")
            .arg(json!({"source": source, "output": readback}).to_string())
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "decode {}: {}",
            source.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        let receipt: Value = serde_json::from_slice(&output.stdout).unwrap();
        (
            receipt["frames"].as_u64().unwrap_or_default(),
            receipt["width"].as_u64().unwrap_or_default(),
            receipt["height"].as_u64().unwrap_or_default(),
        )
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// The fixture clip every extra is encoded from: four frames of genuine
/// MPEG-2 at 64x48.
fn video_clip_bytes() -> Vec<u8> {
    let bytes = generate_mpeg2_clip(&Mpeg2ClipSpec {
        width: 64,
        height: 48,
        aspect: VideoAspect::Ratio4x3,
        frame_count: 4,
        telecined: false,
        letterboxed: false,
        luma_level: 100,
    });
    assert!(bytes.len() > 100);
    bytes
}

/// One packed sector of a VOB, as the disc reader expects it.
fn sector(id: u8, payload: &[u8]) -> [u8; 2048] {
    let mut out = [0xff; 2048];
    out[..14].copy_from_slice(&[0, 0, 1, 0xba, 0x44, 0, 4, 0, 4, 1, 0x89, 0xc3, 0xf8, 0]);
    out[14..18].copy_from_slice(&[0, 0, 1, id]);
    let size = payload.len() + 8;
    out[18..20].copy_from_slice(&(size as u16).to_be_bytes());
    out[20..28].copy_from_slice(&[0x80, 0x80, 5, 0x21, 0, 1, 0, 1]);
    out[28..28 + payload.len()].copy_from_slice(payload);
    let at = 20 + size;
    out[at..at + 4].copy_from_slice(&[0, 0, 1, 0xbe]);
    out[at + 4..at + 6].copy_from_slice(&((2048 - at - 6) as u16).to_be_bytes());
    out
}

/// The video object every title's cells read: the fixture clip in video
/// packs plus the subpicture pack the reader expects alongside.
fn vob_bytes() -> Vec<u8> {
    let mut sectors = Vec::new();
    for chunk in video_clip_bytes().chunks(1900) {
        sectors.extend_from_slice(&sector(0xe0, chunk));
    }
    let mut spu = vec![
        0, 0, 0, 4, 0, 0, 0, 0, 1, 3, 0xe1, 0x42, 4, 0xf0, 3, 5, 0, 0, 3, 0, 0, 1, 6, 0, 28, 0,
        31, 0xff, 0x90, 0, 0x30, 0x90, 0, 0x30,
    ];
    let size = spu.len() as u16;
    spu[..2].copy_from_slice(&size.to_be_bytes());
    let mut private = vec![0x20];
    private.extend(spu);
    sectors.extend_from_slice(&sector(0xbd, &private));
    sectors
}

/// The number of sectors one VOB carries.
fn vob_sector_count() -> u32 {
    (vob_bytes().len() / 2048) as u32
}

/// One cell spanning the whole VOB, one second long.
fn cell(vob_id: u16, cell_id: u8) -> CellSpec {
    CellSpec {
        vob_id,
        cell_id,
        first_sector: 0,
        last_sector: vob_sector_count() - 1,
        duration_secs: 1,
    }
}

/// One playable title: the cells, one chapter each.
fn pgc(cells: Vec<CellSpec>) -> PgcSpec {
    PgcSpec {
        chapters: cells.len() as u16,
        cells,
        vm_commands: vec![],
    }
}

fn vts(number: u8, pgcs: Vec<PgcSpec>) -> VtsSpec {
    VtsSpec {
        vts_number: number,
        aspect: AspectRatio::Ratio4x3,
        angles: 1,
        audio_tracks: vec![],
        pgcs,
    }
}

/// Append one DVD-Text (TXTDT_MG) sector stating the disc and title names.
fn append_text_names(vmg: &mut Vec<u8>, disc: &str, titles: &[&str]) {
    let lu = 32usize;
    let base = lu + 204;
    let entries = 1 + titles.len();
    let mut sector = vec![0u8; 2048];
    sector[0x0E..0x10].copy_from_slice(&1u16.to_be_bytes());
    sector[0x10..0x14].copy_from_slice(&2047u32.to_be_bytes());
    sector[0x14..0x16].copy_from_slice(b"en");
    sector[0x17] = 0x01;
    sector[0x18..0x1C].copy_from_slice(&(lu as u32).to_be_bytes());
    sector[base..base + 2].copy_from_slice(&((entries * 2) as u16).to_be_bytes());
    let names_start = base + 4 + entries * 8;
    let mut cursor = names_start;
    let mut offsets = Vec::new();
    let put = |sector: &mut Vec<u8>, cursor: &mut usize, text: &str, offsets: &mut Vec<u16>| {
        let at = *cursor;
        sector[at..at + text.len()].copy_from_slice(text.as_bytes());
        sector[at + text.len()] = 0;
        offsets.push((at - base) as u16);
        *cursor = at + text.len() + 1;
    };
    put(&mut sector, &mut cursor, disc, &mut offsets);
    for title in titles {
        put(&mut sector, &mut cursor, title, &mut offsets);
    }
    for (index, offset) in offsets.iter().enumerate() {
        let item = base + 4 + index * 8;
        sector[item] = if index == 0 { 0x01 } else { 0x02 };
        sector[item + 6..item + 8].copy_from_slice(&offset.to_be_bytes());
    }
    vmg.extend_from_slice(&sector);
    let sector_index = (vmg.len() / 2048 - 1) as u32;
    vmg[0xD4..0xD8].copy_from_slice(&sector_index.to_be_bytes());
}

/// Write a disc: every VTS gets its IFO and one VOB carrying the clip, and
/// the DVD-Text table names the disc and every title in title order.
fn write_disc(root: &Path, vts_list: &[VtsSpec], names: (&str, &[&str])) {
    let video_ts = root.join("VIDEO_TS");
    fs::create_dir_all(&video_ts).unwrap();
    let mut vmg = build_vmg_ifo(vts_list, &[]);
    append_text_names(&mut vmg, names.0, names.1);
    fs::write(video_ts.join("VIDEO_TS.IFO"), vmg).unwrap();
    for spec in vts_list {
        fs::write(
            video_ts.join(format!("VTS_{:02}_0.IFO", spec.vts_number)),
            build_vts_ifo(spec),
        )
        .unwrap();
        fs::write(
            video_ts.join(format!("VTS_{:02}_1.VOB", spec.vts_number)),
            vob_bytes(),
        )
        .unwrap();
    }
}

/// A movie disc: the feature followed by three named extras.
fn write_movie_disc(root: &Path) {
    write_disc(
        root,
        &[vts(
            1,
            vec![
                pgc(vec![cell(1, 1), cell(1, 2), cell(1, 3)]),
                pgc(vec![cell(1, 1)]),
                pgc(vec![cell(1, 1)]),
                pgc(vec![cell(1, 1)]),
            ],
        )],
        (
            "SAMPLE MOVIE",
            &[
                "MAIN FEATURE",
                "TRAILER",
                "BEHIND THE SCENES",
                "DELETED SCENES",
            ],
        ),
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn the_extras_of_a_movie_disc_are_scanned_and_saved_beside_the_movie() {
    let scratch = Scratch::new("movie-disc");
    write_movie_disc(&scratch.disc);

    // The scan separates the movie from its extras and says where they came from.
    let scan = scratch.operation(&json!({"action": "scan", "source": scratch.disc}));
    assert_eq!(scan["action"], json!("scan"));
    assert_eq!(scan["bonus_disc"], json!(false));
    assert_eq!(scan["main_feature"], json!(1));
    let extras = scan["extras"].as_array().expect("the scan lists extras");
    assert_eq!(extras.len(), 3, "three named extras: {scan}");
    let kinds: Vec<&str> = extras
        .iter()
        .map(|e| e["kind"].as_str().expect("each extra names a kind"))
        .collect();
    assert_eq!(
        kinds,
        ["trailer", "behind_the_scenes", "deleted_scenes"],
        "the vocabulary reads the disc's own names: {scan}"
    );
    let titles: Vec<u64> = extras
        .iter()
        .map(|e| e["title"].as_u64().expect("each extra names its title"))
        .collect();
    assert_eq!(titles, [2, 3, 4], "the feature is never an extra: {scan}");
    assert!(
        extras.iter().all(|e| e["source"] == json!("movie_disc")),
        "the extras came from the movie disc: {scan}"
    );
    assert!(
        extras.iter().all(|e| e["secs"].as_u64().unwrap_or(0) > 0),
        "every extra carries its runtime: {scan}"
    );
    let listed = scan["titles"].as_array().expect("the scan lists every title");
    assert_eq!(listed.len(), 4);
    assert_eq!(listed[0]["is_extra"], json!(false), "the feature stays home");

    // The same disc seen as a bonus volume names every title an extra.
    let bonus = scratch.operation(&json!({
        "action": "scan",
        "source": scratch.disc,
        "label": "SAMPLE BONUS",
    }));
    assert_eq!(bonus["bonus_disc"], json!(true));
    let bonus_extras = bonus["extras"].as_array().expect("a bonus volume lists extras");
    assert_eq!(bonus_extras.len(), 4, "every title is an extra: {bonus}");
    let bonus_kinds: Vec<&str> = bonus_extras
        .iter()
        .map(|e| e["kind"].as_str().expect("each extra names a kind"))
        .collect();
    assert_eq!(
        bonus_kinds,
        ["bonus", "trailer", "behind_the_scenes", "deleted_scenes"]
    );
    assert!(
        bonus_extras.iter().all(|e| e["source"] == json!("bonus_disc")),
        "the extras came from the bonus disc: {bonus}"
    );

    // The export saves each extra beside the movie under its library name.
    let receipt = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2, 3, 4],
    }));
    assert_eq!(receipt["action"], json!("export"));
    assert_eq!(receipt["movie"], json!("Sample"));
    let saved = receipt["saved"].as_array().expect("the export saves every extra");
    assert_eq!(saved.len(), 3, "nothing failed: {receipt}");
    assert_eq!(receipt["failed"], json!([]));
    assert_eq!(receipt["duplicates_skipped"], json!(0));
    let names: Vec<String> = saved
        .iter()
        .map(|s| {
            Path::new(s["path"].as_str().expect("each save names its path"))
                .file_name()
                .expect("the path has a file name")
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(
        names,
        [
            "Sample - Trailer.mp4",
            "Sample - Behind the Scenes.mp4",
            "Sample - Deleted Scenes.mp4",
        ],
        "the media-library naming is exact"
    );
    for entry in saved {
        let path = PathBuf::from(entry["path"].as_str().expect("a path"));
        assert!(path.is_file(), "{} was not written", path.display());
        let bytes = fs::metadata(&path).unwrap().len();
        assert_eq!(bytes, entry["bytes"].as_u64().expect("a byte count"));
        assert!(bytes > 100, "{} is empty", path.display());
        let head = fs::read(&path).unwrap();
        assert_eq!(&head[4..8], b"ftyp", "{} is not an MP4", path.display());
        scratch.probe(&path);
    }

    // One extra decodes back to the frames it was cut from.
    let readback = scratch.out.join("readback.mp4");
    let (frames, width, height) =
        scratch.readback(Path::new(saved[0]["path"].as_str().unwrap()), &readback);
    assert_eq!(
        (frames, width, height),
        (4, 64, 48),
        "the delivered extra lost its picture"
    );
}

#[test]
fn a_colliding_name_steps_aside_and_replace_and_folder_honour_the_request() {
    let scratch = Scratch::new("collision");
    write_movie_disc(&scratch.disc);

    // The first save takes the plain name.
    let first = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2],
    }));
    let first_path = PathBuf::from(first["saved"][0]["path"].as_str().unwrap());
    assert_eq!(first_path, scratch.out.join("Sample - Trailer.mp4"));
    let original = fs::read(&first_path).unwrap();

    // The second save steps aside instead of overwriting.
    let second = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2],
    }));
    let second_path = PathBuf::from(second["saved"][0]["path"].as_str().unwrap());
    assert_eq!(
        second_path,
        scratch.out.join("Sample - Trailer (2).mp4"),
        "the collision stepped aside: {second}"
    );
    assert_eq!(
        fs::read(&first_path).unwrap(),
        original,
        "the first copy is untouched"
    );

    // With replace, the plain name is taken back even when it exists.
    let replaced = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2],
        "replace": true,
    }));
    let replaced_path = PathBuf::from(replaced["saved"][0]["path"].as_str().unwrap());
    assert_eq!(
        replaced_path, first_path,
        "replace takes the plain name back: {replaced}"
    );

    // A folder keeps the extras in their own subfolder.
    let foldered = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [3],
        "folder": "Extras",
    }));
    let foldered_path = PathBuf::from(foldered["saved"][0]["path"].as_str().unwrap());
    assert_eq!(
        foldered_path,
        scratch.out.join("Extras").join("Sample - Behind the Scenes.mp4"),
        "the folder is honoured: {foldered}"
    );
    scratch.probe(&foldered_path);
}

#[test]
fn a_duplicate_extra_is_recognised_and_skipped() {
    let scratch = Scratch::new("duplicate");
    // Two titles carry the same name and the same runtime: the same extra twice.
    write_disc(
        &scratch.disc,
        &[vts(
            1,
            vec![
                pgc(vec![cell(1, 1), cell(1, 2), cell(1, 3)]),
                pgc(vec![cell(1, 1)]),
                pgc(vec![cell(1, 1)]),
            ],
        )],
        ("SAMPLE MOVIE", &["MAIN FEATURE", "TRAILER", "TRAILER"]),
    );
    let scan = scratch.operation(&json!({"action": "scan", "source": scratch.disc}));
    let extras = scan["extras"].as_array().expect("the scan lists extras");
    assert_eq!(extras.len(), 2, "both copies are planned: {scan}");
    assert!(
        extras.iter().all(|e| e["kind"] == json!("trailer")),
        "both copies are trailers: {scan}"
    );

    let receipt = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2, 3],
    }));
    let saved = receipt["saved"].as_array().expect("the export saves");
    assert_eq!(saved.len(), 1, "only the first copy is saved: {receipt}");
    assert_eq!(receipt["duplicates_skipped"], json!(1));
    assert_eq!(receipt["failed"], json!([]));
    assert_eq!(
        fs::read_dir(&scratch.out).unwrap().count(),
        1,
        "the skipped duplicate left no second copy behind"
    );
}

#[test]
fn one_bad_title_does_not_sink_the_healthy_exports() {
    let scratch = Scratch::new("scoped-failure");
    // VTS 1 carries the feature and the trailer; VTS 2 carries the
    // behind-the-scenes title whose VOB has been cut short: its cell claims
    // sectors the file no longer carries.
    write_disc(
        &scratch.disc,
        &[
            vts(
                1,
                vec![
                    pgc(vec![cell(1, 1), cell(1, 2), cell(1, 3)]),
                    pgc(vec![cell(1, 1)]),
                ],
            ),
            vts(
                2,
                vec![pgc(vec![CellSpec {
                    vob_id: 1,
                    cell_id: 1,
                    first_sector: 0,
                    last_sector: 400,
                    duration_secs: 1,
                }])],
            ),
        ],
        ("SAMPLE MOVIE", &["MAIN FEATURE", "TRAILER", "BEHIND THE SCENES"]),
    );
    // Cut the second VOB short: the healthy sectors stay, the claimed tail is gone.
    let vob = scratch.disc.join("VIDEO_TS").join("VTS_02_1.VOB");
    let short = fs::read(&vob).unwrap();
    fs::write(&vob, &short[..2 * 2048]).unwrap();

    let scan = scratch.operation(&json!({"action": "scan", "source": scratch.disc}));
    assert_eq!(scan["main_feature"], json!(1));
    assert_eq!(scan["extras"].as_array().expect("extras").len(), 2);

    // The healthy extra still exports; the bad one fails only itself.
    let receipt = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2, 3],
    }));
    let saved = receipt["saved"].as_array().expect("the healthy extra exports");
    assert_eq!(saved.len(), 1, "the healthy extra exported: {receipt}");
    assert_eq!(saved[0]["title"], json!(2));
    assert_eq!(saved[0]["kind"], json!("trailer"));
    let failed = receipt["failed"].as_array().expect("the bad title failed alone");
    assert_eq!(failed.len(), 1, "only the bad title failed: {receipt}");
    assert_eq!(failed[0]["title"], json!(3));
    assert_eq!(failed[0]["kind"], json!("behind_the_scenes"));
    let error = failed[0]["error"].as_str().expect("the failure names itself");
    assert!(!error.is_empty());
    scratch.probe(Path::new(saved[0]["path"].as_str().unwrap()));
}

#[test]
fn an_unusable_request_is_refused_by_name() {
    let scratch = Scratch::new("refusal");
    write_movie_disc(&scratch.disc);

    // A placeholder the engine cannot render is named in the refusal.
    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "name_template": "{movie} - {oops}",
        }),
        "Unknown placeholder",
    );

    // A title that is no bonus extra of this disc is refused.
    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "titles": [9],
        }),
        "not bonus extras",
    );

    // A request without its source is refused.
    scratch.operation_refusal(&json!({"action": "scan"}), "source");

    // A height outside u32 range is refused rather than silently narrowed.
    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "height": 4_294_968_016u64,
            "titles": [2],
        }),
        "height",
    );
}

#[test]
fn a_colliding_name_continues_past_ninety_nine_existing_copies() {
    let scratch = Scratch::new("collision-past-99");
    write_movie_disc(&scratch.disc);

    fs::write(scratch.out.join("Sample - Trailer.mp4"), b"existing").unwrap();
    for n in 2..=100u32 {
        fs::write(
            scratch.out.join(format!("Sample - Trailer ({n}).mp4")),
            b"existing",
        )
        .unwrap();
    }

    let receipt = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "titles": [2],
    }));
    let saved = receipt["saved"].as_array().expect("saved array");
    assert_eq!(saved.len(), 1, "export succeeded past 99 copies: {receipt}");
    let path = PathBuf::from(saved[0]["path"].as_str().unwrap());
    assert_eq!(path, scratch.out.join("Sample - Trailer (101).mp4"));
    scratch.probe(&path);
}

#[test]
fn bonus_extras_works_over_served_rpc_including_refusal_and_recovery() {
    let scratch = Scratch::new("rpc");
    write_movie_disc(&scratch.disc);
    fs::write(
        scratch.data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut server = Server(
        scratch
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );

    let mut address = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "unexpected server address: {address}"
    );
    let key = fs::read_to_string(scratch.data.join("server.key")).unwrap();

    let rpc = |id: u32, args: Value| -> Value {
        let payload = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": "bonus_extras",
                "arguments": args,
            }
        })
        .to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            key.trim(),
            payload.len()
        )
        .unwrap();
        let mut bytes = Vec::new();
        stream.read_to_end(&mut bytes).unwrap();
        let offset = bytes
            .windows(4)
            .position(|part| part == b"\r\n\r\n")
            .unwrap()
            + 4;
        serde_json::from_slice::<Value>(&bytes[offset..]).unwrap()
    };

    // Ordinary scan over served RPC.
    let scan_resp = rpc(1, json!({"action": "scan", "source": scratch.disc}));
    assert!(
        scan_resp.get("error").is_none() && scan_resp["result"]["isError"] != json!(true),
        "RPC scan failed: {scan_resp}"
    );
    let scan_text = scan_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("scan payload text");
    let scan_json: Value = serde_json::from_str(scan_text).unwrap();
    assert_eq!(scan_json["extras"].as_array().unwrap().len(), 3);

    // Out-of-range height is refused over served RPC instead of wrapping to 720.
    let bad_height = rpc(
        2,
        json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "height": 4_294_968_016u64,
            "titles": [2],
        }),
    );
    assert!(
        bad_height["result"]["isError"] == json!(true) || bad_height.get("error").is_some(),
        "RPC should refuse overflowing height: {bad_height}"
    );

    // Path-escaping name template is also refused over served RPC without writing outside.
    let bad_template = rpc(
        20,
        json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "name_template": "../outside/{movie}",
            "replace": true,
            "titles": [2],
        }),
    );
    assert!(
        bad_template["result"]["isError"] == json!(true) || bad_template.get("error").is_some(),
        "RPC should refuse path-escaping name template: {bad_template}"
    );
    assert!(
        !scratch.root.join("outside").exists(),
        "refused path-escaping RPC export must not create outside folder"
    );

    // Ordinary export still succeeds immediately after the refusal.
    let export_resp = rpc(
        3,
        json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "titles": [2],
        }),
    );
    assert!(
        export_resp.get("error").is_none() && export_resp["result"]["isError"] != json!(true),
        "RPC export after refusal failed: {export_resp}"
    );
    let export_text = export_resp["result"]["content"][0]["text"]
        .as_str()
        .expect("export payload text");
    let export_json: Value = serde_json::from_str(export_text).unwrap();
    let saved_path = PathBuf::from(export_json["saved"][0]["path"].as_str().unwrap());
    assert!(saved_path.is_file(), "RPC exported file missing: {}", saved_path.display());
    scratch.probe(&saved_path);

    drop(server);
}

#[test]
fn the_policy_and_naming_settings_are_described_and_saved() {
    let scratch = Scratch::new("settings");

    // The registry describes the feature's policy and naming knobs.
    let described = scratch
        .command()
        .arg("--settings-describe")
        .output()
        .unwrap();
    assert!(
        described.status.success(),
        "settings describe: {}",
        String::from_utf8_lossy(&described.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&described.stdout).expect("the rows");
    let row = |key: &str| {
        rows.iter()
            .find(|r| r["key"] == json!(key))
            .unwrap_or_else(|| panic!("the {key} setting is described"))
            .clone()
    };
    let policy = row("disc.bonus_extras_policy");
    assert!(
        policy["label"].as_str().unwrap().contains("Bonus extras"),
        "the policy names itself: {policy}"
    );
    assert_eq!(policy["default"], json!("review"), "review is the default");
    assert_eq!(policy["value"], json!("review"), "review is the saved value");
    let template = row("disc.bonus_extras_name_template");
    assert_eq!(template["default"], json!("{movie} - {kind}"));
    let folder = row("disc.bonus_extras_folder");
    assert_eq!(folder["default"], json!(""), "the default keeps extras beside the movie");
    let operation = row("bonus_extras");
    assert!(
        operation["label"].as_str().unwrap().contains("bonus-disc"),
        "the operation describes itself: {operation}"
    );

    // The policy saves and reads back; a choice outside the list is refused.
    let set = scratch
        .command()
        .arg("--settings-set")
        .arg("disc.bonus_extras_policy=auto")
        .output()
        .unwrap();
    assert!(
        set.status.success(),
        "the policy saves: {}",
        String::from_utf8_lossy(&set.stderr)
    );
    let saved: Value = serde_json::from_slice(&set.stdout).expect("the saved row");
    assert_eq!(saved["value"], json!("auto"));

    let got = scratch
        .command()
        .arg("--settings-get")
        .arg("disc.bonus_extras_policy")
        .output()
        .unwrap();
    assert!(got.status.success());
    let read: Value = serde_json::from_slice(&got.stdout).expect("the row");
    assert_eq!(read["value"], json!("auto"), "the saved policy reads back");

    let refused = scratch
        .command()
        .arg("--settings-set")
        .arg("disc.bonus_extras_policy=somewhere")
        .output()
        .unwrap();
    assert!(!refused.status.success());
    let message = String::from_utf8_lossy(&refused.stderr).into_owned();
    assert!(
        message.contains("auto, review, skip"),
        "the refusal names the choices: {message}"
    );
}

#[test]
fn export_with_no_extras_on_disc_is_refused_instead_of_fake_success() {
    let scratch = Scratch::new("empty-export");
    write_disc(
        &scratch.disc,
        &[vts(1, vec![pgc(vec![cell(1, 1), cell(1, 2)])])],
        ("SAMPLE MOVIE", &["MAIN FEATURE"]),
    );

    let scan = scratch.operation(&json!({"action": "scan", "source": scratch.disc}));
    assert_eq!(scan["extras"].as_array().expect("extras").len(), 0);

    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
        }),
        "No bonus extras",
    );
    assert_eq!(
        fs::read_dir(&scratch.out).unwrap().count(),
        0,
        "a refused empty export must not write any files"
    );
}

#[test]
fn concurrent_exports_over_served_rpc_never_clobber_each_other() {
    use std::collections::BTreeSet;
    use std::sync::{Arc, Barrier};

    let scratch = Scratch::new("concurrent-rpc");
    write_movie_disc(&scratch.disc);
    fs::write(
        scratch.data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
    )
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);

    struct Server(std::process::Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut server = Server(
        scratch
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );

    let mut address = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut address)
        .unwrap();
    assert!(
        address.starts_with("http://127.0.0.1:"),
        "unexpected server address: {address}"
    );
    let key = Arc::new(fs::read_to_string(scratch.data.join("server.key")).unwrap().trim().to_owned());

    let workers = 4usize;
    let barrier = Arc::new(Barrier::new(workers));
    let mut handles = Vec::with_capacity(workers);
    for i in 0..workers {
        let key = Arc::clone(&key);
        let barrier = Arc::clone(&barrier);
        let disc = scratch.disc.clone();
        let out = scratch.out.clone();
        handles.push(std::thread::spawn(move || {
            let payload = json!({
                "jsonrpc": "2.0",
                "id": (i + 1) as u32,
                "method": "tools/call",
                "params": {
                    "name": "bonus_extras",
                    "arguments": {
                        "action": "export",
                        "source": disc,
                        "output": out,
                        "movie": "Sample",
                        "titles": [2],
                    }
                }
            })
            .to_string();
            barrier.wait();
            let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(120)))
                .unwrap();
            write!(
                stream,
                "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            )
            .unwrap();
            let mut bytes = Vec::new();
            stream.read_to_end(&mut bytes).unwrap();
            let offset = bytes
                .windows(4)
                .position(|part| part == b"\r\n\r\n")
                .expect("HTTP response separator")
                + 4;
            serde_json::from_slice::<Value>(&bytes[offset..]).unwrap()
        }));
    }

    let mut saved_paths = BTreeSet::new();
    for handle in handles {
        let resp = handle.join().unwrap();
        assert!(
            resp.get("error").is_none() && resp["result"]["isError"] != json!(true),
            "concurrent RPC export failed: {resp}"
        );
        let text = resp["result"]["content"][0]["text"]
            .as_str()
            .expect("export payload text");
        let parsed: Value = serde_json::from_str(text).unwrap();
        let saved = parsed["saved"].as_array().expect("saved array");
        assert_eq!(saved.len(), 1, "expected 1 saved file per concurrent request: {parsed}");
        let path = PathBuf::from(saved[0]["path"].as_str().unwrap());
        assert!(
            saved_paths.insert(path.clone()),
            "concurrent RPC exports collided on the same output path: {}",
            path.display()
        );
    }

    assert_eq!(saved_paths.len(), workers);
    let expected_names: BTreeSet<String> = [
        "Sample - Trailer.mp4".to_owned(),
        "Sample - Trailer (2).mp4".to_owned(),
        "Sample - Trailer (3).mp4".to_owned(),
        "Sample - Trailer (4).mp4".to_owned(),
    ]
    .into_iter()
    .collect();
    let actual_names: BTreeSet<String> = saved_paths
        .iter()
        .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(actual_names, expected_names);

    let entries: Vec<PathBuf> = fs::read_dir(&scratch.out)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(
        entries.len(),
        workers,
        "unexpected residual staging/extra files in output dir: {entries:?}"
    );
    for path in &saved_paths {
        let head = fs::read(path).unwrap();
        assert!(head.len() > 100, "{} is unexpectedly small", path.display());
        assert_eq!(&head[4..8], b"ftyp", "{} is not a valid MP4", path.display());
        scratch.probe(path);
    }

    drop(server);
}

fn create_dir_link(link: &Path, target: &Path) {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).unwrap();
    }
    #[cfg(windows)]
    {
        if std::os::windows::fs::symlink_dir(target, link).is_err() {
            let link_win = link.to_string_lossy().replace('/', "\\");
            let target_win = target.to_string_lossy().replace('/', "\\");
            let status = Command::new("cmd")
                .args(["/C", "mklink", "/J", &link_win, &target_win])
                .status()
                .expect("invoke mklink /J");
            assert!(status.success(), "mklink /J failed for {link_win}");
        }
    }
}

#[test]
fn name_template_escape_and_symlink_paths_are_refused_before_publishing() {
    let scratch = Scratch::new("path-escape");
    write_movie_disc(&scratch.disc);

    let outside = scratch.root.join("outside");
    fs::create_dir_all(&outside).unwrap();
    let sentinel = outside.join("Sample.mp4");
    fs::write(&sentinel, b"outside-sentinel").unwrap();
    let trailer_sentinel = outside.join("Sample - Trailer.mp4");
    fs::write(&trailer_sentinel, b"trailer-sentinel").unwrap();

    // 1. Traversal and absolute templates are refused before publishing, even with replace=true.
    for bad_template in [
        "../outside/{movie}",
        "..\\outside\\{movie}",
        "{movie}/../outside",
        "/outside/{movie}",
        "C:\\outside\\{movie}",
    ] {
        scratch.operation_refusal(
            &json!({
                "action": "export",
                "source": scratch.disc,
                "output": scratch.out,
                "movie": "Sample",
                "name_template": bad_template,
                "replace": true,
                "titles": [2],
            }),
            "output folder",
        );
    }
    assert_eq!(fs::read(&sentinel).unwrap(), b"outside-sentinel");
    assert_eq!(fs::read(&trailer_sentinel).unwrap(), b"trailer-sentinel");

    // 2. Symlinked / junctioned subdirectories inside output are refused for both template and folder.
    let link_dir = scratch.out.join("link");
    create_dir_link(&link_dir, &outside);

    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "name_template": "link/{movie} - {kind}",
            "replace": true,
            "titles": [2],
        }),
        "symlink",
    );
    scratch.operation_refusal(
        &json!({
            "action": "export",
            "source": scratch.disc,
            "output": scratch.out,
            "movie": "Sample",
            "folder": "link",
            "replace": true,
            "titles": [2],
        }),
        "symlink",
    );
    assert_eq!(fs::read(&trailer_sentinel).unwrap(), b"trailer-sentinel");

    // 3. A safe relative nested template stays inside output and publishes a valid MP4.
    let nested = scratch.operation(&json!({
        "action": "export",
        "source": scratch.disc,
        "output": scratch.out,
        "movie": "Sample",
        "name_template": "{movie}/{kind}/{title}",
        "titles": [2],
    }));
    let nested_path = PathBuf::from(nested["saved"][0]["path"].as_str().unwrap());
    assert_eq!(
        nested_path,
        scratch.out.join("Sample").join("Trailer").join("2.mp4")
    );
    assert!(nested_path.is_file());
    scratch.probe(&nested_path);
}