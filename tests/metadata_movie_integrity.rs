use disc_library::metadata_tag_editor::operation;
use serde_json::json;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);

fn bx(name: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
    out.extend_from_slice(name);
    out.extend_from_slice(body);
    out
}
fn full(name: &[u8; 4], flags: u32, body: &[u8]) -> Vec<u8> {
    let mut p = flags.to_be_bytes().to_vec();
    p.extend_from_slice(body);
    bx(name, &p)
}
fn boxes(data: &[u8], mut at: usize, end: usize) -> Vec<(usize, usize, [u8; 4])> {
    let mut out = Vec::new();
    while at + 8 <= end {
        let len = u32::from_be_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        assert!(len >= 8 && at + len <= end);
        out.push((at, at + len, data[at + 4..at + 8].try_into().unwrap()));
        at += len;
    }
    assert_eq!(at, end);
    out
}
fn child(data: &[u8], lo: usize, hi: usize, name: &[u8; 4]) -> (usize, usize) {
    boxes(data, lo, hi)
        .into_iter()
        .find(|v| &v.2 == name)
        .map(|v| (v.0, v.1))
        .unwrap()
}
fn num(data: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(data[at..at + 4].try_into().unwrap())
}
fn fixture(extra: &[u8]) -> Vec<u8> {
    let ftyp = bx(b"ftyp", b"isom\0\0\0\0isom");
    let title = bx(b"\xa9nam", &full(b"data", 1, b"\0\0\0\0Old"));
    let encoder = bx(b"\xa9too", &full(b"data", 1, b"\0\0\0\0PriorOperator"));
    let mut ilst = title;
    ilst.extend(encoder);
    ilst.extend_from_slice(extra);
    let meta = full(b"meta", 0, &bx(b"ilst", &ilst));
    let moov = bx(b"moov", &bx(b"udta", &meta));
    let sidx = full(b"sidx", 0, &[0u8; 20]);
    let tfhd = full(b"tfhd", 1, &[0u8; 12]);
    let trun = full(b"trun", 1, &[0, 0, 0, 1, 0, 0, 0, 0]);
    let moof = bx(b"moof", &bx(b"traf", &[tfhd, trun].concat()));
    let mdat = bx(b"mdat", b"sample-payload-unchanged");
    let tfra = full(
        b"tfra",
        0,
        &[0u8; 8]
            .iter()
            .copied()
            .chain(1u32.to_be_bytes())
            .chain([0u8; 11])
            .collect::<Vec<_>>(),
    );
    let mfra = bx(b"mfra", &tfra);
    let mut out = [ftyp, moov, sidx, moof, mdat, mfra].concat();
    let (sidx_start, sidx_end) = child(&out, 0, out.len(), b"sidx");
    let (moof_start, moof_end) = child(&out, 0, out.len(), b"moof");
    let (mdat_start, _) = child(&out, 0, out.len(), b"mdat");
    out[sidx_start + 24..sidx_start + 28]
        .copy_from_slice(&((moof_start - sidx_end) as u32).to_be_bytes());
    let (traf_start, traf_end) = child(&out, moof_start + 8, moof_end, b"traf");
    let (tfhd_start, _) = child(&out, traf_start + 8, traf_end, b"tfhd");
    out[tfhd_start + 16..tfhd_start + 24].copy_from_slice(&(moof_start as u64).to_be_bytes());
    let (trun_start, _) = child(&out, traf_start + 8, traf_end, b"trun");
    out[trun_start + 16..trun_start + 20]
        .copy_from_slice(&((mdat_start + 8 - moof_start) as u32).to_be_bytes());
    let (mfra_start, mfra_end) = child(&out, 0, out.len(), b"mfra");
    let (tfra_start, _) = child(&out, mfra_start + 8, mfra_end, b"tfra");
    out[tfra_start + 28..tfra_start + 32].copy_from_slice(&(moof_start as u32).to_be_bytes());
    out
}
fn addresses(data: &[u8]) -> (usize, usize, usize, usize) {
    let (sidx_start, sidx_end) = child(data, 0, data.len(), b"sidx");
    let (moof_start, moof_end) = child(data, 0, data.len(), b"moof");
    let (mdat_start, _) = child(data, 0, data.len(), b"mdat");
    let (traf_start, traf_end) = child(data, moof_start + 8, moof_end, b"traf");
    let (tfhd_start, _) = child(data, traf_start + 8, traf_end, b"tfhd");
    let (trun_start, _) = child(data, traf_start + 8, traf_end, b"trun");
    let (mfra_start, mfra_end) = child(data, 0, data.len(), b"mfra");
    let (tfra_start, _) = child(data, mfra_start + 8, mfra_end, b"tfra");
    assert_eq!(sidx_end + num(data, sidx_start + 24) as usize, moof_start);
    assert_eq!(
        u64::from_be_bytes(data[tfhd_start + 16..tfhd_start + 24].try_into().unwrap()) as usize,
        moof_start
    );
    assert_eq!(
        moof_start + num(data, trun_start + 16) as usize,
        mdat_start + 8
    );
    assert_eq!(num(data, tfra_start + 28) as usize, moof_start);
    (sidx_start, moof_start, mdat_start, mfra_start)
}
#[test]
fn fragment_addresses_and_identity_survive_edits() {
    let dir = std::env::temp_dir().join(format!(
        "metadata-movie-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    let source = dir.join("source.mp4");
    fs::write(&source, fixture(&[])).unwrap();
    let before = fs::read(&source).unwrap();
    let old = addresses(&before);
    let output = dir.join("output.mp4");
    operation(&json!({"action":"write","source":source,"output":output,"title":"A substantially longer title to outgrow the former encoder entry"})).unwrap();
    let changed = fs::read(&output).unwrap();
    let new = addresses(&changed);
    assert!(new.1 > old.1);
    assert!(!changed
        .windows(b"PriorOperator".len())
        .any(|w| w == b"PriorOperator"));
    assert!(changed
        .windows(b"sample-payload-unchanged".len())
        .any(|w| w == b"sample-payload-unchanged"));
    let sidecar = dir.join("movie.nfo");
    operation(&json!({"action":"export_sidecar","source":output,"sidecar":sidecar,"sidecar_format":"nfo"})).unwrap();
    operation(&json!({"action":"strip","source":output})).unwrap();
    let stripped = fs::read(&output).unwrap();
    addresses(&stripped);
    assert!(!stripped
        .windows(b"PriorOperator".len())
        .any(|w| w == b"PriorOperator"));
    operation(&json!({"action":"import_sidecar","source":output,"sidecar":sidecar})).unwrap();
    let imported = fs::read(&output).unwrap();
    addresses(&imported);
    assert!(!imported
        .windows(b"PriorOperator".len())
        .any(|w| w == b"PriorOperator"));
}

#[test]
fn freeform_name_variants_scrub_only_identity_items() {
    let dir = std::env::temp_dir().join(format!("movie-keys-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("keys.mp4");
    let item = |name: Vec<u8>, value: &[u8]| {
        let mut body = full(b"mean", 0, b"local");
        body.extend(name);
        body.extend(full(b"data", 1, value));
        bx(b"----", &body)
    };
    let extra = [
        item(bx(b"name", b"TOOL"), b"PrivateTool"),
        item(full(b"name", 0, b"ENCODED_BY"), b"PrivatePerson"),
        item(bx(b"name", b"CUSTOM"), b"PublicValue"),
    ]
    .concat();
    fs::write(&path, fixture(&extra)).unwrap();
    operation(&json!({"action":"write","source":path,"title":"Revised"})).unwrap();
    let edited = fs::read(&path).unwrap();
    let contains = |text: &[u8]| edited.windows(text.len()).any(|w| w == text);
    assert!(!contains(b"PrivateTool"));
    assert!(!contains(b"PrivatePerson"));
    assert!(contains(b"PublicValue"));
    addresses(&edited);
}
