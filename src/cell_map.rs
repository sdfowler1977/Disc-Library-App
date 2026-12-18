// Multiple entries can describe the same feature, even with identical clocks.
// Cross-check every program cell against the independent VTS address table.
// An unavailable table is unknown, never evidence against a competing movie.
fn cell_layout(a: &[u8], c: usize, table: usize, count: usize) -> Option<&'static str> {
    use std::collections::BTreeMap;
    let get = |p, n| word(a, p, n).ok();
    let ad = get(224, 4)?.checked_mul(2048)?;
    let off = get(c + 234, 2)?;
    if ad == 0 || off == 0 || count == 0 {
        return None;
    }
    let pos = c + off;
    let size = get(ad + 4, 4)? + 1;
    if size < 20 || (size - 8) % 12 != 0 || ad + size > a.len() {
        return None;
    }
    let mut ranges = BTreeMap::new();
    for i in (ad + 8..ad + size).step_by(12) {
        let key = (get(i, 2)?, get(i + 2, 1)?);
        let bounds = (get(i + 4, 4)?, get(i + 8, 4)?);
        if bounds.1 < bounds.0 || ranges.insert(key, bounds).is_some() {
            return None;
        }
    }
    let mut end = None;
    let mut seq = true;
    for i in 0..count {
        let p = pos + i * 4;
        let key = (get(p, 2)?, get(p + 3, 1)?);
        let k = table + i * 24;
        let pair = (get(k + 8, 4)?, get(k + 20, 4)?);
        if ranges.get(&key)? != &pair {
            return Some("mismatch");
        }
        if end.is_some_and(|last| last + 1 != pair.0) {
            seq = false;
        }
        end = Some(pair.1);
    }
    Some(if seq { "continuous" } else { "branched" })
}
// Only resolve a crowded title list when one complete route remains.
// Preserve genuine branches and alternate editions unless the other
// entries actually contradict the DVD map or repeat the same scenes.
fn mapped_feature(all: &[serde_json::Value], unknown: Option<u64>) -> Option<i32> {
    let mut consistent = Vec::new();
    let mut conflicts = 0;
    for v in all {
        if v["expected_ms"].as_u64()? < 1_200_000 {
            consistent.push(v.clone());
            continue;
        }
        match v["cell_layout"].as_str()? {
            "continuous" => consistent.push(v.clone()),
            "mismatch" => conflicts += 1,
            "branched" if v["duplicate_cells"] == true => conflicts += 1,
            _ => return None,
        }
    }
    if conflicts < 2 {
        return None;
    }
    let target = auto_feature(&consistent, unknown)?;
    let chosen = consistent.iter().find(|v| v["title"] == target)?;
    let duration = chosen["expected_ms"].as_u64()?;
    if all
        .iter()
        .filter(|v| {
            v["cell_layout"] == "mismatch"
                && v["start_ms"] == chosen["start_ms"]
                && v["expected_ms"] == duration
        })
        .count()
        < 2
    {
        return None;
    }
    Some(target)
}
#[test]
fn cell_map_rejects_wrong_range_and_keeps_unknowns() {
    let mut a = vec![0u8; 2200];
    a[227] = 1;
    a[235] = 240;
    a[2055] = 31;
    for i in 0..2 {
        a[240 + i * 4 + 1] = 1;
        a[240 + i * 4 + 3] = 1 + i as u8;
        a[2056 + i * 12 + 1] = 1;
        a[2056 + i * 12 + 2] = 1 + i as u8;
        a[2056 + i * 12 + 7] = 10 * i as u8;
        a[2056 + i * 12 + 11] = 10 * i as u8 + 9;
        a[300 + i * 24 + 11] = 10 * i as u8;
        a[300 + i * 24 + 23] = 10 * i as u8 + 9;
    }
    assert_eq!(cell_layout(&a, 0, 300, 2), Some("continuous"));
    a[323] = 8;
    assert_eq!(cell_layout(&a, 0, 300, 2), Some("mismatch"));
    assert_eq!(cell_layout(&a[..2060], 0, 300, 2), None);
}
#[test]
fn choose_only_unambiguous_supported_cell_path() {
    let m = json!({"title":4,"expected_ms":5500000,"chapter_count":3,"start_ms":[0,100000,600000],"tracks":[{}],"sectors":2400000,"cell_layout":"continuous"});
    let mut a = m.clone();
    a["title"] = json!(1);
    a["cell_layout"] = json!("mismatch");
    let mut b = a.clone();
    b["title"] = json!(2);
    let mut c = m.clone();
    c["title"] = json!(3);
    c["expected_ms"] = json!(7300000);
    c["cell_layout"] = json!("branched");
    c["duplicate_cells"] = json!(true);
    let mut list = vec![a, b, c, m];
    assert_eq!(mapped_feature(&list, Some(0)), Some(4));
    assert_eq!(mapped_feature(&list, None), None);
    list[2]["duplicate_cells"] = json!(false);
    assert_eq!(mapped_feature(&list, Some(0)), None);
    list[2]["cell_layout"] = json!("continuous");
    assert_eq!(mapped_feature(&list, Some(0)), None);
    list[2]["cell_layout"] = serde_json::Value::Null;
    assert_eq!(mapped_feature(&list, Some(0)), None);
}

// Some discs branch out of the final movie cell instead of playing
// the sub-second end marker. The player announces a new set and then
// closes, without opening a cell or emitting a new stream from that set.
fn terminal_exit<'a>(idx: &serde_json::Value, log: &'a str) -> Option<(&'a str, u64)> {
    let (main, tail) = log.rsplit_once("dvdnav debug: DVDNAV_VTS_CHANGE")?;
    let cells = idx["cell_ends"].as_array()?;
    let count = cells.len();
    let programs = idx["program_cells"].as_array()?;
    let marks = idx["start_ms"].as_array()?;
    let sectors = idx["chapter_sectors"].as_array()?;
    let commands = idx["commands"].as_array()?;
    if idx["navigation"] != true
        || idx["cell_layout"] != "continuous"
        || count < 4
        || commands.len() != count
        || programs.len() != marks.len() + 1
        || marks.len() < 3
        || sectors.len() != programs.len()
        || idx["chapter_count"] != programs.len()
        || programs[0] != 1
        || programs.last()? != count
        || commands[count - 2].as_u64()? == 0
        || idx["expected_ms"] != cells[count - 1]
        || idx["angle_path"].is_array()
        || !tail.contains("main debug: EOF reached")
        || !tail.contains("main debug: removing module \"dvdnav\"")
        || tail.contains("adding a new sout input")
        || tail.contains("successfully opened")
        || tail.contains("DVDNAV_CELL_CHANGE")
        || reader_status(log).is_err()
    {
        return None;
    }
    let end = cells[count - 2].as_u64()?;
    let marker = cells[count - 1].as_u64()?.checked_sub(end)?;
    let next = sectors.last()?.as_u64()?;
    if !(1..=1000).contains(&marker) || next >= idx["sectors"].as_u64()? || next == 0 {
        return None;
    }
    fn values(s: &str, tag: &str) -> Option<Vec<u64>> {
        s.lines()
            .filter(|l| l.starts_with("dvdnav "))
            .filter_map(|l| l.split_once(tag))
            .map(|(_, v)| v.trim().parse().ok())
            .collect()
    }
    let set = values(tail, "- vtsN=")?;
    if set.len() != 1
        || !(1..=99).contains(&set[0])
        || idx["set"] == set[0]
        || values(tail, "- domain=")? != [2]
        || tail.contains("- cellN=")
        || tail.contains("- pgN=")
        || tail.contains("dvdnav error:")
        || values(main, "- vtsN=")? != [idx["set"].as_u64()?]
        || values(main, "- domain=")? != [2]
    {
        return None;
    }
    let starts = programs
        .iter()
        .map(|n| n.as_u64())
        .collect::<Option<Vec<_>>>()?;
    if starts.windows(2).any(|v| v[1] <= v[0]) {
        return None;
    }
    let lengths = values(main, "- cell_length=")?;
    let played = values(main, "- cellN=")?;
    let chapters = values(main, "- pgN=")?;
    if [lengths.len(), played.len(), chapters.len()]
        .iter()
        .any(|&n| n != count - 1)
        || lengths.windows(2).any(|v| v[1] <= v[0])
    {
        return None;
    }
    for i in 0..count - 1 {
        if played[i] != i as u64 + 1
            || chapters[i] != starts.partition_point(|&p| p <= played[i]) as u64
        {
            return None;
        }
    }
    let first = idx["first_sector"].as_u64()?;
    for (i, &p) in starts.iter().enumerate().skip(1) {
        if lengths.get(p as usize - 2).copied() != Some(first.checked_add(sectors[i].as_u64()?)?) {
            return None;
        }
    }
    Some((main, end))
}

#[test]
fn set_change_only_after_complete_movie() {
    let idx = json!({"navigation":true,"cell_layout":"continuous","cell_ends":[10000,20000,30000,30500],
        "set":4,"title":6,"chapter_count":4,"start_ms":[0,10000,20000],"expected_ms":30500,
        "program_cells":[1,2,3,4],"commands":[0,0,1,0],"chapter_sectors":[0,100,200,300],
        "first_sector":5,"sectors":312});
    let mut s=String::from("main debug: dvd:///D:/#6:1-6:4' successfully opened\ndvdnav debug: - vtsN=4\ndvdnav debug: - domain=2\n");
    for i in 1..=3 {
        s += &format!(
            "dvdnav debug: - cellN={i}\ndvdnav debug: - pgN={i}\ndvdnav debug: - cell_length={}\n",
            5 + i * 100
        );
    }
    s+="dvdnav debug: DVDNAV_VTS_CHANGE\ndvdnav debug: - vtsN=7\ndvdnav debug: - domain=2\nmain debug: EOF reached\nmain debug: removing module \"dvdnav\"\n";
    assert_eq!(navigation_timeline(&idx, &s).unwrap()["expected_ms"], 30000);
    for bad in [
        "- cellN=1",
        "- pgN=1",
        "DVDNAV_CELL_CHANGE",
        "dvdnav error: fault",
        "adding a new sout input",
        "dvdread error: read failed",
    ] {
        assert!(navigation_timeline(&idx, &format!("{s}dvdnav debug: {bad}\n")).is_err());
    }
    for bad in [
        "EOF reached",
        "cell_length=305",
        "cellN=2",
        "pgN=2",
        "cell_length=105",
        "domain=2",
    ] {
        assert!(navigation_timeline(&idx, &s.replace(bad, "missing")).is_err());
    }
}

// Some discs (including multi-angle features such as Book of Life and titles
// whose final cell jumps to a post-feature menu VTS) finish all feature chapters
// and then emit a trailing DVDNAV_VTS_CHANGE right before EOF with no new cells
// or streams opened in that VTS. Strip only that verified post-feature tail.
fn trailing_vts_exit<'a>(idx: &serde_json::Value, log: &'a str) -> Option<(&'a str, Option<u64>)> {
    if idx["navigation"] != true {
        return None;
    }
    let (main, tail) = log.rsplit_once("dvdnav debug: DVDNAV_VTS_CHANGE")?;
    if !tail.contains("main debug: EOF reached")
        || !tail.contains("main debug: removing module \"dvdnav\"")
        || tail.contains("adding a new sout input")
        || tail.contains("successfully opened")
        || tail.contains("DVDNAV_CELL_CHANGE")
        || tail.contains("- cellN=")
        || tail.contains("- pgN=")
        || tail.contains("dvdnav error:")
        || reader_status(log).is_err()
    {
        return None;
    }
    fn values(s: &str, tag: &str) -> Option<Vec<u64>> {
        s.lines()
            .filter(|l| l.starts_with("dvdnav "))
            .filter_map(|l| l.split_once(tag))
            .map(|(_, v)| v.trim().parse().ok())
            .collect()
    }
    let tail_vts = values(tail, "- vtsN=")?;
    let expected_vts = idx["set"].as_u64()?;
    if tail_vts.len() != 1
        || !(1..=99).contains(&tail_vts[0])
        || tail_vts[0] == expected_vts
        || values(tail, "- domain=")? != [2]
    {
        return None;
    }
    let main_vts = values(main, "- vtsN=")?;
    if main_vts.is_empty() || main_vts.iter().any(|&v| v != expected_vts) {
        return None;
    }
    let main_domains = values(main, "- domain=")?;
    if main_domains.is_empty() || main_domains.iter().any(|&d| d != 2) {
        return None;
    }
    let chapters = values(main, "- pgN=")?;
    let last_pg = *chapters.last()?;
    let chapter_count = idx["chapter_count"].as_u64()?;
    if last_pg >= chapter_count {
        return Some((main, None));
    }
    None
}

#[test]
fn trailing_vts_change_after_complete_multi_angle_feature_recovers() {
    let idx = json!({
        "navigation": true,
        "set": 2,
        "title": 2,
        "chapter_count": 3,
        "start_ms": [0, 10000, 20000],
        "expected_ms": 30000,
        "angle_count": 3,
        "angle_path": [1, 2, 5]
    });
    let log = "\
main debug: dvd:///D:/#2:1-2:3' successfully opened
dvdnav debug: DVDNAV_VTS_CHANGE
dvdnav debug:      - vtsN=2
dvdnav debug:      - domain=2
dvdnav debug: DVDNAV_CELL_CHANGE
dvdnav debug:      - cellN=1
dvdnav debug:      - pgN=1
dvdnav debug: DVDNAV_CELL_CHANGE
dvdnav debug:      - cellN=2
dvdnav debug:      - pgN=2
dvdnav debug: DVDNAV_CELL_CHANGE
dvdnav debug:      - cellN=5
dvdnav debug:      - pgN=3
dvdnav debug: DVDNAV_VTS_CHANGE
dvdnav debug:      - vtsN=5
dvdnav debug:      - domain=2
main debug: EOF reached
main debug: removing module \"dvdnav\"
";
    let res = navigation_timeline(&idx, log).unwrap();
    assert_eq!(res["terminal_exit"], true);
    assert_eq!(res["expected_ms"], 30000);
    let mid_movie = "\
main debug: dvd:///D:/#2:1-2:3' successfully opened
dvdnav debug: DVDNAV_VTS_CHANGE
dvdnav debug:      - vtsN=2
dvdnav debug:      - domain=2
dvdnav debug: DVDNAV_CELL_CHANGE
dvdnav debug:      - cellN=1
dvdnav debug:      - pgN=1
dvdnav debug: DVDNAV_VTS_CHANGE
dvdnav debug:      - vtsN=5
dvdnav debug:      - domain=2
main debug: EOF reached
main debug: removing module \"dvdnav\"
";
    assert!(navigation_timeline(&idx, mid_movie).is_err());
}
