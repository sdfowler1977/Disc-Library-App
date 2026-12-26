// Read the program durations even for unsupported titles. Ignoring those
// titles can make an extra appear to be the only movie on a disc.
fn title_runtime(vm: &[u8], a: &[u8], r: usize) -> Option<u64> {
    let get = |b: &[u8], i, n| word(b, i, n).ok();
    let tt = get(vm, r + 7, 1)?.checked_sub(1)?;
    let n = get(vm, r + 2, 2)?;
    if n == 0 || n > 999 {
        return None;
    }
    let ptt = get(a, 200, 4)? * 2048;
    let link = ptt + get(a, ptt + 8 + tt * 4, 4)?;
    let pg = get(a, 204, 4)? * 2048;
    let mut last = 0;
    let mut ms = 0;
    for i in 0..n {
        let chain = get(a, link + i * 4, 2)?;
        if chain == 0 || chain > get(a, pg, 2)? {
            return None;
        }
        if chain == last {
            continue;
        }
        last = chain;
        let c = pg + get(a, pg + 12 + (chain - 1) * 8, 4)?;
        let mut seconds = 0;
        for &b in a.get(c + 4..c + 7)? {
            if b & 15 > 9 || b >> 4 > 9 {
                return None;
            }
            seconds = seconds * 60 + bcd(b as usize);
        }
        ms += seconds as u64 * 1000 + 1000;
    }
    Some(ms)
}
fn auto_feature(all: &[serde_json::Value], unknown: Option<u64>) -> Option<i32> {
    let mut ranked: Vec<_> = all.iter().collect();
    ranked.sort_by_key(|t| std::cmp::Reverse(t["expected_ms"].as_u64().unwrap_or(0)));
    let best = *ranked.first()?;
    let len = best["expected_ms"].as_u64()?;
    if len < 2_400_000 || unknown? >= len * 2 / 3 {
        return None;
    }
    let pick = if ranked
        .get(1)
        .is_some_and(|t| t["expected_ms"].as_u64().unwrap_or(0) >= len * 2 / 3)
    {
        let wide = menu_pair(all)?;
        all.iter().find(|t| t["title"] == wide)?
    } else {
        best
    };
    if menu_pair(all).is_none() && crate::series::has_secondary_program(all, pick) {
        return None;
    }
    let marks = pick["start_ms"].as_array()?;
    let duration = pick["expected_ms"].as_u64()?;
    if marks.len() < 3
        || marks[0] != 0
        || !marks.windows(2).all(|p| {
            matches!(
        (p[0].as_u64(),p[1].as_u64()),(Some(a),Some(b)) if a<b && b<duration)
        })
        || !plausible_feature(all, pick, 0, 0)
        || pick["tracks"].as_array()?.is_empty()
        || pick["sectors"].as_u64()? < duration / 10
    {
        return None;
    }
    i32::try_from(pick["title"].as_u64()?)
        .ok()
        .filter(|n| (1..=99).contains(n))
}
fn opening(
    all: &[serde_json::Value],
    target: i32,
    t: i32,
    len: i64,
    now: i64,
    ch: i32,
    track: i32,
) -> Option<serde_json::Value> {
    if t != target {
        return None;
    }
    let base = all.iter().find(|v| v["title"] == t)?;
    if !plausible_feature(all, base, now, ch) {
        return None;
    }
    let mut idx = manual_title(all, t, len, track).ok()?;
    let stream = base["tracks"]
        .as_array()?
        .iter()
        .find(|s| s["stream"] == (track & 7))?;
    if !matches!(stream["role"].as_u64(), Some(0 | 1)) {
        return None;
    }
    idx.as_object_mut()?.remove("manual_menu");
    idx["play_ms"] = json!(now);
    idx["play_chapter"] = json!(ch);
    idx["auto_feature"] = json!(true);
    Some(idx)
}
#[test]
fn automatic_selection_requires_clear_evidence() {
    let film = json!({"expected_ms":4398227,"chapter_count":13,"start_ms":[0,248248,410110,3689719],"sectors":2060173,"wide":true,"pal":false,"title":7,"tracks":[{"stream":0,"lang":25966,"role":0}]});
    let mut other = film.clone();
    other["title"] = json!(1);
    other["expected_ms"] = json!(311778);
    let titles = [other.clone(), film.clone()];
    assert_eq!(auto_feature(&titles, Some(627293)), Some(7));
    assert_eq!(auto_feature(&titles, None), None);
    assert_eq!(auto_feature(&titles, Some(4400000)), None);
    assert_eq!(auto_feature(&titles[..1], Some(0)), None);
    let ok = opening(&titles, 7, 7, 4393833, 1800, 0, 48512).unwrap();
    assert_eq!(ok["language"], "eng");
    assert!(ok["manual_menu"].is_null());
    for (t, ms, now, ch, a) in [
        (1, 311778, 100, 0, 48512),
        (7, 311778, 100, 0, 48512),
        (7, 4393833, 20000, 0, 48512),
        (7, 4393833, 1000, 4, 48512),
        (7, 4393833, 1000, 0, -1),
    ] {
        assert!(opening(&titles, 7, t, ms, now, ch, a).is_none());
    }
    other["expected_ms"] = json!(4398227);
    assert_eq!(auto_feature(&[film.clone(), other.clone()], Some(0)), None);
    other["wide"] = json!(false);
    assert_eq!(
        auto_feature(&[other.clone(), film.clone()], Some(0)),
        Some(7)
    );
    other["start_ms"] = json!([0, 400000, 410110, 3689719]);
    assert_eq!(auto_feature(&[other, film], Some(0)), None);
}

// Consult only the app's local completion receipts. A title button or a
// partially read file alone is never training evidence for a later insertion.
fn verified_choice(
    all: &[serde_json::Value],
    key: &str,
    proof: &serde_json::Value,
) -> Option<(i32, i32)> {
    let v = &proof["queen"]["selection"];
    if !confirmed_title(all, v, key)
        || proof["frames"].as_u64()? == 0
        || proof["bytes"].as_u64()? == 0
        || proof["chapters"].as_u64()? < 3
        || proof["video_ms"]
            .as_u64()?
            .abs_diff(v["expected_ms"].as_u64()?)
            > 15000
        || v["expected_ms"].as_u64()? < 1_200_000
        || v["start_ms"].as_array()?.len() < 3
    {
        return None;
    }
    let sha = proof["audio_hash"].as_str()?.strip_prefix("SHA256=")?;
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let target = i32::try_from(v["title"].as_i64()?).ok()?;
    let track = i32::try_from(v["audio_id"].as_i64()?).ok()?;
    let base = all.iter().find(|t| t["title"] == target)?;
    if ![
        "chapter_sectors",
        "angle_path",
        "commands",
        "cell_ends",
        "program_cells",
    ]
    .iter()
    .all(|&k| v[k] == base[k])
    {
        return None;
    }
    if !base["tracks"]
        .as_array()?
        .iter()
        .any(|t| t["stream"] == (track & 7) && matches!(t["role"].as_u64(), Some(0 | 1)))
    {
        return None;
    }
    if track < 0 || !(128..=135).contains(&(track & 255)) {
        return None;
    }
    Some((target, track))
}
fn prior_choice(all: &[serde_json::Value], key: &str) -> Option<(i32, i32)> {
    if key.is_empty() {
        return None;
    }
    let mut saved = None;
    for entry in fs::read_dir(crate::queue::home().join("cache"))
        .ok()?
        .flatten()
    {
        if !entry.file_type().is_ok_and(|t| t.is_dir()) {
            continue;
        }
        let dir = entry.path();
        let Ok(job) = fs::read_to_string(dir.join("job")) else {
            continue;
        };
        if job.lines().nth(5) != Some("Saved") || job.lines().nth(10) != Some(key) {
            continue;
        }
        let Ok(data) = fs::read(dir.join("queen-proof.json")) else {
            continue;
        };
        let Ok(proof) = serde_json::from_slice(&data) else {
            continue;
        };
        if let Some(choice) = verified_choice(all, key, &proof) {
            if saved.is_some_and(|s| s != choice) {
                return None;
            }
            saved = Some(choice);
        }
    }
    saved
}
#[test]
fn memory_requires_verified_matching_disc_and_layout() {
    let film = json!({"title":49,"set":2,"chapter_count":4,"start_ms":[0,1200000,2399000],"expected_ms":3600000,
        "first_sector":128,"sectors":1800000,"wide":true,"pal":false,"tracks":[{"stream":0,"role":1,"lang":25966}],"chapter_sectors":[0,500000,1050000]});
    let mut choice = film.clone();
    choice["identity"] = json!("disc-a");
    choice["audio_id"] = json!(48512);
    let mut proof = json!({"queen":{"selection":choice},"frames":86200,"bytes":4210000000u64,"video_ms":3599900,
        "chapters":3,"audio_hash":format!("SHA256={}","e".repeat(64))});
    let all = &[film];
    assert_eq!(verified_choice(all, "disc-a", &proof), Some((49, 48512)));
    assert_eq!(verified_choice(all, "disc-b", &proof), None);
    proof["queen"]["selection"]["chapter_sectors"][1] = json!(600000);
    assert_eq!(verified_choice(all, "disc-a", &proof), None);
    proof["queen"]["selection"]["chapter_sectors"][1] = json!(500000);
    proof["audio_hash"] = json!("");
    assert_eq!(verified_choice(all, "disc-a", &proof), None);
}

// Use the disc index when title, chapter and cell maps agree. A recorded
// manual choice takes precedence over heuristics. Incomplete or branching
// layouts stay on the normal navigation path.
pub(crate) fn indexed_movie(
    all: &[serde_json::Value],
    unknown: Option<u64>,
    key: &str,
) -> Option<serde_json::Value> {
    if key.is_empty() {
        return None;
    }
    let prior = prior_choice(all, key);
    let mapped = mapped_feature(all, unknown);
    let target = prior
        .map(|x| x.0)
        .or(mapped)
        .or_else(|| auto_feature(all, unknown))?;
    let v = all.iter().find(|v| v["title"] == target)?;
    if v["cell_layout"] != "continuous"
        || !v["commands"].is_null()
        || !v["angle_path"].is_null()
        || v["duplicate_cells"] == true
    {
        return None;
    }
    let count = v["chapter_count"].as_u64()? as usize;
    if v["sectors"].as_u64()? < v["expected_ms"].as_u64()? / 10
        || !crate::series::full_chapter_map(v)
    {
        return None;
    }
    let mut idx = batch_selection(v, 1, count).ok()?;
    if let Some((_, audio)) = prior {
        if idx["audio_id"] != audio {
            return None;
        }
        idx["prior_feature"] = json!(true)
    }
    if mapped == Some(target) {
        idx["mapped_feature"] = json!(true)
    }
    idx["identity"] = json!(key);
    idx["auto_feature"] = json!(true);
    Some(idx)
}
pub(crate) fn fallback_plan(d: &crate::disc::Drive) -> Option<serde_json::Value> {
    let (all, unknown) = title_inventory(&d.root).ok()?;
    let mut plan = crate::series::plan(&d.label, &all, unknown, true)?;
    let rows = plan["items"].as_array_mut()?;
    let mut total = 0;
    for row in rows.iter_mut() {
        let ms = row["source"]["expected_ms"].as_u64()?;
        row["enabled"] = json!(false);
        if ms >= 900000 {
            total += 1;
        }
    }
    if total == 0 || total > 12 {
        return None;
    }
    rows.sort_by_key(|v| std::cmp::Reverse(v["source"]["expected_ms"].as_u64().unwrap_or(0)));
    if total == 1 {
        rows[0]["enabled"] = json!(true);
        rows[0]["name"] = json!(crate::queue::lookup(&d.label));
    }
    Some(plan)
}
