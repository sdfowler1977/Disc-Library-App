pub(crate) fn batch_selection(
    base: &serde_json::Value,
    a: usize,
    b: usize,
) -> R<serde_json::Value> {
    let track = base["tracks"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|x| matches!(x["role"].as_u64(), Some(0 | 1)))
        .min_by_key(|x| (x["lang"] != 25966, x["stream"].as_u64()))
        .ok_or("No main Dolby audio track")?;
    let stream = track["stream"]
        .as_u64()
        .filter(|n| *n <= 7)
        .ok_or("Invalid audio track")?;
    let mut v = select(
        std::slice::from_ref(base),
        base["title"].as_u64().ok_or("Title number")? as usize,
        48512 + stream as i32,
    )?;
    v["batch"] = json!(true);
    let count = base["chapter_count"]
        .as_u64()
        .ok_or("Missing chapter count")? as usize;
    if a == 0 || a > b || b > count {
        return Err("Invalid chapter range".into());
    }
    if (a, b) == (1, count) {
        return Ok(v);
    }
    if !base["commands"].is_null()
        || !base["angle_path"].is_null()
        || base["cell_layout"] == "branched"
            && !(a == 1
                && b + 1 == count
                && base["exit_sector"].is_u64()
                && base["episode_sectors"] == base["chapter_sectors"][b])
    {
        return Err("Multi-angle or branched titles need individual programs.".into());
    }
    for (field, total) in [("start_ms", "expected_ms"), ("chapter_sectors", "sectors")] {
        let data = base[field].as_array().ok_or("Missing chapter map")?;
        let at = |i: usize| {
            data.get(i)
                .and_then(|x| x.as_u64())
                .ok_or("Incomplete chapter boundaries")
        };
        let start = at(a - 1)?;
        let end = if b == count {
            base[total].as_u64().ok_or("No duration")?
        } else {
            at(b)?
        };
        if start >= end {
            return Err("Empty chapter".into());
        }
        let marks = (a - 1..b.min(data.len()))
            .map(|i| at(i)?.checked_sub(start).ok_or("Invalid chapter sequence"))
            .collect::<Result<Vec<_>, _>>()?;
        if field == "chapter_sectors" {
            v["first_sector"] = json!(base["first_sector"]
                .as_u64()
                .ok_or("No start sector")?
                .checked_add(start)
                .ok_or("Sector overflow")?)
        }
        v[field] = json!(marks);
        v[total] = json!(end - start);
    }
    if a == 1
        && b + 1 == count
        && base["cell_layout"] == "continuous"
        && base["start_ms"][b].is_u64()
        && base["ordered_cells"]
            .as_array()
            .and_then(|c| c.last())
            .is_some_and(|tail| {
                tail[0]
                    == base["first_sector"].as_u64().unwrap_or_default()
                        + v["sectors"].as_u64().unwrap_or_default()
                    && tail[1]
                        .as_u64()
                        .and_then(|end| end.checked_sub(tail[0].as_u64()?))
                        .is_some_and(|n| n < 256)
            })
        && base["expected_ms"]
            .as_u64()
            .and_then(|m| m.checked_sub(v["expected_ms"].as_u64()?))
            .is_some_and(|n| n <= 2000)
    {
        v["exit_sector"] = base["ordered_cells"].as_array().unwrap().last().unwrap()[0].clone();
        v["episode_sectors"] = v["sectors"].clone();
    }
    v["chapter_count"] = json!(b - a + 1);
    v["range_start"] = json!(a);
    v["range_end"] = json!(b);
    Ok(v)
}
fn recheck_batch(
    all: &[serde_json::Value],
    v: &serde_json::Value,
    key: &str,
) -> R<serde_json::Value> {
    let base = all
        .iter()
        .find(|t| t["title"] == v["title"])
        .ok_or("Selected program unavailable")?;
    let mut fresh = batch_selection(
        base,
        v["range_start"].as_u64().unwrap_or(1) as usize,
        v["range_end"]
            .as_u64()
            .or(base["chapter_count"].as_u64())
            .unwrap_or(0) as usize,
    )?;
    if key.is_empty()
        || v["identity"] != key
        || fresh
            .as_object()
            .unwrap()
            .iter()
            .any(|(k, value)| !(k == "audio_channels" && v[k].is_null()) && v[k] != *value)
    {
        return Err("DVD or program changed. Reinsert the original disc.".into());
    }
    if v["retry_navigation"] == true && v["range_start"].is_null() {
        fresh["retry_navigation"] = json!(true)
    }
    fresh["identity"] = json!(key);
    Ok(fresh)
}

// The IFO map gives exact offsets within the full title. Slice its ordered
// VOB spans, including when one chapter crosses a VOB file boundary.
pub(crate) fn direct_program(
    root: &Path,
    job: &Path,
    idx: &serde_json::Value,
    key: &str,
) -> R<u64> {
    let all = titles(root)?;
    let checked = recheck_batch(&all, idx, key)?;
    if checked["navigation"] == true || checked["retry_navigation"] == true {
        return Err("Requires navigation".into());
    }
    let mut base = all
        .into_iter()
        .find(|x| x["title"] == checked["title"])
        .ok_or("Missing source title")?;
    base["identity"] = json!(key);
    let source = sector_title(root, &base, key)?;
    let skip = checked["first_sector"]
        .as_u64()
        .ok_or("No sector")?
        .checked_sub(base["first_sector"].as_u64().ok_or("No source sector")?)
        .ok_or("Invalid sector")?
        * 2048;
    let total = checked["sectors"].as_u64().ok_or("No size")? * 2048;
    // Audio is interleaved and may cross a video chapter boundary.
    // Keep a bounded margin within this same ordered title on each side.
    let stage_span = |mut skip: u64, total: u64, name: &str| -> R<crate::disc::SectorRepair> {
        let mut source = source.clone();
        let mut need = total;
        let mut spans = vec![];
        for mut span in source.parts {
            if skip >= span.bytes {
                skip -= span.bytes;
                continue;
            }
            span.start += skip;
            span.bytes = need.min(span.bytes - skip);
            skip = 0;
            need -= span.bytes;
            spans.push(span);
            if need == 0 {
                break;
            }
        }
        if need != 0 || total == 0 {
            return Err("Incomplete program span".into());
        }
        source.parts = spans;
        crate::disc::stage_checked(&source, &job.join(name), |_, _| Ok(()))
    };
    let margin = 2 * 1024 * 1024;
    let prefix = skip.min(margin);
    let suffix = source.len().saturating_sub(skip + total).min(margin);
    if prefix > 0 {
        stage_span(skip - prefix, prefix, "program-prefix.mpg")?;
    }
    let repair = stage_span(skip, total, "program.tmp")?;
    if suffix > 0 {
        stage_span(skip + total, suffix, "program-suffix.mpg")?;
    }
    let tmp = job.join("program.tmp");
    let hash = crate::net::digest(&tmp)?;
    crate::queue::publish(&tmp, &job.join("feature.mpg"))?;
    if repair.repaired > 0 || !repair.damaged.is_empty() {
        eprintln!(
            "DVD sector check: {} damaged sector(s) re-read cleanly, {} unreadable",
            repair.repaired,
            repair.damaged.len()
        );
    }
    crate::queue::save(
        &job.join("sectors.json"),
        &json!({"selection":idx,"bytes":total,"sha256":hash,"missing":[],
            "repaired_sectors":repair.repaired,"damaged_sectors":repair.damaged}).to_string(),
    )?;
    check_reader(job)?;
    Ok(total)
}

/// Repair a finished sector-map read in place before it is encoded.
///
/// Every DVD-Video sector is an MPEG-2 pack. Drives sometimes return a
/// zero-filled or garbage block for a marginal area without reporting an
/// error, and the OS file cache then keeps serving that bad copy. This scan
/// finds every sector of the staged program that is not a valid pack and
/// re-reads it uncached from the original disc. Repaired sectors are written
/// back and the sector receipt is re-sealed with the new digest. Returns
/// (repaired, still damaged).
pub(crate) fn repair_program_sectors(root: &Path, job: &Path, key: &str) -> R<(u64, u64)> {
    use std::io::{Read, Seek, SeekFrom, Write};
    const SECTOR: usize = 2048;
    let receipt: serde_json::Value = serde_json::from_slice(&fs::read(job.join("sectors.json")).msg()?)
        .map_err(|e| e.to_string())?;
    let idx: serde_json::Value = serde_json::from_slice(&fs::read(job.join("selection.json")).msg()?)
        .map_err(|e| e.to_string())?;
    if receipt["selection"] != idx || idx["navigation"] == true {
        return Ok((0, 0));
    }
    // A repair interrupted after rewriting sectors but before re-sealing the
    // receipt leaves this marker; the next pass always re-seals.
    let interrupted = receipt["repair_pending"].as_u64().unwrap_or(0);
    let path = job.join("feature.mpg");
    let mut file = fs::OpenOptions::new().read(true).write(true).open(&path).msg()?;
    let bytes = file.metadata().msg()?.len();
    if bytes % SECTOR as u64 != 0 || receipt["bytes"] != bytes {
        return Ok((0, 0));
    }
    // Find the invalid sectors first; a clean read never touches the disc.
    let mut bad = Vec::new();
    let mut buf = vec![0u8; 512 * SECTOR];
    let mut at = 0u64;
    while at < bytes {
        let n = (bytes - at).min(buf.len() as u64) as usize;
        file.read_exact(&mut buf[..n]).msg()?;
        for (i, sector) in buf[..n].chunks_exact(SECTOR).enumerate() {
            if !crate::disc::dvd_pack_valid(sector) {
                bad.push(at / SECTOR as u64 + i as u64);
            }
        }
        at += n as u64;
    }
    let reseal = |path: &Path, repaired: u64| -> R<()> {
        let hash = crate::net::digest(path)?;
        let mut sealed = receipt.clone();
        if let Some(map) = sealed.as_object_mut() {
            map.remove("repair_pending");
        }
        sealed["sha256"] = json!(hash);
        sealed["repaired_sectors"] =
            json!(receipt["repaired_sectors"].as_u64().unwrap_or(0) + repaired);
        crate::queue::save(&job.join("sectors.json"), &sealed.to_string())
    };
    if bad.is_empty() {
        if interrupted > 0 {
            drop(file);
            reseal(&path, interrupted)?;
            return Ok((interrupted, 0));
        }
        return Ok((0, 0));
    }
    let all = titles(root)?;
    let checked = recheck_batch(&all, &idx, key)?;
    let mut base = all
        .into_iter()
        .find(|x| x["title"] == checked["title"])
        .ok_or("Missing source title")?;
    base["identity"] = json!(key);
    let source = sector_title(root, &base, key)?;
    let skip = checked["first_sector"]
        .as_u64()
        .ok_or("No sector")?
        .checked_sub(base["first_sector"].as_u64().ok_or("No source sector")?)
        .ok_or("Invalid sector")?
        * SECTOR as u64;
    let locate = |logical: u64| -> Option<(std::path::PathBuf, u64)> {
        let mut left = logical;
        for part in &source.parts {
            if left < part.bytes {
                return Some((part.path.clone(), part.start + left));
            }
            left -= part.bytes;
        }
        None
    };
    let deadline = Instant::now() + Duration::from_secs(600);
    let mut repaired = 0u64;
    let mut sector = [0u8; SECTOR];
    let mut marked = false;
    for &index in &bad {
        let offset = index * SECTOR as u64;
        let attempts = if Instant::now() < deadline { 8 } else { 1 };
        let Some((file_path, file_offset)) = locate(skip + offset) else {
            continue;
        };
        if crate::disc::reread_dvd_sector(&file_path, file_offset, &mut sector, attempts) {
            if !marked {
                let mut pending = receipt.clone();
                pending["repair_pending"] = json!(interrupted + bad.len() as u64);
                crate::queue::save(&job.join("sectors.json"), &pending.to_string())?;
                marked = true;
            }
            file.seek(SeekFrom::Start(offset)).msg()?;
            file.write_all(&sector).msg()?;
            repaired += 1;
        }
    }
    if repaired > 0 || interrupted > 0 {
        file.sync_all().msg()?;
        drop(file);
        reseal(&path, repaired + interrupted)?;
    }
    Ok((repaired + interrupted, bad.len() as u64 - repaired))
}
#[cfg(test)]
#[test]
#[ignore]
fn series_library_dvd_reader_ranges() {
    let fixture = std::path::PathBuf::from(std::env::var_os("DISC_EPISODE_FIXTURE").unwrap());
    for (root, limits, fpc) in [
        (
            fixture.clone(),
            [0usize, 855, 1646, 2448, 3303, 4094, 4896],
            100u64,
        ),
        (
            fixture.with_file_name("sampler30"),
            [0usize, 856, 1648, 2449, 3305, 4097, 4898],
            120u64,
        ),
    ] {
        let original = fs::read(root.join("VIDEO_TS/VTS_01_1.VOB")).unwrap();
        let all = titles(&root).unwrap();
        assert_eq!(all.len(), 2);
        let lab = crate::queue::home().join(format!("programs-{fpc}"));
        for (title, a, b) in [
            (1usize, 1usize, 3usize),
            (2, 1, 3),
            (2, 2, 2),
            (1, 2, 3),
            (1, 1, 1),
            (1, 2, 2),
            (1, 3, 3),
        ] {
            let mut selected = batch_selection(&all[title - 1], a, b).unwrap();
            selected["identity"] = json!("sampler");
            let picked = recheck_batch(&all, &selected, "sampler").unwrap();
            assert!(recheck_batch(&all, &selected, "other").is_err());
            assert_eq!(selected, picked);
            let dir = lab.join(format!("title-{title}-{a}-{b}"));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("selection.json"), selected.to_string()).unwrap();
            let bytes = direct_program(&root, &dir, &selected, "sampler").unwrap();
            let first = limits[(title - 1) * 3 + a - 1] * 2048;
            let end = limits[(title - 1) * 3 + b] * 2048;
            assert_eq!(bytes as usize, end - first);
            assert!(fs::read(dir.join("feature.mpg")).unwrap() == original[first..end]);
            crate::queue::verify_sector_bytes(&dir).unwrap();
            fs::write(dir.join("complete"), bytes.to_string()).unwrap();
            assert_eq!(complete_read(&dir).unwrap(), bytes);
            let (frames, duration) = crate::planner::audit_program(&dir, &selected).unwrap();
            eprintln!(
                "DVD program {title} chapters {a}–{b}, measured {duration} ms, {frames} pictures"
            );
            assert_eq!(frames, fpc * (b - a + 1) as u64);
            assert_eq!(duration, selected["expected_ms"].as_u64().unwrap());
        }
        // Adjacent cuts must reproduce the original track byte for byte,
        // including the final chapter where the prefix is only partial.
        let ff = std::env::var_os("DISC_FFMPEG").unwrap();
        let output = std::process::Command::new(ff)
            .current_dir(&lab)
            .args([
                "-nostdin",
                "-v",
                "error",
                "-i",
                "title-1-1-3/feature.mpg",
                "-map",
                "0:i:0x80",
                "-c:a",
                "copy",
                "-f",
                "ac3",
                "pipe:1",
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        let joined = (1..=3)
            .flat_map(|n| fs::read(lab.join(format!("title-1-{n}-{n}/program.ac3"))).unwrap())
            .collect::<Vec<_>>();
        assert!(
            !joined.is_empty() && joined == output.stdout,
            "Dolby frame lost or repeated at a cut"
        );
        assert!(joined[96000..] == fs::read(lab.join("title-1-2-3/program.ac3")).unwrap());
    }
}
