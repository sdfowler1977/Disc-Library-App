// A DVD title can switch between film and video several times. The DVD
// field clock is the source of truth. Before using it on a direct read,
// match the read transcript to the selected title and its physical span.
#[derive(Default, Debug, Eq, PartialEq)]
struct DirectClock {
    confirmed: bool,
    shared_end: bool,
}
fn direct_clock(idx: &V, log: &str) -> Option<DirectClock> {
    if idx["navigation"] == true || idx["pal"] != false {
        return None;
    }
    let title = idx["title"].as_u64()?;
    let set = idx["set"].as_u64()?;
    let count = idx["chapter_count"].as_u64()?;
    let first = idx["first_sector"].as_u64()?;
    let blocks = idx["sectors"].as_u64()?;
    let last = first.checked_add(blocks.checked_sub(1)?)?;
    if !(1..=99).contains(&title) || !(1..=99).contains(&set) || count < 1 {
        return None;
    }
    let request = format!("#{title}:1-{title}:{count}' successfully opened");
    let mut spans = Vec::new();
    let mut current = None;
    let mut opened = false;
    let mut eof = false;
    for line in log.lines() {
        if let Some(v) = line.strip_prefix("dvdread debug: open VTS ") {
            let (a, b) = v.split_once(", for title ")?;
            current = Some((a.trim().parse::<u64>().ok()?, b.trim().parse::<u64>().ok()?));
        }
        if let Some(v) = line
            .strip_prefix("dvdread debug: title ")
            .filter(|s| s.contains(" vts_title "))
        {
            let words: Vec<_> = v.split_whitespace().collect();
            let num = |s: &str| {
                words
                    .get(words.iter().position(|&w| w == s)? + 1)?
                    .parse::<u64>()
                    .ok()
            };
            let (vts, n) = current.take()?;
            if eof || words.first()?.parse::<u64>().ok()? != n || num("pgn")? != 1 {
                return None;
            }
            spans.push((vts, n, num("start")?, num("end")?, num("blocks:")?));
        }
        if line.contains("dvdsimple:") && line.contains(&request) && spans.len() == 1 {
            if title!=1 && spans[0].1==1 && idx["batch"]==true {spans.clear();}
            opened = true
        }
        if opened && line.contains("EOF reached") {
            eof = true
        }
    }
    let exit_ok=if episode_cut(idx) && spans.len()==1 {
        let exit=idx["exit_sector"].as_u64()?;
        let (_,_,_,end,size)=spans[0];
        let tail=size.checked_sub(blocks)?;
        (exit>last || exit.checked_add(tail)?<=first) && (1..=256).contains(&tail) && exit.checked_add(tail-1)==Some(end)
            && spans[0]==(set,title,first,end,size)
    }else{false};
    if !eof || !exit_ok && spans.first() != Some(&(set, title, first, last, blocks)) {
        return None;
    }
    // Some discs reuse the one-second terminal cell as a separate title.
    // Only recognize that convention with exact agreement on both sectors.
    let shared_end = if let [_, (next_set, next, start, end, size)] = spans.as_slice() {
        idx["chapter_sectors"].as_array().is_some_and(|chapters| {
            chapters.len() as u64 == count
                && chapters
                    .last()
                    .and_then(V::as_u64)
                    .and_then(|s| first.checked_add(s))
                    == Some(*start)
        }) && *next_set == set
            && *next == title + 1
            && *end == last
            && *start > first
            && *start <= last
            && *size == last - start + 1
    } else {
        false
    };
    Some(DirectClock {
        confirmed: true,
        shared_end,
    })
}

fn shared_marker(evidence: &DirectClock, ms: u64, fields: u64, expected: u64, last: bool) -> bool {
    last && evidence.confirmed
        && evidence.shared_end
        && ms > 0
        && fields <= ms
        && ms - fields <= 42
        && expected >= ms
        && expected - ms <= 1100
}

fn needs_correction(field_ms: u64, nominal_ms: u64, opening: u64, timeline: &[(u64, u64)]) -> bool {
    field_ms.abs_diff(nominal_ms) > 100
        || opening > 0 && field_ms.abs_diff(nominal_ms) > 17
        || timeline.iter().any(|&(x, y)| x.abs_diff(y) > 50_000)
}

#[test]
fn direct_timing_requires_matching_read_and_end() {
    let idx = json!({"title":4,"set":3,"first_sector":11,"sectors":90,"chapter_count":3,"chapter_sectors":[0,25,80],"pal":false});
    let log="dvdread debug: open VTS 3, for title 4\ndvdread debug: title 4 vts_title 1 pgc 1 pgn 1 start 11 end 100 blocks: 90\nmain debug: dvdsimple:///D:/#4:1-4:3' successfully opened\ndvdread debug: open VTS 3, for title 5\ndvdread debug: title 5 vts_title 2 pgc 2 pgn 1 start 91 end 100 blocks: 10\nmain debug: EOF reached";
    let ev = direct_clock(&idx, log).unwrap();
    assert!(shared_marker(&ev, 81000, 80966, 82001, true));
    assert!(!shared_marker(&ev, 81000, 80966, 82001, false));
    assert!(!shared_marker(&ev, 81000, 80890, 82001, true));
    assert!(!shared_marker(&ev, 81000, 80966, 84000, true));
    for bad in [
        log.replace("EOF reached", "stopped"),
        log.replace("start 11", "start 12"),
        log.replace("4:1-4:3", "4:1-4:2"),
        log.replace("VTS 3, for title 4", "VTS 5, for title 4"),
    ] {
        assert!(direct_clock(&idx, &bad).is_none());
    }
    assert!(
        !direct_clock(&idx, &log.replace("start 91", "start 92"))
            .unwrap()
            .shared_end
    );
    assert!(
        !direct_clock(&idx, &log.replace("title 5", "title 6"))
            .unwrap()
            .shared_end
    );
}
#[test]
fn local_rate_changes_can_cancel_over_the_whole_film() {
    let gops = [(0, 0), (1_000_000, 800_000), (2_000_000, 2_000_000)];
    assert!(needs_correction(2000, 2000, 0, &gops));
    assert!(!needs_correction(
        2000,
        2000,
        0,
        &[(0, 0), (1_000_000, 999_999)]
    ));
    let mut points = vec![gops[0], gops[2]];
    refine_clock(&mut points, &gops).unwrap();
    assert!(field_clock(&points, &gops, 40.0).is_ok());
}

#[test]
fn episode_requires_requested_title_after_initial_play_all(){
 let idx=json!({"batch":true,"title":3,"set":1,"chapter_count":7,"range_start":1,"range_end":7,"cell_layout":"branched","pal":false,"exit_sector":3592094,"first_sector":1179237,"sectors":1249865,"episode_sectors":1249865});
 let log="dvdread debug: open VTS 1, for title 1\ndvdread debug: title 1 vts_title 1 pgc 1 pgn 1 start 0 end 3592093 blocks: 3592094\nmain debug: dvdsimple:///D:/#3:1-3:7' successfully opened\ndvdread debug: open VTS 1, for title 3\ndvdread debug: title 3 vts_title 3 pgc 3 pgn 1 start 1179237 end 3592120 blocks: 1249892\nmain debug: EOF reached";
 assert!(confirmed_span(&idx,log));
 for bad in [log.replace("for title 3","for title 4"),log.replace("1179237","1179238"),log.replace("3592120","3592119"),log.replace("1249892","1249891"),log.replace("EOF reached","timeout"),log.replace("3:1-3:7","3:1-3:8")]{
 assert!(!confirmed_span(&idx,&bad));}
}
