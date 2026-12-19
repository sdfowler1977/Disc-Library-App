fn exit_candidate(idx: &V, video: u64, audio: u64, cadence: Cadence) -> Option<(u64, usize)> {
    let marks = idx["start_ms"].as_array()?;
    let end = marks.last()?.as_u64()?;
    let expected = idx["expected_ms"].as_u64()?;
    let len = video.checked_sub(end)?;
    if marks.len() < 3
        || marks.len() as u64 != idx["chapter_count"].as_u64()?
        || !idx["range_start"].is_null()
        || !idx["commands"].is_null()
        || idx["cell_layout"] != "continuous"
        || audio.abs_diff(end) > 32
        || !(101..=750).contains(&video.checked_sub(audio)?)
        || !(100..=750).contains(&len)
        || !(len..=1500).contains(&expected.checked_sub(end)?)
    {
        return None;
    }
    let period = cadence.timing().2;
    let frames = (len as f64 / period).round();
    if (frames * period - len as f64).abs() > 2.0 {
        return None;
    }
    Some((end, frames as usize))
}
fn exit_matches(quiet: bool, original: &[u8], output: &[u8], frames: usize) -> bool {
    const SIZE: usize = 64 * 36;
    let black = |data: &[u8]| {
        data.len() % SIZE == 0
            && data.len() > frames * SIZE
            && data[data.len() - frames * SIZE..].iter().all(|&p| p <= 12)
    };
    quiet && black(original) && black(output)
}
#[test]
fn final_chapter_must_match_movie_and_audio() {
    let mut idx = json!({"chapter_count":3,"start_ms":[0,1100000,1374874],"expected_ms":1375875,"cell_layout":"continuous"});
    assert_eq!(
        exit_candidate(&idx, 1375341, 1374848, Cadence::Ntsc),
        Some((1374874, 14))
    );
    assert!(exit_candidate(&idx, 1375341, 1374800, Cadence::Ntsc).is_none());
    idx["chapter_count"] = 4.into();
    assert!(exit_candidate(&idx, 1375341, 1374848, Cadence::Ntsc).is_none());
    let mut tail = vec![2; 16 * 64 * 36];
    tail[0] = 130;
    let mut source = tail.clone();
    assert!(exit_matches(true, &source, &tail, 14));
    source[2 * 64 * 36] = 32;
    assert!(!exit_matches(true, &source, &tail, 14));
    assert!(!exit_matches(true, &tail, &source, 14));
    assert!(!exit_matches(false, &tail, &tail, 14));
    assert!(!exit_matches(true, &[], &tail, 14));
}
