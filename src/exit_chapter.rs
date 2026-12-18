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
fn exit_matches(pcm: &[u8], original: &[u8], output: &[u8], frames: usize) -> bool {
    const SIZE: usize = 64 * 36;
    // Exactly 600 ms of 48 kHz signed 16-bit audio, all channels.
    const MONO: usize = 28800 * 2;
    let channels = pcm.len() / MONO;
    if !(1..=6).contains(&channels) || pcm.len() % MONO != 0 || !(3..=23).contains(&frames) {
        return false;
    }
    let last = &pcm[pcm.len() - channels * 4608 * 2..];
    let black = |data: &[u8]| {
        data.len() % SIZE == 0
            && data.len() > frames * SIZE
            && data[data.len() - frames * SIZE..].iter().all(|&p| p <= 12)
    };
    black(original)
        && black(output)
        && last
            .chunks_exact(2)
            .all(|p| i16::from_le_bytes([p[0], p[1]]).unsigned_abs() <= 64)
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
    let mut pcm = vec![0u8; 115200];
    pcm[0] = 255;
    let mut tail = vec![2; 16 * 64 * 36];
    tail[0] = 130;
    let mut source = tail.clone();
    assert!(exit_matches(&pcm, &source, &tail, 14));
    source[2 * 64 * 36] = 32;
    assert!(!exit_matches(&pcm, &source, &tail, 14));
    assert!(!exit_matches(&pcm, &tail, &source, 14));
    pcm[115199] = 1;
    assert!(!exit_matches(&pcm, &tail, &tail, 14));
    assert!(!exit_matches(&[], &tail, &tail, 14));
}
