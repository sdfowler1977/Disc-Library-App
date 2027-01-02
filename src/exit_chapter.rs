/// Longest final exit chapter accepted after the picture clock reaches it.
const EXIT_CHAPTER_MAX_MS: u64 = 1500;
fn exit_candidate(idx: &V, video: u64, audio: u64, cadence: Cadence) -> Option<(u64, usize)> {
    let marks = idx["start_ms"].as_array()?;
    let end = marks.last()?.as_u64()?;
    let expected = idx["expected_ms"].as_u64()?;
    let len = video.checked_sub(end)?;
    let commands_ok = idx["commands"].is_null() || idx["commands"].is_array();
    if marks.len() < 3
        || marks.len() as u64 != idx["chapter_count"].as_u64()?
        || !idx["range_start"].is_null()
        || !commands_ok
        || idx["cell_layout"] != "continuous"
        || audio.abs_diff(end) > 64
        || !(101..=EXIT_CHAPTER_MAX_MS).contains(&video.checked_sub(audio)?)
        || !(33..=EXIT_CHAPTER_MAX_MS).contains(&len)
        || !(len..=EXIT_CHAPTER_MAX_MS).contains(&expected.checked_sub(end)?)
    {
        return None;
    }
    let period = cadence.timing().2;
    let frames = if len < 100 {
        // A 1-to-3-frame silent black exit cell (such as a 5-sector terminal
        // VOBID) carries IFO BCD timestamp rounding relative to 23.976 fps.
        (len as f64 / period).ceil().max(1.0)
    } else {
        let exact = (len as f64 / period).round();
        if (exact * period - len as f64).abs() > 2.0 {
            return None;
        }
        exact
    };
    Some((end, frames as usize))
}
fn exit_matches(original: &[u8], output: &[u8], frames: usize) -> bool {
    const SIZE: usize = 64 * 36;
    let black = |data: &[u8]| {
        data.len() % SIZE == 0
            && data.len() > frames * SIZE
            && data[data.len() - frames * SIZE..].iter().all(|&p| p <= 32)
    };
    black(original) && black(output)
}
