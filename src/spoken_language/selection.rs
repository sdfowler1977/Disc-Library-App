//! Choosing an audio track when the container's language tag and the spoken
//! language disagree.
//!
//! The container tag is a claim; the audio is the fact. A selection policy has
//! to answer one question: when the two disagree, what does the program do?
//! Every policy here reports the disagreement, and none of them quietly hands
//! the user a track in a language they did not ask for.

use super::TrackLanguage;

/// Code the detector gives a source whose language it cannot read.
pub const UNDETERMINED: &str = "und";

/// Code a container uses for a track whose language is not declared.
pub const NO_LANGUAGE: &str = "zxx";

/// What the program does when a track's spoken language disagrees with its tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MismatchPolicy {
    /// Deliver every track in the container's own order. Nothing is dropped and
    /// nothing is reordered; a disagreement is reported.
    PreserveAll,
    /// Deliver every track, but the track whose *spoken* language satisfies
    /// the user's preference leads the delivery even when another track only
    /// claims that language by its tag. The delivered tags follow the audio.
    PreferDetected,
    /// Deliver every track in the container's own order and trust the tags:
    /// a disagreement is reported, but the tags stay as the source wrote them.
    KeepTagged,
}

/// The names the policy is known by.
pub const MISMATCH_POLICIES: &[&str] = &["preserve_all", "prefer_detected", "keep_tagged"];

/// The policy used when the user names none.
pub const DEFAULT_MISMATCH_POLICY: &str = "preserve_all";

/// Parse the name of a policy.
pub fn policy_from_name(raw: &str) -> Result<MismatchPolicy, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "preserve_all" => Ok(MismatchPolicy::PreserveAll),
        "prefer_detected" => Ok(MismatchPolicy::PreferDetected),
        "keep_tagged" => Ok(MismatchPolicy::KeepTagged),
        other => Err(format!(
            "Unknown spoken-language policy {other}: expected one of {}",
            MISMATCH_POLICIES.join(", ")
        )),
    }
}

/// What the policy decided about the audio tracks of one source.
#[derive(Clone, Debug)]
pub struct TrackChoice {
    /// The tracks to deliver, in the order they are delivered.
    pub order: Vec<usize>,
    /// The track that leads the delivery.
    pub leading: Option<usize>,
    /// Whether the leading track speaks a language the user asked for.
    pub matches_preference: bool,
    /// Whether the delivery may keep only the leading track.
    pub may_truncate: bool,
    /// The tracks whose spoken language disagreed with their tag.
    pub mismatched: Vec<usize>,
    /// The tracks whose delivered tag must follow the audio instead of the
    /// source's own claim.
    pub corrected: Vec<(usize, &'static str)>,
    /// Why the policy chose what it chose.
    pub reason: &'static str,
}

/// The names the program accepts a language under, in every spelling a
/// user may write.
const CODE_ALIASES: &[(&str, &str)] = &[
    ("en", "eng"),
    ("eng", "eng"),
    ("english", "eng"),
    ("es", "spa"),
    ("spa", "spa"),
    ("spanish", "spa"),
    ("fr", "fra"),
    ("fra", "fra"),
    ("fre", "fra"),
    ("french", "fra"),
    ("de", "deu"),
    ("deu", "deu"),
    ("ger", "deu"),
    ("german", "deu"),
    ("it", "ita"),
    ("ita", "ita"),
    ("italian", "ita"),
    ("pt", "por"),
    ("por", "por"),
    ("portuguese", "por"),
    ("ru", "rus"),
    ("rus", "rus"),
    ("russian", "rus"),
    ("ja", "jpn"),
    ("jpn", "jpn"),
    ("japanese", "jpn"),
    ("zh", "zho"),
    ("zho", "zho"),
    ("chi", "zho"),
    ("cmn", "zho"),
    ("chinese", "zho"),
    ("mandarin", "zho"),
    ("ko", "kor"),
    ("kor", "kor"),
    ("korean", "kor"),
    ("ar", "ara"),
    ("ara", "ara"),
    ("arabic", "ara"),
    ("hi", "hin"),
    ("hin", "hin"),
    ("hindi", "hin"),
    ("nl", "nld"),
    ("nld", "nld"),
    ("dut", "nld"),
    ("dutch", "nld"),
    ("pl", "pol"),
    ("pol", "pol"),
    ("polish", "pol"),
    ("tr", "tur"),
    ("tur", "tur"),
    ("turkish", "tur"),
    ("sv", "swe"),
    ("swe", "swe"),
    ("swedish", "swe"),
    ("cs", "ces"),
    ("ces", "ces"),
    ("cze", "ces"),
    ("czech", "ces"),
    ("el", "ell"),
    ("ell", "ell"),
    ("gre", "ell"),
    ("greek", "ell"),
    ("fi", "fin"),
    ("fin", "fin"),
    ("finnish", "fin"),
    ("vi", "vie"),
    ("vie", "vie"),
    ("vietnamese", "vie"),
    ("sw", "swa"),
    ("swa", "swa"),
    ("swahili", "swa"),
];

/// Reduce a language code to the three-letter form the detector reports.
pub fn normalize_code(raw: &str) -> String {
    let lowered = raw.trim().to_ascii_lowercase();
    let head = lowered.split(['-', '_']).next().unwrap_or("").to_owned();
    if let Some(model) = super::models::by_code(&head) {
        return model.code.to_string();
    }
    if let Some((_, long)) = CODE_ALIASES.iter().find(|(alias, _)| *alias == head) {
        return (*long).to_owned();
    }
    match head.get(..3) {
        Some(short) if head.len() > 3 => short.to_owned(),
        _ => head,
    }
}

/// Whether two language codes name the same language, whichever length they
/// are written in.
pub fn same_language(left: &str, right: &str) -> bool {
    normalize_code(left) == normalize_code(right)
}

/// Decide which audio track the delivery leads with.
///
/// `readings` carries what the detector read from each track, `preferred` the
/// languages the user asked for, `policy` what to do about a disagreement and
/// `minimum_confidence` the share of the posterior a reading must hold before
/// it is trusted to contradict a tag.
pub fn choose_track(
    readings: &[TrackLanguage],
    preferred: &[String],
    policy: MismatchPolicy,
    minimum_confidence: f64,
) -> TrackChoice {
    let mut ordered: Vec<&TrackLanguage> = readings.iter().collect();
    ordered.sort_by_key(|reading| reading.track);

    // A reading is trusted when the detector was sure of it and the posterior
    // it holds is beyond the share the user demanded.
    let trusted = |reading: &TrackLanguage| -> bool {
        !reading.uncertain
            && reading.detected != UNDETERMINED
            && reading.confidence >= minimum_confidence
    };
    let declares = |reading: &TrackLanguage| -> Option<String> {
        let code = normalize_code(&reading.declared);
        if code.is_empty() || code == UNDETERMINED || code == NO_LANGUAGE {
            None
        } else {
            Some(code)
        }
    };
    let preference_rank = |reading: &TrackLanguage| -> Option<usize> {
        if !trusted(reading) {
            return None;
        }
        preferred
            .iter()
            .position(|code| same_language(code, reading.detected))
    };

    let mismatched: Vec<usize> = ordered
        .iter()
        .filter(|reading| match (declares(reading), trusted(reading)) {
            (Some(declared), true) => declared != normalize_code(reading.detected),
            _ => false,
        })
        .map(|reading| reading.track)
        .collect();

    let corrected: Vec<(usize, &'static str)> = if policy == MismatchPolicy::KeepTagged {
        Vec::new()
    } else {
        ordered
            .iter()
            .filter(|reading| trusted(reading))
            .filter_map(|reading| {
                let spoken = normalize_code(reading.detected);
                let declared = declares(reading);
                match declared {
                    Some(declared) if declared == spoken => None,
                    _ => Some((reading.track, reading.detected)),
                }
            })
            .collect()
    };

    let mut order: Vec<usize> = ordered.iter().map(|reading| reading.track).collect();
    let mut reason = "container_order";
    if policy == MismatchPolicy::PreferDetected {
        let mut preferred_tracks: Vec<(usize, usize)> = ordered
            .iter()
            .filter_map(|reading| {
                preference_rank(reading).map(|rank| (rank, reading.track))
            })
            .collect();
        preferred_tracks.sort_by_key(|(rank, _)| *rank);
        if let Some((_, best)) = preferred_tracks.first().copied() {
            order.retain(|track| *track != best);
            order.insert(0, best);
            reason = "spoken_language";
        }
    }

    let leading = order.first().copied();
    let leading_reading = ordered
        .iter()
        .find(|reading| Some(reading.track) == leading)
        .copied();
    let matches_preference = leading_reading
        .and_then(|reading| preference_rank(reading))
        .is_some();

    // The delivery may drop the other tracks only when the leading track is
    // known to speak a language the user asked for. A reading that is not
    // trusted says nothing about the audio, so the container's own tag is
    // all there is, and it is only followed when it says what the user
    // asked for. A track the user did not ask for is never delivered on
    // its own. When the user named no language at all, the delivery is not
    // about languages and the container's own order stands.
    let may_truncate = if preferred.is_empty() {
        true
    } else {
        match leading_reading {
            None => true,
            Some(reading) if trusted(reading) => matches_preference,
            Some(reading) => declares(&reading)
                .map(|declared| {
                    preferred
                        .iter()
                        .any(|code| same_language(code, &declared))
                })
                .unwrap_or(false),
        }
    };

    TrackChoice {
        order,
        leading,
        matches_preference,
        may_truncate,
        mismatched,
        corrected,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reading(track: usize, declared: &str, detected: &'static str, confidence: f64) -> TrackLanguage {
        TrackLanguage {
            track,
            declared: declared.to_owned(),
            detected,
            confidence,
            uncertain: false,
        }
    }

    #[test]
    fn a_tag_that_claims_the_language_the_audio_speaks_is_not_a_disagreement() {
        let readings = vec![reading(0, "eng", "eng", 0.9)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(choice.mismatched.is_empty(), "{choice:?}");
        assert!(choice.matches_preference);
        assert!(choice.may_truncate);
    }

    #[test]
    fn a_track_whose_audio_contradicts_its_tag_is_reported() {
        let readings = vec![reading(0, "eng", "spa", 0.9)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert_eq!(choice.mismatched, vec![0]);
        assert!(!choice.matches_preference);
    }

    #[test]
    fn the_delivery_keeps_every_track_rather_than_a_wrong_language_one() {
        let readings = vec![
            reading(0, "eng", "spa", 0.9),
            reading(1, "spa", "spa", 0.9),
        ];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(!choice.may_truncate, "{choice:?}");
        assert_eq!(choice.order, vec![0, 1]);
    }

    #[test]
    fn the_policy_that_prefers_the_audio_leads_with_the_track_that_speaks_it() {
        let readings = vec![
            reading(0, "eng", "spa", 0.9),
            reading(1, "spa", "eng", 0.9),
        ];
        let choice = choose_track(
            &readings,
            &["eng".to_owned()],
            MismatchPolicy::PreferDetected,
            0.5,
        );
        assert_eq!(choice.order, vec![1, 0], "{choice:?}");
        assert_eq!(choice.leading, Some(1));
        assert!(choice.matches_preference);
        assert!(choice.may_truncate);
        assert_eq!(choice.mismatched, vec![0, 1]);
    }

    #[test]
    fn a_reading_below_the_demanded_share_cannot_contradict_a_tag() {
        let readings = vec![reading(0, "eng", "spa", 0.2)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(choice.mismatched.is_empty(), "{choice:?}");
        assert!(choice.may_truncate);
    }

    #[test]
    fn an_uncertain_reading_cannot_contradict_a_tag() {
        let mut uncertain = reading(0, "eng", "spa", 0.99);
        uncertain.uncertain = true;
        let choice = choose_track(
            &[uncertain],
            &["eng".to_owned()],
            MismatchPolicy::PreserveAll,
            0.5,
        );
        assert!(choice.mismatched.is_empty(), "{choice:?}");
        assert!(choice.may_truncate);
    }

    #[test]
    fn the_policy_that_trusts_the_tags_keeps_them_and_keeps_every_track() {
        let readings = vec![reading(0, "eng", "spa", 0.9)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::KeepTagged, 0.5);
        assert_eq!(choice.mismatched, vec![0]);
        assert!(choice.corrected.is_empty(), "{choice:?}");
        // The audio speaks another language than the user asked for, so the
        // track is kept beside the others instead of being delivered alone.
        assert!(!choice.may_truncate, "{choice:?}");
    }

    #[test]
    fn a_track_whose_language_could_not_be_read_is_not_delivered_in_another_language() {
        // Nothing could be read from the audio, so the container's tag is
        // the only claim there is, and it says another language.
        let readings = vec![reading(0, "spa", "und", 0.0)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(!choice.may_truncate, "{choice:?}");
        assert!(!choice.matches_preference, "{choice:?}");
    }

    #[test]
    fn a_track_whose_language_could_not_be_read_is_delivered_when_its_tag_says_what_was_asked() {
        let readings = vec![reading(0, "eng", "und", 0.0)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(choice.may_truncate, "{choice:?}");
    }

    #[test]
    fn an_untagged_track_whose_language_could_not_be_read_is_not_delivered_alone() {
        let readings = vec![reading(0, "und", "und", 0.0)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(!choice.may_truncate, "{choice:?}");
    }

    #[test]
    fn a_track_is_delivered_alone_when_no_language_was_asked_for() {
        let readings = vec![reading(0, "spa", "und", 0.0)];
        let choice = choose_track(&readings, &[], MismatchPolicy::PreserveAll, 0.5);
        assert!(choice.may_truncate, "{choice:?}");
    }

    #[test]
    fn a_track_that_speaks_another_language_is_not_delivered_alone_when_one_was_asked_for() {
        let readings = vec![reading(0, "eng", "spa", 0.9)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(!choice.may_truncate, "{choice:?}");
    }

    #[test]
    fn the_policy_that_follows_the_audio_corrects_the_delivered_tag() {
        let readings = vec![reading(0, "eng", "spa", 0.9)];
        let choice = choose_track(
            &readings,
            &["eng".to_owned()],
            MismatchPolicy::PreferDetected,
            0.5,
        );
        assert_eq!(choice.corrected, vec![(0, "spa")], "{choice:?}");
    }

    #[test]
    fn an_untagged_track_is_not_a_disagreement() {
        let readings = vec![reading(0, "und", "spa", 0.9)];
        let choice = choose_track(&readings, &["eng".to_owned()], MismatchPolicy::PreserveAll, 0.5);
        assert!(choice.mismatched.is_empty(), "{choice:?}");
    }

    #[test]
    fn the_language_codes_compare_across_lengths() {
        assert!(same_language("en", "eng"));
        assert!(same_language("EN", "eng"));
        assert!(same_language("spa", "spa"));
        assert!(!same_language("spa", "por"));
    }

    #[test]
    fn every_policy_name_is_accepted_and_nothing_else_is() {
        for name in MISMATCH_POLICIES {
            assert!(policy_from_name(name).is_ok(), "{name}");
        }
        assert!(policy_from_name("nonsense").is_err());
    }
}
