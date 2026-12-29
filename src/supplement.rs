// Explicit bonus-volume labels are a hint. Confirm an extras-style
// layout and no single main feature before skipping unattended imports.
pub(crate) fn bonus_label(label: &str) -> bool {
    let label = label.to_ascii_uppercase();
    let parts: Vec<_> = label
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();
    if parts
        .iter()
        .any(|t| matches!(*t, "PLUS" | "WITH" | "MOVIE" | "FEATURE" | "MAIN" | "AND"))
    {
        return false;
    }
    let tokens = parts
        .strip_suffix(&["DVD"])
        .or_else(|| parts.strip_suffix(&["DISC"]))
        .unwrap_or(&parts);
    tokens.ends_with(&["BONUS"])
        || tokens.ends_with(&["EXTRAS"])
        || tokens.ends_with(&["SPECIAL", "FEATURES"])
        || tokens.ends_with(&["SUPPLEMENTS"])
        || tokens.ends_with(&["BONUS", "FEATURES"])
        || tokens.ends_with(&["BONUS", "MATERIAL"])
}
fn supplement_layout(all: &[serde_json::Value], unknown: Option<u64>) -> bool {
    if unknown.is_none_or(|t| t >= 1_200_000)
        || all.len() < 4
        || auto_feature(all, unknown).is_some()
        || mapped_feature(all, unknown).is_some()
    {
        return false;
    }
    let mut short = 0;
    let mut long = 0;
    let mut longest = 0;
    for title in all {
        let Some(ms) = title["expected_ms"].as_u64() else {
            return false;
        };
        if (30_000..1_200_000).contains(&ms) {
            short += 1;
        }
        if ms >= 1_200_000 {
            long += 1;
        }
        longest = longest.max(ms);
    }
    short >= 3 && (longest < 1_200_000 || long >= 3 && longest <= 5_400_000)
}
pub(crate) fn bonus_disc(d: &Drive) -> bool {
    d.kind == "DVD"
        && !d.key.is_empty()
        && bonus_label(&d.label)
        && title_inventory(&d.root).is_ok_and(|(all, unknown)| supplement_layout(&all, unknown))
}
#[test]
fn supplement_requires_explicit_label_and_supported_layout() {
    for label in [
        "EXAMPLE_BONUS",
        "SAMPLE-SPECIAL_FEATURES",
        "TITLE EXTRAS",
        "FILM_BONUS_DVD",
        "SAMPLE_BONUS_DISC",
    ] {
        assert!(bonus_label(label));
    }
    for label in [
        "FILM_D2",
        "EXTRAS_2_MOVIE",
        "BONUS_TRACK",
        "THE_BONUS_YEAR",
        "MOVIE_AND_EXTRAS",
        "DISC_2",
        "MAIN_FEATURE",
        "WITH_BONUS",
        "TITLE_BONUS_EDITION",
    ] {
        assert!(!bonus_label(label));
    }
    let mut titles:Vec<_>=[5007000,3756000,3185000,1468000,130000,75000,240000].into_iter().enumerate()
        .map(|(n,ms)|json!({"title":n+1,"expected_ms":ms,"chapter_count":4,"start_ms":[0,1000,2000,3000],"tracks":[{}],"sectors":1300000})).collect();
    assert!(supplement_layout(&titles, Some(118000)));
    assert!(!supplement_layout(&titles, None));
    assert!(!supplement_layout(&titles, Some(1500000)));
    titles[0]["expected_ms"] = json!(7100000);
    assert!(!supplement_layout(&titles, Some(0)));
    assert!(!supplement_layout(&titles[2..], Some(0)));
}
#[test]
#[ignore = "Isolated DVD index directory"]
fn inspect_supplement_volume() {
    let d = Drive {
        kind: "DVD".into(),
        label: "TEST_BONUS".into(),
        key: "test".into(),
        root: std::env::var_os("DISC_SUPPLEMENT_FIXTURE").unwrap().into(),
    };
    assert!(bonus_disc(&d));
    assert!(!bonus_disc(&Drive {
        label: "TEST_DISC_2".into(),
        ..d
    }));
}
