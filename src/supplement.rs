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
