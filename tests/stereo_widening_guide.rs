//! The stereo widening guide carries its technical requirements and cites only
//! published algorithms and standards. Product files name no commercial audio
//! program and link to no commercial product guide, so the guide links only to
//! published standards and its research section names no program.
use std::fs;
use std::path::Path;

const GUIDE: &str = "docs/stereo-widening.md";
const RESEARCH: &str = "## Research references";

/// Hosts that publish the standards the guide is allowed to cite.
const PUBLISHED_HOSTS: [&str; 1] = ["www.rfc-editor.org"];

/// Path shapes that belong to a commercial product guide rather than to a
/// published standard.
const GUIDE_PATHS: [&str; 5] = ["/docs/", "/download", "/how-to", "/guide/", "/products/"];

fn guide() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(GUIDE))
        .expect("the stereo widening guide reads")
}

/// The research section of the guide, the one part of a product file that is
/// allowed to point at outside material.
fn research_section(text: &str) -> String {
    let (_, tail) = text
        .split_once(RESEARCH)
        .expect("the guide holds a research section");
    tail.split("\n## ").next().unwrap_or(tail).to_owned()
}

/// Every link the guide holds, with its host and its path.
fn links(text: &str) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("http") {
        rest = &rest[at..];
        let end = rest
            .find(|c: char| c.is_whitespace() || c == ')' || c == ']')
            .unwrap_or(rest.len());
        let link = &rest[..end];
        if let Some(tail) = link.split_once("//").map(|(_, tail)| tail) {
            let (host, path) = match tail.split_once('/') {
                Some((host, path)) => (host, format!("/{path}")),
                None => (tail, String::new()),
            };
            found.push((host.to_owned(), path));
        }
        rest = &rest[end..];
    }
    found
}

/// The words of the guide, without the markdown punctuation that surrounds
/// them, so that a name is read the way a reader reads it.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|word| {
            word.trim_matches(|c: char| {
                matches!(
                    c,
                    '*' | '_' | '`' | '[' | ']' | '(' | ')' | '"' | '\'' | ',' | '.' | ':' | ';'
                )
            })
            .to_owned()
        })
        .filter(|word| !word.is_empty())
        .collect()
}

/// The runs of capitalised words the text holds. A program name is written as
/// such a run, while a format name and an algorithm name are written as one
/// word.
fn capitalised_runs(text: &str) -> Vec<Vec<String>> {
    let mut runs: Vec<Vec<String>> = Vec::new();
    for word in words(text) {
        let capitalised = word.chars().next().is_some_and(|c| c.is_uppercase());
        if capitalised {
            match runs.last_mut() {
                Some(run) => run.push(word),
                None => runs.push(vec![word]),
            }
        } else {
            runs.push(Vec::new());
        }
    }
    runs.into_iter().filter(|run| !run.is_empty()).collect()
}

#[test]
fn guide_links_only_to_published_standards() {
    let text = guide();
    let linked = links(&text);
    assert!(!linked.is_empty(), "the guide keeps its published source");
    for (host, path) in linked {
        assert!(
            PUBLISHED_HOSTS.contains(&host.as_str()),
            "the guide must link only to published standards, found {host}"
        );
        for marker in GUIDE_PATHS {
            assert!(
                !path.contains(marker),
                "the guide must not link to a product guide, found {host}{path}"
            );
        }
    }
}

#[test]
fn research_section_names_no_program() {
    let section = research_section(&guide());
    for run in capitalised_runs(&section) {
        assert!(
            run.len() < 2,
            "the research section must not name a program, found {}",
            run.join(" ")
        );
    }
}

#[test]
fn guide_cites_published_algorithms_and_standards() {
    let text = guide();
    assert!(text.contains(RESEARCH), "{}", text);
    for anchor in ["mid/side", "RFC 8794", "section 11.3.1"] {
        assert!(text.contains(anchor), "the guide must cite {anchor}");
    }
}

#[test]
fn guide_keeps_the_technical_requirements() {
    let text = guide();
    for anchor in [
        "M = (L + R) / 2",
        "S = (L − R) / 2",
        "width",
        "low_width",
        "mid_width",
        "high_width",
        "low_crossover_hz",
        "high_crossover_hz",
        "bass_mono_hz",
        "mix",
        "meter_window_ms",
        "workers",
        "resource_mode",
        "mono_energy_fraction",
        "mono_peak_error",
        "minimum_at_seconds",
        "hardware",
    ] {
        assert!(text.contains(anchor), "the guide must keep {anchor}");
    }
}
