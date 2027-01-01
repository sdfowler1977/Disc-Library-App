//! The Wave64 import guide cites the container's own format reference and the
//! published standards behind it, and keeps every operational field the
//! operations panel exposes.
use std::fs;
use std::path::Path;

const GUIDE: &str = "docs/wave64-import.md";
const RESEARCH: &str = "## Research references";

/// Hosts that publish the standards and the format reference the guide cites.
const PUBLISHED_HOSTS: [&str; 3] = [
    "www.rfc-editor.org",
    "www.itu.int",
    "standards.ieee.org",
];

/// Path shapes that belong to a commercial product guide rather than to a
/// published standard.
const GUIDE_PATHS: [&str; 5] = ["/docs/", "/download", "/how-to", "/guide/", "/products/"];

fn guide() -> String {
    fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(GUIDE))
        .expect("the Wave64 import guide reads")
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
                Some((host, path)) => (host.to_owned(), format!("/{path}")),
                None => (tail.to_owned(), String::new()),
            };
            found.push((host, path));
        }
        rest = &rest[end..];
    }
    found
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
fn guide_cites_the_container_format_reference() {
    let section = research_section(&guide());
    for anchor in [
        "Wave64 Sound File Format",
        "revision 1.0",
        "RFC 4122",
        "G.711",
    ] {
        assert!(section.contains(anchor), "the research section must cite {anchor}");
    }
}

#[test]
fn guide_documents_every_chunk_and_encoding() {
    let text = guide();
    for anchor in [
        "riff", "wave", "fmt ", "fact", "data", "levl", "list", "junk", "bext", "acid", "marker",
        "sumlist",
    ] {
        assert!(text.contains(anchor), "the guide must document the {anchor:?} chunk");
    }
    for anchor in ["0x0001", "0x0003", "0x0006", "0x0007", "Mu-law", "A-law"] {
        assert!(text.contains(anchor), "the guide must document encoding {anchor}");
    }
    // The GUID markers are printed byte for byte so a reader can check them
    // against the file without a hex viewer.
    for marker in [
        "72 69 66 66 2E 91 CF 11 A5 D6 28 DB 04 C1 00 00",
        "66 6D 74 20 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A",
        "64 61 74 61 F3 AC D3 11 8C D1 00 C0 4F 8E DB 8A",
    ] {
        assert!(text.contains(marker), "the guide must print the marker {marker}");
    }
}

#[test]
fn guide_keeps_every_operational_field_and_measurement() {
    let text = guide();
    for anchor in [
        "format",
        "workers",
        "source",
        "output",
        "overwrite",
        "fact_frames",
        "data_offset",
        "data_bytes",
        "channel_mask",
        "valid_bits",
    ] {
        assert!(text.contains(anchor), "the guide must keep {anchor}");
    }
}