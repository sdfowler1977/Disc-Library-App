//! The CLI/settings parity gate for the 0.4.41 settings inventory.
//!
//! The inventory numbers 67 rows (plus the upscaling rows 68-70 added after
//! the base). This gate holds four contracts of the shipped product at once:
//!
//! 1. Every setting that is omitted - no command line, no environment
//!    variable, no config file, no interface edit - resolves to the 0.4.41
//!    GUI default. The 14 base rows are observed through the shipped
//!    binary's own `--export` surface; the advanced rows are observed by
//!    running the real resolver module; the derived rows carry no persisted
//!    default at all.
//! 2. The precedence is strictly CLI > environment > config file > GUI >
//!    default, at every layer: the generic resolvers, the real per-setting
//!    resolvers with a config-file layer, the settings file that persists the
//!    GUI layer, and the neutral/legacy environment alias pairs.
//! 3. Live Config lives only in the Settings tab, never on the main page.
//! 4. The product keeps 100% of its functionality with AI off: the AI switch
//!    defaults off, the optional provider registry reports every capability
//!    closed with a reason, and the shipped binary's `--providers` surface
//!    proves the product runs with the AI door shut.
//!
//! Scope: the package has no lib target, so the settings resolver module
//! (`src/overrides.rs`, self-contained: no `crate::` references) and the
//! provider registry (`src/ai_providers.rs`, which needs only the crate's
//! `R` alias) are pulled in by path and run for real; the product surfaces
//! are checked by running the real binary. The inventory table and the page
//! wiring are checked as source text, the way the release gates do it.
//!
//! Tests that change the process environment hold the one shared lock the
//! resolver module publishes (`overrides::test_env_lock`), so they serialise
//! against each other and against the resolver module's own tests.

use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicUsize, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use ai_providers::{Capability, Registry};
use overrides::{ExtraSettings, OverrideSource};

// The settings resolvers: the real production module, pulled in by path.
// A few of its helpers serve only the binary build, so the dead-code lint
// is scoped off for this compilation of it.
#[allow(dead_code)]
#[path = "../src/overrides.rs"]
mod overrides;

// The provider registry needs only the crate's R alias (Result<T, String>);
// the registry logic under test is the real production module.
mod disc {
    pub type R<T> = Result<T, String>;
}
// The provider registry's local-peer transport answers through the product's
// in-process engine, so the real transport module is pulled in by path as
// well; it carries no crate:: references of its own.
#[path = "../src/net.rs"]
mod net;
#[path = "../src/ai_providers.rs"]
mod ai_providers;

/// The repository root (the package manifest directory).
fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).to_path_buf()
}

/// Read a source file of the product.
fn source(rel: &str) -> String {
    fs::read_to_string(root().join(rel)).unwrap_or_else(|e| panic!("cannot read {rel}: {e}"))
}

/// A unique scratch directory inside the project work tree (gitignored under
/// target/), removed when the guard drops.
struct TempDir {
    path: PathBuf,
}

static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_nanos();
        let path = root()
            .join("target")
            .join("cli-settings-parity-scratch")
            .join(format!("{label}-{}-{seq}-{nanos}", std::process::id()));
        fs::create_dir_all(&path)
            .unwrap_or_else(|e| panic!("create scratch {}: {e}", path.display()));
        TempDir { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

/// Every environment variable the settings resolvers read: the neutral names
/// and the legacy aliases. A test that runs a resolver clears all of them (or
/// sets them to a known value) while holding the shared environment lock.
const RESOLVER_ENV: &[&str] = &[
    "DISC_LIBRARY_DATA",
    "DISC_VIDEO_ENGINE",
    "DISC_PLAYBACK_ENGINE",
    "DISC_MEDIA_PROBE",
    "DISC_PLANNER",
    "DISC_PLANNER_HOME",
    "DISC_PLANNER_PEER",
    "DISC_SEQUENTIAL",
    "DISC_SOFTWARE",
    "DISC_PLAY_UP",
    "DISC_MOUNTS",
    "DISC_SEARCH_PEER",
    "DISC_TITLES_TSV",
    "DISC_CATALOG_TSV",
    "DISC_SPECIALS_TSV",
    "DISC_NODE_HOME",
    "DISC_WEIGHTS",
    "DISC_NODE_IP",
    "DISC_ADVERTISE",
    "DISC_SERVE_PORT",
    "DISC_LIBRARY_SCAN_PLANNER",
    "DISC_UPSCALE_AI_BACKEND",
    "DISC_UPSCALE_DENOISE",
    "DISC_UPSCALE_SHARPEN",
    "DISC_CAPTURE_MODE",
    "DISC_AI_ASSIST",
    "DISC_CAPTURE_AUTO_RECORD",
    // The legacy aliases.
    "DISC_RLLM",
    "DISC_RLLM_HOME",
    "DISC_FFMPEG",
    "DISC_VLC",
    "DISC_FFPROBE",
];

/// Removes every resolver environment variable and restores it on drop.
struct EnvGuard {
    saved: Vec<(&'static str, Option<std::ffi::OsString>)>,
}

impl EnvGuard {
    fn clear_all() -> Self {
        let saved = RESOLVER_ENV
            .iter()
            .map(|name| {
                let previous = env::var_os(name);
                env::remove_var(name);
                (*name, previous)
            })
            .collect();
        Self { saved }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        for (name, previous) in self.saved.drain(..) {
            match previous {
                Some(v) => env::set_var(name, v),
                None => env::remove_var(name),
            }
        }
    }
}

/// Run the real binary with a cleared environment and a dedicated data
/// folder, so every setting resolves as if nothing was ever configured.
fn run_binary(args: &[&str], data: &Path) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_disc-library"))
        .env_clear()
        .env("DISC_LIBRARY_DATA", data)
        .args(args)
        .output()
        .expect("run the shipped binary")
}

/// One parsed row of the SETTINGS_INVENTORY table.
struct ParsedRow {
    row: u32,
    kind: &'static str,
    field: String,
    group: String,
    sources: String,
    cli_flag: String,
    env_var: String,
    config_line: String,
}

/// The text between `key: "` and the next quote.
fn quoted_field(line: &str, key: &str) -> String {
    let marker = format!("{key}: \"");
    let start = line
        .find(&marker)
        .unwrap_or_else(|| panic!("the inventory row is missing {key}: {line}"))
        + marker.len();
    let end = line[start..]
        .find('"')
        .unwrap_or_else(|| panic!("the {key} string is not closed: {line}"));
    line[start..start + end].to_owned()
}

/// Parse the SETTINGS_INVENTORY table out of the catalog source.
fn parse_inventory() -> Vec<ParsedRow> {
    let text = source("src/dazzle_catalog_widgets.rs");
    let start = text
        .find("pub const SETTINGS_INVENTORY")
        .expect("the inventory const exists");
    let end = text[start..]
        .find("\n];")
        .map(|p| start + p)
        .expect("the inventory const closes");
    let mut rows = Vec::new();
    for line in text[start..end].lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("InventoryRow {") else {
            continue;
        };
        let row_start = rest
            .find("row: ")
            .map(|p| p + "row: ".len())
            .expect("the row number");
        let row_end = row_start
            + rest[row_start..]
                .find(',')
                .expect("the row number is terminated");
        let kind_start = rest
            .find("kind: RowKind::")
            .map(|p| p + "kind: RowKind::".len())
            .expect("the row kind");
        let kind_end = kind_start + rest[kind_start..].find(',').expect("the kind is terminated");
        let sources_start = rest
            .find("sources: &")
            .map(|p| p + "sources: &".len())
            .expect("the sources");
        let sources_end = sources_start
            + rest[sources_start..]
                .find(", cli_flag")
                .expect("the sources are terminated");
        rows.push(ParsedRow {
            row: rest[row_start..row_end].trim().parse().expect("the row is a number"),
            kind: match &rest[kind_start..kind_end] {
                "Base" => "Base",
                "Advanced" => "Advanced",
                "Derived" => "Derived",
                other => panic!("unknown inventory row kind {other}"),
            },
            field: quoted_field(rest, "field"),
            group: quoted_field(rest, "group"),
            sources: rest[sources_start..sources_end].to_owned(),
            cli_flag: quoted_field(rest, "cli_flag"),
            env_var: quoted_field(rest, "env_var"),
            config_line: quoted_field(rest, "config_line"),
        });
    }
    rows
}

/// Contract 1a: the inventory numbers all 67 rows exactly once, and every row
/// carries the kind, field, group and source set the product documents.
#[test]
fn the_inventory_numbers_all_sixty_seven_rows_exactly_once() {
    let text = source("src/dazzle_catalog_widgets.rs");
    assert!(
        text.contains("numbers rows 1 to 67"),
        "the inventory doc must state that it numbers rows 1 to 67"
    );

    let rows = parse_inventory();
    // 14 base rows + 23 advanced entries (the 18 advanced rows 50-67; rows
    // 54, 62 and 63 each carry several fields) + 35 derived rows = the 67
    // numbered rows, plus the three upscaling rows added after the base
    // inventory: 75 entries in all.
    assert_eq!(rows.len(), 75, "the inventory must carry 75 row entries");

    let base: Vec<&ParsedRow> = rows.iter().filter(|r| r.kind == "Base").collect();
    let base_rows: Vec<u32> = base.iter().map(|r| r.row).collect();
    assert_eq!(
        base_rows,
        vec![1, 2, 4, 5, 6, 7, 11, 12, 14, 17, 20, 21, 22, 23],
        "the 14 persisted base rows"
    );
    let base_fields = [
        (1u32, "dest"),
        (2, "height"),
        (4, "auto"),
        (5, "eject"),
        (6, "hw"),
        (7, "detail"),
        (11, "rate"),
        (12, "texture"),
        (14, "watch"),
        (17, "ai"),
        (20, "device"),
        (21, "mcp"),
        (22, "share"),
        (23, "advertise"),
    ];
    for (row, field) in base_fields {
        let r = base
            .iter()
            .find(|r| r.row == row)
            .unwrap_or_else(|| panic!("base row {row} is missing"));
        assert_eq!(r.field, field, "base row {row} edits the wrong field");
        assert_eq!(
            r.sources, "BASE_SOURCES",
            "base row {row} must be set by the settings file and the interface only"
        );
        assert!(
            r.cli_flag.is_empty() && r.env_var.is_empty() && r.config_line.is_empty(),
            "base row {row} must carry no command line, environment or config file source"
        );
    }

    let advanced: Vec<&ParsedRow> = rows.iter().filter(|r| r.kind == "Advanced").collect();
    let mut advanced_rows: Vec<u32> = advanced.iter().map(|r| r.row).collect();
    advanced_rows.sort_unstable();
    advanced_rows.dedup();
    assert_eq!(
        advanced_rows,
        (50..=70).collect::<Vec<u32>>(),
        "the advanced rows are 50-67 plus the upscaling rows 68-70"
    );
    assert_eq!(
        advanced.len(),
        26,
        "the 18 advanced rows 50-67 carry 23 entries and the three upscaling rows carry one each"
    );
    let advanced_fields = [
        (50u32, vec!["data_dir"]),
        (51, vec!["ffmpeg_path"]),
        (52, vec!["vlc_path"]),
        (53, vec!["ffprobe_path"]),
        (54, vec!["planner_runner", "planner_home"]),
        (55, vec!["planner_peer"]),
        (56, vec!["sequential"]),
        (57, vec!["force_software"]),
        (58, vec!["play_up"]),
        (59, vec!["mount_roots"]),
        (60, vec!["search_peer"]),
        (61, vec!["titles_tsv"]),
        (62, vec!["catalog_overrides", "specials_overrides"]),
        (
            63,
            vec!["node_home", "node_weights", "node_ip", "node_advertise"],
        ),
        (64, vec!["serve_port"]),
        (65, vec!["import_source"]),
        (66, vec!["queen_dvd_source"]),
        (67, vec!["library_scan_queen"]),
        (68, vec!["upscale_ai_backend"]),
        (69, vec!["upscale_denoise"]),
        (70, vec!["upscale_sharpen"]),
    ];
    for (row, fields) in advanced_fields {
        let mut found: Vec<&str> = advanced
            .iter()
            .filter(|r| r.row == row)
            .map(|r| r.field.as_str())
            .collect();
        found.sort_unstable();
        let mut want = fields.clone();
        want.sort_unstable();
        assert_eq!(found, want, "advanced row {row} carries the wrong fields");
        for field in &want {
            let r = advanced
                .iter()
                .find(|r| r.row == row && r.field == *field)
                .unwrap();
            assert!(
                !r.cli_flag.is_empty(),
                "advanced row {row} ({field}) must name its command line flag"
            );
            if row == 65 || row == 66 {
                // Import source and guided DVD conversion are CLI-only rows.
                assert_eq!(
                    r.sources, "CLI_ONLY_SOURCES",
                    "row {row} ({field}) must be set by the command line and the interface only"
                );
                assert!(
                    r.env_var.is_empty(),
                    "row {row} ({field}) must carry no environment variable"
                );
            } else {
                assert!(
                    !r.env_var.is_empty(),
                    "advanced row {row} ({field}) must name its environment variable"
                );
                assert!(
                    r.sources == "FILE_SOURCES" || r.sources == "NO_FILE_SOURCES",
                    "row {row} ({field}) must name its source set"
                );
            }
            assert_eq!(
                !r.config_line.is_empty(),
                r.sources == "FILE_SOURCES",
                "row {row} ({field}): the config file line must exist exactly when the row \
                 takes a config file source"
            );
        }
    }

    let derived: Vec<&ParsedRow> = rows.iter().filter(|r| r.kind == "Derived").collect();
    let mut derived_rows: Vec<u32> = derived.iter().map(|r| r.row).collect();
    derived_rows.sort_unstable();
    let mut want: Vec<u32> = vec![3, 8, 9, 10, 13, 15, 16, 18, 19];
    want.extend(24..=49);
    want.sort_unstable();
    assert_eq!(
        derived_rows, want,
        "the 35 derived rows carry runtime state and no persisted default"
    );
    for r in &derived {
        assert_eq!(r.sources, "[]", "derived row {} must carry no sources", r.row);
        assert!(
            r.cli_flag.is_empty() && r.env_var.is_empty() && r.config_line.is_empty(),
            "derived row {} must carry no persisted surface",
            r.row
        );
        assert_eq!(r.group, "runtime-state", "derived row {}", r.row);
    }

    // Every numbered row 1-67 appears exactly once, and rows 68-70 are the
    // post-0.4.41 upscaling additions.
    let mut numbered: Vec<u32> = rows.iter().filter(|r| r.row <= 67).map(|r| r.row).collect();
    numbered.sort_unstable();
    numbered.dedup();
    assert_eq!(
        numbered,
        (1..=67).collect::<Vec<u32>>(),
        "the 0.4.41 base inventory numbers rows 1 to 67"
    );
    let mut all_rows: Vec<u32> = rows.iter().map(|r| r.row).collect();
    all_rows.sort_unstable();
    all_rows.dedup();
    assert_eq!(
        all_rows,
        (1..=70).collect::<Vec<u32>>(),
        "the inventory numbers rows 1 to 67 plus the upscaling rows 68-70"
    );
}

/// Contract 1b: every omitted base setting holds its 0.4.41 GUI default.
///
/// The shipped binary's `--export` surface is the observable: with a clean
/// data folder the export is exactly the 16 base values at their 0.4.41
/// defaults (the 14 base rows; row 7 carries detail, remote and queen) and
/// carries no `adv.*` rows, so the 18 advanced rows 50-67 all resolve to
/// their defaults and are omitted, and the 35 derived rows have no persisted
/// surface at all.
#[test]
fn every_omitted_base_setting_holds_its_0_4_41_default() {
    let tmp = TempDir::new("base-defaults");
    let data = tmp.path.join("data");
    fs::create_dir_all(&data).unwrap();
    let export = tmp.path.join("exported-settings");

    let out = run_binary(&["--export", export.to_str().unwrap()], &data);
    assert!(
        out.status.success(),
        "the binary must export the settings: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = fs::read_to_string(&export).expect("read the export file");
    let rows: Vec<&str> = text.lines().collect();

    // The 0.4.41 defaults Config::data() serializes, in serialization order:
    // dest, height, auto, eject, hw, detail, watch, ai, remote, mcp, share,
    // advertise, device, queen, quality rate, quality texture. Each value is
    // the default of the inventory row it maps to.
    let base_defaults = [
        "",       // row 1: movie folder
        "1080",   // row 2: resolution
        "false",  // row 4: auto-start on insert
        "false",  // row 5: eject after reading
        "true",   // row 6: prefer hardware encoding (empty means not "false")
        "false",  // row 7: detail
        "",       // row 14: recording intake
        "",       // row 17: AI processing
        "false",  // row 7: remote worker
        "false",  // row 21: MCP server
        "false",  // row 22: allow Tailscale
        "false",  // row 23: advertise via mDNS
        "cpu",    // row 20: render device
        "false",  // row 7: Queen
        "normal", // row 11: video quality rate
        "off",    // row 12: video quality texture
    ];
    assert_eq!(
        rows, base_defaults,
        "a clean data folder must export the 16 base 0.4.41 defaults"
    );

    // The export must map onto the inventory: every base row's field holds
    // the default above, and no advanced or derived row persists.
    let inventory = parse_inventory();
    let base_rows = [
        (1u32, "dest"),
        (2, "height"),
        (4, "auto"),
        (5, "eject"),
        (6, "hw"),
        (7, "detail"),
        (11, "rate"),
        (12, "texture"),
        (14, "watch"),
        (17, "ai"),
        (20, "device"),
        (21, "mcp"),
        (22, "share"),
        (23, "advertise"),
    ];
    for (row, field) in base_rows {
        let r = inventory
            .iter()
            .find(|r| r.row == row && r.kind == "Base")
            .unwrap_or_else(|| panic!("base row {row} is missing from the inventory"));
        assert_eq!(r.field, field, "inventory row {row}");
    }
    assert!(
        rows.iter().all(|r| !r.starts_with("adv.")),
        "the advanced rows 50-67 must resolve to their defaults and be omitted, \
         found: {rows:?}"
    );
    assert!(
        fs::read_dir(&data).unwrap().next().is_none(),
        "the export is read-only and must not write into the data folder"
    );
}

/// Contract 1c: every omitted advanced setting resolves to its 0.4.41 GUI
/// default, through the real resolver module.
#[test]
fn every_omitted_advanced_setting_resolves_to_its_0_4_41_default() {
    let _lock = overrides::test_env_lock();
    let _env = EnvGuard::clear_all();
    overrides::clear_cli_overrides();
    let home = TempDir::new("advanced-home");
    let extra = ExtraSettings::default();
    let default = |r: overrides::Resolved<String>| {
        assert_eq!(r.source, OverrideSource::Default, "the source must be the default");
        r.value
    };

    // Row 50: the data folder defaults to the platform data directory.
    let r = overrides::resolve_data_dir(&extra);
    assert_eq!(r.source, OverrideSource::Default, "row 50 data_dir");
    assert_eq!(
        r.value,
        overrides::default_data_dir(),
        "row 50: the omitted data folder must be the default data directory"
    );

    // Rows 51-53: the optional engine paths default to empty.
    assert_eq!(
        default(overrides::resolve_engine("DISC_FFMPEG", &extra)),
        "",
        "row 51: the video engine path must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_engine("DISC_VLC", &extra)),
        "",
        "row 52: the playback engine path must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_engine("DISC_FFPROBE", &extra)),
        "",
        "row 53: the media probe path must default to empty"
    );

    // Rows 54-55: the planner runner, home and peer default to empty.
    assert_eq!(
        default(overrides::resolve_planner_runner(&extra)),
        "",
        "row 54: the planner runner must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_planner_home(&extra)),
        "",
        "row 54: the planner home must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_planner_peer(&home.path, &extra)),
        "",
        "row 55: the planner peer must default to empty"
    );

    // Rows 56-59: the processing switches default off and the counters unset.
    assert_eq!(
        overrides::resolve_sequential(&extra).value,
        false,
        "row 56: sequential processing must default off"
    );
    assert_eq!(
        overrides::resolve_sequential(&extra).source,
        OverrideSource::Default
    );
    assert_eq!(
        overrides::resolve_force_software(&extra).value,
        false,
        "row 57: the software encoder switch must default off"
    );
    assert_eq!(
        overrides::resolve_force_software(&extra).source,
        OverrideSource::Default
    );
    assert_eq!(
        overrides::resolve_play_up(&extra).value,
        None,
        "row 58: the menu nav counter must default unset"
    );
    assert_eq!(
        overrides::resolve_play_up(&extra).source,
        OverrideSource::Default
    );
    assert_eq!(
        default(overrides::resolve_mount_roots(&extra)),
        "",
        "row 59: the mount roots must default to empty"
    );

    // Rows 60-62: the peer and map paths default to empty, except the title
    // map, which defaults to the home folder's titles.tsv.
    assert_eq!(
        default(overrides::resolve_search_peer(&home.path, &extra)),
        "",
        "row 60: the search peer must default to empty"
    );
    let r = overrides::resolve_titles_tsv(&home.path, &extra);
    assert_eq!(r.source, OverrideSource::Default, "row 61 titles_tsv");
    assert_eq!(
        r.value,
        home.path.join("titles.tsv"),
        "row 61: the omitted title map must be the home folder's titles.tsv"
    );
    assert_eq!(
        default(overrides::resolve_catalog_overrides(&home.path, &extra)),
        "",
        "row 62: the catalog map override must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_specials_overrides(&home.path, &extra)),
        "",
        "row 62: the specials map override must default to empty"
    );

    // Row 63: the node settings keep their 0.4.41 defaults.
    assert_eq!(
        default(overrides::resolve_node_home(&extra)),
        "state",
        "row 63: the node home must default to the state folder"
    );
    assert_eq!(
        default(overrides::resolve_node_weights(&extra)),
        "general.safetensors",
        "row 63: the node weights must default to the general model"
    );
    assert_eq!(
        default(overrides::resolve_node_ip(&extra)),
        "",
        "row 63: the node bind IP must default to empty"
    );
    assert_eq!(
        overrides::resolve_node_advertise(&extra).value,
        false,
        "row 63: advertising over the local network must default off"
    );
    assert_eq!(
        overrides::resolve_node_advertise(&extra).source,
        OverrideSource::Default
    );

    // Row 64: the headless server port defaults unset.
    assert_eq!(
        overrides::resolve_serve_port(&extra).value,
        None,
        "row 64: the serve port must default unset"
    );
    assert_eq!(
        overrides::resolve_serve_port(&extra).source,
        OverrideSource::Default
    );

    // Rows 65-67: the CLI-only rows and the library scan default.
    assert_eq!(
        default(overrides::resolve_import_source(&extra)),
        "",
        "row 65: the import source must default to empty"
    );
    assert_eq!(
        default(overrides::resolve_queen_dvd_source(&extra)),
        "",
        "row 66: the guided DVD source must default to empty"
    );
    assert_eq!(
        overrides::resolve_library_scan_queen(&extra).value,
        false,
        "row 67: the library scan planner suggestions must default off"
    );
    assert_eq!(
        overrides::resolve_library_scan_queen(&extra).source,
        OverrideSource::Default
    );

    // Rows 68-70: the upscaling rows keep their defaults.
    assert_eq!(
        default(overrides::resolve_upscale_ai_backend(&extra)),
        "",
        "row 68: the upscale AI backend must default to empty so the built-in \
         model or the pure-software baseline stays in charge"
    );
    assert_eq!(
        overrides::resolve_upscale_denoise(&extra).value,
        false,
        "row 69: noise reduction must default off"
    );
    assert_eq!(
        overrides::resolve_upscale_denoise(&extra).source,
        OverrideSource::Default
    );
    assert_eq!(
        overrides::resolve_upscale_sharpen(&extra).value,
        true,
        "row 70: sharpening must default on"
    );
    assert_eq!(
        overrides::resolve_upscale_sharpen(&extra).source,
        OverrideSource::Default
    );

    // The capture rows added after the base inventory keep their defaults.
    let mode = overrides::resolve_capture_mode(&extra);
    assert_eq!(mode.value, "basic", "row 71: the capture mode must default basic");
    assert_eq!(mode.source, OverrideSource::Default);
    assert!(
        !overrides::capture_mode_is_advanced(&extra),
        "row 71: the omitted capture mode must not be advanced"
    );
    assert_eq!(
        overrides::resolve_ai_assist(&extra).value,
        false,
        "row 79: AI assistance must default off"
    );
    assert_eq!(
        overrides::resolve_ai_assist(&extra).source,
        OverrideSource::Default
    );
    assert_eq!(
        overrides::resolve_capture_auto_record(&extra).value,
        false,
        "row 80: capture auto-record must default off"
    );
    assert_eq!(
        overrides::resolve_capture_auto_record(&extra).source,
        OverrideSource::Default
    );
}

/// Contract 2a: the settings file that persists the GUI layer holds its
/// value, and the command line and the environment outrank it.
#[test]
fn the_settings_file_layer_holds_the_gui_value_under_cli_and_env() {
    let _lock = overrides::test_env_lock();
    let _env = EnvGuard::clear_all();
    overrides::clear_cli_overrides();

    // The GUI layer persists through the settings file as adv.* lines.
    let mut extra = ExtraSettings::default();
    extra.load_from_lines(
        "adv.sequential=true\n\
         adv.node_home=/gui/node\n\
         adv.node_advertise=true\n\
         adv.serve_port=18770\n\
         adv.upscale_sharpen=false\n\
         adv.ai_assist=true\n"
            .lines(),
    );
    assert!(extra.sequential, "the saved GUI layer must load back");
    assert!(extra.node_advertise);
    assert!(extra.ai_assist);
    assert_eq!(extra.node_home, "/gui/node");
    assert_eq!(extra.serve_port, Some(18770));
    assert!(!extra.upscale_sharpen);

    // Every saved value resolves as the GUI layer while nothing outranks it.
    assert_eq!(
        overrides::resolve_sequential(&extra).source,
        OverrideSource::Gui,
        "row 56: the saved GUI value must hold when nothing outranks it"
    );
    assert!(overrides::resolve_sequential(&extra).value);
    assert_eq!(
        overrides::resolve_node_home(&extra).source,
        OverrideSource::Gui,
        "row 63: the saved GUI value must hold when nothing outranks it"
    );
    assert_eq!(overrides::resolve_node_home(&extra).value, "/gui/node");
    assert_eq!(
        overrides::resolve_serve_port(&extra).source,
        OverrideSource::Gui,
        "row 64: the saved GUI value must hold when nothing outranks it"
    );
    assert_eq!(overrides::resolve_serve_port(&extra).value, Some(18770));

    // The environment outranks the saved GUI layer.
    env::set_var("DISC_SEQUENTIAL", "false");
    let r = overrides::resolve_sequential(&extra);
    assert_eq!(r.source, OverrideSource::Env("DISC_SEQUENTIAL".into()));
    assert!(!r.value, "the environment must outrank the saved GUI layer");

    // The command line outranks the environment.
    overrides::set_cli_override("sequential", "--sequential", "true");
    let r = overrides::resolve_sequential(&extra);
    assert_eq!(r.source, OverrideSource::Cli("--sequential".into()));
    assert!(r.value, "the command line must outrank the environment");

    // Peeling the command line back leaves the environment, then the GUI.
    overrides::clear_cli_overrides();
    assert_eq!(
        overrides::resolve_sequential(&extra).source,
        OverrideSource::Env("DISC_SEQUENTIAL".into())
    );
    env::remove_var("DISC_SEQUENTIAL");
    assert_eq!(
        overrides::resolve_sequential(&extra).source,
        OverrideSource::Gui
    );

    // The GUI layer round-trips through the settings file unchanged.
    let text = extra.serialize_lines();
    let mut loaded = ExtraSettings::default();
    loaded.load_from_lines(text.lines());
    assert_eq!(loaded, extra, "the settings file must round-trip the GUI layer");
}

/// Contract 2b: the precedence ladder is strictly CLI > environment > config
/// file > GUI > default, at the generic resolvers and at a real resolver
/// with a config-file layer.
#[test]
fn the_precedence_ladder_orders_cli_over_env_over_config_over_gui() {
    let _lock = overrides::test_env_lock();
    let _env = EnvGuard::clear_all();
    overrides::clear_cli_overrides();

    // The CLI override store is last-write-wins and clearable.
    overrides::set_cli_override("parity", "--parity", "one");
    overrides::set_cli_override("parity", "--parity", "two");
    assert_eq!(
        overrides::get_cli_override("parity"),
        Some(("--parity".to_owned(), "two".to_owned())),
        "the last command line write must win"
    );
    overrides::clear_cli_overrides();
    assert!(
        overrides::get_cli_override("parity").is_none(),
        "the command line store must clear"
    );

    // The generic string resolver, layer by layer.
    let r = overrides::resolve_str(
        Some(("--parity", "cli")),
        Some(("DISC_PARITY", Some("env".into()))),
        Some(("parity.tsv", Some("cfg".into()))),
        "gui",
        "default",
    );
    assert_eq!(r.value, "cli");
    assert_eq!(r.source, OverrideSource::Cli("--parity".into()));

    let r = overrides::resolve_str(
        None,
        Some(("DISC_PARITY", Some("env".into()))),
        Some(("parity.tsv", Some("cfg".into()))),
        "gui",
        "default",
    );
    assert_eq!(r.value, "env");
    assert_eq!(r.source, OverrideSource::Env("DISC_PARITY".into()));

    let r = overrides::resolve_str(
        None,
        None,
        Some(("parity.tsv", Some("cfg".into()))),
        "gui",
        "default",
    );
    assert_eq!(r.value, "cfg");
    assert_eq!(r.source, OverrideSource::ConfigFile("parity.tsv".into()));

    let r = overrides::resolve_str(None, None, None, "gui", "default");
    assert_eq!(r.value, "gui");
    assert_eq!(r.source, OverrideSource::Gui);

    let r = overrides::resolve_str(None, None, None, "", "default");
    assert_eq!(r.value, "default");
    assert_eq!(r.source, OverrideSource::Default);

    // A blank environment variable or config file line does not override the
    // layer below it.
    let r = overrides::resolve_str(
        None,
        Some(("DISC_PARITY", Some(String::new()))),
        Some(("parity.tsv", Some("cfg".into()))),
        "gui",
        "default",
    );
    assert_eq!(r.value, "cfg", "a blank environment value must not override");
    let r = overrides::resolve_str(
        None,
        None,
        Some(("parity.tsv", Some(String::new()))),
        "gui",
        "default",
    );
    assert_eq!(r.value, "gui", "a blank config file value must not override");

    // The generic bool resolver: the command line and a set environment
    // variable outrank the GUI, and the GUI outranks the default.
    let r = overrides::resolve_bool(Some(("--parity", true)), None, false, false);
    assert_eq!(r.value, true);
    assert_eq!(r.source, OverrideSource::Cli("--parity".into()));
    let r = overrides::resolve_bool(None, Some(("DISC_PARITY", Some("true".into()))), false, false);
    assert_eq!(r.value, true);
    assert_eq!(r.source, OverrideSource::Env("DISC_PARITY".into()));
    let r = overrides::resolve_bool(None, Some(("DISC_PARITY", Some("false".into()))), true, true);
    assert_eq!(r.value, false);
    assert_eq!(r.source, OverrideSource::Env("DISC_PARITY".into()));
    let r = overrides::resolve_bool(None, None, true, false);
    assert_eq!(r.value, true);
    assert_eq!(r.source, OverrideSource::Gui);
    let r = overrides::resolve_bool(None, None, false, false);
    assert_eq!(r.value, false);
    assert_eq!(r.source, OverrideSource::Default);

    // A real resolver with a config-file layer: row 61, the title map. The
    // file lives in the home folder, and every layer peels off in order.
    let tmp = TempDir::new("titles-precedence");
    let home = tmp.path.join("home");
    fs::create_dir_all(&home).unwrap();
    fs::write(home.join("titles.tsv"), "1\tMovie\n").unwrap();
    let mut extra = ExtraSettings::default();
    extra.titles_tsv = "/gui/titles.tsv".into();

    overrides::set_cli_override("titles_tsv", "--titles-tsv", "/cli/titles.tsv");
    let r = overrides::resolve_titles_tsv(&home, &extra);
    assert_eq!(r.value, PathBuf::from("/cli/titles.tsv"));
    assert_eq!(r.source, OverrideSource::Cli("--titles-tsv".into()));

    overrides::clear_cli_overrides();
    env::set_var("DISC_TITLES_TSV", "/env/titles.tsv");
    let r = overrides::resolve_titles_tsv(&home, &extra);
    assert_eq!(r.value, PathBuf::from("/env/titles.tsv"));
    assert_eq!(r.source, OverrideSource::Env("DISC_TITLES_TSV".into()));

    env::remove_var("DISC_TITLES_TSV");
    let r = overrides::resolve_titles_tsv(&home, &extra);
    assert_eq!(
        r.value,
        home.join("titles.tsv"),
        "the config file must outrank the GUI value"
    );
    assert_eq!(r.source, OverrideSource::ConfigFile("titles.tsv".into()));

    fs::remove_file(home.join("titles.tsv")).unwrap();
    let r = overrides::resolve_titles_tsv(&home, &extra);
    assert_eq!(r.value, PathBuf::from("/gui/titles.tsv"));
    assert_eq!(r.source, OverrideSource::Gui);

    extra.titles_tsv.clear();
    let r = overrides::resolve_titles_tsv(&home, &extra);
    assert_eq!(r.value, home.join("titles.tsv"));
    assert_eq!(r.source, OverrideSource::Default);

    // The planner peer keeps the legacy file wired: the neutral planner.peer
    // wins over the legacy queen.peer, and the legacy file alone still
    // resolves.
    fs::write(home.join("planner.peer"), "neutral\n").unwrap();
    fs::write(home.join("queen.peer"), "legacy\n").unwrap();
    let r = overrides::resolve_planner_peer(&home, &ExtraSettings::default());
    assert_eq!(
        r.source,
        OverrideSource::ConfigFile("planner.peer".into()),
        "the neutral peer file must win over the legacy one"
    );
    fs::remove_file(home.join("planner.peer")).unwrap();
    let r = overrides::resolve_planner_peer(&home, &ExtraSettings::default());
    assert_eq!(
        r.source,
        OverrideSource::ConfigFile("queen.peer".into()),
        "the legacy peer file must still resolve"
    );
}

/// Contract 2c: the neutral environment name wins over its legacy alias, and
/// the alias copy keeps legacy readers working.
#[test]
fn the_neutral_environment_name_wins_over_its_legacy_alias() {
    let _lock = overrides::test_env_lock();
    let _env = EnvGuard::clear_all();
    overrides::clear_cli_overrides();

    // The neutral name alone resolves under its own name.
    env::set_var("DISC_PLANNER", "neutral-runner");
    let r = overrides::resolve_planner_runner(&ExtraSettings::default());
    assert_eq!(r.value, "neutral-runner");
    assert_eq!(r.source, OverrideSource::Env("DISC_PLANNER".into()));

    // The legacy name alone still works, and the source names the legacy
    // variable.
    env::remove_var("DISC_PLANNER");
    env::set_var("DISC_RLLM", "legacy-runner");
    let r = overrides::resolve_planner_runner(&ExtraSettings::default());
    assert_eq!(r.value, "legacy-runner");
    assert_eq!(r.source, OverrideSource::Env("DISC_RLLM".into()));

    // Both set: the neutral name wins.
    env::set_var("DISC_PLANNER", "neutral-runner");
    let r = overrides::resolve_planner_runner(&ExtraSettings::default());
    assert_eq!(r.value, "neutral-runner");
    assert_eq!(r.source, OverrideSource::Env("DISC_PLANNER".into()));

    // The alias copy keeps legacy readers working: apply_env_aliases copies
    // the neutral value onto the legacy name.
    env::remove_var("DISC_RLLM");
    overrides::apply_env_aliases();
    assert_eq!(
        env::var("DISC_RLLM").unwrap(),
        "neutral-runner",
        "the legacy name must carry the neutral value"
    );
}

/// Contract 3: Live Config lives only in the Settings tab, never on the main
/// page. The runtime render path (src/ui.rs) is the shipped surface: the
/// main page draws the drive and the import queue, and the Live Config
/// controls are drawn only by draw_settings_tab, which runs only under
/// Page::Settings.
#[test]
fn live_config_sits_only_in_the_settings_tab() {
    let ui = source("src/ui.rs");
    assert!(
        ui.contains("The Settings / Live Config panel moved off the main page into its own Settings tab"),
        "the move must stay documented at the page dispatch"
    );
    assert!(
        ui.contains("Page::Main | Page::Quality => design::PAGE_IMPORT,"),
        "the main page must use the import surface identity"
    );
    assert!(
        ui.contains("Page::Settings => design::PAGE_SETTINGS,"),
        "the Settings tab must use the settings surface identity"
    );

    // draw_settings_tab is called exactly once, and the call sits directly
    // inside the Page::Settings branch.
    assert_eq!(
        ui.matches("draw_settings_tab").count(),
        1,
        "ui.rs must call draw_settings_tab exactly once"
    );
    let gate = ui
        .find("if self.page == Page::Settings {")
        .expect("the Settings branch must exist");
    let call = ui
        .find("self.draw_settings_tab(c, w, h);")
        .expect("the Settings branch must call draw_settings_tab");
    assert!(call > gate, "the call must sit inside the Settings branch");
    assert!(
        call - gate < 64,
        "the Settings branch must call draw_settings_tab directly"
    );

    // The Settings tab body is a separate included module.
    assert!(
        ui.contains("include!(\"ui_settings_tab.rs\");"),
        "the Settings tab body must stay its own module"
    );

    // The in-crate runtime test proves the drawn controls: the Settings tab
    // hosts them and the main page does not.
    assert!(
        ui.contains("fn settings_tab_hosts_the_live_config_controls"),
        "the runtime proof of the Settings tab placement must stay"
    );

    let tab = source("src/ui_settings_tab.rs");
    assert!(
        tab.contains("Live Config moved off the main page into its own tab"),
        "the Settings tab module must document the move"
    );
    assert_eq!(
        tab.matches("fn draw_settings_tab").count(),
        1,
        "the Settings tab body must be defined exactly once"
    );
    assert!(
        tab.contains("\"Settings\""),
        "the Settings tab must carry its own title"
    );
    for control in [
        "adv:open", "Output", "Automation", "Enhancement", "\"dest\"", "\"quality\"",
        "\"auto\"", "\"eject\"", "\"hw\"", "\"reset\"", "\"export\"", "\"apply\"",
    ] {
        assert!(
            tab.contains(control),
            "the Settings tab must host the Live Config control {control}"
        );
    }
    // The resolution and enhancement modes are generated control ids.
    assert!(
        tab.contains("format!(\"size{n}\")") && tab.contains("[(\"Source\", 0), (\"1080p\", 1080), (\"4K\", 2160)]"),
        "the Settings tab must host the resolution controls"
    );
    assert!(
        tab.contains("format!(\"mode{i}\")") && tab.contains("[\"Standard\", \"Adaptive\", \"AI worker\", \"AI DVD\"]"),
        "the Settings tab must host the enhancement mode controls"
    );

    // The settings design page carries the Live Config declaration and is
    // compiled into the design surface.
    let page = source("design/pages/page.disc-library.settings.dzv3");
    let page: serde_json::Value =
        serde_json::from_str(&page).expect("the settings page must be valid JSON");
    assert_eq!(page["title"], serde_json::json!("Settings"));
    assert!(
        page["description"]
            .as_str()
            .is_some_and(|d| d.contains("Settings") && !d.to_ascii_lowercase().contains(concat!("live", " config"))),
        "the settings page description must describe Settings neutrally"
    );
    assert_eq!(
        page["host_contract"]["surface_identity"],
        serde_json::json!("page.disc-library.settings")
    );
    let build = source("build.rs");
    assert!(
        build.contains("\"import\", \"review\", \"connections\", \"preview\", \"settings\""),
        "the settings page must be compiled into the design surface"
    );
}

/// Contract 4: the product keeps 100% of its functionality with AI off.
#[test]
fn the_product_runs_with_ai_off() {
    // The AI switch defaults off, and the contract is stated in the resolver.
    let _lock = overrides::test_env_lock();
    let _env = EnvGuard::clear_all();
    overrides::clear_cli_overrides();
    let overrides_src = source("src/overrides.rs");
    assert!(
        overrides_src.contains("the product runs 100% with AI off"),
        "the AI switch contract must stay documented"
    );
    let r = overrides::resolve_ai_assist(&ExtraSettings::default());
    assert_eq!(r.value, false, "AI assistance must default off");
    assert_eq!(r.source, OverrideSource::Default);

    // The switch resolves through the ladder like every other row.
    let mut extra = ExtraSettings::default();
    extra.ai_assist = true;
    let r = overrides::resolve_ai_assist(&extra);
    assert_eq!(r.value, true);
    assert_eq!(r.source, OverrideSource::Gui);
    env::set_var("DISC_AI_ASSIST", "true");
    let r = overrides::resolve_ai_assist(&extra);
    assert_eq!(r.value, true);
    assert_eq!(r.source, OverrideSource::Env("DISC_AI_ASSIST".into()));
    overrides::set_cli_override("ai_assist", "--ai-assist", "false");
    let r = overrides::resolve_ai_assist(&extra);
    assert_eq!(r.value, false, "the command line must outrank the environment");
    assert_eq!(r.source, OverrideSource::Cli("--ai-assist".into()));
    overrides::clear_cli_overrides();

    // With no configuration file the optional registry leaves the AI door
    // closed, and every capability reports the closure with a reason.
    let tmp = TempDir::new("ai-off");
    let missing = tmp.path.join("providers.json");
    let registry = Registry::read(&missing).expect("a missing file must read as empty");
    assert!(!registry.enabled, "the AI switch must default off");
    assert!(registry.providers.is_empty(), "no provider is configured");
    for capability in Capability::ALL {
        let selection = registry.select(capability);
        assert!(
            !selection.is_ready(),
            "capability {} must report the AI door closed",
            capability.name()
        );
        match &selection {
            ai_providers::Selection::Unavailable { reason, note } => {
                assert_eq!(*reason, ai_providers::Reason::Disabled);
                assert_eq!(reason.name(), "disabled");
                assert_eq!(note, "AI is switched off");
            }
            other => panic!("capability {} resolved unexpectedly: {other:?}", capability.name()),
        }
    }
    let report = registry.report();
    assert_eq!(report["ai_enabled"], serde_json::json!(false));
    assert_eq!(report["configured"], serde_json::json!(0));
    assert_eq!(report["usable"], serde_json::json!(0));
    assert_eq!(report["servable"], serde_json::json!([]));
    assert_eq!(report["note"], serde_json::json!("AI is switched off"));
    assert_eq!(report["providers"], serde_json::json!([]));
    let selection = report["selection"].as_object().expect("the report carries selections");
    assert_eq!(selection.len(), Capability::ALL.len());
    for (capability, entry) in selection {
        assert_eq!(entry["ready"], serde_json::json!(false), "capability {capability}");
        assert_eq!(entry["reason"], serde_json::json!("disabled"), "capability {capability}");
        assert_eq!(
            entry["note"],
            serde_json::json!("AI is switched off"),
            "capability {capability}"
        );
    }

    // The shipped binary's own provider report proves the product runs with
    // the AI door shut.
    let data = tmp.path.join("data");
    fs::create_dir_all(&data).unwrap();
    let out = run_binary(&["--providers"], &data);
    assert!(
        out.status.success(),
        "the product must run with AI off: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("the provider report is UTF-8");
    let report: serde_json::Value =
        serde_json::from_str(stdout.trim()).expect("the provider report must be JSON");
    assert_eq!(report["ai_enabled"], serde_json::json!(false));
    assert_eq!(report["configured"], serde_json::json!(0));
    assert_eq!(report["usable"], serde_json::json!(0));
    assert_eq!(report["note"], serde_json::json!("AI is switched off"));
    let selection = report["selection"].as_object().expect("the report carries selections");
    assert_eq!(selection.len(), Capability::ALL.len());
    for (capability, entry) in selection {
        assert_eq!(entry["ready"], serde_json::json!(false), "capability {capability}");
        assert_eq!(entry["reason"], serde_json::json!("disabled"), "capability {capability}");
    }

    // The contract holds in the sources: the registry sits on no
    // deterministic workflow, the capture workspace says everything runs
    // locally with AI off, and both capture modes expose the AI toggle.
    let providers_src = source("src/ai_providers.rs");
    assert!(
        providers_src.contains("the product keeps running at full capability without AI"),
        "the registry must stay off the deterministic workflow path"
    );
    let capture_tab = source("src/ui_capture_tab.rs");
    assert!(
        capture_tab.contains("Everything runs locally when AI is off."),
        "the capture workspace must state the AI-off contract"
    );
    let dialogs = source("src/dialogs.rs");
    assert!(
        dialogs.contains("\"aifx\""),
        "the AI toggle action must stay wired"
    );
    assert!(
        ui_source().contains("fn basic_and_advanced_capture_modes_share_controls"),
        "the runtime proof that both capture modes share the AI toggle must stay"
    );
}

/// Read src/ui.rs (helper for the AI-off contract scan).
fn ui_source() -> String {
    source("src/ui.rs")
}

/// The operations entry drives the same registry the `--providers` surface
/// reports: it reads and writes the peer record, chooses a peer for a
/// capability, reports the protocol revision the build and the peer agree on,
/// and refuses a field the action it was given does not name.
#[test]
fn the_ai_provider_operation_reads_configures_and_reports() {
    let tmp = TempDir::new("ai-operation");
    let config = tmp.path.join("peers.json");
    let path = serde_json::json!(config.display().to_string());
    let call = |fields: serde_json::Value| {
        ai_providers::operation(&fields, &tmp.path).map_err(|e| e.to_string())
    };

    // Nothing configured yet: the door is closed and the report says why.
    let status = call(serde_json::json!({"action": "status", "path": path}))
        .expect("a missing configuration must still report");
    assert_eq!(status["ai_enabled"], serde_json::json!(false));
    assert_eq!(status["stored"], serde_json::json!(false));
    assert_eq!(status["note"], serde_json::json!("AI is switched off"));
    assert_eq!(status["path"], path);

    // A peer is registered and the record is written.
    let registered = call(serde_json::json!({
        "action": "register",
        "path": path,
        "provider": {
            "id": "desk",
            "kind": "chat",
            "url": "http://127.0.0.1:9000",
            "capabilities": ["text"],
            "priority": 10,
        },
    }))
    .expect("registering a peer must succeed");
    assert_eq!(registered["written"], serde_json::json!(true));
    assert_eq!(registered["providers"][0]["id"], serde_json::json!("desk"));
    assert!(config.exists(), "the record must be written");

    // The switch turns on and the peer is then selected for its capability.
    let enabled = call(serde_json::json!({"action": "enable", "path": path}))
        .expect("turning the switch on must succeed");
    assert_eq!(enabled["ai_enabled"], serde_json::json!(true));
    let selection = call(serde_json::json!({
        "action": "select",
        "path": path,
        "capability": "text",
    }))
    .expect("selecting a peer must succeed");
    assert_eq!(selection["selection"]["ready"], serde_json::json!(true));
    assert_eq!(
        selection["selection"]["provider"],
        serde_json::json!("desk")
    );

    // The protocol revision this build and the peer agree on is reported.
    let negotiated = call(serde_json::json!({
        "action": "negotiate",
        "path": path,
        "id": "desk",
    }))
    .expect("negotiating a protocol must succeed");
    assert_eq!(
        negotiated["providers"][0]["negotiated"],
        serde_json::json!("1")
    );

    // The peer is switched off, then removed, and the record follows.
    let disabled = call(serde_json::json!({
        "action": "disable",
        "path": path,
        "id": "desk",
    }))
    .expect("switching a peer off must succeed");
    assert_eq!(disabled["providers"][0]["enabled"], serde_json::json!(false));
    let removed = call(serde_json::json!({
        "action": "remove",
        "path": path,
        "id": "desk",
    }))
    .expect("removing a peer must succeed");
    assert_eq!(
        removed["providers"].as_array().map(Vec::len),
        Some(0),
        "the record must hold no peer"
    );

    // A field the action does not name is refused rather than ignored.
    let error = call(serde_json::json!({
        "action": "select",
        "path": path,
        "question": "why",
    }))
    .expect_err("an unrelated field must be refused");
    assert!(
        error.contains("question"),
        "the refusal must name the field: {error}"
    );
}