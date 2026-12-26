//! Validation and binding contracts for the unified studio shell, the
//! multi-pane Professional Mode studio workspace, and the Settings studio.json
//! surface.
//!
//! Every widget declaration lives under `design/widgets/` and every main page
//! declaration lives under `design/pages/`. All five documents are embedded at
//! build time and also verified from disk when a `design/` tree is shipped
//! alongside the binary. Each document is checked against the universal host
//! contract, canonical SHA-256 content digest, widget slot catalog, neutral
//! user-facing label rule, and Basic/Professional operating mode pair before
//! CLI, headless server, or desktop GUI startup proceeds.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::capture_studio_widgets::{
    canonical_digest, forbidden_label,
    legacy_compat::{
        LEGACY_HOST_FORMAT as HOST_FORMAT, LEGACY_HOST_ID as HOST_ID,
        LEGACY_HOST_VERSION as HOST_VERSION, LEGACY_WIDGET_FORMAT as WIDGET_FORMAT,
    },
    validate_declaration, version_number, well_formed_stable_id, BindingError,
};

// ---------------------------------------------------------------------------
// Shipped widget declarations
// ---------------------------------------------------------------------------

/// Unified top workstation header bar widget identity.
pub const STUDIO_HEADER_CHROME_WIDGET: &str = "widget.disc-library.studio-header-chrome";
/// Relative path to the unified top workstation header bar declaration.
pub const STUDIO_HEADER_CHROME_PATH: &str =
    "design/widgets/widget.disc-library.studio-header-chrome.dzv3";
/// Embedded unified top workstation header bar declaration.
pub const STUDIO_HEADER_CHROME_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.studio-header-chrome.dzv3");

/// Live GUI action commands bound by the unified header chrome widget.
pub const STUDIO_HEADER_CHROME_COMMANDS: [&str; 6] = [
    "capmode:basic",
    "capmode:professional",
    "nav_home",
    "capture_page",
    "settings_page",
    "connections",
];

/// Multi-pane Professional Mode studio workspace widget identity.
pub const PRO_STUDIO_WORKSPACE_WIDGET: &str = "widget.disc-library.pro-studio-workspace";
/// Relative path to the Professional Mode studio workspace declaration.
pub const PRO_STUDIO_WORKSPACE_PATH: &str =
    "design/widgets/widget.disc-library.pro-studio-workspace.dzv3";
/// Embedded Professional Mode studio workspace declaration.
pub const PRO_STUDIO_WORKSPACE_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.pro-studio-workspace.dzv3");

/// Live GUI action commands bound by the Professional Mode studio workspace widget.
pub const PRO_STUDIO_WORKSPACE_COMMANDS: [&str; 12] = [
    "capmode:basic",
    "capmode:professional",
    "pro:transition_exec",
    "pro:studio_mode",
    "pro:scene_add",
    "capture_toggle",
    "cs_stream",
    "pro:replay_toggle",
    "pro:vcam_toggle",
    "pro:export",
    "pro:chapter_marker",
    "pro:split_recording",
];

/// Studio Settings surface widget identity.
pub const SETTINGS_STUDIO_JSON_WIDGET: &str = "widget.disc-library.settings-studio-json";
/// Relative path to the Studio Settings declaration.
pub const SETTINGS_STUDIO_JSON_PATH: &str =
    "design/widgets/widget.disc-library.settings-studio-json.dzv3";
/// Embedded Studio Settings declaration.
pub const SETTINGS_STUDIO_JSON_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.settings-studio-json.dzv3");

/// GUI action commands bound by the Studio Settings widget.
pub const SETTINGS_STUDIO_JSON_COMMANDS: [&str; 9] = [
    "capmode:basic",
    "capmode:professional",
    "cfg:validate",
    "cfg:reload",
    "cfg:save",
    "adv:open",
    "apply",
    "reset",
    "export",
];

// ---------------------------------------------------------------------------
// Shipped main page declarations
// ---------------------------------------------------------------------------

/// Multi-pane Professional Mode studio page surface identity.
pub const STUDIO_PAGE_ID: &str = "page.disc-library.studio";
/// Relative path to the studio page declaration.
pub const STUDIO_PAGE_PATH: &str = "design/pages/page.disc-library.studio.dzv3";
/// Embedded studio page declaration.
pub const STUDIO_PAGE_SOURCE: &str =
    include_str!("../design/pages/page.disc-library.studio.dzv3");

/// Settings page surface identity hosting studio.json configuration.
pub const SETTINGS_PAGE_ID: &str = "page.disc-library.settings";
/// Relative path to the settings page declaration.
pub const SETTINGS_PAGE_PATH: &str = "design/pages/page.disc-library.settings.dzv3";
/// Embedded settings page declaration.
pub const SETTINGS_PAGE_SOURCE: &str =
    include_str!("../design/pages/page.disc-library.settings.dzv3");

/// Required workspace dock layouts in Professional Mode.
pub const PRO_WORKSPACE_LAYOUTS: [&str; 4] = ["broadcast", "edit_color", "macros", "compact"];

/// Required Settings categories hosted inside the Settings tab.
pub const SETTINGS_CATEGORIES: [&str; 6] = [
    "overview",
    "broadcast_output",
    "audio_video",
    "nle_color",
    "disc_tape_compute",
    "studio_json",
];

// ---------------------------------------------------------------------------
// Validation helpers
// ---------------------------------------------------------------------------

fn expect_str<'a>(object: &'a Value, key: &str) -> Result<&'a str, BindingError> {
    object
        .get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| BindingError::Field {
            field: key.to_owned(),
            message: "missing or not a string".to_owned(),
        })
}

fn check_neutral_text(key: &str, value: &str) -> Result<(), BindingError> {
    if let Some(token) = forbidden_label(value) {
        return Err(BindingError::UserText {
            key: key.to_owned(),
            violation: format!("carries forbidden token {token:?}"),
        });
    }
    if let Some(num) = version_number(value) {
        return Err(BindingError::UserText {
            key: key.to_owned(),
            violation: format!("carries version number {num:?}"),
        });
    }
    Ok(())
}

/// Validate a main-page declaration against the universal host contract,
/// canonical SHA-256 content digest, offline web policy, and neutral user text.
pub fn validate_page_declaration(text: &str, expected_id: &str) -> Result<Value, BindingError> {
    let document: Value =
        serde_json::from_str(text).map_err(|error| BindingError::Parse(error.to_string()))?;
    if expect_str(&document, "format")? != WIDGET_FORMAT {
        return Err(BindingError::Field {
            field: "format".to_owned(),
            message: format!("expected {WIDGET_FORMAT:?}"),
        });
    }
    if expect_str(&document, "id")? != expected_id {
        return Err(BindingError::Field {
            field: "id".to_owned(),
            message: format!("expected {expected_id:?}"),
        });
    }
    let stable_id = expect_str(&document, "stable_id")?;
    if !well_formed_stable_id(stable_id) {
        return Err(BindingError::Field {
            field: "stable_id".to_owned(),
            message: format!("{stable_id:?} is not a well-formed identifier"),
        });
    }
    if expect_str(&document, "declaration_kind")? != "main_page" {
        return Err(BindingError::Field {
            field: "declaration_kind".to_owned(),
            message: "expected main_page".to_owned(),
        });
    }
    if expect_str(&document, "surface_class")? != "main_page" {
        return Err(BindingError::Field {
            field: "surface_class".to_owned(),
            message: "expected main_page".to_owned(),
        });
    }
    let stored = expect_str(&document, "content_digest")?;
    let serialized = serde_json::to_string(&document).unwrap_or_default();
    let computed = canonical_digest(&serialized);
    if stored != computed {
        return Err(BindingError::Digest {
            stored: stored.to_owned(),
            computed,
        });
    }
    let host = document
        .get("host_contract")
        .ok_or_else(|| BindingError::Field {
            field: "host_contract".to_owned(),
            message: "missing".to_owned(),
        })?;
    if expect_str(host, "host_id")? != HOST_ID {
        return Err(BindingError::Field {
            field: "host_contract.host_id".to_owned(),
            message: format!("expected {HOST_ID:?}"),
        });
    }
    if expect_str(host, "format")? != HOST_FORMAT {
        return Err(BindingError::Field {
            field: "host_contract.format".to_owned(),
            message: format!("expected {HOST_FORMAT:?}"),
        });
    }
    if expect_str(host, "host_version")? != HOST_VERSION {
        return Err(BindingError::Field {
            field: "host_contract.host_version".to_owned(),
            message: format!("expected {HOST_VERSION:?}"),
        });
    }
    if expect_str(host, "surface_identity")? != expected_id {
        return Err(BindingError::Field {
            field: "host_contract.surface_identity".to_owned(),
            message: format!("expected {expected_id:?}"),
        });
    }
    let web_policy = document
        .get("web_policy")
        .ok_or_else(|| BindingError::Field {
            field: "web_policy".to_owned(),
            message: "missing".to_owned(),
        })?;
    if web_policy.get("authorizes_web").and_then(|v| v.as_bool()) != Some(false) {
        return Err(BindingError::Field {
            field: "web_policy.authorizes_web".to_owned(),
            message: "must be false".to_owned(),
        });
    }
    if web_policy.get("html_webview").and_then(|v| v.as_bool()) != Some(false) {
        return Err(BindingError::Field {
            field: "web_policy.html_webview".to_owned(),
            message: "must be false".to_owned(),
        });
    }
    let title = expect_str(&document, "title")?;
    check_neutral_text("title", title)?;
    let description = expect_str(&document, "description")?;
    check_neutral_text("description", description)?;
    Ok(document)
}

/// Validate the embedded unified header chrome widget declaration.
pub fn studio_header_chrome_declaration() -> Result<Value, BindingError> {
    validate_declaration(
        STUDIO_HEADER_CHROME_SOURCE,
        STUDIO_HEADER_CHROME_WIDGET,
        &STUDIO_HEADER_CHROME_COMMANDS,
    )
}

/// Validate the embedded Professional Mode studio workspace widget declaration.
pub fn pro_studio_workspace_declaration() -> Result<Value, BindingError> {
    validate_declaration(
        PRO_STUDIO_WORKSPACE_SOURCE,
        PRO_STUDIO_WORKSPACE_WIDGET,
        &PRO_STUDIO_WORKSPACE_COMMANDS,
    )
}

/// Validate the embedded Studio Settings widget declaration.
pub fn settings_studio_json_declaration() -> Result<Value, BindingError> {
    validate_declaration(
        SETTINGS_STUDIO_JSON_SOURCE,
        SETTINGS_STUDIO_JSON_WIDGET,
        &SETTINGS_STUDIO_JSON_COMMANDS,
    )
}

/// Validate the embedded studio main-page declaration.
pub fn studio_page_declaration() -> Result<Value, BindingError> {
    let document = validate_page_declaration(STUDIO_PAGE_SOURCE, STUDIO_PAGE_ID)?;
    verify_studio_page_contract(&document)?;
    Ok(document)
}

/// Validate the embedded settings main-page declaration.
pub fn settings_page_declaration() -> Result<Value, BindingError> {
    let document = validate_page_declaration(SETTINGS_PAGE_SOURCE, SETTINGS_PAGE_ID)?;
    verify_settings_page_contract(&document)?;
    Ok(document)
}

fn verify_studio_page_contract(document: &Value) -> Result<(), BindingError> {
    let widgets: Vec<&str> = document
        .get("content_widgets")
        .and_then(|v| v.as_array())
        .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
        .unwrap_or_default();
    for required in [STUDIO_HEADER_CHROME_WIDGET, PRO_STUDIO_WORKSPACE_WIDGET] {
        if !widgets.contains(&required) {
            return Err(BindingError::Field {
                field: "content_widgets".to_owned(),
                message: format!("studio page must include {required:?}"),
            });
        }
    }
    let layouts: Vec<&str> = document
        .get("layout")
        .and_then(|v| v.get("layouts"))
        .and_then(|v| v.as_array())
        .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
        .unwrap_or_default();
    for layout in PRO_WORKSPACE_LAYOUTS {
        if !layouts.contains(&layout) {
            return Err(BindingError::Field {
                field: "layout.layouts".to_owned(),
                message: format!("studio page must declare layout {layout:?}"),
            });
        }
    }
    Ok(())
}

fn verify_settings_page_contract(document: &Value) -> Result<(), BindingError> {
    if expect_str(document, "title")? != "Settings" {
        return Err(BindingError::Field {
            field: "title".to_owned(),
            message: "settings page title must be Settings".to_owned(),
        });
    }
    let desc = expect_str(document, "description")?;
    if desc.trim().is_empty() || !desc.contains("studio.json") {
        return Err(BindingError::Field {
            field: "description".to_owned(),
            message: "settings page description must describe studio.json settings".to_owned(),
        });
    }
    if expect_str(document, "content_widget")? != SETTINGS_STUDIO_JSON_WIDGET {
        return Err(BindingError::Field {
            field: "content_widget".to_owned(),
            message: format!("expected {SETTINGS_STUDIO_JSON_WIDGET:?}"),
        });
    }
    let categories: Vec<&str> = document
        .get("layout")
        .and_then(|v| v.get("categories"))
        .and_then(|v| v.as_array())
        .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
        .unwrap_or_default();
    for category in SETTINGS_CATEGORIES {
        if !categories.contains(&category) {
            return Err(BindingError::Field {
                field: "layout.categories".to_owned(),
                message: format!("settings page must declare category {category:?}"),
            });
        }
    }
    Ok(())
}

fn resolve_shell_document_path(relative: &str) -> Option<PathBuf> {
    let mut roots = Vec::new();
    let exe_opt = std::env::current_exe().ok();
    if let Some(ref exe) = exe_opt {
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                roots.push(parent.join("share").join("disc-library"));
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if !roots.iter().any(|existing| existing == &cwd) {
            roots.push(cwd);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let in_build_tree = exe_opt.as_ref().is_some_and(|exe| {
        exe.starts_with(&manifest)
            || std::fs::canonicalize(exe)
                .ok()
                .zip(std::fs::canonicalize(&manifest).ok())
                .is_some_and(|(ce, cm)| ce.starts_with(&cm))
    });
    if in_build_tree && !roots.iter().any(|existing| existing == &manifest) {
        roots.push(manifest);
    }
    let rel = Path::new(relative);
    for root in roots {
        let candidate = root.join(rel);
        if std::fs::symlink_metadata(&candidate).is_ok() {
            return Some(candidate);
        }
    }
    None
}

fn load_shipped_widget(
    document_path: &str,
    embedded: fn() -> Result<Value, BindingError>,
    widget_id: &str,
    commands: &[&str],
) -> Result<Value, BindingError> {
    match resolve_shell_document_path(document_path) {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|error| {
                BindingError::Parse(format!("{} could not be read: {error}", path.display()))
            })?;
            validate_declaration(&text, widget_id, commands)
        }
        None => embedded(),
    }
}

fn load_shipped_page(
    document_path: &str,
    embedded: fn() -> Result<Value, BindingError>,
    page_id: &str,
    extra_check: fn(&Value) -> Result<(), BindingError>,
) -> Result<Value, BindingError> {
    match resolve_shell_document_path(document_path) {
        Some(path) => {
            let text = std::fs::read_to_string(&path).map_err(|error| {
                BindingError::Parse(format!("{} could not be read: {error}", path.display()))
            })?;
            let document = validate_page_declaration(&text, page_id)?;
            extra_check(&document)?;
            Ok(document)
        }
        None => embedded(),
    }
}

/// Validate all shipped unified studio shell widget and page declarations
/// (preferring on-disk files when a `design/` tree is shipped beside the
/// binary, falling back to embedded declarations for relocated binaries).
pub fn validate_shipped_studio_shell() -> Result<(), BindingError> {
    load_shipped_widget(
        STUDIO_HEADER_CHROME_PATH,
        studio_header_chrome_declaration,
        STUDIO_HEADER_CHROME_WIDGET,
        &STUDIO_HEADER_CHROME_COMMANDS,
    )?;
    load_shipped_widget(
        PRO_STUDIO_WORKSPACE_PATH,
        pro_studio_workspace_declaration,
        PRO_STUDIO_WORKSPACE_WIDGET,
        &PRO_STUDIO_WORKSPACE_COMMANDS,
    )?;
    load_shipped_widget(
        SETTINGS_STUDIO_JSON_PATH,
        settings_studio_json_declaration,
        SETTINGS_STUDIO_JSON_WIDGET,
        &SETTINGS_STUDIO_JSON_COMMANDS,
    )?;
    load_shipped_page(
        STUDIO_PAGE_PATH,
        studio_page_declaration,
        STUDIO_PAGE_ID,
        verify_studio_page_contract,
    )?;
    load_shipped_page(
        SETTINGS_PAGE_PATH,
        settings_page_declaration,
        SETTINGS_PAGE_ID,
        verify_settings_page_contract,
    )?;
    Ok(())
}
