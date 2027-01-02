use std::path::Path;

/// Read the saved device choice from the legacy settings row used by Config.
pub fn saved_device(row: &str) -> &str {
    let row = row.trim();
    if row.is_empty() {
        "cpu"
    } else {
        row
    }
}

pub fn saved_device_is_cpu(data_dir: &Path) -> bool {
    let path = data_dir.join("settings");
    path.is_file() && device_row(&std::fs::read_to_string(path).unwrap_or_default())
        .eq_ignore_ascii_case("cpu")
}

fn device_row(settings: &str) -> &str {
    saved_device(settings.lines().nth(12).unwrap_or(""))
}

