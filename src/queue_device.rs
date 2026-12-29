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
    path.is_file()
        && device_row(&std::fs::read_to_string(path).unwrap_or_default())
            .eq_ignore_ascii_case("cpu")
}

fn device_row(settings: &str) -> &str {
    saved_device(settings.lines().nth(12).unwrap_or(""))
}

#[cfg(test)]
mod tests {
    #[test]
    fn legacy_rows_preserve_pins_and_default_an_absent_choice_to_cpu() {
        assert_eq!(super::device_row(""), "cpu");
        for (raw, expected) in [
            (" ", "cpu"),
            (" CPU ", "CPU"),
            ("auto", "auto"),
            ("gpu:0000:09:00.0", "gpu:0000:09:00.0"),
        ] {
            let settings = format!("{}{raw}\r\ntrue\r\n", "false\r\n".repeat(12));
            assert_eq!(super::device_row(&settings), expected);
        }
    }
}
