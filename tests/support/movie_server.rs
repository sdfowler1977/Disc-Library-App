use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};

const BIN: &str = env!("CARGO_BIN_EXE_disc-library");
pub struct ChildGuard(pub Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The serve bridge only answers peers once MCP is enabled in the settings.
pub fn enable_mcp_settings(data_dir: &Path) {
    let mut rows = [""; 11];
    rows[9] = "true";
    fs::write(data_dir.join("settings"), rows.join("\n")).expect("the settings write");
}

/// Start `--serve` on a free port with an isolated data directory and return
/// the child guard, the port and the pairing key.
pub fn start_serve(data_dir: &Path) -> (ChildGuard, u16, String) {
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .expect("a free port is found")
        .local_addr()
        .expect("the port reads")
        .port();
    let mut child = ChildGuard(
        Command::new(BIN)
            .args(["--serve", &port.to_string()])
            .env("DISC_LIBRARY_DATA", data_dir)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn --serve"),
    );
    let mut line = String::new();
    BufReader::new(child.0.stdout.take().expect("stdout"))
        .read_line(&mut line)
        .expect("the serve output reads");
    assert!(
        line.contains("/mcp"),
        "--serve failed to advertise /mcp (got {line:?})"
    );
    let key = fs::read_to_string(data_dir.join("server.key"))
        .unwrap_or_else(|e| panic!("the pairing key writes: {e}"));
    (child, port, key.trim().to_owned())
}
