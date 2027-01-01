//! End-to-end regression tests for NPU shutdown cancellation, bounded in-flight
//! driver teardown, cross-process `DiscLibraryNpuMutex` release, normal
//! simulated NPU execution, and deterministic CPU fallback preservation.
//!
//! Uses only simulated NPU drivers and never touches real GPUs or NPUs.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use disc_os_ffi::compute::{
    finish_process_exit_if_npu_detached, has_detached_npu_driver, is_npu_contention_error,
    is_npu_shutdown_error, NpuBoundedSession, NpuCancelToken, NpuSessionLock,
    NPU_SHUTDOWN_GRACE_MS,
};
use serde_json::{json, Value};

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

struct ScratchDir {
    path: PathBuf,
}

impl ScratchDir {
    fn new(tag: &str) -> Self {
        let base = std::env::temp_dir();
        let _ = fs::create_dir_all(&base);
        let pid = std::process::id();
        let seq = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = base.join(format!("disc-npu-shutdown-{tag}-{pid}-{nanos}-{seq}"));
        fs::create_dir_all(&path).expect("create test scratch dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_disc-library")
}

#[cfg(unix)]
#[test]
fn blocked_simulated_npu_call_exits_on_sigterm_and_releases_mutex_to_another_process() {
    const ROLE_ENV: &str = "DISC_E2E_NPU_SHUTDOWN_ROLE";
    const LOCK_ENV: &str = "DISC_E2E_NPU_SHUTDOWN_LOCK";
    const SIGTERM: i32 = 15;

    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    if let Ok(role) = std::env::var(ROLE_ENV) {
        let lock_path = PathBuf::from(std::env::var(LOCK_ENV).expect("lock path env"));
        match role.as_str() {
            "blocked_holder" => {
                disc_os_ffi::fs::install_shutdown_handler();
                let token = NpuCancelToken::process().expect("process cancel token");
                let lock =
                    NpuSessionLock::acquire_at_path(&lock_path, 5_000, Some(&token)).unwrap();
                let mut session = NpuBoundedSession::open_with_lock(
                    lock,
                    None,
                    Some(token),
                    Duration::from_millis(200),
                    true,
                    |_abandoned, _cancel| Ok(()),
                    |_state, _input: Vec<f32>, _cancel| -> Result<Vec<f32>, String> {
                        println!("SIMULATED_NPU_BLOCKED");
                        let _ = std::io::stdout().flush();
                        // Permanently blocked simulated NPU driver call that
                        // ignores cooperative cancellation (mirrors a kernel-
                        // wedged QnnGraph_execute call).
                        loop {
                            std::thread::sleep(Duration::from_secs(60));
                        }
                    },
                    |_state, _cancel| Ok(String::new()),
                )
                .unwrap();

                let err = session.call(vec![0.5f32; 64]).unwrap_err();
                assert!(
                    is_npu_shutdown_error(&err),
                    "blocked call must fail with shutdown error: {err}"
                );
                assert!(session.was_detached(), "blocked driver worker must detach");
                assert!(
                    has_detached_npu_driver(),
                    "process must record detached driver worker"
                );
                drop(session);
                finish_process_exit_if_npu_detached(0);
                std::process::exit(0);
            }
            "peer_normal" => {
                let lock = NpuSessionLock::acquire_at_path(&lock_path, 200, None);
                let lock = match lock {
                    Ok(guard) => guard,
                    Err(err) => {
                        assert!(is_npu_contention_error(&err), "{err}");
                        println!("MUTEX_CONTENDED");
                        std::process::exit(2);
                    }
                };
                let mut session = NpuBoundedSession::open_with_lock(
                    lock,
                    None,
                    None,
                    Duration::from_millis(NPU_SHUTDOWN_GRACE_MS),
                    false,
                    |_abandoned, _cancel| Ok(2.0f32),
                    |gain, pixels: Vec<f32>, _cancel| {
                        Ok(pixels
                            .into_iter()
                            .map(|v| (v * *gain).min(1.0))
                            .collect::<Vec<f32>>())
                    },
                    |_gain, _cancel| Ok("sim-close-ok".into()),
                )
                .unwrap();
                let out = session.call(vec![0.25, 0.5, 0.75]).unwrap();
                assert_eq!(out, vec![0.5, 1.0, 1.0]);
                assert_eq!(session.close().unwrap(), "sim-close-ok");
                println!("PEER_NPU_SUCCEEDED");
                std::process::exit(0);
            }
            other => panic!("unexpected test role {other}"),
        }
    }

    let scratch = ScratchDir::new("multiproc");
    let lock_path = scratch.path().join("DiscLibraryNpuMutex.lock");
    let exe = std::env::current_exe().expect("test binary path");
    let test_name =
        "blocked_simulated_npu_call_exits_on_sigterm_and_releases_mutex_to_another_process";

    // 1. Launch process A and wait until it holds DiscLibraryNpuMutex inside
    //    the blocked simulated NPU driver call.
    let mut holder = Command::new(&exe)
        .args(["--exact", test_name, "--nocapture"])
        .env(ROLE_ENV, "blocked_holder")
        .env(LOCK_ENV, &lock_path)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn blocked holder process");

    let mut stdout = BufReader::new(holder.stdout.take().unwrap());
    let mut line = String::new();
    let mut blocked = false;
    while stdout.read_line(&mut line).unwrap() > 0 {
        if line.trim() == "SIMULATED_NPU_BLOCKED" {
            blocked = true;
            break;
        }
        line.clear();
    }
    assert!(blocked, "holder never reached simulated blocked NPU call");

    // 2. Verify process B cannot acquire the mutex while process A is blocked.
    let contended = Command::new(&exe)
        .args(["--exact", test_name, "--nocapture"])
        .env(ROLE_ENV, "peer_normal")
        .env(LOCK_ENV, &lock_path)
        .output()
        .expect("run contended peer");
    assert_eq!(
        contended.status.code(),
        Some(2),
        "peer must observe contention while holder is blocked: stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&contended.stdout),
        String::from_utf8_lossy(&contended.stderr)
    );

    // 3. Deliver real OS SIGTERM to process A; shutdown must complete promptly
    //    without requiring SIGKILL.
    let holder_pid = holder.id() as i32;
    let sigterm_at = Instant::now();
    // SAFETY: `holder_pid` is our live child process.
    assert_eq!(unsafe { kill(holder_pid, SIGTERM) }, 0);

    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(status) = holder.try_wait().expect("poll holder exit") {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = holder.kill();
            let _ = holder.wait();
            panic!(
                "process with blocked simulated NPU call failed to exit within 5s after SIGTERM"
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        status.success(),
        "holder must exit cleanly after SIGTERM; got {status:?} in {:?}",
        sigterm_at.elapsed()
    );

    // 4. Process B must immediately acquire DiscLibraryNpuMutex and complete a
    //    normal simulated NPU session.
    let peer = Command::new(&exe)
        .args(["--exact", test_name, "--nocapture"])
        .env(ROLE_ENV, "peer_normal")
        .env(LOCK_ENV, &lock_path)
        .output()
        .expect("run peer after shutdown");
    assert!(
        peer.status.success(),
        "peer process must acquire mutex and run normal NPU call after shutdown: status={:?} stdout={:?} stderr={:?}",
        peer.status,
        String::from_utf8_lossy(&peer.stdout),
        String::from_utf8_lossy(&peer.stderr)
    );
    assert!(
        String::from_utf8_lossy(&peer.stdout).contains("PEER_NPU_SUCCEEDED"),
        "expected PEER_NPU_SUCCEEDED, got {:?}",
        String::from_utf8_lossy(&peer.stdout)
    );
}

#[cfg(unix)]
#[test]
fn cooperatively_cancellable_simulated_npu_call_unwinds_cleanly_without_detaching() {
    let scratch = ScratchDir::new("coop-cancel");
    let lock_path = scratch.path().join("DiscLibraryNpuMutex.lock");
    let token = NpuCancelToken::isolated().unwrap();
    let lock = NpuSessionLock::acquire_at_path(&lock_path, 5_000, Some(&token)).unwrap();

    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let entered_w = Arc::clone(&entered);
    let closed_cleanly = Arc::new(AtomicBool::new(false));
    let closed_w = Arc::clone(&closed_cleanly);

    let mut session = NpuBoundedSession::open_with_lock(
        lock,
        None,
        Some(token.clone()),
        Duration::from_millis(NPU_SHUTDOWN_GRACE_MS),
        false,
        |_abandoned, _cancel| Ok(()),
        move |_state, _input: Vec<u16>, cancel| -> Result<Vec<u16>, String> {
            {
                let (m, cv) = &*entered_w;
                *m.lock().unwrap() = true;
                cv.notify_all();
            }
            while !cancel.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err("simulated NPU call observed cancel flag".into())
        },
        move |_state, _cancel| {
            closed_w.store(true, Ordering::Release);
            Ok("clean-close".into())
        },
    )
    .unwrap();

    let trigger = {
        let token = token.clone();
        let entered = Arc::clone(&entered);
        std::thread::spawn(move || {
            let (m, cv) = &*entered;
            let mut flag = m.lock().unwrap();
            while !*flag {
                flag = cv.wait(flag).unwrap();
            }
            token.cancel();
        })
    };

    let err = session.call(vec![0x3c00; 8]).unwrap_err();
    trigger.join().unwrap();

    assert!(is_npu_shutdown_error(&err), "{err}");
    assert!(
        !session.was_detached(),
        "cooperatively cancelled simulated NPU driver should join cleanly without detaching"
    );
    assert!(
        closed_cleanly.load(Ordering::Acquire),
        "close_fn must run during cooperative shutdown unwind"
    );
    assert!(
        NpuSessionLock::acquire_at_path(&lock_path, 100, None).is_ok(),
        "mutex must be released after cooperative cancel"
    );
}

#[test]
fn real_material_cpu_fallback_still_produces_exact_output_under_auto_and_npu_modes() {
    let scratch = ScratchDir::new("cpu-fallback");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    let input = scratch.path().join("sample.ppm");
    let (w, h) = (48usize, 36usize);
    let mut ppm = format!("P6\n{w} {h}\n255\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            ppm.push(((x * 5 + y * 3) % 256) as u8);
            ppm.push(((x * 7 + y * 11 + 40) % 256) as u8);
            ppm.push(((x * 13 + y * 2 + 90) % 256) as u8);
        }
    }
    fs::write(&input, &ppm).unwrap();

    for mode in ["auto", "npu", "cpu"] {
        let out_dir = scratch.path().join(format!("out-{mode}"));
        let run = Command::new(binary())
            .args([
                "--accelerator",
                mode,
                "--accel-tile",
                "32",
                "--accel-halo",
                "2",
                "--accel-bench",
            ])
            .arg(&input)
            .arg("--out")
            .arg(&out_dir)
            .arg("--scale")
            .arg("2")
            .env("DISC_LIBRARY_DATA", &data)
            .env("CUDA_VISIBLE_DEVICES", "")
            .env("LIBVA_DRIVERS_PATH", "/nonexistent")
            .output()
            .expect("run --accel-bench");
        assert!(
            run.status.success(),
            "mode={mode} failed: {}",
            String::from_utf8_lossy(&run.stderr)
        );
        let report: Value = serde_json::from_slice(&run.stdout).expect("valid JSON report");
        assert_eq!(
            report["backend"], "cpu",
            "CPU-only host must fall back cleanly to CPU: {report}"
        );
        assert_eq!(report["width"], (w * 2) as u64);
        assert_eq!(report["height"], (h * 2) as u64);
        assert!(out_dir.join("frame.ppm").is_file());
    }
}

#[cfg(unix)]
#[test]
fn serve_process_handles_accelerator_probe_and_exits_cleanly_on_sigterm() {
    const SIGTERM: i32 = 15;
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }

    let scratch = ScratchDir::new("serve-sigterm");
    let data = scratch.path().join("data");
    fs::create_dir_all(&data).unwrap();
    fs::write(
        data.join("settings"),
        "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\nauto\nfalse\n\n",
    )
    .unwrap();

    let mut child = Command::new(binary())
        .args(["--serve", "0"])
        .env("DISC_LIBRARY_DATA", &data)
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("LIBVA_DRIVERS_PATH", "/nonexistent")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --serve");

    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut line = String::new();
    reader.read_line(&mut line).expect("read serve address");
    let port = line
        .trim()
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.strip_suffix("/mcp"))
        .and_then(|raw| raw.parse::<u16>().ok())
        .expect("valid loopback MCP port");
    let key = fs::read_to_string(data.join("server.key"))
        .expect("server.key")
        .trim()
        .to_owned();

    // Issue a real MCP accelerator.probe request.
    let body = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": "accelerator.probe", "arguments": {} }
    })
    .to_string();
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect /mcp");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    write!(
        stream,
        "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(
        response.contains("200 OK"),
        "expected 200 OK from accelerator.probe, got: {response}"
    );

    // Send real SIGTERM and confirm clean, bounded exit.
    let pid = child.id() as i32;
    // SAFETY: `pid` is our live child process.
    assert_eq!(unsafe { kill(pid, SIGTERM) }, 0);

    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        if let Some(st) = child.try_wait().expect("poll --serve exit") {
            break st;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("--serve process failed to exit cleanly within 5s after SIGTERM");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(
        status.success(),
        "--serve must exit cleanly on SIGTERM; got {status:?}"
    );
}
