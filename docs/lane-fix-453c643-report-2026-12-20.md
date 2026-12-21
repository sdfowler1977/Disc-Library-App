# Lane fix-453c643-npu-stdout-tests-e2e — completion report

Date: 2026-12-20. Branch: `lane-fix-453c643-npu-stdout-tests-e2e`.
Machine: bodhi (CPU-only), builds under `CUDA_VISIBLE_DEVICES=""`,
`nice -n 19`, `CARGO_TARGET_DIR=bloat/target`.

## Final state

- Lane work commit: `0426864e06480fda7ef4aa129d3a61e8ce0a0763`
  ("Send QNN diagnostics to stderr and repair the Windows e2e test suite").
- Rework pass commit: `1966c8c71707a5f01989c95167448d74d87eec0a`
  ("Discover QNN provider packages dynamically and negotiate HTP
  versions") — the two pre-audit defects below; see REWORK PASS.
- Report commit: the commit that carries this file (branch tip).
- Pushed to `origin/lane-fix-453c643-npu-stdout-tests-e2e` (new branch;
  local and remote verified identical). Master untouched, per the brief.
- 0 attribution trailers on every commit (the harness appended a
  Co-authored-by trailer; rewritten away with `git commit-tree`, tree
  byte-identical).

## STEP 0 — merge result

`f9bd66d` merges `origin/master` (`c69ff19`) into the lane's `453c643`,
0 conflicts reported by git, 1 real conflict resolved by hand:
`src/engine_cli.rs` help text — kept both sides (the lane's `--backend`
accelerator selector and master's `--audio-master-check`). Merge commit
carries 0 trailers.

## BLOCKER 1 — QNN stdout pollution ("option 66")

Root cause, two parts:

1. The message ` <E> unexpected GraphHtpSettings option 66` is emitted
   inside the QNN HTP backend itself — SDK-internal and benign on QNN SDK
   2.51 (core API 2.40.0), once per graph create. It is not caused by the
   app's FFI code: every function-table slot offset, the
   `QnnHtpGraph_CustomConfig_t` layout (56 bytes: option u32 at 0, union
   u64[6] at 8) and the config values were verified against the published
   v2.51 headers downloaded under `bloat/qnn-headers-new/`.
2. The stdout pollution happens because `backendCreate` and
   `deviceCreate` were called with `logger = NULL`, so QNN fell back to
   its default log stream — stdout on Windows. The diagnostic line lands
   after the probe JSON and `serde_json` fails with "trailing characters"
   (4 of 12 accelerator tests on SurfaceLT).

Fix (`crates/disc-os-ffi/src/compute/npu_graph.rs`):

- Added `LogCallback`, `LogCreate`, `LogSetLevel` types and exposed QNN
  interface slots 25–27 (`log_create`, `log_set_level`, `log_free`) by
  splitting `other: [usize; 14]` into the trio plus `other: [usize; 11]`;
  const asserts pin offsets 25*8, 26*8, 27*8.
- `log_to_stderr`: renders each message with `vsnprintf` (Windows aarch64
  passes `va_list` as a pointer) and writes a level-tagged (E/W/I/V) line
  to stderr.
- `Handles` gained `logger` and `log_free`; the logger is freed last
  (it outlives the backend and device it is handed to); `close()` and
  `Drop` updated.
- `execute()` now creates the logger with
  `log_create(log_to_stderr, 4 /*VERBOSE*/, &mut logger)` before
  `backendCreate`/`deviceCreate` and passes `h.logger` to both instead of
  `null_mut()`.

Effect: QNN diagnostics go to stderr; stdout stays pure parseable JSON.
The graph execution path is untouched — real HTP (`npu_tiles=3`, API HTP,
Conv2d+DepthToSpace, PSNR 95.046 dB) and Adreno DirectML GPU execution
are unaffected by the logger parameter change. SurfaceLT runtime
confirmation is pending on the owner's device.

## BLOCKER 2 — the three sota_pipeline_e2e failures

1. `accel_kernels::tests::the_capability_scan_reports_only_what_the_os_exposes`
   (`src/accel_kernels.rs`): Windows adds the DirectML engine for a GPU,
   so a GPU-only scan returns 3 entries and CPU+GPU+NPU returns 4. The
   assertions now read `2 + usize::from(cfg!(windows))` and
   `3 + usize::from(cfg!(windows))` — the count states what the OS
   actually exposes on each platform.
2. `sr_engine::tests::upscale_enlarges_the_fused_sequence`
   (`src/sr_engine.rs`): automatic selection reads the tile timing the
   first run recorded, so the second run can land on a different
   precision route (NPU FP16, GPU FP16, or CPU); those routes round the
   same bicubic within one code value, giving ±1 LSB pixel differences.
   The test now asserts equal length and a maximum drift of 1 code, with
   the drift named in the failure message.
3. `screen_capture::studio::encoder::tests::the_packet_file_round_trips`
   (`src/capture/studio/encoder.rs`): on SurfaceLT (ARM64, no HEVC)
   negotiation falls back to AV1 and a machine whose AV1 encoder takes
   the picture at ten bits records P010, so the hardcoded
   `contains("format=NV12")` failed. The test now asserts the
   announcement carries the machine's own negotiated receipt: codec
   label, pixel-format label, and lookahead frame count, all read from
   `config.receipt()`.

## Merge gap fixed in this lane — Windows e2e compilation

The merged Studio and settings trees (master's `recorder.rs`,
`stream.rs`, `settings.rs`) reference seven crate-root modules the sota
test binary does not carry, so `cargo test --test sota_pipeline_e2e`
stopped compiling on Windows ARM64: 47 errors
(`transport_srt` 21, `stream` 10, `engine_cli` 4, `streaming_outputs` 4,
`footage` 3, `audio_mastering` 3, `settings_registry` 2). The branch
compiled there before the merge; the merge broke the owner's SurfaceLT
verification path. Fixed in `tests/sota_pipeline_e2e.rs` plus the new
`tests/support/legacy_footage_shim.rs`:

- Eleven real product modules are now carried at the test crate root,
  all `cfg(windows)`: `transport_srt`, `stream`, `streaming_outputs`,
  `settings_registry`, `audio_mastering`, `hevc_av1`, `dvd_reader`,
  `css`, `footage`, and two special cases below. The SRT tests drive
  real handshakes over loopback UDP, so the transport is the product
  code, not a stand-in.
- `playback`: the real `playback.rs` reaches its route table through
  `include!("audio_route.rs")`, and the route file takes `R`, the `json!`
  macro, `fs` and `Path` from its includer's imports. The test carries a
  wrapper with the same imports and the same include, so
  `crate::playback::iso639_2` — the one item the footage reader takes —
  resolves with product semantics.
- `legacy_footage`: loaded through a shim copy of `src/legacy_footage.rs`
  that names each child (`asf`, `bink`, `dv`, `smacker`, `hevc`) with an
  explicit path. A bare child declaration inside a path-loaded module
  resolves one directory up (proved with a minimal rustc repro: the help
  text names `tests/../src/child.rs`, not `.../legacy_footage/child.rs`).
  This mirrors the existing `support/bdmv_shim.rs` pattern.
- `engine_cli`: the real module reaches across a third of the crate
  root, so the test carries the two consumed entry points
  (`runtime_settings`, `stream_passphrase`) with their product bodies
  copied verbatim.
- `media_pipeline`: added the `pub(crate) use aac_lc::decode_audio`
  re-export for parity with `src/media_pipeline.rs:15` (gated
  `cfg(windows)` — only the Windows capture tree consumes it here).

Note for the device run: the Windows sota binary now carries more tests
than before (the included modules' own `cfg(test)` tests plus the
Studio/recorder/stream/settings tests that could not compile). The
SurfaceLT test count will be higher than the Linux count.

## Verification (exact counts)

Linux, all on this machine per the machine rules:

- `cargo test --test accelerator`: 12 passed, 0 failed.
- `cargo test --test release_gates`: 6 passed, 0 failed.
- `cargo test --test sota_pipeline_e2e`: 548 passed, 0 failed,
  2 ignored (both pre-existing, e.g. the scratch-fixture experiment).
- `cargo test --bin disc-library the_packet_file_round_trips`: 1 passed,
  0 failed. (The encoder test runs on Linux through the bin root —
  `src/screen_capture.rs` includes the studio tree ungated — while the
  sota test gates `screen_capture::studio` on `cfg(windows)`.)
- `cargo check --target aarch64-pc-windows-msvc --all-targets`: 0
  errors (was 47). The plain workspace check stays clean.
- A fresh recheck of the sota crate on the Windows target emits the same
  7 warnings as before this change; the new section adds none.

Not run here, pending on the owner's device: the SurfaceLT runtime
(`--accel-probe`/`--accel-bench` JSON parse with the logger fix, and the
sota suite on Windows). bodhi is CPU-only with no Windows ARM64
execution, so the logger fix and the new sota-binary modules are proved
by compilation here and by execution on SurfaceLT.

Pre-existing, untouched by this lane (each verified untouched via diff
against the merge commit):

- `disc-node` bin warning: unused `aac_lc::decode_audio` re-export in
  `src/media_pipeline.rs:15` (master's file; the node bin does not carry
  the legacy footage decoder that consumes it).
- `disc-os-ffi` warning: `driver_from_uevent` never used — proved
  pre-existing by stashing this lane's npu_graph change and re-checking.
- The 48th pre-existing error class from the merge (Windows
  `--all-targets`) is resolved by this lane's test-harness work above.

## REWORK PASS (2026-12-20) — dynamic package discovery, provider negotiation

Two pre-audit defects reworked on top of the completion report above.
Work commit: `1966c8c71707a5f01989c95167448d74d87eec0a`
("Discover QNN provider packages dynamically and negotiate HTP versions",
4 files changed, 827 insertions, 101 deletions). Trailer census 0; no
ai-attribution note on the commit object.

### Defect 1 — dynamic OS WinML/QNN EP package discovery

`crates/disc-os-ffi/src/compute/npu_package.rs` no longer carries a
hardcoded FAMILIES array. Installed Qualcomm QNN Execution Provider
packages are discovered at runtime from the Windows registry:

- Enumerates `SOFTWARE\Microsoft\Windows\CurrentVersion\Appx\
  AppxAllUserStore\Applications` and `SOFTWARE\Microsoft\Windows\
  CurrentVersion\AppModel\Repository\Packages`
  (RegOpenKeyExW / RegEnumKeyExW / RegQueryInfoKeyW / RegQueryValueExW,
  i32 returns matching the crate's existing registry FFI convention in
  `signal.rs` and `capture_devices.rs`).
- Matches case-insensitive "qualcomm" + "qnn" substrings in package full
  names; parses the semantic version out of
  `Name_Version_Architecture_ResourceId` and orders packages so newer
  versions are tried first.
- Resolves each install root via GetPackagePathByFullName with an
  InstallLocation registry fallback, probing
  `ExecutionProvider\QnnHtp.dll` then `QnnHtp.dll` under the root.
- FindPackagesByPackageFamily is queried only for discovered family
  names, never for a pinned list.

The pure logic (family matching, version parsing/ordering, DLL candidate
paths) lives in platform-neutral functions, so its unit tests run on
every platform including Linux; only the registry and WinML calls are
`cfg(windows)`.

### Defect 2 — dynamic QNN provider / API version negotiation

`crates/disc-os-ffi/src/compute/npu_graph.rs` previously took the first
provider returned by `QnnInterface_getProviders`. It now collects every
provider and selects the highest compatible HTP provider through the new
`crates/disc-os-ffi/src/compute/npu_provider.rs` module:

- Compatibility: backend_id 6 (HTP), or backend_id 0 when exactly one
  provider is reported (single-provider null convention); core API major
  must be 2.
- Among compatible providers the highest
  (core_minor, core_patch, backend_major, backend_minor, backend_patch)
  tuple wins; ties keep the first listed provider.
- Required function pointers including log_create are verified; log_free
  is now `Option<Free>` so providers that do not export it degrade
  gracefully instead of aborting the load.
- The hardcoded 8 MB VTCM cap (VTCM_SIZE_IN_MB) is removed; the fp16
  precision config is kept, and graphCreate is retried without custom
  configs when the backend rejects them.

### Verification (exact counts, re-run fresh after the rework)

Linux, bodhi, same machine rules as above
(`CUDA_VISIBLE_DEVICES=""`, `nice -n 19`,
`CARGO_TARGET_DIR=bloat/target`):

- `cargo test -p disc-os-ffi`: 46 passed, 0 failed (was 28; +18 new
  unit tests — 11 in npu_provider, 7 in npu_package; the baseline
  carried 0 tests in these modules).
- `cargo check --target aarch64-pc-windows-msvc --all-targets`: 0 errors
  (only the pre-existing warning baseline).
- `cargo test --test accelerator`: 12 passed, 0 failed.
- `cargo test --test release_gates`: 6 passed, 0 failed.
- `cargo test --test sota_pipeline_e2e`: 548 passed, 0 failed, 2 ignored.

Still pending on the owner's SurfaceLT device: runtime confirmation that
the discovered package loads, the negotiated provider executes, and the
VTCM removal changes nothing on real HTP.

## MSVC LINK FIX PASS (2026-12-20) — log_to_stderr names no C symbol

Work commit: `f3fd66ed0cb1b325dd6aacf1ee1da9b0ce81f378`
("Render QNN log lines without vsnprintf so MSVC links", 2 files
changed, 25 insertions, 27 deletions). Trailer census 0; no
ai-attribution note on the commit object. This pass supersedes two
statements above: the BLOCKER 1 bullet describing `log_to_stderr` as
rendering each message with `vsnprintf`, and the Verification bullet
calling the `driver_from_uevent` warning pre-existing and untouched.

### The failure this pass fixes

The pre-audit Windows build on the owner's SurfaceLT failed to link
`disc-library` on `aarch64-pc-windows-msvc`:

```text
error LNK2019: unresolved external symbol vsnprintf referenced in
               function disc_os_ffi::compute::npu_graph::log_to_stderr
msvcrt.lib(vsnprintf.obj) : error LNK2001: unresolved external symbol
               vsnprintf
msvcrt.lib(vsnprintf.obj) : error LNK2001: unresolved external symbol
               _vsnprintf
fatal error LNK1120: 2 unresolved externals
```

The MSVC universal CRT implements `vsnprintf` as an inline wrapper in its
headers and does not export it to the linker; `msvcrt.lib` carries a stub
object that references `vsnprintf` and `_vsnprintf` without defining
either. Those two were the only unresolved externals in the failed link.

### The fix

`log_to_stderr` now names no C symbol at all. Each QNN message is written
to `std::io::stderr()` as one line — `[qnn level={level}
ts={timestamp}] {fmt}` — from `CStr::from_ptr` with a null check (a null
format is reported as `(null)` rather than read), so stdout stays pure
JSON and no import library joins the link line. The trade: printf
arguments are no longer expanded. The QNN v2.51 contract in
`bloat/qnn-headers-new/QnnLog.h` still passes `fmt`, `level`,
`timestamp` and `va_list`; the callback receives the `va_list` but does
not consume it, so its ABI is unchanged on every Windows target. With no
C symbol left to resolve, the failure class above is gone by
construction on `aarch64-pc-windows-msvc` and
`x86_64-pc-windows-msvc`; the Linux build is unaffected (`npu_graph` is
`cfg(windows)`).

`driver_from_uevent` (`crates/disc-os-ffi/src/accel.rs`) is now gated
`#[cfg(target_os = "linux")]`: its only caller is the Linux `gpus()`, and
the gate removes the one `disc-os-ffi` warning recorded above as
pre-existing. No `#[allow(dead_code)]` was added anywhere; the tree-wide
count stays at 96.

### Verification (exact counts, bodhi, fresh after the change)

Same machine rules (`CUDA_VISIBLE_DEVICES=""`, `nice -n 19`,
`CARGO_TARGET_DIR=bloat/target`):

- `cargo test -p disc-os-ffi`: 46 passed, 0 failed.
- `cargo check --all-targets` on Linux: 534 warnings before the change
  and 534 after, with an identical location set — zero new warnings.
- `cargo check --target aarch64-pc-windows-msvc --all-targets`: the only
  location delta against the pre-fix log is the removed
  `crates/disc-os-ffi/src/accel.rs:170` warning; `disc-os-ffi` goes from
  1 warning to 0 and the new logger compiles cleanly.
- `cargo check -p disc-os-ffi --target x86_64-pc-windows-msvc
  --all-targets`: 0 warnings. The `x86_64-pc-windows-msvc` rustup target
  was added on bodhi for this check.

Bodhi has no MSVC linker, so the link itself is verified on the
SurfaceLT as with every Windows claim above: rebuild both Windows
targets, confirm stdout stays pure JSON and the QNN diagnostics arrive on
stderr, together with the runtime confirmations the rework pass left
pending.
