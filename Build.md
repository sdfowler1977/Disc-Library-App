# Building & Testing Disc Library

Disc Library is a single pure-Rust workspace (`disc-library` desktop/CLI, `disc-node` compute/media worker, `disc-client` CLI, and `crates/disc-os-ffi` isolated OS ABI crate). There are **zero third-party runtime binaries** (no `ffmpeg`, `ffprobe`, `vlc`, `obs`, or `python`) and **zero bundled QNN/CUDA/NVENC SDK libraries**—OS/driver runtimes are discovered dynamically at runtime.

See **[BUILD_PLAN.md](BUILD_PLAN.md)** for the full State-of-the-Art architecture and completed progress ledger.

## Prerequisites

- **Rust**: Stable toolchain (2021 edition).
- **Windows**: MSVC build tools + Windows SDK (Win32, D3D11/D3D12, DXGI, Media Foundation, `mfsensorgroup.dll`, WinHTTP, Schannel, WASAPI).
- **Linux**: Standard C linker (`cc`/`rust-lld`) and system libraries present at runtime (`libX11`, `libgtk-3`, `libcairo`, `libpangocairo`, `libssl`, optional `libcuda.so.1` / `libnvidia-encode.so.1` / `libva.so.2` / `libva-drm.so.2` / `libvulkan.so.1` / `libpipewire-0.3.so.0` / `libpulse-simple.so.0` / `libasound.so.2`).

## Release Builds (Stripped ThinLTO)

```powershell
# Windows ARM64 (Snapdragon X Elite / X2) + Windows Virtual Camera COM Provider DLL
cargo build --release --bins
cargo build --release --manifest-path crates/disc-vcam-source/Cargo.toml

# Windows x64 cross-check / build
cargo check --bins --target x86_64-pc-windows-msvc
cargo build --release --target x86_64-pc-windows-msvc --bins

# Linux x86_64 / aarch64 (DGX Spark / QNAP) cross-check / build
cargo check --bins --target x86_64-unknown-linux-gnu
cargo build --release --target x86_64-unknown-linux-gnu --bins
# On Linux hosts: ./packaging/linux/build-release.sh  or  ./packaging/qnap/build-qpkg.sh
```

## Verification Suites

```powershell
# Isolated OS FFI crate (includes zero-copy D3D11 WGC->HW MFT 1080p bench, HW AV1 1080p bench, Windows Virtual Camera, Wayland PipeWire/VA-API, Linux audio, Annex-B/hvcC/av1C, TLS, NPU)
cargo test -p disc-os-ffi -- --test-threads=1

# Core library unit suite (219+ tests, including HLS/DASH/RTSP/MPEG-TS Direct Stream Ingest E2E)
cargo test --lib

# Studio capture, RTMP/RTMPS/E-RTMP v2/SRT/WHIP (Opus CELT + DTLS 1.2 + SRTP + STUN), HW MFT/NVENC/VA-API/CABAC, Audio Restoration & LUFS (110+ tests)
cargo test --bin disc-library "screen_capture::studio::"

# Desktop GUI E2E, Pro Studio workspace, Settings studio.json round-trip & live Replay Clip tests
cargo test --bin disc-library "ui::ui_tests::" -- --test-threads=1

# MP4 lossless title metadata, chapter rescue, damaged-disc recovery, AACS, MKV/FLAC converter & VSR tests
cargo test --bin disc-library "media_pipeline::mp4"
cargo test --bin disc-library "chapter_rescue"
cargo test --bin disc-library "vsr_engine"
```

## Useful CLI Commands

```text
--drives                                      List optical drives and mounted discs
--scan DISC_ROOT                              Inspect DVD / Blu-ray structure
--probe VIDEO                                 Pure-Rust container/stream probe
--hw-verify [--quick]                         Cross-platform live hardware matrix & VSR/H.264/AAC smoke verification
--hw-soak verify|movie|capture [flags]         Repeat a hardware, full-movie or live-capture soak and report the telemetry
--vsr-status                                  Inspect active HardwareProfile & VSR architecture routing
--accel-probe                                 Probe DXCore/DirectML/WinML QNN/CUDA accelerators
--vcam-status                                 Inspect Windows Virtual Camera COM & MFCreateVirtualCamera readiness
--vcam-register [DLL_PATH]                    Register per-user HKCU COM server for disc_vcam_source.dll (zero admin)
--vcam-unregister                             Remove per-user HKCU COM registration for disc_vcam_source.dll
--aacs-status [KEYDB_PATH]                    Inspect Blu-ray AACS KEYDB.cfg & BD+ readiness
--aacs-import PATH_TO_KEYDB.CFG               Validate and install KEYDB.cfg atomically for Blu-ray AACS decryption
--convert INPUT OUTPUT [options]              Universal pure-Rust video/FLAC/WAV/M4A/AC3/SRT converter
--stream-ingest URL --out DIR --title NAME    Pure-Rust HLS / MPEG-DASH / RTSP / MPEG-TS direct stream capture
--set-title VIDEO.mp4 "Clean Movie Title"     Losslessly update MP4 ©nam title metadata in place
--serve [PORT]                                Headless MCP/JSON-RPC server (default port 18767)
--help                                        Full CLI reference
```
