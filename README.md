# Disc Library

Self-contained Rust desktop and command-line application for optical disc archival, media conversion, video and tape restoration, internet radio and podcast recording, and live broadcast capture on Linux (`x86_64`, `aarch64`) and Windows (`x86_64`, `aarch64`).

Disc Library ships as standalone binaries (`disc-library`, `disc-node`, and `disc-client`) with no external media toolchains or third-party runtime binaries required. Hardware accelerators and OS audio/video interfaces are discovered dynamically at runtime with multicore CPU fallback.

## Capabilities

- **Optical Disc Archival & Recovery**: Direct optical drive inspection and reading for DVD-Video and Blu-ray discs, key database management, lossless MP4/MKV preservation with selectable audio and subtitle tracks, adaptive deinterlacing, missing-frame gap repair, chapter extraction, and disc mastering.
- **Media & Audio Conversion**: In-process conversion across MP4, M4V, MOV, MKV, M2TS, TS, MPG, VOB, AVI, WMV, FLAC, WAV, M4A, AC-3, MP3, Ogg, AIFF, image sequences, and subtitle tracks. Includes CFR cadence enforcement, CBR, 1-pass/2-pass VBR, CRF, CQP, All-Intra mezzanine output, EBU R128 loudness mastering, lip-sync correction, silence splitting, commercial break analysis, and audio restoration.
- **Video Enhancement & Analog Tape Restoration**: Multicore CPU and hardware-accelerated upscaling, interlaced field handling, chroma alignment, temporal denoising, faded color restoration, dropout and hum cleanup, and keyframe/generation-loss repair.
- **Internet Radio & Podcast Recording**: Station directory and `.m3u`/`.m3u8`/`.pls` playlist import, live stream recording with metadata track splitting, wishlists, scheduled captures, and RSS/Atom podcast downloads.
- **Live Capture & Broadcast Studio**: Standard and Professional studio modes with per-application and per-window audio routing, live LUFS loudness metering, multi-track mixing, scenes and transitions, video/audio filters, replay clip buffers, hotkeys, MIDI control, crash-safe hybrid MP4 recording, virtual camera output, and native RTMP/RTMPS, SRT, RIST, WHIP/WHEP, HLS, DASH, RTSP, and MPEG-TS streaming.
- **Native Desktop UI & Headless Automation**: Direct native GUI on Windows (Win32) and Linux (X11/Wayland) with full CLI parity and local JSON-RPC, MCP, ACP, and A2A automation interfaces.

## Installation

### Prerequisites

- **Rust**: Stable Rust toolchain (2021 edition). Crate dependencies are bundled in `crates/sources/` and configured in `.cargo/config.toml` for offline, reproducible builds.
- **Linux**: Standard C linker (`cc`) and standard desktop/media system libraries present on the target system.
- **Windows**: MSVC build tools and Windows SDK.

### Build from Source

```sh
# Build release binaries (disc-library, disc-node, disc-client)
cargo build --release --bins
```

On Windows, to also build the optional virtual camera COM provider DLL:

```powershell
cargo build --release --manifest-path crates/disc-vcam-source/Cargo.toml
```

### Linux Release Package & Installer

Stage a verified Linux release bundle with checksums, desktop entry, and systemd user service:

```sh
./packaging/linux/build-release.sh
```

Then install from the staged output directory (`target/linux-release-<arch>/`):

```sh
./install-linux.sh
```

To manage the optional background worker service (`disc-node`):

```sh
systemctl --user daemon-reload
systemctl --user enable --now disc-library-node
systemctl --user status disc-library-node
```

### QNAP NAS Worker Package

```sh
./packaging/qnap/build-qpkg.sh
```

## Usage

### Desktop Application

Launch the desktop GUI directly:

```sh
disc-library
```

### Command-Line Interface

```sh
# Inspect hardware capabilities and run a quick encoder/VSR check
disc-library --hw-verify --quick

# List optical drives and inspect a mounted disc
disc-library --drives
disc-library --scan /media/disc

# Probe media tracks and container metadata
disc-library --probe movie.mp4

# Convert media files
disc-library --convert input.mkv output.mp4

# Capture live HLS, DASH, RTSP, or MPEG-TS streams
disc-library --stream-ingest https://example.invalid/live.m3u8 --out ./captures --title "Live Event"

# Record internet radio or manage podcast subscriptions
disc-library --radio-podcast --help

# Inspect, query, or update settings
disc-library --settings-describe
disc-library --settings-get audio.source_filters_json
disc-library --settings-set watch_state.threshold_percent=92.5
disc-library --export settings-backup.txt

# Validate embedded UI widget declarations
disc-library --widget-diagnostics

# Full command reference
disc-library --help
```

### Headless Server & Automation (MCP / ACP / A2A)

Start the local headless server (default port `18767` for desktop service, `18768` for `disc-node` worker):

```sh
disc-library --serve
```

The server binds to loopback by default and exposes Streamable HTTP JSON-RPC 2.0 at `/mcp` with bearer authentication. Keep `.peer` credential files private and never expose the service ports publicly.

Use `disc-client` with a private `.peer` file (line 1: `host:port`, line 2: bearer token):

```sh
disc-client /path/to/worker.peer list
disc-client /path/to/worker.peer call list_upscalers '{}'
disc-client --discover
```

JSON-RPC / MCP clients initialize with `initialize` + `notifications/initialized`, carry the returned `Mcp-Session-Id` header, discover operations via `tools/list`, invoke operations via `tools/call`, and optionally subscribe to `movie://queue` or `studio://events` via `resources/subscribe`.

## Verification

Run the repository quality gates:

```sh
cargo test --test quality_gates
```

## Repository Layout

- `src/` — Application, CLI, desktop GUI, media engines, embedded UI assets (`src/ui_assets/`), runtime lookup tables (`src/data/`), build script (`src/build.rs`), and quality gates (`src/quality_gates.rs`).
- `crates/` — Isolated OS FFI crate (`disc-os-ffi`), Windows virtual camera source (`disc-vcam-source`), and bundled crate archives (`crates/sources/`).
- `packaging/` — Linux installer and systemd unit (`packaging/linux/`), QNAP NAS packaging (`packaging/qnap/`), and Windows icon/resource definitions (`packaging/windows/`).

## License

See [LICENSE](LICENSE).
