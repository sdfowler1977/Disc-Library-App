# Disc Library

Self-contained Rust desktop and command-line application for optical disc archival, media conversion, video and tape restoration, internet radio and podcast recording, and live broadcast capture on Linux (`x86_64`, `aarch64`) and Windows (`x86_64`, `aarch64`).

Disc Library ships as standalone binaries (`disc-library`, `disc-node`, and `disc-client`) with no external media toolchains or third-party runtime binaries required. Hardware accelerators and OS audio/video interfaces are discovered dynamically at runtime with multicore CPU fallback.

## Capabilities

- **Optical Disc Archival & Recovery**: Direct optical drive inspection and reading for DVD-Video and Blu-ray discs, key database management, lossless MP4/MKV preservation with selectable audio and subtitle tracks, adaptive deinterlacing, missing-frame gap repair, chapter extraction, and disc mastering.
- **Media & Audio Conversion**: In-process conversion across MP4, M4V, MOV, MKV, M2TS, TS, MPG, VOB, AVI, WMV, FLAC, WAV, M4A, AC-3, MP3, Ogg, AIFF, Sun/NeXT AU (`.au`/`.snd`, including G.711 mu-law/A-law, linear PCM, IEEE float, and G.726/G.722 ADPCM), SOL (`.sol`, `.aud`, `.sfx`, including sequential resource collections, signed/unsigned 8-bit and 16-bit PCM, and 8-bit/16-bit DPCM), image sequences, and subtitle tracks. Includes delivery presets, anamorphic pixel aspect ratio preservation, CFR cadence enforcement, CBR, 1-pass/2-pass VBR, CRF, CQP, All-Intra mezzanine output, EBU R128 loudness mastering, lip-sync correction, silence splitting, commercial break analysis, and audio restoration.
- **Video Enhancement & Analog Tape Restoration**: Multicore CPU and hardware-accelerated upscaling, interlaced field handling, chroma alignment, temporal denoising, faded color restoration, dropout and hum cleanup, and keyframe/generation-loss repair.
- **Internet Radio & Podcast Recording**: Station directory and `.m3u`/`.m3u8`/`.pls` playlist import, live stream recording with metadata track splitting, wishlists, scheduled captures, and RSS/Atom podcast downloads.
- **Live Capture & Broadcast Studio**: Standard and Professional studio modes with per-application and per-window audio routing, live LUFS loudness metering, multi-track mixing, scenes and transitions, video/audio filters, replay clip buffers, hotkeys, MIDI control, crash-safe hybrid MP4 recording, virtual camera output, and native RTMP/RTMPS, SRT, RIST, WHIP/WHEP, HLS, DASH, RTSP, and MPEG-TS streaming.
- **Library Catalog & Credits Search**: Local library indexing with actor/director tag search and concurrent multi-source online metadata fetching.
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

### Optional Hexagon V73 CDSP Signal Kernel

`crates/disc-os-ffi/dsp/` contains the freestanding Rust Hexagon V73 arithmetic kernel (`src/lib.rs`), its minimal FastRPC and optional-queue C ABI shim (`signal.c`, `signal.h`), and the prebuilt `disc_signal.so` shared object (staged beside the Windows ARM64 executable by `src/build.rs` and loaded via `crates/disc-os-ffi/src/signal.rs` when present in the device CDSP search path). FastRPC methods 0/1 open and close the module; methods 2/3 run the 16-byte request contract on row-major FP16 buffers for separable scale-1 (`[1, 6, 1] / 8`) and scale-2 phase filtering (output clamped to `[0, 1]`); method 4 runs zero-padded FP32 3x3 cross-correlation convolution on CHW input, OIHW weights, and CHW output. To regenerate `disc_signal.so` offline, build `crates/disc-os-ffi/dsp/Cargo.toml` for `hexagon-unknown-none-elf` with `RUSTC_BOOTSTRAP=1 RUSTFLAGS='-C target-cpu=hexagonv73'` and `-Z build-std=core --release --offline`, compile `signal.c` with `clang --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b -O2 -ffreestanding -fPIC -ffunction-sections -fdata-sections -fvisibility=hidden`, and link both with `rust-lld -flavor gnu -shared --gc-sections --strip-all --exclude-libs ALL -T crates/disc-os-ffi/dsp/sections.ld`.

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

# Import Sun/NeXT AU audio files (PCM, float, G.711, G.726/G.722 ADPCM)
disc-library --au-import '{"source":"greeting.au","output":"greeting.wav","bitrate_kbps":0}'

# Analyze or import SOL audio files and sequential .AUD/.SFX resource collections
disc-library --sol_audio_import '{"source":"track.sol"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"analyze"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"import","record_index":0,"output":"track.wav"}'

# Browse, plan, and export delivery presets
disc-library --delivery-presets '{"action":"list"}'
disc-library --delivery-presets '{"action":"plan","preset":"vod-upload-1080p","duration_seconds":60}'
disc-library --delivery-presets '{"action":"export","output":"presets.json"}'

# Query multiple metadata sources concurrently for actor/director credits
disc-library --actor-director-tag-search '{"action":"online_search","director":"Denis Villeneuve","metadata_sources":["catalog_a","catalog_b"],"source_workers":4}'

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

### Sun/NeXT AU Audio Import

Open **Operations → AU import**, select a Sun/NeXT `.au` or `.snd` file and choose an output path, or run `--au-import` on the command line (and `au_import` over JSON-RPC/MCP). The decoder detects files by the `.snd` magic regardless of filename or extension, preserves the declared sample rate and channel count, carries any annotation `title` to the output track, and writes to any published audio or video container format (`wav`, `flac`, `alac`, `m4a`, `mp4`, `mov`, `mp3`, `mp2`, `aac`, `ac3`, `aiff`, `aifc`, `ogg`, or `opus`).

Supported encodings:

| Encoding | Code | Reported bit depth |
| --- | ---: | ---: |
| 8-bit ISDN mu-law (G.711) | 1 | 16 |
| 8-bit signed linear PCM | 2 | 8 |
| 16-bit signed big-endian linear PCM | 3 | 16 |
| 24-bit signed big-endian linear PCM | 4 | 24 |
| 32-bit signed big-endian linear PCM | 5 | 32 |
| 32-bit big-endian IEEE float | 6 | 32 |
| 64-bit big-endian IEEE float | 7 | 64 |
| G.726 4-bit ADPCM | 23 | 16 |
| G.722 64 kbit/s sub-band ADPCM | 24 | 16 |
| G.726 3-bit ADPCM | 25 | 16 |
| G.726 5-bit ADPCM | 26 | 16 |
| 8-bit ISDN A-law (G.711) | 27 | 16 |
| G.726 2-bit ADPCM (`7262` private tag) | `0x37323632` | 16 |

The ADPCM family (codes 23–26 and `0x37323632`) is mono and expands in pure Rust to 16-bit linear PCM (G.726 2/3/4/5-bit LSB-first codewords and G.722 64 kbit/s dual-band adaptive predictor with 12-tap QMF synthesis). Float64 sources retain exact 64-bit samples through writers that support them.

Request fields: `source` (required), `output` (required), `track` (default `0`; single-track only), `format` (default `auto`), `bitrate_kbps` (default `0`), `workers` (default `0` for automatic multicore chunked decoding; ADPCM decodes sequentially on one core), `resource_mode` (`auto`, `standard`, `performance`, or `yolo`), and `overwrite` (default `false`). Standing preferences can be set via `au_import.*` settings (e.g., `--settings-set au_import.workers=4`); explicit request fields override saved defaults. Malformed, truncated, misaligned, or unsupported inputs return scoped errors, self-replacement (`output` equal to `source`) is refused, and symlinked output ancestors are rejected before decoding starts.

### SOL Audio Import

Open **Operations → SOL audio import**, select a SOL (`.sol`, `.aud`, or `.sfx`) file or sequential SOL resource collection, and choose **Analyze file** to review its header and sequential records, or **Import track** to publish a decoded `.wav`, `.flac`, or `.m4a` copy through a hidden staging file. The source stays untouched and an existing output is never replaced unless `overwrite` is `true`.

```sh
disc-library --sol_audio_import '{"source":"track.sol"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"analyze"}'
disc-library --sol_audio_import '{"source":"RESOURCE.AUD","action":"import","record_index":3,"output":"track_3.wav"}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.m4a","bitrate_kbps":192}'
disc-library --sol_audio_import '{"source":"track.sol","action":"import","output":"track.wav","low_pass_filter":true}'
```

The served `sol_audio_import` tool accepts the same JSON fields directly or under `input`. Set standing defaults with `--settings-set 'sol_audio_import={"pcm_endianness":"big_endian"}'` or in Settings; explicit request values override saved defaults, while `source`, `output`, `record_index`, and `overwrite` stay request-scoped.

| Field | Default | Meaning |
| --- | --- | --- |
| `source` | Required | Standalone `.sol` file or sequential `.aud`/`.sfx` SOL resource collection |
| `action` | `analyze` | `analyze` reports the selected header and all sequential records; `import` decodes and publishes the output |
| `record_index` | `0` | Zero-based sequential record index to inspect or import |
| `output` | Empty | Destination for `import`, ending in `.wav`, `.flac`, or `.m4a` |
| `pcm_endianness` | `little_endian` | Byte order for 16-bit PCM (`little_endian`, `little`, `le`, `big_endian`, `big`, `be`) |
| `workers` | `0` | `0` selects all available CPU cores; positive values request that exact count without capping while starting only as many worker threads as frame tasks (`min(total_frames, workers)`) |
| `bitrate_kbps` | `0` | Positive M4A bitrate in kbps (required for `.m4a` output, validated against ISO/IEC 14496-3 AAC-LC channel bitrate bounds; unused for lossless `.wav` and `.flac`) |
| `overwrite` | `false` | Allow atomic replacement of an existing output |
| `low_pass_filter` | `false` | Apply the format reference low-pass filter `FilteredSound[i] = (Sound[i] + Sound[i+2]) / 2` to decoded samples |

Both documented container layouts are supported: the classic 13-byte `AUDHeader` (`bShift >= 11`, payload at `offset + bShift + 2`, 32-bit little-endian `dwDataSize` at offsets `9..13`) and the modern 11-byte header (payload at `offset + 11`, 16-bit little-endian size at offsets `9..11`). Sequential `.aud`/`.sfx` collections store back-to-back `SOL\0` records ending at exact EOF; truncated records, unexplained trailing bytes, incomplete trailing PCM samples or stereo PCM frames, and zero-frame imports are refused with scoped errors and write nothing.

Flag bits follow the audio container reference: `0x01` DPCM compression, `0x04` 16-bit audio, `0x08` signed sample coding, and `0x10` stereo audio. Uncompressed PCM decodes unsigned 8-bit (`pcm_u8`: `(sample - 128) * 256`), signed 8-bit (`pcm_s8`: `(sample as i8) * 256`), unsigned 16-bit (`pcm_u16_le`/`pcm_u16_be`: `(sample ^ 0x8000) as i16`), and signed 16-bit (`pcm_s16_le`/`pcm_s16_be`). Compressed DPCM decodes 16-bit ADPCM (`dpcm16`, 128-entry `SOLTable7bit` clipped to `-32768..=32767`), old-variant 8-bit DPCM (`dpcm8_old`, version `0x8D`), and new-variant 8-bit DPCM (`dpcm8_new`, version `0x0D`, states starting at `0x80` clipped to `0..=255`). PCM decodes in frame-aligned chunks across worker threads; DPCM decodes sequentially on the calling thread with cancellation checks. Memory reservations account for co-resident record payload, parallel PCM chunks, decoded `i16`, widened `i32`, and encoder buffers (4096-frame WAV/FLAC blocks per RFC 9639, and 1024-sample / 6144-bit-per-channel AAC-LC frames per ISO/IEC 14496-3).

Research references:
- Audio container write-up — <https://wiki.multimedia.cx/index.php/Sierra_Audio>
- DPCM coding write-up — <https://wiki.multimedia.cx/index.php/Sierra_DPCM>
- AUD/SFX resource layout write-up — <https://www.wiki.sierrahelp.com/index.php/AUD>
- Sequential SOL collection notes — <https://old-file-viewer.bobpritchett.com/docs/sierra-audio-format/>

### Delivery Presets

Choose **Operations → Delivery presets** or run `--delivery-presets` on the command line (and `delivery_presets` over JSON-RPC/MCP) to browse, customize, and validate delivery target presets without altering existing playback delivery profiles (`delivery_profiles`).

Built-in presets cover archival mastering (`archival-master`), broadcast mastering (`broadcast-mastering`), web streaming (`web-streaming`), VOD upload (`vod-upload-1080p`), live broadcast (`live-broadcast-1080p60`), mobile playback (`mobile-playback`), optical disc targets (`optical-dvd`, `optical-bluray`), and editing intermediate (`editing-intermediate`).

Supported actions are `list`, `catalog`, `plan`, `add`, `replace`, `remove`, `import`, and `export`. `plan` estimates total, video, and audio byte sizes and reports target compatibility checks (including DVD and HD/UHD Blu-ray picture, bitrate, and GOP limits) without clamping override values. Write actions (`add`, `replace`, `remove`, `import`) persist the updated catalog in `delivery_presets.catalog`, while `delivery_presets.overrides` and `delivery_presets` store optional default override tokens and request defaults.

### Concurrent Online Metadata Fetching

In **Operations → Actor & director tag search**, choose **Online search** or enable `online` on **Search** to query multiple configured metadata sources in parallel. Pass `metadata_sources` as a JSON array or a comma-, semicolon-, pipe-, or newline-separated list of source names or explicit URLs. Set `source_workers` to `0` for automatic multicore worker selection, or pass any positive count to run that many worker threads across the requested sources (`--settings-set library.credits.source_workers=4`).

The served `actor_director_tag_search` RPC/MCP operation accepts the same `metadata_sources` and `source_workers` fields and supports cancellation while streaming responses. Worker count resolution follows explicit `source_workers`, then explicit `workers`, then `library.credits.source_workers`, then automatic multicore sizing. Results are assembled in deterministic source and record order, per-source failures are isolated in `source_errors` with `online_status` set to `"partial"` when any source succeeds, and in-flight metadata memory is accounted against the shared resident memory budget. Local library files remain untouched unless credits are explicitly applied.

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
