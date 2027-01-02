# Disc Library

Self-contained Rust desktop and command-line application for optical disc archival, media conversion, video and tape restoration, internet radio and podcast recording, and live broadcast capture on Linux (`x86_64`, `aarch64`) and Windows (`x86_64`, `aarch64`).

Disc Library ships as standalone binaries (`disc-library`, `disc-node`, and `disc-client`) with no external media toolchains or third-party runtime binaries required. Hardware accelerators and OS audio/video interfaces are discovered dynamically at runtime with multicore CPU fallback.

## Capabilities

- **Optical Disc Archival & Recovery**: Direct optical drive inspection and reading for DVD-Video and Blu-ray discs, key database management, lossless MP4/MKV preservation with selectable audio and subtitle tracks, adaptive deinterlacing, missing-frame gap repair, chapter extraction, and disc mastering.
- **Media & Audio Conversion**: In-process conversion across MP4, M4V, MOV, MKV, M2TS, TS, MPG, VOB, AVI, WMV, FLAC, WAV, M4A, AC-3, MP3, Ogg, AIFF, Sun/NeXT AU (`.au`/`.snd`, including G.711 mu-law/A-law, linear PCM, IEEE float, and G.726/G.722 ADPCM), image sequences, and subtitle tracks. Includes delivery presets, anamorphic pixel aspect ratio preservation, CFR cadence enforcement, CBR, 1-pass/2-pass VBR, CRF, CQP, All-Intra mezzanine output, EBU R128 loudness mastering, lip-sync correction, silence splitting, commercial break analysis, watch-folder conversion queue completion actions (opt-in sleep or orderly shutdown with crash-safe notices, cancellation, failed-job policies, and durable receipts), and audio restoration.
- **Video Enhancement & Analog Tape Restoration**: Multicore CPU and hardware-accelerated upscaling, interlaced field handling, chroma alignment, temporal denoising, faded color restoration, dropout and hum cleanup, and keyframe/generation-loss repair.
- **Internet Radio & Podcast Recording**: Station directory and `.m3u`/`.m3u8`/`.pls` playlist import, live stream recording with metadata track splitting, wishlists, scheduled captures, and RSS/Atom podcast downloads.
- **Live Capture & Broadcast Studio**: Standard and Professional studio modes with named custom capture profiles (for Basic capture, Studio recording, and live streaming while preserving built-in delivery profiles and presets), per-application and per-window audio routing, live LUFS loudness metering, multi-track mixing, scenes and transitions, video/audio filters, replay clip buffers, hotkeys, MIDI control, crash-safe hybrid MP4 recording, virtual camera output, and native RTMP/RTMPS, SRT, RIST, WHIP/WHEP, HLS, DASH, RTSP, and MPEG-TS streaming.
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

# Browse, plan, and export delivery presets
disc-library --delivery-presets '{"action":"list"}'
disc-library --delivery-presets '{"action":"plan","preset":"vod-upload-1080p","duration_seconds":60}'
disc-library --delivery-presets '{"action":"export","output":"presets.json"}'

# Manage, validate, apply, and record with custom capture profiles
disc-library --custom-capture-profiles list
disc-library --custom-capture-profiles create '{"name":"Studio-1080p60","container":"mp4","video_codec":"h264","rate_control":"vbr","bitrate_kbps":12000,"max_bitrate_kbps":16000,"width":1920,"height":1080,"scaling_mode":"fit","scaling_filter":"lanczos","fps_num":60000,"fps_den":1001,"frame_timing":"cfr","audio_codec":"aac","audio_channels":"stereo","audio_sample_rate_hz":48000,"audio_bitrate_kbps":256}'
disc-library --custom-capture-profiles apply '{"profile":"Studio-1080p60","target":"studio"}'

# Generate, inspect, and export playback preview thumbnails
disc-library --playback-preview-thumbnails '{"action":"generate","source":"movie.mov","interval_seconds":5.0}'
disc-library --playback-preview-thumbnails '{"action":"status","source":"movie.mov"}'
disc-library --playback-preview-thumbnails '{"action":"regenerate","source":"movie.mov"}'
disc-library --playback-preview-thumbnails '{"action":"lookup","source":"movie.mov","position_ms":12500}'
disc-library --playback-preview-thumbnails '{"action":"export","source":"movie.mov","sheet_rows":4,"sheet_columns":5}'
disc-library --playback-preview-thumbnails '{"action":"cancel","source":"movie.mov"}'

# Measure and write ReplayGain tags without re-encoding the audio
disc-library --replay-gain-tagging '{"action":"analyze","source":"track.wav"}'
disc-library --replay-gain-tagging '{"action":"write","sources":["01.wav","02.wav"],"output_directory":"album","album_title":"Silver Lining","album_artist":"The Quiet Hours"}'

# Configure opt-in sleep or orderly shutdown after the conversion queue finishes
disc-library --conversion-queue-completion-actions '{"action":"status"}'
disc-library --conversion-queue-completion-actions '{"action":"configure","power":"sleep","countdown_seconds":60,"failed_jobs":"skip","backend":"os"}'

# Query multiple metadata sources concurrently for actor/director credits
disc-library --actor-director-tag-search '{"action":"online_search","director":"Denis Villeneuve","metadata_sources":["catalog_a","catalog_b"],"source_workers":4}'

# Preview or run verified copy repair on damaged files or disc folders
disc-library --verified-copy-repair '{"source":"damaged.m2v","copies":["copy-a.m2v","copy-b.m2v"],"output":"repaired.m2v","action":"repair"}'

# Master and verify ISO 9660 / UDF optical disc images
disc-library --disc-mastering master_iso '{"sources":["movie.mp4"],"output":"archive.iso","volume_label":"ARCHIVE","filesystem":"iso9660_udf"}'
disc-library --disc-mastering verify '{"path":"archive.iso"}'

# Install, configure, and run user-installed processing extensions
disc-library --processing-extensions list
disc-library --processing-extensions install '{"manifest":"my_filter.json"}'
disc-library --processing-extensions process '{"ids":["pattern_source","my_filter"],"output":"filtered.discri","width":640,"height":360,"frames":16}'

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

Request fields: `source` (required), `output` (required), `track` (default `0`; single-track only), `format` (default `auto`), `bitrate_kbps` (default `0`), `workers` (default `0` for automatic multicore chunked decoding; ADPCM decodes sequentially on one core), `resource_mode` (`auto`, `standard`, `performance`, or `yolo`), and `overwrite` (default `false`). The import report records `decode_workers_used` for the measured AU decode stage (`1` for sequential ADPCM regardless of payload size) and `workers_used` for peak worker participation across the full import job (decode plus output encoding). Standing preferences can be set via `au_import.*` settings (e.g., `--settings-set au_import.workers=4`); explicit request fields override saved defaults. Malformed, truncated, misaligned, or unsupported inputs return scoped errors, self-replacement (`output` equal to `source`) is refused, and symlinked output ancestors are rejected before decoding starts.

### Core Audio Format (CAF) Audio Import

Open **Operations → CAF audio import**, select a `.caf` file and choose an output path, or run `--caf-audio-import` on the command line (and `caf_audio_import` over JSON-RPC/MCP). The pure-Rust CAF reader detects files by the `caff` header, parses `'desc'`, `'data'`, `'pakt'`, `'chan'`, `'kuki'`, and `'info'` chunks (supporting both indexed `CAFStringID` offset tables and sequential NUL-terminated key/value strings), decodes linear PCM (`lpcm`, `twos`, `sowt` — 8/12/16/18/20/24/32-bit signed integers and 32/64-bit floats, big- and little-endian, packed and high-aligned unpacked) across the multicore CPU pool, and decodes G.711 mu-law/A-law, ALAC, MPEG Layer II/III, and AAC-LC sequentially.

Request fields: `source` (required), `output` (required), `format` (default `auto`), `bitrate_kbps` (default `0`), `gain_db` (default `0`), `workers` (default `0` for automatic budget-driven multicore selection), `resource_mode` (`auto`, `standard`, `performance`, or `yolo`), and `overwrite` (default `false`). Parsed `'info'` metadata is returned in the import response, exposed to library indexing and `--media-metadata`, and carries `title` to the output track. Malformed or truncated chunks return scoped errors without writing partial outputs.

### Delivery Presets

Choose **Operations → Delivery presets** or run `--delivery-presets` on the command line (and `delivery_presets` over JSON-RPC/MCP) to browse, customize, and validate delivery target presets without altering existing playback delivery profiles (`delivery_profiles`).

Built-in presets cover archival mastering (`archival-master`), broadcast mastering (`broadcast-mastering`), web streaming (`web-streaming`), VOD upload (`vod-upload-1080p`), live broadcast (`live-broadcast-1080p60`), mobile playback (`mobile-playback`), optical disc targets (`optical-dvd`, `optical-bluray`), and editing intermediate (`editing-intermediate`).

Supported actions are `list`, `catalog`, `plan`, `add`, `replace`, `remove`, `import`, and `export`. `plan` estimates total, video, and audio byte sizes and reports target compatibility checks (including DVD and HD/UHD Blu-ray picture, bitrate, and GOP limits) without clamping override values. Write actions (`add`, `replace`, `remove`, `import`) persist the updated catalog in `delivery_presets.catalog`, while `delivery_presets.overrides` and `delivery_presets` store optional default override tokens and request defaults.

### Custom Capture Profiles

Open **Operations → Capture profiles** (or run `--custom-capture-profiles` on the command line and `custom_capture_profiles` over JSON-RPC/MCP) to create, inspect, update, duplicate, rename, archive, import, export, validate, apply, and record with named local capture profiles. Each profile groups container, video codec, audio codec, rate control, bitrate or quantizer quality, resolution and scaling, fractional frame rate, frame timing (`cfr` or `vfr`), audio layout, and live-streaming transport settings for **Basic capture**, **Studio recording**, and **Live streaming**.

Local capture profiles are stored as JSON documents under the application data directory (`capture-profiles/` by default, or an explicit `directory`). Deleting a profile is non-destructive: the file moves to `archived/` instead of being unlinked (and refuses active profiles unless `force` is `true`). Built-in delivery profiles and delivery presets are read-only and protected from mutation, deletion, or name collisions; duplicate or seed from any built-in entry (`from_builtin`) to create a customized local profile.

Actions: `list`, `show`, `create`, `update`, `duplicate`, `rename`, `delete`, `export`, `import`, `validate`, `apply`, and `record`.

- `validate` checks a local profile, inline field set, or built-in delivery preset (with optional overrides) for target compatibility and 1-minute size estimation without writing state.
- `apply` applies a validated profile to `basic`, `studio`, `streaming`, or `all` settings (rolling back persisted settings on failure) and optionally runs real-media recording when `source` and `output` (or streaming `endpoint`) are supplied.
- `record` executes a profile directly against a real MP4, MKV, or FLV `source` into a local container `output` or a live streaming `endpoint`.
- `export` and `import` support both individual local profiles (`disc-library.capture-profile` with a SHA-256 receipt) and the built-in delivery preset catalog (`disc-delivery-presets`).

```sh
disc-library --custom-capture-profiles validate '{"profile":"Studio-1080p60","target":"all"}'
disc-library --custom-capture-profiles record '{"profile":"Studio-1080p60","target":"studio","source":"clip.mp4","output":"recorded.mp4"}'
disc-library --custom-capture-profiles export '{"profile":"Studio-1080p60","path":"exports/studio-1080p60.json"}'
disc-library --custom-capture-profiles import '{"path":"exports/studio-1080p60.json","new_name":"Studio-Copy"}'
disc-library --custom-capture-profiles show '{"profile":"optical-dvd"}'
disc-library --custom-capture-profiles validate '{"profile":"optical-dvd","bitrate_kbps":15000}'
disc-library --custom-capture-profiles export '{"profile":"delivery-presets","path":"exports/delivery-presets.json"}'
disc-library --custom-capture-profiles import '{"path":"exports/delivery-presets.json","profile":"web-streaming","new_name":"Web-Custom"}'
```

Standing preferences are stored under `custom_capture_profiles` or `custom_capture_profiles.*` (`directory`, `default_target`, `default_container`, `default_video_codec`, `default_audio_codec`, `default_scaling_mode`, `default_scaling_filter`, `batch_frames`, `audio_packet_batch`, `stream_connect_timeout_ms`, `digest_buffer_bytes`), alongside `video.scaling_mode` (`source`, `fit`, `fill`, `stretch`, `upscale`; default `stretch`), `output.bframes` (default `2`, validated against `0..=255` at save time), and active target assignments (`capture.active_profile`, `capture.basic_profile`, `capture.studio_profile`, `capture.stream_profile`).

Resource policy (`resource_mode`: `auto`, `standard`, `performance`, or `yolo`) and CPU worker count (`workers`, `0` for automatic) control execution budgets independently of profile quality. Profile names, bitrates, dimensions above the minimum, frame rates, keyframe intervals, worker counts, batch sizes, connect timeouts, and digest buffer sizes carry no artificial upper ceilings; enforced numeric bounds follow published specifications and storage fields (even dimensions `>= 16` per ITU-T H.264 clauses 6.2/7.4.2.1.1; per-codec quantizer bounds `0..=51` for 8-bit H.264/H.265/VP8/MJPEG and `0..=255` for AV1 `base_q_idx` and `u8` mezzanine codecs; `0..=255` `u8` B-frames; AAC-LC `>= 8000` Hz per ISO/IEC 14496-3 Table 1.18; AC-3 `32000`/`44100`/`48000` Hz and `<= 6` channels per ATSC A/52; FLV/RTMP/RTMPS/WHIP `<= 2` audio channels; `16`/`24`-bit integer PCM; `1..=4294967295` 90 kHz VFR `stts` sample delta). Incompatible codec, container, rate-control, audio, or transport combinations fail with a scoped error without mutating saved profiles or persisted runtime settings.

### Concurrent Online Metadata Fetching

In **Operations → Actor & director tag search**, choose **Online search** or enable `online` on **Search** to query multiple configured metadata sources in parallel. Pass `metadata_sources` as a JSON array or a comma-, semicolon-, pipe-, or newline-separated list of source names or explicit URLs. Set `source_workers` to `0` for automatic multicore worker selection, or pass any positive count to run that many worker threads across the requested sources (`--settings-set library.credits.source_workers=4`).

The served `actor_director_tag_search` RPC/MCP operation accepts the same `metadata_sources` and `source_workers` fields and supports cancellation while streaming responses. Worker count resolution follows explicit `source_workers`, then explicit `workers`, then `library.credits.source_workers`, then automatic multicore sizing. Results are assembled in deterministic source and record order, per-source failures (including worker-thread panics) are isolated in `source_errors` with `online_status` set to `"partial"` when any source succeeds, `online_search` reports that all metadata sources failed together with each source's error when every targeted source fails, and in-flight metadata memory is accounted against the shared resident memory budget. Local library files remain untouched unless credits are explicitly applied. Both `library_search` and `actor_director_tag_search` honor `library.credits.include_nfo` (default `true`) to read sibling NFO and single-movie folder `movie.nfo` actor and director credits during search; setting `false` stops reading NFO files while keeping credits already applied via `apply_credits` or `edit_credits`.

### NFO Sidecar XML Validation

When `include_nfo` is enabled in `library_search` or `actor_director_tag_search` (across the desktop UI, CLI, and JSON-RPC/MCP), sibling `<stem>.nfo` and single-movie folder `movie.nfo` credit sidecars are streamed and strictly validated against W3C XML 1.0 (Fifth Edition). In accordance with XML 1.0 Section 4.1 (`[66] CharRef`), hexadecimal numeric character references require a lowercase `x` prefix, so uppercase `&#X...;` references are rejected (for example, `&#x41;` is valid and `&#X41;` is invalid; hexadecimal digits `0-9`, `a-f`, and `A-F` after `&#x` remain accepted). Any malformed NFO sidecar is reported as a scoped entry in `nfo_errors`—including the complete offending character reference and reason—without blocking valid sibling NFO files or other library results.

### ReplayGain Tagging

Open **Operations → ReplayGain tagging** or run `--replay-gain-tagging` on the command line (and `replay_gain_tagging` over JSON-RPC/MCP) to measure and write ReplayGain tags without re-encoding the audio. Actions are `analyze`, `write`, `read`, `remove`, and `playback`. The measurement applies ITU-R BS.1770 K-weighting and speaker weights over gated 400 ms blocks, and writes `REPLAYGAIN_TRACK_GAIN`, `REPLAYGAIN_TRACK_PEAK`, `REPLAYGAIN_ALBUM_GAIN`, and `REPLAYGAIN_ALBUM_PEAK` losslessly into the container's own metadata (Vorbis comments for FLAC and Ogg, ID3 or APEv2 for MPEG audio, WAVE, and AIFF, freeform items for MP4 and M4A).

Request fields: `action`, `source` or `sources`, `output`, `output_directory`, `in_place`, `overwrite`, `target_lufs` (default −18 LUFS), `peak_mode` (`sample` or `true_peak`), `undocumented_channels` (`equal` or `require_layout`), `playback_mode` (`track`, `album`, or `off`), `preamp_db`, `prevent_clipping`, `hardware`, `album_title`, `album_artist`, `workers` (default `0` for automatic multicore sizing), and `resource_mode`. Saved defaults live under `replay_gain_tagging.*` settings; explicit request values take precedence.

**Album identity.** `album_title` and `album_artist` name the album whose tags are written. The `write` action stores them in the container's own album fields beside the gain tags — `ALBUM` and `ALBUMARTIST` comments for FLAC and Ogg, `TALB` and `TPE2` text frames for MPEG audio, WAVE, and AIFF, and the `©alb` and `aART` items for MP4 and M4A — so the tagged files carry the album they were measured as. A field the request leaves unset keeps the tag the file already carries, and `read` reports both fields per track. Only `write` writes an identity; asking any other action for one fails with a scoped error naming the field, and a value that is empty, not text, or carries control characters is refused before a single byte is written.

**Undocumented channel layouts.** A channel mask declared in the file header always decides the weights. When a track declares nothing usable past the published 1–8 channel orders, no surround is documented and no LFE is named, so ReplayGain 2.0 and ITU-R BS.1770-4 Annex 1 leave every channel at weight 1.0 and drop none: each channel counts once, and nine such channels measure 10 log10(9) ≈ 9.54 LU above the same tone on one channel because the standard sums channel powers rather than averaging them. Every such track reports `channel_weighting` beside its measurement, naming the mode, the channel count, the weight each unnamed channel received, the dropped-channel count, and the reference behind those weights. No gain is ever fabricated: a file whose layout the header never names is measured with all of its channels, or refused with a scoped error that names the channel count under `undocumented_channels: "require_layout"`. Declared layouts are unaffected either way.

```sh
# Write the album's tags and name the album in the same pass
disc-library --replay-gain-tagging '{"action":"write","sources":["01.wav","02.wav"],"output_directory":"album","album_title":"Silver Lining","album_artist":"The Quiet Hours"}'
```

### Audio Stem Separation and Voice Isolation

In **Operations → Audio Stem Separation**, split mixed audio into complementary stems or run the streaming live voice-isolate filter (`--audio-stem-separation` on CLI, `audio_stem_separation` over JSON-RPC/MCP) without external models or third-party runtime tools.

- **Four-stem mode (`stem_mode: "four_stem"`, default)**: separates `vocals`, `music`, `drums`, and `residual` with complementary masks summing to one at every time-frequency bin.
- **Five-stem mode (`stem_mode: "five_stem"`)**: separates `vocals`, `instrumental` (exact vocal complement), `drums`, `bass` (configurable `bass_band_low_hz` / `bass_band_high_hz`), and `other`.
- **Repetition-based background separation (`repetition_separation: true`)**: autocorrelation of the spectrogram magnitude envelope (`repetition_max_lag`, `repetition_weight`) identifies periodic background beds and drum loops and reports the detected period and mean similarity.
- **Streaming windowed analysis and separation**: `analyze` and `separate` process audio in bounded STFT frame windows with sliding overlap-add carry, keeping the separator STFT working set (`estimated_working_bytes`) bounded regardless of track duration while preserving exact sample alignment and separation quality. RIFF WAVE inputs stream directly from disk without allocating a full-file PCM buffer, keeping total resident memory constant with respect to duration for WAVE analysis and WAVE-to-WAVE separation. Compressed and other non-WAVE inputs (such as FLAC, MP3, Ogg, and MP4) are currently fully decoded into a budgeted in-memory PCM buffer before windowed processing, so total process memory still grows with decoded track duration (and non-WAVE output encoding materializes one stem at a time after windowed separation). Set `stream_block_samples` (default `0`, automatic bounded window) to override the streaming block size across `analyze`, `separate`, and `voice_isolate`.
- **Live voice isolation (`action: "voice_isolate"`)**: block-streaming STFT filter with padded overlap-add synthesis and bounded memory leases.
- **Truthful receipts and informational reconstruction**: `analyze`, `separate`, and `voice_isolate` report written-file `peak`, `rms`, `unclipped_peak`, `clipped`, and `clipped_samples`. `analyze` and `separate` also report whole-signal informational `reconstruction` cover metrics (`max_abs_error`, `relative_rms_error`, `within_tolerance`) without blocking output.

```sh
disc-library --audio-stem-separation '{"action":"analyze","input":"mix.wav","stem_mode":"five_stem","repetition_separation":true}'
disc-library --audio-stem-separation '{"action":"separate","input":"mix.wav","output_dir":"stems","stem_mode":"five_stem","repetition_separation":true}'
disc-library --audio-stem-separation '{"action":"voice_isolate","input":"mix.wav","output_dir":"vocals"}'
disc-library --settings-set audio_stem_separation.stem_mode=five_stem
```

### Optical Disc Mastering

Open **Operations → Disc mastering** or run `--disc-mastering` on the command line (and `disc_mastering` over JSON-RPC/MCP) to author ISO 9660 / UDF bridge images (`master_iso`), append sessions (`append_session`), author DVD-Video (`author_dvd`), Blu-ray (`author_bdmv`), Audio CD-DA (`author_cdda`), or MP3 CD (`author_mp3_cd`), verify authored optical outputs (`verify`), list burners (`list_burners`), or burn images (`burn_disc`, `burn_audio_cd`).

On-disc path components validated during image mastering and ISO staging enforce cross-platform safety rules on every host: traversal segments (`..`), control characters, trailing spaces or periods, illegal path characters, and reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `CONIN$`, `CONOUT$`, `COM1`–`COM9`, `LPT1`–`LPT9`, and `COM`/`LPT` followed by superscript `¹`, `²`, or `³`, matched case-insensitively with or without extensions) are rejected with a scoped error without creating or modifying output images, while legitimate disc paths and images build normally.

### Copy Repair

Open **Operations → Copy repair** (or **Verified copy repair**), or run `--copy-repair` / `--verified-copy-repair` on the command line (and `copy_repair` / `verified_copy_repair` over JSON-RPC/MCP) to recover damaged media files or disc folders from user-selected candidate copies. Both routes share the same verification engine (`src/copy_repair.rs`) and never overwrite a differing region without explicit proof:

- **`source_digest`**: Whole-file SHA-256 verification against `expected_sha256` or `<source>.sha256` (**NIST FIPS 180-4** §1, §6.2). If the source already matches its expected digest, every comparison block is reported `intact` and no candidate may overwrite it; a candidate's own `.sha256` sidecar is never trusted.
- **`consensus`**: Strict multi-copy majority voting requiring at least two distinct physical candidate files (deduplicated by OS file identity so hard links, symlinks, and path aliases cannot double-vote) that agree on a replacement block digest and strictly outvote both the source and every competing value with no ties.
- **`media_decode`**: For MPEG-2 streams (`.mpg`, `.mpeg`, `.m2v`, `.m2p`, `.mpv`, `.vob`, `.evo`), per-region verification through the built-in **ISO/IEC 13818-2** resilient decoder; an already cleanly playable source is left untouched, and single-copy replacements are accepted only when they strictly improve measured decode integrity with zero regressions.

Block-size and execution parameters (`copy_repair.*` settings or request fields):

- **`block_size`**: Comparison block size in bytes — defaults to `2048` bytes (the optical disc logical sector size defined by **ECMA-119 (5th ed.) / ISO/IEC 9660:2023 §7.1.2**), minimum `1` byte (smallest positive integer partition size), with no upper cap.
- **`min_match_percent`**: `51`–`100`% (default `51`%, smallest whole percentage strictly greater than `50%`).
- **`workers`**: `0` for automatic multicore sizing by `resource_mode` (`standard`: `(cores / 2).max(2).min(cores)`, `performance`: `cores.saturating_sub(1).max(1)`, `yolo`: `cores`), or any explicit count `>= 1` honoured verbatim without an upper cap.
- Streaming I/O follows the active `resource_mode` budget (`auto`, `standard`, `performance`, or `yolo`), and `.sha256` sidecar files stream through Rust's standard `std::io::BufReader` with UTF-8 validation through EOF. When `action` is `repair` and zero repairable regions can be verified, the operation fails truthfully without creating or modifying the output.

In the Operations panel, both `copy_repair` and `verified_copy_repair` render paginated reports showing the headline summary (`repaired`, `intact`, `unrecoverable` of `total`, bytes recovered, and repaired file count for folders), source and output paths, a `Settings:` line reporting `comparison block <N> B`, minimum match percentage, worker count, and resource mode, warnings/notes and media verification metrics, candidate copy stats, and per-region proof details.

### Playback Preview Thumbnails

In **Operations → Playback preview thumbnails**, choose a video source and run `generate`, `regenerate`, `cancel`, `export`, `lookup`, or `status`. The CLI flag `--playback-preview-thumbnails` and the served MCP tool `playback_preview_thumbnails` accept the same JSON fields and inherit saved defaults from the `playback_preview_thumbnails.*` settings namespace (`chapter_thumbnails` defaults to `true`).

A preview set lives in `output_dir` (or `<stem>_previews` beside the source when empty) and stores chapter thumbnails (when `chapter_thumbnails` is enabled), interval thumbnails across `start_ms..end_ms`, and a local cache index (`preview_index.json` by default) that binds the cached images to a non-identifying SHA-256 hash of the source media bytes without persisting source paths, output paths, generation timestamps, or user/creator metadata. Images are rendered across the active multicore compute topology with hardware and CPU vector accelerators enabled by default (and deterministic scalar CPU fallback when accelerators are explicitly disabled), encoded through the built-in PNG, JPEG, or WebP encoders, and verified by full image decoding on `status`, `lookup`, `export`, `regenerate`, and player loading. Missing, truncated, or corrupt thumbnails mark the set incomplete and are replaced atomically on `regenerate`. Generation, sheet export, and player LRU caching reserve exact working-set host memory leases through the shared memory budget ledger (`Standard`, `Performance`, and `YOLO` modes; `playback_preview_thumbnails.cache_max_bytes` uses automatic headroom at `0`).

### Processing Extensions

Open **Operations → Processing extensions** (or use `--processing-extensions` on the CLI and `processing_extensions` over JSON-RPC/MCP) to `list`, `install`, `remove`, `enable`, `disable`, `order`, `save`, and `process` custom **frame sources**, **video filters**, and **audio filters**. Each extension runs in isolated worker processes over a length-prefixed pipe protocol so a crash, hang, or invalid return value bypasses only that extension and leaves the run intact.

Three built-in examples (`pattern_source`, `scanline_filter`, `gain_filter`) compile against the same C ABI (`disc_extension_entry` returning a `struct DiscExtensionAbi` table with `abi_version = 1`, or a direct table symbol for compatibility) used by user-installed shared libraries (`.so`/`.dylib` on Linux/macOS, `.dll` on Windows). `list` reports both installed extensions and shipped built-ins and accepts optional `kind` (`frame_source`, `video_filter`, `audio_filter`) and `payload` (`builtin`, `library`) filters. `install` installs a shipped built-in directly by `id` or installs from a `manifest` file, copying both the manifest and an extension-specific library copy (`<id>.<library>`) into `<data>/processing_extensions/` so extensions remain isolated even after the original build folder is removed.

- **Worker scheduling**: `workers` defaults to `0`, which sizes stateless worker pools dynamically from the host's usable CPU cores, active resource mode (`standard`, `performance`, or `yolo`), work volume, and live memory headroom. Explicit positive `workers` requests are bounded dynamically by measured host CPU cores, work volume, and available memory without arbitrary fixed product caps.
- **Deterministic stateful & parallel execution**: Built-in extensions are stateless and stripe across scheduled workers with exact stream-wide frame coordinates (`start_frame`, `total_frames`, and rounded `pts_nanos`), so output (including fades in `gain_filter`) is identical regardless of worker count or chunk boundaries. User-installed libraries default to stateful (`stateless: false`) and run sequentially on a single persistent worker process across streaming chunks so recursive audio or temporal video filters produce identical output regardless of requested worker count; purely stateless user libraries may opt into parallel striping by setting `"stateless": true` in their manifest.
- **Streaming & memory budgets**: Both picture sequences (`DISCRGBA` RGBA8) and RIFF/RF64 WAVE audio (written as 24-bit PCM WAVE) stream through fixed-window buffers backed by shared R16 `HostMemoryLease` reservations and atomic sibling staging files. All memory leases and staging files are released automatically on completion, cancellation, or error. Worker shutdown is bounded to `min(timeout_ms, 2000 ms)`.

### Conversion Queue Completion Actions

Open **Operations → Queue completion actions** or use the `--conversion-queue-completion-actions` CLI flag, the served `conversion_queue_completion_actions` RPC/MCP tool, and the `conversion_queue_completion_actions` setting to configure opt-in sleep or orderly shutdown after the watch-folder conversion queue reaches a terminal state.

Completion actions default to `power: "none"`, leaving existing queue summaries, files, and receipts unchanged until configured. Supported actions are `status` (policy, active pending countdown notice, and newest-first streamed paginated receipts via optional `offset` and `limit` under the active memory budget), `configure` (`power`: `none`, `sleep`, or `shutdown`; `countdown_seconds`: any non-negative 64-bit integer, default `60`, `0` issues immediately, no upper cap; `failed_jobs`: `skip` or `proceed`, default `skip`; `backend`: `os` or `simulated`, default `os`), `start`, and `cancel` (optional `id`).

Durable state is stored under `<data home>/queue-completion/` (`pending.json`, `owner.lock`, `state.lock`, and append-only `receipts.jsonl`). Receipt I/O errors are reported in a scoped `receipt_error` field without hiding or overwriting truthful conversion or completion results. Native OS power calls use Win32 `SetSuspendState` / orderly `ExitWindowsEx(EWX_POWEROFF, ...)` on Windows and `org.freedesktop.login1.Manager` `Suspend(false)` / `PowerOff(false)` over `/run/dbus/system_bus_socket` on Linux, without spawning external executables.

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

### Uploads

`begin_upload` accepts the extensions `mp4`, `mkv`, `vob`, `m2ts`, `mov`, `ts`, `avi`, `wmv`, `m4v`, and `wav`, written without the leading dot, and `tools/list` advertises exactly that list. Any other extension is refused before a single byte is transferred. A `.wav` upload is an audio-only source: `get_movie_info` reports its PCM audio stream and duration with no picture geometry.

```sh
disc-client /path/to/worker.peer call begin_upload '{"size":96044,"sha256":"<sha256 of the file>","extension":"wav"}'
disc-client /path/to/worker.peer call upload_video '{"upload_id":"<id>","offset":0,"data":"<base64>"}'
disc-client /path/to/worker.peer call finish_upload '{"upload_id":"<id>"}'
disc-client /path/to/worker.peer call get_movie_info '{"upload_id":"<id>"}'
```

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
