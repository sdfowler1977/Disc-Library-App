# Capture and recovery reference values

## Capture controls

The Automation layout uses the same units as App::draw in src/ui.rs. The origin is
(0, 0). App::draw divides physical dimensions by scale and adds 0.0001 before
integer conversion. Its status bar owns the bottom 28 logical pixels. App::toggle
uses 30 logical pixels per row. The three toggles therefore end at 90. Each
button uses the 26-pixel height of the adjacent assistance segment in
src/ui_capture_tab.rs. The automation panel inset is 12 pixels per side with
a 6-pixel central gutter. The hit test checks a minimum width and height of
24 logical pixels, following WCAG 2.2 success criterion 2.5.8. It probes the
top, midpoint and last included pixel of each half-open target. The canvases
920 × 610, 1200 × 750, 1280 × 720, 1920 × 1080 and 2560 × 1440 are examples
for both detail settings.

The local socket test uses SocketAddr::from_pathname to find the platform
boundary. The temporary directory owns the unique name and the socket keeps
its full basename. No timestamp or path length is truncated.

## Media fields and audio checks

ISO/IEC 14496-12 section 8.4.2 defines the 15-bit mdhd language field.
Three ISO 639-2 letters take five bits each. The existing legacy movie
header uses language code 0 for English. The ISO header packs the language
of each audio track separately.

The recording fixture has one primary track (track 1 for audio export) plus
one derived track when speech boost is enabled, giving two with the default
settings and one when disabled. Each listed audio track must have more than
zero samples. The mixer routing test uses the existing fader IDs 2, 3 and 4,
zero milliseconds of smoothing to inspect the first sample, and the existing
−6 dB solo gain on ID 3.

The recorder isolation test repeats the timeline refusal input on a concurrent
session. Stereo signed 16-bit PCM at 48,000 Hz for 120,000 ms needs exactly
23,040,000 bytes. The existing 5 ms transition and 8 MiB (8,388,608 byte)
Standard budget exercise the same refusal and recovery path. Only the
constrained mix receives this ceiling.

## Reader budgets

Both reader tests start at measured occupancy, calculated as the active
ceiling minus available host headroom, using the combined ceiling on unified
memory. The refusal cases give the reader half of the measured field length
rounded down to whole bytes. In the MP4 test this is 131,072 bytes for the
256 KiB configuration and half the trimmed commentary name for the name
probe. The success case includes the exact configuration, name, raw moov
and one more moov length for sample tables. The uncapped read uses the same
half-configuration probe. The Matroska probe uses half the actual CodecID
length including the V_CUSTOM/ prefix. These are test inputs only.

## Live widget transport

The widget starts a real loopback receiver. The receiver follows the
settings registry default for srt.timeout_ms, 30,000 ms for the handshake
and 30,000 ms for subsequent packet delivery. The stream-start RPC waits
for both phases, so its test deadline is their sum. Other requests retain
the 30-second RPC timeout. The receiver requires four complete packets,
as in the original live widget fixture. The recording and replay probes
retain their original frame, sample and elapsed-time assertions.

## Recording clock and indexed pictures

A constant-frame-rate file scene without a live audio input advances in
periods of 1,000 milliseconds divided by the configured frames per second.
The integer remainder carries into the next period. The packetizer requires
strictly increasing integer millisecond timestamps, so its minimum increment
is one millisecond. At the regression rate of 30 fps the first 30 periods
carry exactly one second of audio. A live take resumes from the last file
timestamp and adds elapsed real time.

AVC playback uses the two-picture minimum cache defined by
PrecisionVideoReader::open_budgeted in src/footage.rs. The cache holds
decoded pictures and places no bound on movie length. Index zero selects
the first presentation picture and the primary audio track. The regression
compares a 16 × 16 H.264 macroblock against the sequential decoder for
three frames at 25 fps and the loop at 120 ms. RGB24 uses three bytes
per pixel. BGRA8 uses four bytes including opaque alpha 255. The existing
ExtraTrackBlock layout uses 1 through 8 channels per track with
a two-channel stereo fold for other layouts. The scene audio clock runs
at 48,000 frames per second.

## Concurrent page fixtures

These local page tests retain the Standard automatic capacity ceiling and
use a zero-byte reserve, matching the MP4 reader fixtures. The setting is
local to the request, including its background page and nested resources.
The budget propagation check uses the Standard page fetch deadline of
10,000 ms from DEFAULT_FETCH_TIMEOUT_MS in src/web_page.rs. The animation
cadence and renderer settings of production requests are unchanged.

## Settings stack

The application and the integration test use the same target linker.
The stack reference is the test executable PE SizeOfStackReserve field.
This avoids assuming one toolchain default for every build. The separate
registry stress test retains its 256 KiB (262,144 byte) worker stack.

## Desktop interruption and WAV verification

The desktop kill test uses its existing 60-second Basic recording duration
as the startup and fragment deadline. It interrupts as soon as it sees a
journal, at least three video samples and a nonempty audio fragment.
The non-default encoder case leaves capture and recovery budgets unchanged.
Its subsequent single-track WAV export uses the MP4 reader fixture reserve
of zero bytes with the Standard ceiling and allocation checks intact.

## Concurrent studio checks

The shared scheduler fixture submits eight sources with max_workers set to
two. Its spawn count belongs to one process. Tests that change the settings
directory or audio selection also use private processes. Each child runs
the named check and must report exactly one pass with a successful exit.
The parent suite and the pages within each refresh round remain concurrent.

## Display probes, snapshots and widget test transport

X11 synchronous request/reply round-trips in
`crates/disc-os-ffi/src/platform_linux.rs` reuse the existing 5-second X11
handshake socket timeout (`X11_SYNC_TIMEOUT = Duration::from_secs(5)`) and
restore the socket's prior read/write timeout immediately afterward so
blocking event loops (`XNextEvent`) stay unbounded while probes cannot stall
indefinitely. The stalled-peer unit test probes with `X11_SYNC_TIMEOUT / 100`
(50 ms).

`open_display_resilient` in `crates/disc-os-ffi/src/capture_devices.rs`
enforces its existing retry budget of 40 attempts spaced 15 ms apart
(`40 * 15 = 600 ms`) as a wall-clock deadline so a slow 5-second handshake
timeout never multiplies across 41 consecutive attempts. Display and window
inventory share one X11 connection (`enumerate_monitors_and_windows`), and
one-shot software snapshots on Linux reuse `x11::create`'s existing headless
hidden handle (`1`) without spawning `StreamSchedulerWorker` or re-querying
displays and windows for `Page::Capture`.

Widget server harnesses pass `--serve 0` (port `0` for atomic kernel
ephemeral TCP binding in `src/net.rs`) and drain piped stdout/stderr
concurrently inside `bounded_output` while keeping the existing 30-second
command deadline, 15-second startup deadline, 25 ms poll interval, and
30-second / two-phase `srt.timeout_ms` RPC deadlines. The pipe-draining
regression asserts `--settings-describe` exceeds Linux's 65,536-byte
(`16 * 4,096` B) default pipe buffer capacity without stalling.
