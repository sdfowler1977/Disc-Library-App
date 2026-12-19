# Dual-mode capture engine

Date: 2026-12-19
Branch: `lane5-capture`
Base this lane stood on: `08c467d`

## What the lane delivers

One capture product with two modes behind a single handle:

- **Window** - the capture the product already had.
- **Automatic** - the hands-free mode that follows the picture on the
  focused monitor without a pilot.
- **Studio** - the white-room rebuild: a scene composed from layers, the
  filter and effect chain over the picture, one encoded packet stream, a
  recording file and the streaming outputs.

The capture page offers all three from one segmented row, and the same
stop path, elapsed clock, frame count and saved-file notice serve every
mode.

## The engine tree

| Module | What it owns |
| --- | --- |
| `src/capture/studio.rs` | The mode session: scene, sources, effects, encoding, outputs |
| `src/capture/studio/scene.rs` | Scene order, activation, and the scene file format |
| `src/capture/studio/sources.rs` | Display, camera, SDI and registered sources |
| `src/capture/studio/compositor.rs` | Layer fit, opacity, chroma key, the opaque canvas |
| `src/capture/studio/filters.rs` | Colour and geometry filters over the composed picture |
| `src/capture/studio/effects.rs` | Camera frame effects and microphone sample effects |
| `src/capture/studio/encoder.rs` | The encoder configuration and the packet stream |
| `src/capture/studio/stream.rs` | The streaming outputs and their track selection |
| `src/capture/studio/sdi.rs` | SDI timecode, key and fill over the probed devices |
| `src/capture/studio/recorder.rs` | The recording host against the real hardware |
| `src/capture/engine.rs` | The unified entry point that runs either mode |

The OS side stays in `crates/disc-os-ffi`: the capture-device probe is
the only place that knows a driver by its own name.

## Effect tuning with no provider

The camera and microphone chains are deterministic and run with no
provider configured. The assist layer proposes validated values and the
deterministic engine applies them, so the same values are used whether
or not a provider is present. A test double implements the assist trait
to prove the path works without a provider.

## Upscaling

Both modes go through one upscaler: `upscale::upscale_frame` and
`upscale::plan_dimensions` in `src/capture/upscale.rs`. The studio mode
plans its encoder geometry from the same call, and the layer resize in
the filter chain runs the same bicubic path.

## Merge with master

`master` at `bb74d15` merged into the branch as `cae9147`. Two files
needed both sides:

- `crates/disc-os-ffi/src/lib.rs` - the crate keeps the capture-device
  probe next to the acceleration and disc-css wrappers.
- `src/main.rs` - the program module list keeps the capture engine tree
  next to the widget and pipeline modules.

Nothing else in the tree needed a hand: the merge touched no capture
source, no capture page and no dialog.

## Commits

| Commit | What it carries |
| --- | --- |
| `507c3f5` | The studio engine: scenes, layers, outputs, device probes, effect tuning |
| `627c8c5` | The unified entry point that runs either mode |
| `6645454` | The capture page modes and the one stop path |
| `cae9147` | The merge with master |

Every commit compiles on its own. Each was materialised from the index
into its own tree and type-checked alone; the merge was checked by the
full suite.

## Evidence

- Merged tree, `CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test -- --test-threads=4`:
  **1275 passed, 0 failed, 43 ignored**, exit 0.
- The five release gates that came with master: **5 passed, 0 failed**.
- Per-commit standalone type check: 3 commits x 1 target, 0 errors.
- `unsafe` blocks outside the OS binding crate: **0**.
- HTML, web-view and browser-shell tokens in the product sources: **0**.
- External program launches from the capture tree: **0**.
- Commit trailers and attribution notes across the lane stack: **0**.

## Naming

R15 lists `advanced` among the tokens that may not appear in a product
name, so the capture tree, its settings type and its module paths use
`studio`. The persisted settings keys keep their old `cap.adv.` prefix
so a hand-edited settings file keeps working.

The product layer names no vendor: the operating system reports the
device identities and the engine matches what it is given. The driver
identifiers themselves stay in `crates/disc-os-ffi`, which is the one
crate whose job is the raw operating-system boundary.

Two observations for other owners, left alone on purpose:

- The product's own settings pages still use `Advanced` as their section
  name. That vocabulary predates this lane and belongs to another surface.
- Master carries design files whose names include a brand token. They are
  master's content.

Scratch from this lane (per-commit trees, test logs, commit messages)
sits under `bloat/scratch/lane5-capture/`.
