# Unified Studio GUI — Dazzle upstream manifest (header chrome, multi-pane studio workspace, and Settings Live Config)

## What this lane adds and updates

Three new Dazzle `.dzv3` widget declarations under `design/widgets/`, one new
main-page declaration and one updated main-page declaration under
`design/pages/`, and the Rust validation binding (`src/dazzle_studio_shell.rs`)
that checks all five documents on CLI, `--serve`, and desktop GUI startup.

| Declaration | Root identity | Kind | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.studio-header-chrome.dzv3` | `widget.disc-library.studio-header-chrome` | `widget` (`slot_catalog.widget` schema 2) | 12 | `sha256:c4ce765f43fc28bbd1067a3d1e26818206f6f13b151f7a58d2bc45f44c6a2e12` |
| `design/widgets/widget.disc-library.pro-studio-workspace.dzv3` | `widget.disc-library.pro-studio-workspace` | `widget` (`slot_catalog.widget` schema 2) | 20 | `sha256:c96d45622048b8eb7fa075d3c54291b1c6155eefb8931a8c12ce1995d45e8d48` |
| `design/widgets/widget.disc-library.settings-live-config.dzv3` | `widget.disc-library.settings-live-config` | `widget` (`slot_catalog.widget` schema 2) | 18 | `sha256:3df2cf507c7bc4fe81efccaaec777c89fac44dd51ac24cfba9d8b4f8e86cf0d7` |
| `design/pages/page.disc-library.studio.dzv3` | `page.disc-library.studio` | `main_page` | — | `sha256:554a5fafe09857601506ddc21b7faa121adb85034cb4b18d1532cae719861255` |
| `design/pages/page.disc-library.settings.dzv3` | `page.disc-library.settings` | `main_page` | — | `sha256:d987ed06b7b2d07a849b6013f0e38cab3ec46920f9e75bafe33b89aeabca70be` |

File digests for the intake record:

```
096ea29abf7ec7bb6dc38b32087a434a4c0b1c0f431558d2bc45f44c6a2e12  design/widgets/widget.disc-library.studio-header-chrome.dzv3
b3582c5b9786678c23e467efc4441444cdf7d8ca0f3a290d39b31cbbbd072bbb  design/widgets/widget.disc-library.pro-studio-workspace.dzv3
6ec353ed73f196349ee05ad3555ef441440eecba7d824868a471a1ed310c3c5c  design/widgets/widget.disc-library.settings-live-config.dzv3
1234435f907f4d13087f6ff6aff2f3e1eea7eaaafe2767cfa521672f75e9dde4  design/pages/page.disc-library.studio.dzv3
702359cce23df4acea275044eabc9b42a67dbf21ecef918559e3e118540c703b  design/pages/page.disc-library.settings.dzv3
```

Every document self-verifies via `content_digest`: the `sha256:` prefix followed
by the SHA-256 digest of the JSON document with `content_digest` removed,
serialized as compact JSON with sorted object keys. `src/dazzle_studio_shell.rs`
validates every widget and page declaration against `host.dazzle.universal`,
`slot_catalog.widget` schema 2, neutral user-facing label rules, no version
numbers in user text, Basic/Professional operating mode parity, offline
`web_policy` (`authorizes_web: false`, `html_webview: false`), and live GUI
command bindings.

## Exact target folders in `/home/shawn/Dazzle`

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
mkdir -p /home/shawn/Dazzle/catalog/pages/disc-library

cp design/widgets/widget.disc-library.studio-header-chrome.dzv3 \
   design/widgets/widget.disc-library.pro-studio-workspace.dzv3 \
   design/widgets/widget.disc-library.settings-live-config.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/

cp design/pages/page.disc-library.studio.dzv3 \
   design/pages/page.disc-library.settings.dzv3 \
   /home/shawn/Dazzle/catalog/pages/disc-library/
```

## Surface summary

1. **`widget.disc-library.studio-header-chrome.dzv3`**
   - Replaces floating blocky pill buttons and the dangling second-row mode button
     with a single `48px` dark graphite header bar: flat architectural workspace
     tabs with a `2px` cyan active underline, an integrated flush segmented
     `Basic | Professional` operating mode switch (`capmode:basic` /
     `capmode:professional`), live readiness/on-air status indicator, and compact
     utility actions.
2. **`widget.disc-library.pro-studio-workspace.dzv3` + `page.disc-library.studio.dzv3`**
   - Full-window multi-pane Professional Mode studio workspace (`broadcast`,
     `edit_color`, `macros`, and `compact` dock layouts): Dual Preview/Program
     monitors with `Transition ->` and safe-area reticles, calibrated signal
     scope, Scenes dock, Sources & Layers dock, Multi-track Audio Mixer with PPM
     level meters and LUFS readout, Transitions & Broadcast Controls dock
     (Hybrid MP4 default + MP4/MKV/MOV/TS, Record, Stream, Replay Buffer, Save
     Replay Clip, Virtual Camera, Studio Mode), NLE & Color interchange dock,
     and Macro Pad / Playbooks strip.
3. **`widget.disc-library.settings-live-config.dzv3` + `page.disc-library.settings.dzv3`**
   - Keeps Live Config completely off the Main side panel and places a prominent,
     100% live `studio.json` Live Config inspector and segmented control panel
     inside Settings, with six tabs (`Live Config`, `Broadcast & Output`,
     `Audio & Video`, `NLE & Color`, `Disc, Tape & Compute`, `Studio JSON`),
     live search filter, inline editing, validation (`cfg:validate`), reload
     (`cfg:reload`), atomic save (`cfg:save`), reset, export, and apply.
