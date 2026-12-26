# Unified Studio GUI — Dazzle upstream manifest (header chrome, multi-pane studio workspace, and Studio Settings)

## What this lane adds and updates

Three Dazzle `.dzv3` widget declarations under `design/widgets/`, one new
main-page declaration and one updated main-page declaration under
`design/pages/`, and the Rust validation binding (`src/dazzle_studio_shell.rs`)
that embeds and checks all five documents on CLI, `--serve`, and desktop GUI
startup.

| Declaration | Root identity | Kind | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.studio-header-chrome.dzv3` | `widget.disc-library.studio-header-chrome` | `widget` (`slot_catalog.widget` schema 2) | 12 | `sha256:6c239ee54023603e7fb908744d25396f80680f4645fd7b349aba8832b71169d3` |
| `design/widgets/widget.disc-library.pro-studio-workspace.dzv3` | `widget.disc-library.pro-studio-workspace` | `widget` (`slot_catalog.widget` schema 2) | 20 | `sha256:a8fdb689dbb3aa04369c059da484862c130aa15515f6b775f94c34751e057d74` |
| `design/widgets/widget.disc-library.settings-studio-json.dzv3` | `widget.disc-library.settings-studio-json` | `widget` (`slot_catalog.widget` schema 2) | 18 | `sha256:f7182436b66ad40ad62baa4e053323764b2bc64272406f3c3425405fab4f9070` |
| `design/pages/page.disc-library.studio.dzv3` | `page.disc-library.studio` | `main_page` | — | `sha256:03ef60945caf133ebbd4022b4b1497155d8bac59bf2a3f050ff9012456ee7360` |
| `design/pages/page.disc-library.settings.dzv3` | `page.disc-library.settings` | `main_page` | — | `sha256:38233ee9cde2158cfc8ec9675b3a024d8657727b737f42d4d4f6a57f188a664a` |

File digests (`sha256sum`) for the intake record:

```
07357cf2cfd2371444cbdf8c4942435b9a4e8d593750c2e39db6c5d91bfbbbf9  design/widgets/widget.disc-library.studio-header-chrome.dzv3
f99ea0ef593fa03d82831bd51856d5348780bc1c26b9092ba87439f254afa697  design/widgets/widget.disc-library.pro-studio-workspace.dzv3
56f889f377e298a8930aa8f2515179381b7d2706a243b11fe8ab5c6dfd62bb2a  design/widgets/widget.disc-library.settings-studio-json.dzv3
1b72dbade9a2b2b64f205b2b02be076bc0b14b01380ce7e249fdfb4634735ae6  design/pages/page.disc-library.studio.dzv3
ee9f1a2b7f130d7a081153e3df9c915c2b4f77155db784aac1c8d7adf53f6e84  design/pages/page.disc-library.settings.dzv3
```

Every document self-verifies via `content_digest`: the `sha256:` prefix followed
by the SHA-256 digest of the JSON document with `content_digest` removed,
serialized as compact JSON with sorted object keys. `src/dazzle_studio_shell.rs`
embeds every declaration with `include_str!` so relocated standalone binaries
work from any directory without `design/`, and validates every widget and page
declaration against `host.dazzle.universal`, `slot_catalog.widget` schema 2,
neutral user-facing label rules, no version numbers in user text, `Basic Mode` /
`Professional Mode` operating mode parity, offline `web_policy`
(`authorizes_web: false`, `html_webview: false`), and GUI command bindings.

## Exact target folder in `/home/shawn/Dazzle`

Dazzle stores both widget and main-page declarations for `disc-library` under
`/home/shawn/Dazzle/catalog/widgets/disc-library/`:

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library

cp design/widgets/widget.disc-library.studio-header-chrome.dzv3 \
   design/widgets/widget.disc-library.pro-studio-workspace.dzv3 \
   design/widgets/widget.disc-library.settings-studio-json.dzv3 \
   design/pages/page.disc-library.studio.dzv3 \
   design/pages/page.disc-library.settings.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

Register each root identity and its file SHA-256 digest in
`/home/shawn/Dazzle/catalog/index.json` and
`/home/shawn/Dazzle/catalog/file_digests.dzcatalog`, and add the
`settings.studio_json` data contract to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` where required.

## Surface summary

1. **`widget.disc-library.studio-header-chrome.dzv3`**
   - Single `48px` dark graphite header bar: flat architectural workspace tabs
     with a `2px` cyan active underline, an integrated flush segmented
     `Basic Mode | Professional Mode` operating mode switch (`capmode:basic` /
     `capmode:professional`), readiness/on-air status indicator, and compact
     utility actions.
2. **`widget.disc-library.pro-studio-workspace.dzv3` + `page.disc-library.studio.dzv3`**
   - Full-window multi-pane `Professional Mode` studio workspace (`broadcast`,
     `edit_color`, `macros`, and `compact` dock layouts): Dual Preview/Program
     monitors with real scene transition execution and safe-area reticles,
     measured signal scope, Scenes dock, Sources & Layers dock, Multi-track
     Audio Mixer with real measured PPM level meters, Solo gating and LUFS
     readout, Transitions & Broadcast Controls dock (crash-safe Hybrid MP4
     default + MP4/MKV/MOV/MPEG-TS, Record, Stream, Replay Buffer, Save Replay
     Clip, Virtual Camera, Studio Mode), NLE & Color interchange dock, and
     Macro Pad / Playbooks strip.
3. **`widget.disc-library.settings-studio-json.dzv3` + `page.disc-library.settings.dzv3`**
   - Keeps all configuration controls off the Main side panel and places a
     tabbed `studio.json` settings editor inside Settings, with six tabs
     (`Overview`, `Broadcast & Output`, `Audio & Video`, `NLE & Color`,
     `Disc, Tape & Compute`, `Studio JSON`), search filter, inline editing,
     validation (`cfg:validate`), reload (`cfg:reload`), atomic save
     (`cfg:save`), `Professional Mode` overrides panel (`adv:open`), reset,
     export, and apply.
