# Dazzle upstream — lane 23: Settings panel and Library catalog widgets

This lane adds two Dazzle widget declarations under `design/widgets/` and
wires them into the program: the settings panel (every row of the settings
inventory, grouped, with the sources that can set each row and the precedence
the rows follow) and the library catalog (the local media library browser,
the duplicate detector badges and the save-journal status). Both
declarations are self-contained — each carries its own `content_digest` and
its own stable identifier, and each claims a slot catalog that already exists
upstream — so no upstream catalog change is needed. Three control primitives
the declarations use are new and are listed under Primitives and
improvements for recursive upstreaming.

## Upstreaming

The exact target folder for recursive upstreaming is:

    /home/shawn/Dazzle/catalog/widgets/disc-library/

The folder name follows the `disc-library` domain the declaration identifiers
carry. The copy is recursive over the whole `design/widgets/` tree, which
today holds exactly the two declarations listed below:

    mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
    cp design/widgets/*.dzv3 /home/shawn/Dazzle/catalog/widgets/disc-library/

Both declarations use the `dazzle.source.v3` source format with
`declaration_kind: "widget"`. If the upstream catalog folder is expected to
hold an older container format, convert on intake; the declarations validate
as-is against the catalog named below.

Every declaration validates itself on load. `content_digest` is the SHA-256
of the document with the digest field removed, serialized with sorted keys
and compact separators, and the program's binding layer
(`src/dazzle_catalog_widgets.rs`) checks each declaration against its slot
catalog — slots, bounds, nesting, sibling order, stable identifiers, the
digest, the action nodes against the actions the binding exposes, and the
two label rules — before anything reads it. A declaration that fails any
check fails the tests rather than the running surface. The byte-identity
checks after upstreaming are the `content_digest` values and the file
SHA-256 values listed under each primitive.

## Declaration convention

Both declarations follow the convention the shipped `design/widgets/`
declarations already carry (the lane 8 serve widget, the lane 17 scaling
widgets, the lane 19 capture widget, the lane 28 queue widgets and the
others agree with them on every point below):

- The top-level `actions` array is empty. Every action is instantiated as a
  `component.v3.control.button` node in the `actions` slot whose
  `properties.command` names the action the binding implements. The binding
  layer refuses a declaration whose action nodes drift from the action
  names the binding exposes.
- The catalog itself is claimed once, under `host_contract.slot_catalog`, as
  `{catalog: "slot_catalog.widget", ownership: "widget_owned",
  schema_version: 2, slots: [...], stable_identity_required: true}`.
- The root node is a `component.v3.layout.group` with `widget_class:
  "widget"` and `slot: "root"`; every node carries a stable UUID
  `stable_id`; the child orders under one parent never repeat, so the render
  order of each family is total.

## Slot catalogs — existing upstream, unchanged

| Catalog | Upstream path | Schema version |
| --- | --- | --- |
| `slot_catalog.widget` | `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | 2 |

Both declarations conform field by field to the catalog their `host_contract`
names, including slot order, count bounds, optional flags and allowed
nesting. The embedded slot table speaks the in-repo `widget_*` form every
`design/widgets/` declaration carries; the intake note the lane 17 manifest
records for the canonical file's vocabulary applies to this lane unchanged.

## Primitives

### Settings panel — `widget.disc-library.settings-panel`

- Declaration: `design/widgets/widget.disc-library.settings-panel.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.settings-panel.dzv3`
- Surface class: `widget`
- Slot catalog: `slot_catalog.widget`, schema version 2
- Stable identifier: `9a33d5a6-fbe4-4045-804e-cfc4968c2f5b`
- `content_digest`: `sha256:54f2dc85b8473202b3e92b9c9437a4fb68af08fc7fa9bc07c6f7749ec6c6d6c0`
- File SHA-256: `22ea73dcedf0099fc6f245f63e0b34c3e0a966c224359ad77375c64adcf74383`
- Data contract: `settings.inventory`
- Consumer: `src/dazzle_catalog_widgets.rs` loads and validates this
  declaration, then derives the settings view from the authoritative
  configuration: `settings_view` resolves every persisted row through the
  same precedence ladder the product uses (`src/overrides.rs` resolvers for
  the advanced rows, the loaded configuration for the base rows), and
  `settings_actions` exposes the three declared actions. No number or label
  is restated in the binding module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.settings-panel` (root)
  - `decoration.disc-library.settings.panel` — slot `decoration`
  - `content.disc-library.settings.output` — slot `content`; children:
    `setting.disc-library.settings.movie-folder`,
    `setting.disc-library.settings.resolution`
  - `content.disc-library.settings.disc-handling` — slot `content`; children:
    `setting.disc-library.settings.auto-start`,
    `setting.disc-library.settings.eject`
  - `content.disc-library.settings.picture-quality` — slot `content`;
    children: `setting.disc-library.settings.enhancement`,
    `setting.disc-library.settings.quality-rate`,
    `setting.disc-library.settings.quality-texture`
  - `content.disc-library.settings.encoder-device` — slot `content`;
    children: `setting.disc-library.settings.hardware`,
    `setting.disc-library.settings.device`
  - `content.disc-library.settings.folders` — slot `content`; children:
    `setting.disc-library.settings.watch`,
    `setting.disc-library.settings.ai`
  - `content.disc-library.settings.connections` — slot `content`; children:
    `setting.disc-library.settings.mcp`,
    `setting.disc-library.settings.share`,
    `setting.disc-library.settings.advertise`
  - `content.disc-library.settings.data-engines` — slot `content`; children:
    `setting.disc-library.settings.data-folder`,
    `setting.disc-library.settings.video-engine`,
    `setting.disc-library.settings.playback-engine`,
    `setting.disc-library.settings.media-probe`
  - `content.disc-library.settings.processing` — slot `content`; children:
    `setting.disc-library.settings.planner-runner`,
    `setting.disc-library.settings.planner-home`,
    `setting.disc-library.settings.sequential`,
    `setting.disc-library.settings.force-software`,
    `setting.disc-library.settings.menu-nav`,
    `setting.disc-library.settings.upscale-backend`,
    `setting.disc-library.settings.upscale-denoise`,
    `setting.disc-library.settings.upscale-sharpen`
  - `content.disc-library.settings.network-node` — slot `content`; children:
    `setting.disc-library.settings.planner-peer`,
    `setting.disc-library.settings.mount-roots`,
    `setting.disc-library.settings.search-peer`,
    `setting.disc-library.settings.node-home`,
    `setting.disc-library.settings.node-weights`,
    `setting.disc-library.settings.node-ip`,
    `setting.disc-library.settings.node-advertise`,
    `setting.disc-library.settings.serve-port`
  - `content.disc-library.settings.maps-actions` — slot `content`; children:
    `setting.disc-library.settings.title-map`,
    `setting.disc-library.settings.catalog-map`,
    `setting.disc-library.settings.specials-map`,
    `setting.disc-library.settings.import`,
    `setting.disc-library.settings.guided-dvd`,
    `setting.disc-library.settings.library-scan`
  - `content.disc-library.settings.runtime-state` — slot `content`; the 35
    derived rows `state.disc-library.settings.derived-{3,8,9,10,13,15,16,18,19,24..49}`
  - `status.disc-library.settings.precedence` — slot `status`; carries the
    text `Precedence: CLI > env > config > GUI.`
  - `action.disc-library.settings.reset` — slot `actions`, command
    `settings_reset`
  - `action.disc-library.settings.export` — slot `actions`, command
    `settings_export`
  - `action.disc-library.settings.apply` — slot `actions`, command
    `settings_apply`

Every field node carries `inventory_row` (the row number), `field` (the
product field it edits), `label`, `summary`, `default`, `sources` (the
sources that can set the row) and `priority` (the precedence the row
follows); rows whose source is a command line flag, an environment variable
or a config file also carry `cli_flag`, `env_var` or `config_line`. Every
derived node carries `state_source` instead of `field`. The binding's
inventory (`SETTINGS_INVENTORY`) and the declaration are cross-checked row
by row by the tests.

The settings inventory the declaration covers:

| Row | Field | Group | Sources |
| --- | --- | --- | --- |
| 1 | `dest` | output | config file, interface |
| 2 | `height` | output | config file, interface |
| 3 | `job_phase` | runtime-state | derived |
| 4 | `auto` | disc-handling | config file, interface |
| 5 | `eject` | disc-handling | config file, interface |
| 6 | `hw` | encoder-device | config file, interface |
| 7 | `detail` | picture-quality | config file, interface |
| 8 | `enhancement_route` | runtime-state | derived |
| 9 | `worker_pair` | runtime-state | derived |
| 10 | `quality_preset` | runtime-state | derived |
| 11 | `rate` | picture-quality | config file, interface |
| 12 | `texture` | picture-quality | config file, interface |
| 13 | `quality_bitrate` | runtime-state | derived |
| 14 | `watch` | folders | config file, interface |
| 15 | `watch_active` | runtime-state | derived |
| 16 | `inbox_notices` | runtime-state | derived |
| 17 | `ai` | folders | config file, interface |
| 18 | `drive_present` | runtime-state | derived |
| 19 | `drive_label` | runtime-state | derived |
| 20 | `device` | encoder-device | config file, interface |
| 21 | `mcp` | connections | config file, interface |
| 22 | `share` | connections | config file, interface |
| 23 | `advertise` | connections | config file, interface |
| 24–49 | runtime state (`active_page` .. `hit_regions`) | runtime-state | derived |
| 50 | `data_dir` | data-engines | command line, environment, interface |
| 51 | `ffmpeg_path` | data-engines | command line, environment, config file, interface |
| 52 | `vlc_path` | data-engines | command line, environment, config file, interface |
| 53 | `ffprobe_path` | data-engines | command line, environment, config file, interface |
| 54 | `planner_runner`, `planner_home` | processing | command line, environment, interface |
| 55 | `planner_peer` | network-node | command line, environment, config file, interface |
| 56 | `sequential` | processing | command line, environment, interface |
| 57 | `force_software` | processing | command line, environment, interface |
| 58 | `play_up` | processing | command line, environment, interface |
| 59 | `mount_roots` | network-node | command line, environment, interface |
| 60 | `search_peer` | network-node | command line, environment, config file, interface |
| 61 | `titles_tsv` | maps-actions | command line, environment, config file, interface |
| 62 | `catalog_overrides`, `specials_overrides` | maps-actions | command line, environment, config file, interface |
| 63 | `node_home`, `node_weights`, `node_ip`, `node_advertise` | network-node | command line, environment, interface |
| 64 | `serve_port` | network-node | command line, environment, interface |
| 65 | `import_source` | maps-actions | command line, interface |
| 66 | `queen_dvd_source` | maps-actions | command line, interface |
| 67 | `library_scan_queen` | maps-actions | command line, environment, interface |
| 68 | `upscale_ai_backend` | processing | command line, environment, interface |
| 69 | `upscale_denoise` | processing | command line, environment, interface |
| 70 | `upscale_sharpen` | processing | command line, environment, interface |

Rows 1 to 67 are the base inventory; rows 68 to 70 are the upscaling rows
added after it. The inventory persists 32 rows (14 base, 18 advanced); the
remaining 35 rows carry runtime state. Rows 54, 62 and 63 each carry several
fields; every field is one node so that every field carries its own source
badge, which is why the declaration holds 40 field nodes for 35 persisted
rows.

Acceptance scenarios:

- `acceptance.widget.settings-panel.every_setting_grouped` — Every row of
  the 67-row settings inventory appears exactly once, plus the upscaling
  rows added after it. Every setting row carries one plain label, its
  inventory row and the field it edits. The groups are Output, Disc
  handling, Picture quality, Encoder and device, Folders, Connections, Data
  and engines, Processing, Network and node, Maps and actions and Runtime
  state. No label carries a model, company or product name.
- `acceptance.widget.settings-panel.precedence_is_reported` — The status
  reports the precedence: CLI > env > config > GUI. Every row lists the
  sources that can set it. A row overridden by a higher source names that
  source.
- `acceptance.widget.settings-panel.runtime_state_is_honest` — The runtime
  state rows report the session state. No runtime state row claims a
  persisted default.
- `acceptance.widget.settings-panel.actions_are_reachable` — Reset, Export
  and Apply are reachable by pointer and keyboard. Apply saves the changed
  settings; Reset restores the defaults.
- `acceptance.widget.settings-panel.layout_holds` — The panel keeps its
  focus order at every text scale. The layout survives translation expansion
  without clipping.

### Library catalog — `widget.disc-library.library-catalog`

- Declaration: `design/widgets/widget.disc-library.library-catalog.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.library-catalog.dzv3`
- Surface class: `widget`
- Slot catalog: `slot_catalog.widget`, schema version 2
- Stable identifier: `fdf24503-7d52-4c17-88bd-8ff044339624`
- `content_digest`: `sha256:fa01bb0cedd148fd760f543e6c7a59137168c19c0aa518003573e0b7421381e7`
- File SHA-256: `97e9addb4bf87a43ee6848c0ac7b6281bcb074a1f4083d1af4d6eace01790e93`
- Data contracts: `library.catalog`, `library.duplicates`, `library.journal`
- Consumer: `src/dazzle_catalog_widgets.rs` loads and validates this
  declaration, then derives the library view from the authoritative catalog
  in `src/library_catalog.rs`: `library_view` reports the title groups, the
  duplicate badges and the save journal, `recovery_view` reports what
  recovery found, and `library_actions` exposes the three declared actions.
  No number or label is restated in the binding module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.library-catalog` (root)
  - `decoration.disc-library.library.panel` — slot `decoration`
  - `content.disc-library.library.browse` — slot `content`; child:
    `control.disc-library.library.title-list` (the catalogued titles,
    grouped, each row carrying its season status)
  - `content.disc-library.library.duplicates` — slot `content`; children:
    `state.disc-library.library.duplicates-exact` (badge `Identical
    content`) and `state.disc-library.library.duplicates-probable` (badge
    `Matching structure`)
  - `content.disc-library.library.save-journal` — slot `content`; child:
    `control.disc-library.library.journal-list` (every save job and what
    the destination proved)
  - `status.disc-library.library.catalog` — slot `status`; the catalogued
    files and the last scan report
  - `action.disc-library.library.refresh` — slot `actions`, command
    `library_refresh`
  - `action.disc-library.library.save` — slot `actions`, command
    `library_save`
  - `action.disc-library.library.recover` — slot `actions`, command
    `library_recover`

The duplicate badges are earned by evidence, exactly as the catalog's own
vocabulary words them: a group whose content digests are identical carries
`Identical content` (basis `digest`); a group that shares a structural
fingerprint without a proven identical digest carries `Matching structure`
(basis `fingerprint`). The save journal reports one row per job at the state
the job last reached, in the catalog's own words (`planned`, `staged`,
`verified`, `committed`, `failed`); the recovery report names what recovery
did (`Confirmed`, `Committed`, `Cleared`, `Resume`, `Cleaned`, `Lost`,
`Failed`) and what it found.

Acceptance scenarios:

- `acceptance.widget.library-catalog.browse_is_honest` — The browse list
  holds every catalogued title, grouped. An empty catalog reports the empty
  state honestly.
- `acceptance.widget.library-catalog.duplicate_badges_earned` — The
  identical-content badge appears only for groups whose content digests are
  identical. The matching-structure badge appears only for groups that share
  a structural fingerprint without a proven digest.
- `acceptance.widget.library-catalog.journal_reports_truth` — A committed
  row means the destination holds the file and it was proven to hold the
  recorded content. A failed row states the reason the job stopped.
- `acceptance.widget.library-catalog.recovery_resolves` — Every
  interrupted job is resumed, committed, cleared, cleaned, lost, failed or
  confirmed by recovery. The recovery report names what it found for each
  job.
- `acceptance.widget.library-catalog.actions_are_reachable` — Refresh, Save
  and Recover are reachable by pointer and keyboard. The layout survives
  translation expansion without clipping.

## New control primitives — upstream registrations

The three control primitives below are new: no shipped declaration carries
them. Each is registered upstream under the control family tree:

| Primitive | Upstream target | Why it is needed |
| --- | --- | --- |
| `component.v3.control.text_field` | `/home/shawn/Dazzle/DAZZLE_UNIVERSAL_TEMPLATE_PLATFORM/v3_sources/components/control/text_field/` | A single-line text input. The settings panel edits paths, folders and a port as text; the shipped primitive set has no text input (the serve widget's port is a stepper over a number). |
| `component.v3.control.option_list` | `/home/shawn/Dazzle/DAZZLE_UNIVERSAL_TEMPLATE_PLATFORM/v3_sources/components/control/option_list/` | A settings row that selects one of a fixed set of values and carries a default. The shipped `choice_list` is a bare choice control with no default; a settings row must declare the default its unset sources fall back to. |
| `component.v3.control.list` | `/home/shawn/Dazzle/DAZZLE_UNIVERSAL_TEMPLATE_PLATFORM/v3_sources/components/control/list/` | A scrollable, keyboard-navigable list of rows. The library catalog holds every catalogued title and every save-journal entry; neither is a choice. |

Each primitive carries the same semantics contract the shipped control
primitives carry: a plain name and role, a description, focusability,
complete keyboard operation, a non-drag alternative and required status
announcements.

## Improvements — upstream registrations

| Improvement | Upstream target | What it adds |
| --- | --- | --- |
| Settings precedence reporting | `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.settings-panel.dzv3` | A widget pattern no shipped declaration carries: one status node reporting `Precedence: CLI > env > config > GUI.` and every row carrying the sources that can set it, so a row overridden by a higher source names that source. |
| Duplicate detector badges | `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.library-catalog.dzv3` | Two earned badges — `Identical content` for a group whose content digests match, `Matching structure` for a group that shares a structural fingerprint without a proven digest — so a duplicate is never claimed by structure alone. |
| Save-journal status | `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.library-catalog.dzv3` | A journal list that reports one row per save job at the state the job last reached, and a recovery report that names what recovery did and what it found. |
| Derived-row honesty | `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.settings-panel.dzv3` | Runtime-state rows that carry a state source and no persisted default, so an inventory row that is not a setting never claims one. |

## Provenance of the derived rows

The canonical settings inventory file that names rows 1 to 67 individually
is not on this machine; it was searched for across the repository branches,
the Dazzle project trees and the standards trees. The inventory this lane
ships is reconstructed from the product's own code evidence: the release
gate that pins the 67-row inventory and its 32 persisted rows, the row
tests in `src/queue.rs`, the resolvers and labels in `src/overrides.rs`,
and the labels drawn by `src/ui.rs` and `src/dialogs.rs`. The 35 derived
rows keep their inventory numbers and carry a state source naming the
product state each reports; the state sources are the reconstruction, and
they are recorded here so the upstream intake can replace them with the
canonical names when the inventory file is available.

## Label rules

Both declarations carry only neutral domain labels and no version numbers in
user-facing text — the product rules R15 and R22 — and the conformance tests
enforce both rules over every label the declarations carry, including the
acceptance scenarios. The forbidden-token list carries every token the
shipped conformance layer forbids, and the version check refuses any digit
that reads like a version in user-facing text.

## Verification

- `CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test -- --test-threads=4` run
  on 2026-12-19 — exit 0, 0 failures across the whole workspace, including
  5/5 release gates and the 18 binding-module tests, which load both
  declarations from disk and run the full conformance check over them, plus
  drift tests for every rule above, the inventory cross-check, the
  precedence ladder, the duplicate badges and the save journal.
- The two declarations' `content_digest` values and file SHA-256 values are
  the byte-identity checks listed under each primitive; both file hashes
  were re-verified against the declarations on disk after the final
  regeneration.
- Remote Dazzle MCP validation on `mini-mcp` was attempted on 2026-12-19:
  `initialize` answered HTTP 503 `too many open MCP sessions (64); DELETE
  one first` — the server is at its session cap and admits no new session,
  and freeing a slot needs a live session id. Per DAZZLE-UI-RULE.md, Hack
  Saw validates and upstreams the committed declarations through Dazzle MCP
  on `mini-mcp` after this commit; the local conformance tests above are
  the validation recorded for this lane.