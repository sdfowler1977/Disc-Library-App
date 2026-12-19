# Dazzle upstream — lane 17: Memory budget and Display scale widgets

This lane adds two Dazzle widget declarations under `design/widgets/` and
wires them into the program: the memory-budget widget (the R16 Standard /
Performance mode selector plus the live budget gauges) and the display-scale
widget (the DPI-aware responsive layout container and metrics contract). Both
declarations are self-contained — each carries its own `content_digest` and
its own stable identifier, and each claims a slot catalog that already exists
upstream — so no upstream catalog change is needed.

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
(`src/dazzle_scaling_widgets.rs`) checks each declaration against its slot
catalog — slots, bounds, nesting, sibling order, stable identifiers, the
digest, the declared actions, the two label rules — before anything reads it.
A declaration that fails any check fails the tests rather than the running
surface. The byte-identity checks after upstreaming are the `content_digest`
values and the file SHA-256 values listed under each primitive.

## Declaration convention

Both declarations follow the convention the shipped `design/widgets/`
declarations already carry (the lane 8 serve widget and the lane 19 capture
widget agree with each other on every point below):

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
nesting.

One intake note, recorded honestly: the canonical
`standards/slot_catalog_widget.dzcatalog` file (format `dazzle.slot.catalog`)
writes its slot entries with `typed_content` / `typed_decoration` /
`typed_status` / `typed_action` types, `minimum_count` / `maximum_count`
field names and a nesting vocabulary of `text` / `vector` / `action`, while
the `design/widgets/` declarations — this lane's two, the lane 8 serve widget
and the lane 19 capture widget — embed the same catalog as
`widget_content` / `widget_decoration` / `widget_status` / `widget_actions`
types with `min_count` / `max_count` fields and `widget` / `resource`
nesting. The two surfaces agree on the catalog id, the schema version, the
slot ids, the slot order (0..4), the count bounds (64 / 32 / 1 / 32 / 16),
the optional flags and `stable_identity_required`; they differ only in the
vocabulary each surface writes the table in. The in-repo precedent wins for
folder consistency: every declaration under `design/widgets/` speaks the
`widget_*` form, and this lane's declarations were aligned to it. Upstream
intake should treat the embedded table as the declaration-side form of
`slot_catalog.widget` version 2 and map it onto the canonical file's
vocabulary on conversion if the upstream tooling requires that form.

## Primitives

### Memory budget — `widget.disc-library.memory-budget`

- Declaration: `design/widgets/widget.disc-library.memory-budget.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.memory-budget.dzv3`
- Surface class: `widget`
- Slot catalog: `slot_catalog.widget`, schema version 2
- Stable identifier: `ad881d92-08a2-5d20-b83d-d0280535c42a`
- `content_digest`: `sha256:19b65c83fa02db47f8d3a55a87a6e1151b45f84aa07e5440fe210bbce67ea0de`
- File SHA-256: `906a3c6b4fd971547f773ee30630e70c060852772eee2b1eba0cc18781b7941c`
- Data contract: `memory.budget.residency`
- Consumer: `src/dazzle_scaling_widgets.rs` loads and validates this
  declaration, then derives the widget view from the authoritative residency
  ledger in `src/memory_budget.rs`: `capture_memory_budget` produces the
  gauges, `select_memory_mode`, `load_module` and `release_module` expose the
  three declared actions, and `focus_order` builds the keyboard focus
  navigator from the focusable controls the declaration marks. No number or
  label is restated in the binding module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.memory-budget` (root)
  - `widget.disc-library.memory-budget.content` — slot `content`
    - `widget.disc-library.memory-budget.content.memory_mode` — slot
      `content`; the mode selector; default selection `standard`; options
      `standard` and `performance`
      - `widget.disc-library.memory-budget.content.memory_mode.standard` —
        slot `content`; the standard option, the default
      - `widget.disc-library.memory-budget.content.memory_mode.performance` —
        slot `content`; the performance option
    - `widget.disc-library.memory-budget.content.budget_gauges` — slot
      `content`; the live budget gauges
      - `...budget_gauges.system_memory` — slot `content`; the system-memory
        gauge, percent of the system ceiling
      - `...budget_gauges.accelerator_memory` — slot `content`; the
        accelerator-memory gauge, percent of the accelerator ceiling
      - `...budget_gauges.headroom` — slot `content`; the headroom readout,
        bytes left on each pool
    - `widget.disc-library.memory-budget.content.resident_modules` — slot
      `content`; the bounded residency collection
  - `widget.disc-library.memory-budget.status` — slot `status`; the
    authoritative budget state
  - `widget.disc-library.memory-budget.actions.select_memory_mode` — slot
    `actions`, command `select_memory_mode`, parameters `standard`,
    `performance`
  - `widget.disc-library.memory-budget.actions.load_module` — slot `actions`,
    command `load_module`
  - `widget.disc-library.memory-budget.actions.release_module` — slot
    `actions`, command `release_module`

The host contract pins the R16 semantics: `device_local_default_fraction` and
`host_default_fraction` are both `0.5` (the default share is half of each
measured capacity), `unified_backing_counted_once` is `true`, the operating
system display reserve is preserved, and spill eviction is reported. The
binding tests assert those numbers equal the `src/memory_budget.rs`
constants, and the selector default is pinned to `standard`.

Acceptance scenarios:

- `widget.disc-library.memory-budget.standard_default` — The widget opens in
  the standard mode: each budget ceiling is half of its measured capacity.
- `widget.disc-library.memory-budget.performance_selection` — Selecting the
  performance mode raises each ceiling to the usable maximum of its pool,
  keeping the operating system display reserve.
- `widget.disc-library.memory-budget.gauge_tracks_residency` — Each gauge
  tracks the resident share of its ceiling as modules load and release.
- `widget.disc-library.memory-budget.unmeasured_capacity_is_honest` — When
  the platform does not report a capacity, the widget reports the minimum
  supported system budget instead of guessing.
- `widget.disc-library.memory-budget.over_budget_reports_binding` — A load
  that exceeds a ceiling is refused with a report naming the binding and the
  ceiling; nothing is resident that the refusal named.
- `widget.disc-library.memory-budget.budget_drop_evicts_least_recently_used`
  — Lowering the budget evicts the least recently used modules first, until
  residency fits; the eviction report names what went.
- `widget.disc-library.memory-budget.unified_pool_counts_once` — A pool
  backed by unified memory is counted once against the ceilings, never twice.
- `widget.disc-library.memory-budget.release_reclaims_residency` — Releasing
  a module reclaims its residency and moves the gauges.
- `widget.disc-library.memory-budget.empty_state_reports_no_residency` — With
  nothing resident the collection reports the empty state instead of drawing
  rows.

### Display scale — `widget.disc-library.display-scale`

- Declaration: `design/widgets/widget.disc-library.display-scale.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.display-scale.dzv3`
- Surface class: `widget`
- Slot catalog: `slot_catalog.widget`, schema version 2
- Stable identifier: `02d5932d-e43f-50bf-bb5a-155e1eac4d8c`
- `content_digest`: `sha256:9a817a3d211f2af22b6678d6feebfbc8c9d9fb0cff1031717f306fd48f639153`
- File SHA-256: `3545256a4f93172a5c15a50a7ffc70651229c6c8ead4ab441713b955c1de5d1d`
- Data contract: `display.layout.metrics`
- Consumer: `src/dazzle_scaling_widgets.rs` loads and validates this
  declaration, then derives the widget view from the authoritative layout
  scaling profile in `src/layout_scaling.rs`: `capture_display_scale` and
  `display_scale_from_report` produce the metrics and the scale summary,
  `restore_default_scale` and `fit_window_to_screen` expose the two declared
  actions, `container_fit` and `container_shrink` answer the fit-state
  queries, and `focus_order` builds the keyboard focus navigator. No number
  or label is restated in the binding module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.display-scale` (root)
  - `widget.disc-library.display-scale.content` — slot `content`; the
    responsive layout container
    - `widget.disc-library.display-scale.content.layout_metrics` — slot
      `content`; the spacing, control and focus metrics readout, physical
      pixels, readability floors
    - `widget.disc-library.display-scale.content.text_scale` — slot `content`;
      the typography ladder readout, strictly decreasing at every scale
    - `widget.disc-library.display-scale.content.fit_state` — slot `content`;
      the fit-state readout, per-axis overflow in pixels
  - `widget.disc-library.display-scale.status` — slot `status`; the
    authoritative scale summary
  - `widget.disc-library.display-scale.actions.restore_default_scale` — slot
    `actions`, command `restore_default_scale`
  - `widget.disc-library.display-scale.actions.fit_to_screen` — slot
    `actions`, command `fit_to_screen`

The host contract pins the layout constants: the design basis is
1200x750 dip, the DPI baseline is 96, the display scale range is 50..400
percent, the layout scale range is 0.5..8.0, readability floors hold per
metric, and the same logical window reads the same on every monitor. The
binding tests assert those numbers equal the `src/layout_scaling.rs`
constants. The target contract pins the display scale clamp (minimum 50,
maximum 400, with both ends among its reference values).

Acceptance scenarios:

- `widget.disc-library.display-scale.scale_derives_from_display_profile` —
  The layout scale derives from the display profile the platform reports; no
  number is restated.
- `widget.disc-library.display-scale.same_logical_window_reads_same_on_every_monitor`
  — The same logical window reads the same on every monitor, because the
  scale follows the display profile, not the pixel count.
- `widget.disc-library.display-scale.metrics_floors_hold_at_minimum_scale` —
  At the minimum scale every metric holds its readability floor.
- `widget.disc-library.display-scale.type_ladder_stays_ordered_at_every_scale`
  — The typography ladder stays strictly ordered at every scale.
- `widget.disc-library.display-scale.unusable_report_defaults_to_one_hundred_percent`
  — An unusable display report means one hundred percent, not a crash and not
  a guess.
- `widget.disc-library.display-scale.out_of_range_report_clamps` — A report
  outside the supported range clamps to it, and the clamp is reported.
- `widget.disc-library.display-scale.overflow_reports_per_axis_pixels` —
  Content that overflows reports the overflow per axis, in pixels.
- `widget.disc-library.display-scale.focus_ring_scales_with_the_profile` —
  The focus ring scales with the display profile.
- `widget.disc-library.display-scale.keyboard_traversal_is_total` — Keyboard
  traversal reaches every focusable control and is never trapped.

## Label rules

Both declarations carry only neutral domain labels and no version numbers in
user-facing text — the product rules R15 and R22 — and the conformance tests
enforce both rules over every label the declarations carry, including the
acceptance scenarios. The forbidden-token list carries every token the
shipped conformance layer forbids, and the version check refuses any digit
that reads like a version in user-facing text.

## Verification

- `CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test` — 0 failures across the
  workspace at the time of writing; the binding module's tests load both
  declarations from disk and run the full conformance check over them, plus
  drift tests for every rule above.
- The two declarations' `content_digest` values and file SHA-256 values are
  the byte-identity checks listed under each primitive.