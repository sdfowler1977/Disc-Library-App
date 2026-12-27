# Lane 51 — Dazzle upstream manifest (series planner and delivery profiles widgets)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.series-planner.dzv3` | `widget.disc-library.series-planner` | `slot_catalog.widget` schema 2 | 10 | `sha256:a619358fa537db9ab281d976f05376f420a1e15cf4a02df26217b0c06454b806` |
| `design/widgets/widget.disc-library.delivery-profiles.dzv3` | `widget.disc-library.delivery-profiles` | `slot_catalog.widget` schema 2 | 9 | `sha256:fd7fad5cc7d91277a2a1a26e6851f69ab271cf479f5e82e0606446517f39c150` |

File digests for the intake record:

```
b85f8003ebd908f4f6784dc2def67f99449396dd471714647b24bce5a860b338  widget.disc-library.series-planner.dzv3
8cdea4435e0d4865535f325cf84849e450279a5a6e98569d88ed76fdd10fdd87  widget.disc-library.delivery-profiles.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised with sorted keys and compact separators. The program's conformance
layer (`src/design_widgets.rs`, which the binding in `src/dazzle_series_widgets.rs`
reuses rather than duplicating) recomputes it on every read and refuses the
declaration when it does not match, so a declaration that reaches Dazzle with a
stale digest is refused there rather than rendered wrong.

The two engine modules the bindings drive are already in the product:
`src/series.rs` builds the multi-disc plan for a series disc from the title
inventory — the show, the season, the disc number, the episode partition with
its chapter ranges and the per-program identities — and `src/delivery_profiles.rs`
publishes the delivery profiles and predicts what each one selects for a source
picture, including the size estimate and the free-space verdict. Neither engine
is changed in this lane; the binding only reads their outputs.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lanes' manifests name
(`design/DAZZLE_UPSTREAM_lane8.md`, `design/DAZZLE_UPSTREAM_lane28.md`,
`design/DAZZLE_UPSTREAM_lane35.md`) and it matches the convention the Dazzle
tree uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.dzv3`, one folder per domain group.
The `disc-library` group is created by the sibling lanes' intake; this lane's
copy lands in the same folder:

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.series-planner.dzv3 \
   design/widgets/widget.disc-library.delivery-profiles.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
registries beside the widget folder, and a declaration that is present but not
registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.series-planner` and `widget.disc-library.delivery-profiles`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `series.plan.review` on the
planner and `delivery.profile.estimates` on the profiles surface — are new to
the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a data contract it has never seen.

## Every widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

### Series planner — `widget.disc-library.series-planner.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| S1 | A plan summary readout that names the show, the season, the disc number, the program count, the total runtime and the total chapter count of the plan the engine built, so the operator reads the plan the engine holds rather than a claim. | `content.disc-library.series-planner.plan_summary` | `catalog/widgets/disc-library/widget.disc-library.series-planner.dzv3` |
| S2 | A bounded program list — every planned program with its title number, its name, its runtime, its chapter count, its selection and its chapter ranges — ordered by title, with a declared empty state while no plan is built. | `content.disc-library.series-planner.program_list` | same file |
| S3 | A status surface with declared empty, planned and unreadable states, so a surface that has no plan reports the empty state rather than a guess. | `status.disc-library.series-planner` | same file |
| S4 | Series planner actions — build the plan from a title list, suggest program names, set the season, the starting episode and the disc, and render the plan report — each wired to a handler in the binding. | `actions.disc-library.series-planner.build_plan`, `.suggest_names`, `.set_identity`, `.report` | same file |
| S5 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.series-planner.panel` | same file |
| S6 | Exact runtime geometry at every required target: 100 to 400 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

Object tree:

- `widget.disc-library.series-planner` (root)
  - `widget.disc-library.series-planner.decoration.panel` — slot `decoration`;
    carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.series-planner.content` — slot `content`; the content
    group
    - `widget.disc-library.series-planner.content.plan_summary` — readout;
      fields `show`, `season`, `disc`, `programs`, `runtime`, `chapters`
    - `widget.disc-library.series-planner.content.program_list` — bounded
      collection ordered by `title_order`; fields `title`, `name`, `minutes`,
      `chapters`, `enabled`, `ranges`; empty state declared
  - `widget.disc-library.series-planner.status` — slot `status`; state surface
    with fields `state`, `detail` and the declared empty, unmeasured and error
    states
  - `widget.disc-library.series-planner.actions.build_plan` — slot `actions`,
    command `build_plan`, parameters `label`, `titles`, `unknown`
  - `widget.disc-library.series-planner.actions.suggest_names` — slot
    `actions`, command `suggest_names`
  - `widget.disc-library.series-planner.actions.set_identity` — slot
    `actions`, command `set_identity`, parameters `season`, `first`, `disc`
  - `widget.disc-library.series-planner.actions.report` — slot `actions`,
    command `report`

Acceptance scenarios:

- `acceptance.widget.series_planner.empty_reports_no_plan` — Open the widget
  before any plan is built: the status surface reports that no plan is built
  and the program list carries no programs.
- `acceptance.widget.series_planner.plan_is_built_from_the_titles` — Build a
  plan from the title inventory of a series disc: the plan summary names the
  show, the season and the disc number, and the program list carries every
  planned program.
- `acceptance.widget.series_planner.suggested_names_replace_the_planned_names`
  — Ask for program names after a plan is built: the suggested names replace
  the planned episode names and the plan stays the plan the titles carried.
- `acceptance.widget.series_planner.identity_is_set_and_validated` — Set a
  season, a first episode and a disc number after a plan is built: the plan
  carries the new identity and the status surface reports the planned state.
- `acceptance.widget.series_planner.an_invalid_identity_is_refused` — Set a
  season the plan cannot carry: the refusal names the field the engine refused
  and the plan keeps the identity it carried.
- `acceptance.widget.series_planner.report_renders_the_plan` — Run the report
  command after a plan is built: the report names the show, the season, the
  disc number and every planned program.
- `acceptance.widget.series_planner.titles_that_form_no_series_are_refused` —
  Build a plan from titles that do not form a series: the refusal names the
  reason and no plan is kept.
- `acceptance.widget.series_planner.a_new_plan_replaces_the_old_one` — Build a
  plan after a different plan was built: the new plan replaces the old one and
  the old report is gone.

### Delivery profiles — `widget.disc-library.delivery-profiles.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| N1 | A profile catalog list — every delivery profile the engine publishes, with its identifier, its display name, the picture it selects, the video rate, the key frame interval and the channel layout — planned against a reference source so every ceiling and floor is visible at once, ordered by catalog order, with a declared empty state. | `content.disc-library.delivery-profiles.profile_catalog` | `catalog/widgets/disc-library/widget.disc-library.delivery-profiles.dzv3` |
| N2 | A delivery estimate readout that predicts the picture, the video rate, the channel layout and the total size a source will reach under the selected profile, so the operator reads the engine's prediction rather than a claim. | `content.disc-library.delivery-profiles.delivery_estimate` | same file |
| N3 | A free-space check readout — the required space, the free space, the reserve, the verdict and the shortfall — so every planned delivery is checked against a volume before the bytes move. | `content.disc-library.delivery-profiles.free_space_check` | same file |
| N4 | A status surface with a declared empty state, so a surface that has estimated nothing reports nothing rather than a guess. | `status.disc-library.delivery-profiles` | same file |
| N5 | Delivery actions — estimate one source against a profile and check the estimate against a volume's free space — each wired to a handler in the binding. | `actions.disc-library.delivery-profiles.estimate_delivery`, `.check_space` | same file |
| N6 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.delivery-profiles.panel` | same file |
| N7 | Exact runtime geometry at every required target, same contract as the planner widget. | `target_contract` | same file |

Object tree:

- `widget.disc-library.delivery-profiles` (root)
  - `widget.disc-library.delivery-profiles.decoration.panel` — slot
    `decoration`; carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.delivery-profiles.content` — slot `content`; the
    content group
    - `widget.disc-library.delivery-profiles.content.profile_catalog` — bounded
      collection ordered by `catalog_order`; fields `id`, `label`, `width`,
      `height`, `video_kbps`, `gop_interval_frames`, `audio_layout`; empty
      state declared
    - `widget.disc-library.delivery-profiles.content.delivery_estimate` —
      readout; fields `profile`, `width`, `height`, `video_kbps`,
      `audio_layout`, `total_bytes`
    - `widget.disc-library.delivery-profiles.content.free_space_check` —
      readout; fields `required`, `free`, `reserve`, `fits`, `shortfall`
  - `widget.disc-library.delivery-profiles.status` — slot `status`; state
    surface with fields `state`, `detail` and the declared empty, unmeasured
    and error states
  - `widget.disc-library.delivery-profiles.actions.estimate_delivery` — slot
    `actions`, command `estimate_delivery`, parameters `profile`, `width`,
    `height`, `seconds`, `channels`
  - `widget.disc-library.delivery-profiles.actions.check_space` — slot
    `actions`, command `check_space`, parameters `total`, `free`, `reserve`

Acceptance scenarios:

- `acceptance.widget.delivery_profiles.empty_reports_no_estimate` — Open the
  widget before any delivery is estimated: the status surface reports that no
  delivery is estimated or checked, and the estimate and the free-space
  readouts carry no values.
- `acceptance.widget.delivery_profiles.the_catalog_lists_every_profile` — Read
  the profile catalog: the catalog carries every profile the engine publishes
  and each row names the profile and the settings it selects.
- `acceptance.widget.delivery_profiles.estimate_is_predicted_for_a_source` —
  Estimate a source against a delivery profile: the estimate predicts the size
  the source will reach and the estimate readout carries the profile and the
  size.
- `acceptance.widget.delivery_profiles.a_free_space_check_is_run` — Check the
  estimate against the free space of a volume: the verdict names the required
  space, the free space and the reserve, and says whether the volume carries
  the delivery.
- `acceptance.widget.delivery_profiles.an_unknown_profile_is_refused` —
  Estimate a source against an identifier no profile carries: the refusal names
  the identifier and no estimate is kept.
- `acceptance.widget.delivery_profiles.a_new_estimate_replaces_the_old_one` —
  Estimate a second source after the first: the new estimate replaces the old
  one and the old verdict is gone.

## Engine bindings — the refusal contract every row carries

| Widget command | Engine call | Refusal it passes through |
|---|---|---|
| `build_plan` | `crate::series::plan` | The engine returns no plan for titles that form no series; the binding refuses with "These titles form no series plan." and keeps no plan. |
| `suggest_names` | `crate::series::suggest` | The engine's provider refusal passes through untouched ("AI is switched off" when no provider is configured); the plan stays the plan the titles carried. |
| `set_identity` | `crate::series::parse` | The engine's identity parser refuses a season or a first episode it cannot carry ("Check season number", "Check first number"); the disc is bounded to the engine's own range and the refusal names it; a refused identity leaves the plan untouched. |
| `report` | the plan view | The report renders only from the engine's plan; with no plan the refusal names the missing plan. |
| `estimate_delivery` | `PlaybackProfile::select` and `DeliveryPlan::estimate` | The engine refuses picture sizes outside 16x16 to 8192x4320, aspects outside a quarter to four times, frame rates above 120 pictures per second and program lengths above 100000 seconds, each by name; an unknown profile identifier is refused by name; neither refusal leaves an estimate behind. |
| `check_space` | `crate::delivery_profiles::space_check` | The engine's verdict — required, free, reserve, the fits flag and the shortfall — is read from the engine, never restated; a negative free space is refused by the engine. |

Every view model the widgets draw is derived from the engine's plan, delivery
record or verdict: no number in a view is a number the binding restates, and
the panel geometry is read from each declaration's own tokens.

## Slot catalogs — existing upstream, unchanged

Both declarations claim the five-slot widget catalog the sibling lanes already
name; no upstream catalog change is needed.

| Catalog | Upstream path | Schema version |
|---|---|---|
| `slot_catalog.widget` | `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | 2 |

| Slot | Type | Bounds | Optional | Allowed nesting |
|---|---|---|---|---|
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

## Standards and tokens — read, not changed

| Path | Role in this lane |
|---|---|
| `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | The five-slot widget catalog both declarations claim. |
| `/home/shawn/Dazzle/forms/UNIVERSAL_TEMPLATE_MINIMUM_STANDARD.md` | The minimum template standard the `standard_contract` block cites. |
| `/home/shawn/Dazzle/tokens/core.tokens.json` | Token names the declarations consume. |
| `/home/shawn/dl-specs/DAZZLE-UI-RULE.md` | The standing rule this lane's declarations and manifest follow. |

## Deliberately not upstreamed

`src/dazzle_series_widgets.rs` is this product's reader for the two
declarations: it binds them to the series engine and the delivery profiles
engine, exposes the view models the widgets draw, and wires every declared
command to a handler. It is product code and stays in `src/`. Upstreaming it
would put this product's engine into the Dazzle tree, which the standing rule
reserves for the declarations, tokens, standards and pages.

## Proof status

Verified on this machine:

- Both declarations parse through `src/design_widgets.rs` — the same
  conformance layer the sibling lanes' bindings reuse — and both pass the
  strict widget contract of `src/dazzle_scaling_widgets.rs`
  (`validate_widget`): the slot catalog claim, the slot array, the command
  set, the data contract, the state matrix, the acceptance scenarios, the
  user-text rules and the target range
  (`src/dazzle_series_widgets.rs` unit tests).
- Every node binds to a declared slot and carries an identifier, a stable
  identifier and a type; every command a declaration carries is wired to a
  handler and back, in both directions (`declared_commands` pinned against
  the command tables).
- The declarations compiled into the program with `include_str!` match the
  files on disk byte for byte.
- Neither declaration draws a forbidden label or a version number in
  user-facing text — product rules R15 and R22 — enforced over every label the
  declarations carry, including the acceptance scenarios, by the binding's own
  user-text scan and label check.
- A tampered title is refused by the digest, and a broken stable identifier is
  refused by the identifier rule; both refusals are named in the tests.
- The series planner binding builds a real plan from a synthetic title list
  through the engine: three episode-length titles under a season label derive
  the show, the season, the first episode, the program list and the rendered
  report; titles that form no series are refused and keep no plan; an invalid
  identity is refused by the engine's own parser and leaves the plan untouched;
  a new plan replaces the old one and clears the stale report.
- The delivery profiles binding lists every published profile planned against
  a reference source — the two archives keep the reference height, the
  full-high-definition profile caps at it, the portable profile drops to its
  handheld size and the wide-screen profile scales up — estimates a real
  delivery through the engine, checks the estimate against a volume's free
  space in both verdicts, refuses an unknown profile identifier, and replaces
  an old estimate and its verdict with a new one.
- No HTML or WebView, and no `unsafe` code in the new sources.
- `design/pages/*.dzv3`, `src/ui.rs` and the other lanes' widget files carry
  no change in this lane.

Not verified here, and it needs the live tree:

`/home/shawn/Dazzle` does not exist on this machine; the Dazzle tree lives on
the remote mini-mcp host reached through the Dazzle agent. The target folder,
the registries and the catalog paths named above are taken from the sibling
lanes' manifests and the Dazzle tree's own recorded layout, and must be
confirmed against the live tree before the copy runs:

```sh
ls /home/shawn/Dazzle/catalog/widgets/ | head
test -f /home/shawn/Dazzle/catalog/file_digests.dzcatalog && echo present
```

If the live tree files widgets under a different folder than
`catalog/widgets/<group>/`, the target folder above is wrong and the copy goes
to the folder the tree actually uses — the declarations themselves do not
change, because they carry their own catalog claim and digest. Validation and
upstreaming through the Dazzle agent (`describe`, `mcp-stdio`,
`dazzle.project.receipt`, `dazzle.builder.command` with `propose` then
`apply`) happen on the live tree after this lane's commit, per the standing
rule.