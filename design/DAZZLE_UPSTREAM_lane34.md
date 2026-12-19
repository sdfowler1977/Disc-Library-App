# Lane 34 — Dazzle upstream manifest (restore presets and VHS restore widgets)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.restore-presets.dzv3` | `widget.disc-library.restore-presets` | `slot_catalog.widget` schema 2 | 17 | `sha256:fb7495ba5e09b52738444257b0f123199043bd473207c8c4479c8b5adcc06d15` |
| `design/widgets/widget.disc-library.vhs-restore.dzv3` | `widget.disc-library.vhs-restore` | `slot_catalog.widget` schema 2 | 17 | `sha256:07008a49aa20c49da177bb90b95678660d8d3924ec6a8eecee6cc5bfe11260c8` |

File digests for the intake record:

```
3fefc398bc1bde10467a3ddbe7bb9e72cbe7ab0f10fdd80eb4b7260dbe31b725  widget.disc-library.restore-presets.dzv3
2defdcdfced30d1dfdcd5ce64dad7af00254f4cb003be53ad0369e17ac4aa084  widget.disc-library.vhs-restore.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed
by the digest of the whole JSON document with the `content_digest` key
removed, serialised as compact JSON with sorted object keys. The binding layer
(`src/dazzle_restore_widgets.rs`) reads both declarations through
`design_widgets::parse` against the `slot_catalog.widget` catalog — slots,
bounds, nesting, sibling order, stable identifiers, the digest, the action
nodes against the commands the binding exposes, and the two label rules —
before anything reads them. A declaration that fails any check fails the
tests rather than the running surface.

The two engine modules the bindings drive — `src/restore_presets.rs` (the
preset catalog, the plan builder and the refinement) and `src/vhs_restore.rs`
(the capture restoration pass and its report) — already exist in the product
and are **not** changed by this lane. The lane adds the widgets that expose
them and the bindings that carry them.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lane manifests name
(`design/DAZZLE_UPSTREAM_lane23.md` and the lane 32 manifest) and it matches
the convention the Dazzle tree actually uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.json`, one folder per domain group.
The `disc-library` group is created by the lane 8, lane 19, lane 23 and lane
32 copies when those run; if they have already run, the folder exists and
this copy adds to it.

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.restore-presets.dzv3 \
   design/widgets/widget.disc-library.vhs-restore.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
two registries beside the widget folder, and a declaration that is present but
not registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.restore-presets` and `widget.disc-library.vhs-restore`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The capabilities the two declarations declare — `restore.presets` and
`restore.plan` on the restore presets widget, `vhs.restore` and `vhs.report`
on the VHS restore widget — and the data contracts they name (`restore.presets`
and `vhs.report`) are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates
a widget on a capability it has never seen.

## Acceptance scenarios

The restore presets declaration carries five scenarios
(`acceptance.widget.restore_presets.*`): the catalog lists every preset under
a neutral label; selecting a preset shows the recipe the preset carries; the
apply command builds a validated plan; the refine command without a peer keeps
the deterministic recipe; the export command writes the plan and the recipe it
was built from.

The VHS restore declaration carries five scenarios
(`acceptance.widget.vhs_restore.*`): a chosen field order reaches every
captured picture and the report names it; a chosen deinterlace mode is the one
the pass uses; a flipped correction switch changes the settings; the restore
command measures the capture before and after; the export command writes the
report.

Every scenario's expected text is drawn from the engine's own values, so a
widget that reports anything the engine did not produce fails its scenario.

## Every restore presets widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| R1 | The catalog control is a choice list bound to `preset`: it lists every preset of the restoration catalog with the label the engine's catalog carries, in catalog order, so the operator chooses the material class the way the catalog states it. | `widget.disc-library.restore-presets.content.catalog` | `catalog/widgets/disc-library/widget.disc-library.restore-presets.dzv3` |
| R2 | The recipe readouts are a bounded group of nine readouts, one per recipe field the engine's preset carries — block reduction, luma denoise, chroma denoise, temporal denoise, deband, sharpen, grain preserved, resampler, field policy — each showing the selected preset's own value, inside the recipe's documented range. | `widget.disc-library.restore-presets.content.recipe` and its nine children | same file |
| R3 | A state surface in the status slot reports the selected preset, the recipe it carries and the plan built from it — the source geometry and the destination geometry — instead of leaving the operator to guess what apply would do. | `widget.disc-library.restore-presets.status.selection` | same file |
| R4 | Apply builds the plan for the selected preset over the source geometry: the plan keeps the source aspect at an even size, stays inside the preset's documented height range, and is refused when the source does not belong to the preset's material class. | `widget.disc-library.restore-presets.action.apply` | same file |
| R5 | Refine refines the selected preset's recipe through a peer when one answers; with no peer the deterministic recipe stands and the refinement reports no contribution rather than failing. | `widget.disc-library.restore-presets.action.refine` | same file |
| R6 | Export writes the plan and the recipe it was built from as a document the user keeps. | `widget.disc-library.restore-presets.action.export` | same file |
| R7 | Every control is focusable, the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip. | `semantics.focusable`, `accessibility` and `input_contract` of every node | same file |
| R8 | Exact runtime geometry at every required target: 100 to 300 percent DPI, 100 to 200 percent text scales, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

## Every VHS restore widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| S1 | The field order selector is a mode-exclusive triple — progressive, top field first, bottom field first. The chosen order is parsed by the engine's own field order reader, and every captured picture carries it, so the restoration reads the layout the capture states. | `widget.disc-library.vhs-restore.content.field_order` and its three toggles | `catalog/widgets/disc-library/widget.disc-library.vhs-restore.dzv3` |
| S2 | The deinterlace selector is a mode-exclusive quad — none, bob, blend, adaptive. The restoration pass uses the chosen mode and stays inside its documented range; a mode the engine does not carry is refused rather than drawn. | `widget.disc-library.vhs-restore.content.deinterlace` and its four toggles | same file |
| S3 | The correction switches set the two restoration corrections the engine exposes: the head-switch treatment (auto, off, or a row count) and the colour-plane alignment. The settings take the chosen value and the next pass honours it. | `widget.disc-library.vhs-restore.content.correction` and its two switches | same file |
| S4 | A state surface in the status slot reports the capture's frame count, the field order in force, the measured picture and sound values before and after the pass, and whether a peer contributed to the tuning — the report is the engine's own, never a guess. | `widget.disc-library.vhs-restore.status.report` | same file |
| S5 | Restore runs the restoration pass over the captured pictures and measures the capture before and after; the report carries the frame count, the field order and the measured values. | `widget.disc-library.vhs-restore.action.restore` | same file |
| S6 | Export writes the report of the last pass as a document the user keeps. | `widget.disc-library.vhs-restore.action.export` | same file |
| S7 | Every control is focusable, the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip; the geometry and accessibility contract is the same as the restore presets widget's. | `semantics.focusable`, `accessibility`, `input_contract` and `target_contract` of every node | same file |

## Standards and tokens — read, not changed

Neither `.dzcatalog` is on this machine, so the binding reproduces the widget
catalog's slot names and bounds through `design_widgets::WIDGET` and checks
both declarations against it. The files below are the upstream source of truth
those constants were taken from, and they are unchanged by this lane. The
declarations consume no named tokens from `tokens/core.tokens.json`.

| Path | Role in this lane |
|---|---|
| `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | The five-slot widget catalog both declarations claim: content, decoration, status, actions, future_extensions. |
| `/home/shawn/Downloads/UNIVERSAL_TEMPLATE_MINIMUM.md` | The minimum template standard the `standard_contract` block cites (revision "SOTA Baseline 8.0", effective 2026-08-26), the same citation every sibling `design/widgets/` declaration carries. |

## Deliberately not upstreamed

- The engine modules (`src/restore_presets.rs`, `src/vhs_restore.rs`) are
  product code the widgets bind to; they are not Dazzle declarations and stay
  in `src/`.
- The declaration generator (`.lane34-gen-widgets.py`) is lane scratch and is
  not committed; the two declarations it produced are the deliverables.
- No page under `design/pages/` and no `src/ui.rs` change belongs to this
  lane: the widgets are standalone declarations and their binding, wired for
  the product to dispatch through the commands the declarations name.

## Verification

`CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test -- --test-threads=4` is the
lane's own check: the binding's tests cover the declaration contracts (catalog,
schema version, slot counts, stable identities, digests), the catalog control
against the engine's catalog, the recipe readouts against the engine's recipe
fields, the VHS choices against the engine's parsers, the commands the
declarations carry against the commands the bindings dispatch, the plan,
refinement, restoration and export behaviour, the neutral-label rule on every
drawn word, and the zero-unsafe rule on the binding module. The release gates
in `tests/release_gates.rs` run with the rest of the suite.