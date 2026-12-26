# Lane 32 — Dazzle upstream manifest (library grid and disc detail card)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.library-grid.dzv3` | `widget.disc-library.library-grid` | `slot_catalog.widget` schema 2 | 21 | `sha256:2b9ba36d7420d663a991dc95ac07ec08bd4e0f33f6762e11fb099fa6eaa4142d` |
| `design/widgets/widget.disc-library.disc-detail.dzv3` | `widget.disc-library.disc-detail` | `slot_catalog.widget` schema 2 | 12 | `sha256:70a4a931faf83a31d9fba0817496c1354722c33bd4d33ad8d1e62de4ff265098` |

File digests for the intake record:

```
44a765ae005ba4e5ad56596eb323e122b91418427aa78c94fbd8ae103a43c74c  widget.disc-library.library-grid.dzv3
4b405820ecc3391ec4c58bfb2904cc7a80abcc53e26df10b661a9f01d2db0359  widget.disc-library.disc-detail.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised as compact JSON with sorted object keys. The binding recomputes it on
every read (`src/dazzle_library_widgets.rs`, `canonical_digest`, reached through
`load_widget` and `validate_declaration`) and refuses the declaration when it
does not match, so a declaration that reaches Dazzle with a stale digest is
refused there rather than rendered wrong. The same binding refuses a non-JSON
body (`Parse`), a document outside the claimed catalog or with a wrong slot
bound (`Field`, `Slot`), drawn text that carries a forbidden name or any digit
(`UserText`), and a document that authorizes or draws through a web projection
(`WebProjection`).

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lane manifests name
(`design/DAZZLE_UPSTREAM_lane8.md` and
`design/DAZZLE_UPSTREAM_lane19.md`) and it matches the convention the Dazzle
tree actually uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.json`, one folder per domain group
(`content-media`, `data-display`, `ai-agent`, `agent-memory`,
`agent-governance`, …). The `disc-library` group is created by the lane 8 and
lane 19 copies when those run; if they have already run, the folder exists and
this copy adds to it.

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.library-grid.dzv3 \
   design/widgets/widget.disc-library.disc-detail.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
two registries beside the widget folder, and a declaration that is present but
not registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.library-grid` and `widget.disc-library.disc-detail`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `library.grid.search`,
`library.grid.format`, `library.grid.status`, `library.grid.rows` and its three
row contracts on the grid; `disc.detail.title`, `disc.detail.chapters`,
`disc.detail.audio_streams`, `disc.detail.subtitle_streams`,
`disc.detail.clean_metadata` and `disc.detail.save_receipt` on the detail card —
are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a capability it has never seen.

## Every library grid and detail card improvement, and where it goes

### Library grid — `widget.disc-library.library-grid.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| G1 | The search field is a text filter bound to `library.grid.search`: its text decides which held titles the grid shows, clearing it admits every held title the filters admit, and a search that matches nothing is reported rather than drawn as an empty grid. | `widget.disc-library.library-grid.content.search` | `catalog/widgets/disc-library/widget.disc-library.library-grid.dzv3` |
| G2 | Format pills are a mode-exclusive segmented selector bound to `library.grid.format`, holding exactly the three kinds a held file can state — movie, episode, tape. The kind a file states is read from the file name, never chosen by the operator, and a held title whose kind is not offered is filtered out and reported. | `widget.disc-library.library-grid.content.format` and its three option children | same file |
| G3 | Status pills are a second mode-exclusive selector bound to `library.grid.status` — catalogued, unmeasured, duplicate, incomplete. Every badge names a state the catalog proved: a held title with no content digest carries the unmeasured badge, one another file proves identical carries the duplicate badge, and no badge is drawn without proof. | `widget.disc-library.library-grid.content.status` and its four option children | same file |
| G4 | The rows are a bounded collection bound to `library.grid.rows`; each entry carries title, format and status readouts on their own data contracts (`library.grid.rows.name`, `.format`, `.status`), each readout declaring `provenance: required_for_displayed_values` and `precision_policy: preserve_source_precision`, so a drawn value is always backed by the catalog record that produced it. | `widget.disc-library.library-grid.content.rows`, `.rows.entry` and its three readout children | same file |
| G5 | A state surface in the status slot reports what the grid is actually doing — which filter is in force and what was filtered out — instead of leaving the operator to guess from an empty grid. | `widget.disc-library.library-grid.status` | same file |
| G6 | Quick play and re-upscale act on the selected held title, and neither is offered while no held title is selected. | `widget.disc-library.library-grid.actions.play`, `widget.disc-library.library-grid.actions.upscale` | same file |
| G7 | Open detail hands the selection to the disc detail card. | `widget.disc-library.library-grid.actions.detail` | same file |
| G8 | Every control is focusable, the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip. | `semantics.focusable`, `accessibility` and `input_contract` of every node | same file |
| G9 | Exact runtime geometry at every required target: 50 to 400 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

### Disc detail card — `widget.disc-library.disc-detail.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| D1 | The title is a readout bound to `disc.detail.title`: the card names the title the disc or file states, and a title that states no chapter is reported as stating none rather than shown as an empty list. | `widget.disc-library.disc-detail.content.title`, `widget.disc-library.disc-detail.content.chapters` | `catalog/widgets/disc-library/widget.disc-library.disc-detail.dzv3` |
| D2 | Chapters are a bounded collection bound to `disc.detail.chapters`, listed in the order the title states them, so the card shows the chapter list the title itself states rather than an assumed one. | `widget.disc-library.disc-detail.content.chapters` | same file |
| D3 | Audio and subtitle streams are separate bounded collections on `disc.detail.audio_streams` and `disc.detail.subtitle_streams`: every audio track is listed with its language and channel count, every subtitle track with its language, and a title that states no track is reported as stating none. | `widget.disc-library.disc-detail.content.audio_streams`, `widget.disc-library.disc-detail.content.subtitle_streams` | same file |
| D4 | Clean-metadata status is a readout bound to `disc.detail.clean_metadata`: the card reports the verdict of the playback-only metadata check, no verdict is drawn before the check has run, and a failed check names what the check found. | `widget.disc-library.disc-detail.content.metadata_status` | same file |
| D5 | Save-destination proof is a readout bound to `disc.detail.save_receipt`: the card reports the destination the save was proven to hold, naming the destination file, its size and its content digest, and a save with no proof is reported as unproved, not as saved. | `widget.disc-library.disc-detail.content.save_proof` | same file |
| D6 | A state surface in the status slot reports the card's state. | `widget.disc-library.disc-detail.status` | same file |
| D7 | Play chapter acts on the selected chapter, save copy writes the held title to the destination the proof names, and re-upscale runs the upscaling pass over the held title again; each action is focusable and keyboard-operable. | `widget.disc-library.disc-detail.actions.play_chapter`, `.save_copy`, `.upscale` | same file |
| D8 | Exact runtime geometry at every required target, same contract as the grid. | `target_contract` | same file |

### Standards and tokens — read, not changed

Neither `.dzcatalog` is on this machine, so the binding reproduces the widget
catalog's slot names and bounds as a constant (`WIDGET_SLOT_CATALOG` in
`src/dazzle_library_widgets.rs`) and checks both declarations against it. The
files below are the upstream source of truth those constants were taken from,
and they are unchanged by this lane. The declarations consume no named tokens
from `tokens/core.tokens.json`.

| Path | Role in this lane |
|---|---|
| `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | The five-slot widget catalog both declarations claim: content, decoration, status, actions, future_extensions. |
| `/home/shawn/Dazzle/forms/UNIVERSAL_TEMPLATE_MINIMUM_STANDARD.md` | The minimum template standard the `standard_contract` block cites (revision "SOTA Baseline 8.0"). |

### Deliberately not upstreamed

`src/dazzle_library_widgets.rs` is this product's reader for the two
declarations: the catalog constants, the digest, bounds and label checks, and
the library grid and detail card domain the declarations describe. It is
product code and stays in `src/`. Upstreaming it would put this product's
engine into the Dazzle tree, which the standing rule reserves for the
declarations, tokens, standards and pages. The module registration in
`src/main.rs` and the release-gate exemption in `tests/release_gates.rs` are
likewise product wiring.

## Proof status

Verified on this machine:

- Both declarations parse, carry every required slot, and refuse a document
  outside their catalog, a mismatched digest, a non-JSON body, and drawn text
  that carries a forbidden name or any digit
  (`src/dazzle_library_widgets.rs`, 35 unit tests).
- The full test suite passes with zero failures: 777 tests across every target,
  including all five release gates (`CUDA_VISIBLE_DEVICES='' nice -n 19 cargo
  test -- --test-threads=4`).
- Neither declaration draws a forbidden label or a version number:
  `scan_user_text` checks the document `title` and `description` and every node
  `title`, `description`, `name`, `label`, `summary` and state text against the
  forbidden token list and against every ASCII digit.
- No HTML or WebView: both declarations carry `web_policy` `policy_required`
  and `remote_web.authorized_projection` `prohibited`, and
  `validate_no_web_projection` refuses a document that authorizes or draws
  through a web projection. No `unsafe` code in `src/` — the release gate
  `zero_unsafe_outside_disc_os_ffi` passes, and every occurrence of the word in
  `src/` is a comment or a test assertion.
- `design/pages/*.dzv3`, `src/ui.rs` and the other lanes' widget files
  (`viewport.disc-library.capture.dzv3`, `viewport.disc-library.preview.dzv3`,
  `widget.disc-library.capture-controls.dzv3`,
  `widget.disc-library.display-scale.dzv3`,
  `widget.disc-library.memory-budget.dzv3`, `widget.disc-library.serve.dzv3`)
  carry no change in this lane.

Not verified here, and it needs the live tree:

`/home/shawn/Dazzle` does not exist on this machine. The target folder, the two
registries and the capability matrix named above are taken from the Dazzle
tree's own recorded layout as the sibling lane manifests recorded it, and the
folder names must be confirmed against the live tree before the copy runs:

```sh
ls /home/shawn/Dazzle/catalog/widgets/ | head
test -f /home/shawn/Dazzle/catalog/file_digests.dzcatalog && echo present
```

If the live tree files widgets under a different folder than
`catalog/widgets/<group>/`, the target folder above is wrong and the copy goes
to the folder the tree actually uses — the declarations themselves do not
change, because they carry their own catalog claim and digest.
