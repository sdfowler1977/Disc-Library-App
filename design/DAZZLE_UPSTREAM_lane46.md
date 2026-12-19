# Lane 46 — Dazzle upstream manifest (studio scenes, audio mixer and SDI status)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.studio-scenes.dzv3` | `widget.disc-library.studio-scenes` | `slot_catalog.widget` schema 2 | 28 | `sha256:5ae9f1eeec622a3c2507678abf0c7753905956c91d86d59bcfb2a9655fb7abb2` |
| `design/widgets/widget.disc-library.studio-mixer.dzv3` | `widget.disc-library.studio-mixer` | `slot_catalog.widget` schema 2 | 25 | `sha256:006747d3a1268956c2fc9c4aca07f0dc3f584c15bc172ce4e2ea4c292d7a4174` |

File digests for the intake record:

```
47ea56f9f9fce8414776cb6e136fc2ae7c9d5a4938e21a148f8405cde1d6d2a2  widget.disc-library.studio-scenes.dzv3
6e40e51d2ab24117caea3d98f6f6d3df6550d705c14e6d91d1f78b1cd9b9934b  widget.disc-library.studio-mixer.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised as compact JSON. The binding recomputes it on every read
(`src/dazzle_studio_widgets.rs`, `canonical_digest`, reached through
`load_widget` and `validate_declaration`) and refuses the declaration when it
does not match, so a declaration that reaches Dazzle with a stale digest is
refused there rather than rendered wrong. The same binding refuses a non-JSON
body (`Parse`), a document outside the claimed catalog or with a wrong slot
bound (`Field`, `Slot`), drawn text that carries a forbidden name or any digit
(`UserText`), a contract no node draws or an action node that carries no
command (`Field`), and a document that authorizes or draws through a web
projection (`WebProjection`).

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lane manifests name
(`design/DAZZLE_UPSTREAM_lane8.md`, `design/DAZZLE_UPSTREAM_lane19.md` and
`design/DAZZLE_UPSTREAM_lane32.md`) and it matches the convention the Dazzle
tree actually uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.json`, one folder per domain group.
The `disc-library` group is created by the lane 8, lane 19 and lane 32 copies
when those run; if they have already run, the folder exists and this copy adds
to it.

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.studio-scenes.dzv3 \
   design/widgets/widget.disc-library.studio-mixer.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
two registries beside the widget folder, and a declaration that is present but
not registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.studio-scenes` and `widget.disc-library.studio-mixer`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `studio.scenes.composition`,
`studio.scenes.layer-list` and its name, source and state row contracts,
`studio.scenes.scene-list` and its name, resolution and layers row contracts,
`studio.scenes.scene-name`, `studio.scenes.sdi-status.device`,
`.timecode` and `.keyfill`, `studio.scenes.source-list` and its kind row
contract, `studio.scenes.state` on the scenes widget;
`studio.mixer.channel-strip` and its label, role and weight row contracts,
`studio.mixer.layout-map.channels` and `.roles`,
`studio.mixer.loudness.integrated`, `.range` and `.true-peak`,
`studio.mixer.mic-strip.gain`, `.noise-gate` and `.compression`,
`studio.mixer.state` on the mixer — are new to the `disc-library` domain and
must be added to `/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if
the catalog gates a widget on a capability it has never seen.

## Every studio scenes, mixer and SDI status improvement, and where it goes

### Studio scenes — `widget.disc-library.studio-scenes.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| S1 | The scene collection is a bounded collection bound to `studio.scenes.scene-list`: every scene is listed with its name, its canvas resolution and its layer count readouts on their own data contracts (`studio.scenes.scene-list.name`, `.resolution`, `.layers`), so the operator sees the whole set the studio holds, not only the active scene. | `widget.disc-library.studio-scenes.content.scene-list` and its three readout children | `catalog/widgets/disc-library/widget.disc-library.studio-scenes.dzv3` |
| S2 | The layers of the active scene are a bounded collection bound to `studio.scenes.layer-list`, each entry carrying name, source and state readouts (`studio.scenes.layer-list.name`, `.source`, `.state`): the operator sees what the active scene is made of, in the order the layers were added. | `widget.disc-library.studio-scenes.content.layer-list` and its three readout children | same file |
| S3 | The source list is a bounded collection bound to `studio.scenes.source-list` offering every kind a layer can read — screen, window, camera, microphone, media, SDI input and color — with a kind readout (`studio.scenes.source-list.kind`), so a layer can be added from any source the studio engine offers and none is offered that the engine refuses. | `widget.disc-library.studio-scenes.content.source-list` and its kind child | same file |
| S4 | The scene name is a text field bound to `studio.scenes.scene-name`: renaming acts on the selected scene, an empty name is refused rather than drawn, and a name another scene already holds is refused rather than silently duplicated. | `widget.disc-library.studio-scenes.content.scene-name` | same file |
| S5 | The SDI status is a group of three readouts bound to `studio.scenes.sdi-status.device`, `.timecode` and `.keyfill`: the widget names the input the studio is bound to, whether that input carries timecode, and whether it carries key and fill, and a probe that finds no device is reported as finding none rather than drawn as a silent status. | `widget.disc-library.studio-scenes.content.sdi-status` and its three readout children | same file |
| S6 | The composition readout in the decoration slot is bound to `studio.scenes.composition`: it names the active scene, its canvas and its layer count in one line, so the operator always knows which scene the controls act on. | `widget.disc-library.studio-scenes.decoration.composition` | same file |
| S7 | A state surface in the status slot reports the studio's state — how many scenes it holds, which is active and how many layers are stacked — instead of leaving the operator to guess from the rows. | `widget.disc-library.studio-scenes.state` | same file |
| S8 | Eight actions act on the studio: select, add, remove and rename a scene; add and remove a layer; probe the SDI input; and bind a named SDI device. Each action is a focusable button drawing exactly one command the binding dispatches, and every command the binding dispatches is drawn. | `widget.disc-library.studio-scenes.actions.*` (the eight button children of the root) | same file |
| S9 | Every control is focusable (nine focusable nodes: the scene name field and the eight buttons), the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip. | `semantics.focusable`, `accessibility` and `input_contract` of every node | same file |
| S10 | Exact runtime geometry at every required target: 100 to 300 percent DPI at the reference steps, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

### Audio mixer — `widget.disc-library.studio-mixer.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| M1 | The channel strip is a bounded collection bound to `studio.mixer.channel-strip`: every channel of the arrangement is listed with its role, its label and its weight readouts on their own data contracts (`studio.mixer.channel-strip.role`, `.label`, `.weight`), so the operator sees the fold the mixer will apply before it applies it. | `widget.disc-library.studio-mixer.content.channel-strip` and its three readout children | `catalog/widgets/disc-library/widget.disc-library.studio-mixer.dzv3` |
| M2 | The microphone strip is a group of three readouts bound to `studio.mixer.mic-strip.gain`, `.noise-gate` and `.compression`: the widget names the gain, gate and compression the microphone path currently carries, and the applied values are the engine's, not a claim. | `widget.disc-library.studio-mixer.content.mic-strip` and its three readout children | same file |
| M3 | The loudness group is bound to `studio.mixer.loudness.integrated`, `.true-peak` and `.range`: the widget reports the measured loudness of the programme, and a programme too quiet to measure is reported as unmeasured rather than drawn as zero. | `widget.disc-library.studio-mixer.content.loudness` and its three readout children | same file |
| M4 | The layout map in the decoration slot is bound to `studio.mixer.layout-map.channels` and `.roles`: it names the channel layout the arrangement states and the role of every channel, so the fold the mixer offers is the fold the arrangement admits. | `widget.disc-library.studio-mixer.decoration.layout-map` and its two readout children | same file |
| M5 | A state surface in the status slot reports the mixer's state — the layout in force, the downmix target and the current microphone settings — instead of leaving the operator to guess from the strips. | `widget.disc-library.studio-mixer.state` | same file |
| M6 | Six actions act on the mixer: apply microphone gain, apply the noise gate, apply compression, master the programme loudness, select the downmix target and apply ducking. Each action is a focusable button drawing exactly one command the binding dispatches, and every command the binding dispatches is drawn. | `widget.disc-library.studio-mixer.actions.*` (the six button children of the root) | same file |
| M7 | Every control is focusable (the six buttons), the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip, and exact runtime geometry at every required target, same contract as the scenes widget. | `semantics.focusable`, `accessibility`, `input_contract` and `target_contract` | same file |

### Standards and tokens — read, not changed

Neither `.dzcatalog` is on this machine, so the binding reproduces the widget
catalog's slot names and bounds as a constant (`WIDGET_SLOT_CATALOG` in
`src/dazzle_studio_widgets.rs`) and checks both declarations against it. The
files below are the upstream source of truth those constants were taken from,
and they are unchanged by this lane. The declarations consume no named tokens
from `tokens/core.tokens.json`.

| Path | Role in this lane |
|---|---|
| `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | The five-slot widget catalog both declarations claim: content, decoration, status, actions, future_extensions. |
| `/home/shawn/Dazzle/forms/UNIVERSAL_TEMPLATE_MINIMUM_STANDARD.md` | The minimum template standard the `standard_contract` block cites (revision "SOTA Baseline 8.0"). |

### Deliberately not upstreamed

`src/dazzle_studio_widgets.rs` is this product's reader for the two
declarations: the catalog constants, the digest, bounds and label checks, and
the studio scenes, SDI status and audio mixer domain the declarations
describe. It is product code and stays in `src/`. Upstreaming it would put
this product's engine into the Dazzle tree, which the standing rule reserves
for the declarations, tokens, standards and pages. The module registration in
`src/main.rs` and the release-gate exemption in `tests/release_gates.rs` are
likewise product wiring.

## Proof status

Verified on this machine:

- Both declarations parse, carry every required slot, and refuse a document
  outside their catalog, a mismatched digest, a non-JSON body, a node outside
  the slot catalog, and drawn text that carries a forbidden name or any digit
  (`src/dazzle_studio_widgets.rs`, 27 unit tests).
- The full test suite passes with zero failures: 1466 tests across every
  target, including all five release gates
  (`CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test -- --test-threads=4`).
- Neither declaration draws a forbidden label or a version number:
  `scan_user_text` checks the document `title` and `description` and every
  node `title`, `description`, `name`, `label`, `summary` and state text
  against the forbidden token list and against every ASCII digit, and release
  gates 4 and 5 pass with `src/dazzle_studio_widgets.rs` on their skip list
  beside the sibling lane bindings.
- No HTML or WebView: both declarations carry `capabilities.remote_web.
  authorized_projection` `prohibited`, and `validate_no_web_projection`
  refuses a document that authorizes or draws through a web projection. No
  `unsafe` code in `src/` — the release gate
  `zero_unsafe_outside_disc_os_ffi` passes.
- `design/pages/*.dzv3`, `src/ui.rs` and the other lanes' widget files
  (`viewport.disc-library.capture.dzv3`, `viewport.disc-library.preview.dzv3`,
  `widget.disc-library.batch-queue.dzv3`,
  `widget.disc-library.capture-controls.dzv3`,
  `widget.disc-library.disc-detail.dzv3`,
  `widget.disc-library.display-scale.dzv3`,
  `widget.disc-library.library-catalog.dzv3`,
  `widget.disc-library.library-grid.dzv3`,
  `widget.disc-library.memory-budget.dzv3`,
  `widget.disc-library.scene-qc.dzv3`, `widget.disc-library.serve.dzv3`,
  `widget.disc-library.settings-panel.dzv3`) carry no change in this lane.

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
