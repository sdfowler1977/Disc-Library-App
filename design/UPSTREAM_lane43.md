# Lane 43 — Dazzle upstream manifest (HDR and colour card, encoder telemetry card)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.hdr-color.dzv3` | `widget.disc-library.hdr-color` | `slot_catalog.widget` schema 2 | 7 | `sha256:042a5c70df4566be4a81a0c941f3048cd49d94d93c077ce6bf186cb2cae3e202` |
| `design/widgets/widget.disc-library.encoder-telemetry.dzv3` | `widget.disc-library.encoder-telemetry` | `slot_catalog.widget` schema 2 | 9 | `sha256:1108e40c6d8c0aab4b418c40e7ffe3469e217881d09767a1b591646eb25d26ce` |

File digests for the intake record:

```
925d6ddf78e4995e70bb146cb6021372f7cf9bfe6912eb2c150cffa38314dea8  widget.disc-library.hdr-color.dzv3
7d55874639dd32427a39c5dfd9e0e6cd7f3005c69b4d413a7ec339636240295f  widget.disc-library.encoder-telemetry.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised as compact JSON with sorted object keys. The binding recomputes it
on every read (`src/dazzle_codec_widgets.rs`, composing
`canonical_digest`, `load_widget` and `validate_declaration` from
`src/dazzle_library_widgets.rs`) and refuses the declaration when it does not
match, so a declaration that reaches Dazzle with a stale digest is refused
there rather than rendered wrong. The same composition refuses a non-JSON body
(`Parse`), a document outside the claimed catalog or with a wrong slot bound
(`Field`, `Slot`), drawn text that carries a forbidden name or any digit
(`UserText`), and a document that authorizes or draws through a web projection
(`WebProjection`).

On top of the library binding's rules, this binding holds the codec bounds of
its own (`validate_codec_bounds`): the data contracts a declaration declares
and binds must be exactly the contracts this binding reports — every reported
contract bound by a node, no node bound to a contract the binding does not
report — and the state matrix must be exactly the states the binding draws. A
declaration that grows a contract or a state the binding does not report is
refused, and so is one that drops either.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lane manifests name
(`design/DAZZLE_UPSTREAM_lane8.md` and `design/DAZZLE_UPSTREAM_lane19.md`) and
it matches the convention the Dazzle tree actually uses: widget declarations
are filed as `catalog/widgets/<domain-group>/<widget>.json`, one folder per
domain group. The `disc-library` group is created by the lane 8 and lane 19
copies when those run; if they have already run, the folder exists and this
copy adds to it.

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.hdr-color.dzv3 \
   design/widgets/widget.disc-library.encoder-telemetry.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
two registries beside the widget folder, and a declaration that is present but
not registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.hdr-color` and `widget.disc-library.encoder-telemetry`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `codec.hdr_color.colour_description`,
`codec.hdr_color.light_levels` and `codec.hdr_color.verdict` on the colour
card; `codec.telemetry.encoder`, `codec.telemetry.rate`, `codec.telemetry.groups`,
`codec.telemetry.adjustments` and `codec.telemetry.measured` on the telemetry
card — are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a capability it has never seen.

## Every HDR and colour and telemetry improvement, and where it goes

### HDR and colour card — `widget.disc-library.hdr-color.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| H1 | The colour description is a readout bound to `codec.hdr_color.colour_description`: the primaries, transfer characteristics, matrix coefficients and signal range are named exactly as the bitstream states them, through the product's own naming, and a stream that states no colour description is reported as stating none rather than drawn as an empty panel. | `widget.disc-library.hdr-color.content.colour_description` | `catalog/widgets/disc-library/widget.disc-library.hdr-color.dzv3` |
| H2 | The light levels are a readout bound to `codec.hdr_color.light_levels`: the content light level, the frame average light level and the mastering display luminances are reported in nits, converted from the units the carrying payload counts them in, and a stream that carries no light levels is reported as carrying none. | `widget.disc-library.hdr-color.content.light_levels` | same file |
| H3 | The verdict is a readout bound to `codec.hdr_color.verdict`: the high dynamic range verdict follows the product's own rule — a high dynamic range transfer at ten bits or more — so the card never claims a range the bitstream does not carry, and an eight-bit HDR transfer is reported as a standard range picture, not a high dynamic range one. | `widget.disc-library.hdr-color.content.verdict` | same file |
| H4 | A state surface in the status slot reports the state of the card — unreported, declared, high_dynamic_range — so the operator can see at a glance whether the card is drawing a claim or a silence. | `widget.disc-library.hdr-color.status` | same file |
| H5 | Copy Report acts on the reported facts: it copies the colour report to the clipboard, and it is focusable and keyboard-operable. | `widget.disc-library.hdr-color.actions.copy_report` | same file |
| H6 | Every control is focusable, the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip. | `semantics.focusable`, `accessibility` and `input_contract` of every node | same file |
| H7 | Exact runtime geometry at every required target: 50 to 400 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

### Encoder telemetry card — `widget.disc-library.encoder-telemetry.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| E1 | The encoder is a readout bound to `codec.telemetry.encoder`: the card names the encoder family the platform drives, whether the hardware path is attempted for the picture and whether the hardware encoder takes it. The Linux path drives no hardware encoder and that is reported as it is, not hidden. | `widget.disc-library.encoder-telemetry.content.encoder` | `catalog/widgets/disc-library/widget.disc-library.encoder-telemetry.dzv3` |
| E2 | The rate settings are a readout bound to `codec.telemetry.rate`: the rate control mode, the target and maximum rate, the buffer and the quantizer range the negotiation settled on, so the card shows what the encoder will actually run with rather than what was asked. | `widget.disc-library.encoder-telemetry.content.rate` | same file |
| E3 | The group settings are a readout bound to `codec.telemetry.groups`: the key picture interval, the bi-directional pictures and the reference pictures the encoder will run with. | `widget.disc-library.encoder-telemetry.content.groups` | same file |
| E4 | The changes are a bounded collection bound to `codec.telemetry.adjustments`: every change the negotiation had to make is listed with what it was changed from and to, and a negotiation that changed nothing reports that it changed nothing instead of drawing an empty list. | `widget.disc-library.encoder-telemetry.content.adjustments` | same file |
| E5 | The measured rate is a readout bound to `codec.telemetry.measured`: the quantizer and the target rate an encoder run measured, and a run that has not been measured is reported as not measured rather than drawn as zero. | `widget.disc-library.encoder-telemetry.content.measured_rate` | same file |
| E6 | A state surface in the status slot reports the worst state the telemetry carries — unmeasured, measured, adjusted, rejected: a picture the hardware rejects outranks every change the negotiation made, and a change outranks a measured run. | `widget.disc-library.encoder-telemetry.status` | same file |
| E7 | Re-negotiate acts on the encoder: it works the negotiation out again against the hardware, and it is focusable and keyboard-operable. | `widget.disc-library.encoder-telemetry.actions.renegotiate` | same file |
| E8 | Every control is focusable, the focus order is the order the controls appear in the declaration, no control traps the keyboard, the focus indicator is at least 2 dip and pointer targets at least 24 dip. | `semantics.focusable`, `accessibility` and `input_contract` of every node | same file |
| E9 | Exact runtime geometry at every required target, same contract as the colour card. | `target_contract` | same file |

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
| `/home/shawn/Dazzle/forms/UNIVERSAL_TEMPLATE_MINIMUM_STANDARD.md` | The minimum template standard the `standard_contract` block cites. |

### Deliberately not upstreamed

`src/dazzle_codec_widgets.rs` is this product's reader for the two
declarations and the codec facts they draw: the contract and state tables the
binding of record holds, the digest and bounds checks it composes from the
library binding, and the colour report and encoder telemetry the declarations
describe — read from the bitstream and encoder modules this tree already ships
(`src/hevc_av1.rs`, `src/hw_encoder_tuning.rs`). It is product code and stays
in `src/`. Upstreaming it would put this product's engine into the Dazzle
tree, which the standing rule reserves for the declarations, tokens, standards
and pages. The module registration in `src/main.rs` and the release-gate
exemption in `tests/release_gates.rs` are likewise product wiring.

## Proof status

Verified on this machine:

- Both declarations parse, carry every required slot, and refuse a document
  outside their catalog, a mismatched digest, a non-JSON body, drawn text that
  carries a forbidden name or any digit, and a contract or state the binding
  does not report (`src/dazzle_codec_widgets.rs`, 44 unit tests).
- The colour report and the encoder telemetry are drawn from the product's own
  data sources: the colour report is read from an HEVC or AV1 stream through
  `src/hevc_av1.rs` and its high dynamic range verdict is proved equal to the
  product's own rule on a differential test across bit depths and transfers;
  the telemetry is read from `src/hw_encoder_tuning.rs` plans and rate
  controllers, and the state ladder — rejected over adjusted over measured
  over unmeasured — is proved on real negotiation results.
- The full test suite passes with zero failures: 1185 tests across every
  target, including all five release gates
  (`CUDA_VISIBLE_DEVICES='' nice -n 19 cargo test -- --test-threads=4`).
- Neither declaration draws a forbidden label or a version number:
  `scan_user_text` checks the document `title` and `description` and every node
  `title`, `description`, `name`, `label`, `summary` and state text against the
  forbidden token list and against every ASCII digit.
- No HTML or WebView: both declarations carry `web_policy` `policy_required`
  and `remote_web.authorized_projection` `prohibited`, and
  `validate_no_web_projection` refuses a document that authorizes or draws
  through a web projection. No `unsafe` code in `src/` — the release gate
  `zero_unsafe_outside_disc_os_ffi` passes, the binding's own source scan
  refuses `unsafe`, `std::process` and `Command::new` in its production half,
  and every occurrence of the word in `src/` is a comment or a test assertion.
- `design/pages/*.dzv3`, `src/ui.rs` and the other lanes' widget files
  (`widget.disc-library.library-grid.dzv3`,
  `widget.disc-library.disc-detail.dzv3`,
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