# Lane 19 — Dazzle upstream manifest (capture viewport and capture controls)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/viewport.disc-library.capture.dzv3` | `widget.disc-library.capture.viewport` | `slot_catalog.viewport_widget` schema 2 | 17 | `sha256:7f4a363c6343817146ed250268389161e1df2340d35e324db6fe4e5af0c8ec9f` |
| `design/widgets/widget.disc-library.capture-controls.dzv3` | `widget.disc-library.capture-controls` | `slot_catalog.widget` schema 2 | 14 | `sha256:3d3d1b8adac528caf182e6e1679ec23ec50926e99fbde06aab41b611bbf9e969` |

File digests for the intake record:

```
4124fb537bff6fb8f6a9f4237ea1da571f5a9ab90d625bad7f8d66b99baee24b  viewport.disc-library.capture.dzv3
f7229b2cf24ae99b6fe06b2d5e6323fc110754c54c277a96b1ea45e9d836b618  widget.disc-library.capture-controls.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised with `serde_json`. The binding recomputes it on every read
(`src/dazzle_capture_widgets.rs`, `check_digest`) and refuses the declaration
when it does not match, so a declaration that reaches Dazzle with a stale digest
is refused there rather than rendered wrong.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lane's manifest names
(`/home/shawn/dl-lanes/lane8-preview-serve/design/DAZZLE_UPSTREAM_lane8.md`) and
it matches the convention the Dazzle tree actually uses: widget declarations are
filed as `catalog/widgets/<domain-group>/<widget>.json`, one folder per domain
group (`content-media`, `data-display`, `ai-agent`, `agent-memory`,
`agent-governance`, …). There is no `disc-library` group yet, so the copy
creates it.

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/viewport.disc-library.capture.dzv3 \
   design/widgets/widget.disc-library.capture-controls.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries two
registries beside the widget folder, and a declaration that is present but not
registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.capture.viewport` and `widget.disc-library.capture-controls`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The capability lists the two declarations declare (`media.frames`,
`media.levels` on the viewport; `capture.mode`, `capture.route` on the controls)
are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a capability it has never seen.

## Every viewport and widget improvement, and where it goes

### Live capture preview viewport — `viewport.disc-library.capture.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| V1 | The program picture is a real media slot bound to `resource.media.frames`, not a placeholder surface. | `media.disc-library.capture.program` | `catalog/widgets/disc-library/viewport.disc-library.capture.dzv3` |
| V2 | Metering is a second media slot bound to `resource.media.levels` with a declared `channel_count` of 2, so the meter reads the channel set the source declares instead of assuming one channel. | `media.disc-library.capture.monitor` | same file |
| V3 | The scene node carries `minimum_frame_rate`, `maximum_frame_rate` and `frame_rate`, so the surface reports the rate it measured and holds it inside the declared bounds rather than assuming a rate. | `scene.disc-library.capture.viewport` | same file |
| V4 | The scene node carries `maximum_picture_dip`, so an oversized source is scaled by a declared ceiling in device-independent pixels instead of being clipped or letterboxed by accident. | `scene.disc-library.capture.viewport` | same file |
| V5 | Cropping guides with a five-percent edge inset, a `crop_minimum_edge_percent` clamp that widens an inset past the minimum back to the minimum, drag handles, and even-pixel edge snapping. Even pixels matter because subsampled chroma is split by an odd edge. | `overlays.disc-library.capture.cropping`, `.cropping.grid`, `.cropping.frame` | same file |
| V6 | A thirds guide grid drawn at a declared `line_width_dip`, on the `line` theme role so it reads in every mode. | `overlays.disc-library.capture.cropping.grid` | same file |
| V7 | A safe-area overlay with two separately declared safe percentages — `title_safe_percent` 80 and `action_safe_percent` 90 — drawn as measured lines, so title and action text are checked against the picture they sit on. | `overlays.disc-library.capture.safe-area`, `.safe-area.title`, `.safe-area.action` | same file |
| V8 | A level meter overlay: 24 segments over a −60 to 0 dB scale, a 12 dB clip threshold, 900 ms peak hold and 24 dB per second decay, per channel. Ballistics are declared, not guessed at runtime. | `overlays.disc-library.capture.level-meter` | same file |
| V9 | Source-switch controls — previous, list, next, rescan — with the list drawn from the engine's source list and a chosen source surviving a rescan. | `controls.disc-library.capture.source-switch` and its four children | same file |
| V10 | A capture state surface that reports what the capture is actually doing. | `status.disc-library.capture.state` | same file |
| V11 | Exact runtime geometry at every required target: 100 to 300 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

The Dazzle tree already carries a capture overlay component at
`/home/shawn/Dazzle/DAZZLE_UNIVERSAL_TEMPLATE_PLATFORM/v3_sources/components/viewport/capture_overlay.dzui.dzv3`,
with `gauge_overlay.dzui.dzv3` and `calibration_overlay.dzui.dzv3` beside it.
Rows V5, V6, V7 and V8 are the improvements to offer against that component.
Its contents were not read here — the file is not on this machine — so whether
it already declares a crop inset clamp, separate title and action safe areas,
and meter ballistics is for whoever opens it to confirm. Offering the rows
against the existing component is the upstream ask; the catalog entry above is
the product-side copy.

### Capture controls — `widget.disc-library.capture-controls.dzv3`

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| C1 | A mode-exclusive choice group holding the two capture modes, so exactly one is chosen at a time. | `content.disc-library.capture.mode` | `catalog/widgets/disc-library/widget.disc-library.capture-controls.dzv3` |
| C2 | The two modes as named toggles — automatic capture, and studio or broadcast capture — each carrying its own label and description rather than a bare on/off. | `control.disc-library.capture.mode-automatic`, `control.disc-library.capture.mode-studio` | same file |
| C3 | An auto-start and auto-stop arming switch, on by default, which decides whether an attached source starts a capture. | `control.disc-library.capture.auto-arm` | same file |
| C4 | Upscale routing as three routes with declared ceilings — captured at 100 percent to 4320, adaptive at 100 percent to 2160, enhanced at 200 percent to 4320 — and a route writes an even height inside its ceiling. | `content.disc-library.capture.upscale-route` and its three route children | same file |
| C5 | Switching to the automatic mode takes the route back instead of silently keeping a manual choice, and the choice surface reports the override so the operator is not told a route is in force when it is not. | `status.disc-library.capture.choice` | same file |
| C6 | Start and stop actions, focusable and keyboard-operable. | `action.disc-library.capture.start`, `action.disc-library.capture.stop` | same file |
| C7 | Exact runtime geometry at every required target, same contract as the viewport. | `target_contract` | same file |

### Standards and tokens — read, not changed

Neither `.dzcatalog` is on this machine, so the binding reproduces each
catalog's slot names and bounds as constants (`VIEWPORT_WIDGET` and `WIDGET` in
`src/dazzle_capture_widgets.rs`) and checks a declaration against them. The
files below are the upstream source of truth those constants were taken from,
and they are unchanged by this lane.

| Path | Role in this lane |
|---|---|
| `/home/shawn/Dazzle/standards/slot_catalog_viewport_widget.dzcatalog` | The six-slot viewport catalog the capture viewport declaration claims: scene, media, overlays, controls, status, future_extensions. |
| `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | The five-slot widget catalog the capture controls declaration claims: content, decoration, status, actions, future_extensions. |
| `/home/shawn/Dazzle/forms/UNIVERSAL_TEMPLATE_MINIMUM_STANDARD.md` | The minimum template standard the `standard_contract` block cites. |
| `/home/shawn/Dazzle/tokens/core.tokens.json` | Token names the declarations consume. |

### Deliberately not upstreamed

`src/dazzle_capture_widgets.rs` is this product's reader for the two
declarations: the catalog constants, the digest and bounds checks, and the
capture engine the declarations describe. It is product code and stays in
`src/`. Upstreaming it would put this product's engine into the Dazzle tree,
which the standing rule reserves for the declarations, tokens, standards and
pages.

## Proof status

Verified on this machine:

- Both declarations parse, carry every required slot, and refuse a document
  outside their catalog, a mismatched digest, and a non-JSON body
  (`src/dazzle_capture_widgets.rs`, 31 unit tests).
- Neither declaration draws a forbidden label or a version number
  (`forbidden_label`, `version_number`, enforced over every label in the tree).
- No HTML or WebView, and no `unsafe` code in `src/` — the four occurrences of
  the word in `src/` are comments in modules this lane did not write.
- `design/pages/*.dzv3`, `src/ui.rs` and `src/capture/*` carry no change in
  this lane. The lane 8 and lane 17 widget files live in their own worktrees
  and are not present here to be touched.

Not verified here, and it needs the live tree:

`/home/shawn/Dazzle` does not exist on this machine. The Dazzle-shaped trees
present locally are `/home/shawn/Discombobulator-Rust` and
`/home/shawn/Discombobulator`; neither carries a `catalog/widgets/` tree and
neither contains a single `.dzv3`, so neither can host this copy. The target
folder, the two registries and the component path named above are taken from the
Dazzle tree's own recorded layout, and the folder names must be confirmed
against the live tree before the copy runs:

```sh
ls /home/shawn/Dazzle/catalog/widgets/ | head
ls /home/shawn/Dazzle/DAZZLE_UNIVERSAL_TEMPLATE_PLATFORM/v3_sources/components/viewport/
test -f /home/shawn/Dazzle/catalog/file_digests.dzcatalog && echo present
```

If the live tree files widgets under a different folder than
`catalog/widgets/<group>/`, the target folder above is wrong and the copy goes
to the folder the tree actually uses — the declarations themselves do not
change, because they carry their own catalog claim and digest.
