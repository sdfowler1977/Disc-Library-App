# Dazzle upstream — lane 8: Preview viewport and Serve controls

This lane adds two Dazzle widget declarations under `design/widgets/` and
wires them into the program: the scalable Preview viewport and the Serve
controls. Both declarations are self-contained — each carries its own
`content_digest` and its own stable identifier, and each claims a slot
catalog that already exists upstream — so no upstream catalog change is
needed.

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
as-is against the catalogs named below.

Every declaration validates itself on load. `content_digest` is the SHA-256
of the document with the digest field removed, serialized with sorted keys
and compact separators, and the program's conformance layer
(`src/design_widgets.rs`) checks each declaration against its slot catalog —
slots, bounds, nesting, sibling order, stable identifiers, the digest, and
the two label rules — before anything reads it. A declaration that fails any
check fails the tests rather than the running surface. The byte-identity
checks after upstreaming are the `content_digest` values and the file
SHA-256 values listed under each primitive.

## Slot catalogs — existing upstream, unchanged

| Catalog | Upstream path | Schema version |
| --- | --- | --- |
| `slot_catalog.viewport_widget` | `/home/shawn/Dazzle/standards/slot_catalog_viewport_widget.dzcatalog` | 2 |
| `slot_catalog.widget` | `/home/shawn/Dazzle/standards/slot_catalog_widget.dzcatalog` | 2 |

Both declarations conform field by field to the catalog their `host_contract`
names, including slot order, count bounds, optional flags and allowed
nesting.

## Primitives

### Preview viewport — `widget.disc-library.preview.viewport`

- Declaration: `design/widgets/viewport.disc-library.preview.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/viewport.disc-library.preview.dzv3`
- Surface class: `viewport_widget`
- Slot catalog: `slot_catalog.viewport_widget`, schema version 2
- Stable identifier: `0ce9d743-7653-5407-9d26-4285fa05c8e1`
- `content_digest`: `sha256:034d143ae1c89406299e56433a0a4e529a5c8d1e431d5952645ec1ef0a3f541f`
- File SHA-256: `92c455d9f6fdf3c532038a8278a4e01723e030a4548b81706ee46615b4bf7550`
- Consumer: `src/preview_viewport.rs` reads its geometry, its control
  inventory and its labels from this declaration through
  `src/design_widgets.rs`; no number or label is restated in the module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `scene` | `scene_content` | 0–1 | yes | `scene` |
| `media` | `media_stream` | 0–8 | yes | `resource` |
| `overlays` | `world_overlay` | 0–64 | yes | `widget` |
| `controls` | `viewport_controls` | 1–1 | no | `widget` |
| `status` | `viewport_status` | 1–1 | no | `widget` |
| `future_extensions` | `future_extension_family` | 0–64 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.preview.viewport` (root)
  - `scene.disc-library.preview.viewport` — slot `scene`
  - `media.disc-library.preview.untouched` — slot `media`
  - `media.disc-library.preview.processed` — slot `media`
  - `overlays.disc-library.preview.comparison` — slot `overlays`
  - `controls.disc-library.preview.transport` — slot `controls`
    - `control.disc-library.preview.step_back` — command `step_back`
    - `control.disc-library.preview.scrub` — command `scrub`
    - `control.disc-library.preview.step_forward` — command `step_forward`
    - `control.disc-library.preview.compare` — command `compare_split`
  - `status.disc-library.preview.position` — slot `status`

The geometry tokens the declaration carries are the picture bounds, the
transport height, gap and corner radius, the scrub track, grab and playhead
sizes, the comparison edge travel and handle width, the position readout
offset and height, and the pointer target minimum; each is read by the path
`{node-id}/{key}`.

Acceptance scenarios:

- `acceptance.widget.preview.viewport.fits_the_area` — The picture fills the
  preview area it is given. The picture keeps its display ratio at every
  declared scale. The picture is sampled at the device resolution, not
  stretched.
- `acceptance.widget.preview.viewport.scrub_seeks` — The scrub bar seeks and
  snaps to whole frames. A press seeks to the frame under the pointer. A drag
  keeps seeking and a release ends the drag. Both ends clamp to the first and
  the last frame.
- `acceptance.widget.preview.viewport.frame_step` — The step buttons move one
  frame at a time. Each press moves exactly one frame. Holding a step button
  at an end leaves the position unchanged.
- `acceptance.widget.preview.viewport.split_comparison` — The split view
  shows both pictures across a divider. The untouched picture keeps the left
  of the divider. The processed picture keeps the right of the divider. The
  divider stops at the declared edge travel.
- `acceptance.widget.preview.viewport.pointer_and_focus` — Every control is
  reachable by pointer and by keyboard. Every control answers a pointer
  target of at least the declared minimum. Focus follows the declared order
  and is never trapped.
- `acceptance.widget.preview.viewport.honest_empty` — A missing or
  undecodable picture reports honestly. The empty state names the missing
  picture instead of drawing black. A picture that cannot be decoded reports
  a scoped reason.

### Serve controls — `widget.disc-library.serve`

- Declaration: `design/widgets/widget.disc-library.serve.dzv3`
- Upstream target:
  `/home/shawn/Dazzle/catalog/widgets/disc-library/widget.disc-library.serve.dzv3`
- Surface class: `widget`
- Slot catalog: `slot_catalog.widget`, schema version 2
- Stable identifier: `3ca5aeff-43f6-5265-9458-560e16f2e99a`
- `content_digest`: `sha256:8a6a4db975b8a11655f3428c86dc058a9a388a3d5d514afb83aff5900c007f48`
- File SHA-256: `6d21b46110138cd07fc2437463ffab0f10b5f27be9474a75b03c2e358fc9ff8f`
- Consumer: `src/serve_controls.rs` reads its geometry, its endpoint
  inventory, its binding forms and its labels from this declaration through
  `src/design_widgets.rs`; no number or label is restated in the module.

Slots, conforming to the catalog, in catalog order:

| Slot | Type | Bounds | Optional | Allowed nesting |
| --- | --- | --- | --- | --- |
| `content` | `widget_content` | 0–64 | yes | `widget` |
| `decoration` | `widget_decoration` | 0–32 | yes | `widget` |
| `status` | `widget_status` | 0–1 | yes | `widget` |
| `actions` | `widget_actions` | 0–32 | yes | `widget` |
| `future_extensions` | `future_extension_family` | 0–16 | yes | `widget`, `resource` |

Object tree:

- `widget.disc-library.serve` (root)
  - `decoration.disc-library.serve.panel` — slot `decoration`; carries the
    row, switch, stepper, port field and corner geometry tokens
  - `content.disc-library.serve.endpoint_mcp` — slot `content`, endpoint
    `mcp`
  - `content.disc-library.serve.endpoint_acp` — slot `content`, endpoint
    `acp`
  - `content.disc-library.serve.endpoint_a2a` — slot `content`, endpoint
    `a2a`
  - `content.disc-library.serve.binding` — slot `content`; carries the three
    neutral binding forms and the choice geometry tokens
  - `content.disc-library.serve.discovery` — slot `content`
  - `content.disc-library.serve.port` — slot `content`; carries the port
    range 1024–65535
  - `status.disc-library.serve.summary` — slot `status`
  - `action.disc-library.serve.scan` — slot `actions`, command `scan`
  - `action.disc-library.serve.port_lower` — slot `actions`, command
    `port_lower`
  - `action.disc-library.serve.port_raise` — slot `actions`, command
    `port_raise`

Acceptance scenarios:

- `acceptance.widget.serve.endpoint_switches` — Each endpoint is switched on
  its own row. Every endpoint carries a neutral label and a plain
  description. Switching an endpoint starts or stops the listener.
- `acceptance.widget.serve.binding_choice` — The reachable-from choice
  follows the machine's addresses. The choice list offers only the addresses
  this machine has. The listener binds the address the choice names.
- `acceptance.widget.serve.discovery` — Discovery finds serving peers on the
  local network. A scan reports the peers it found or the reason it found
  none. Announcing needs an address to announce.
- `acceptance.widget.serve.port_stepper` — The port is stepped and checked
  before it is applied. The port steps within the declared range. A port
  outside the range is refused with a scoped reason.
- `acceptance.widget.serve.honest_status` — The status never claims an
  address the surface lacks. A line reports every endpoint that is on with
  the address it has. A line reports every endpoint that is off as off.

## Label rules

Both declarations carry only neutral domain labels and no version numbers in
user-facing text — the product rules R15 and R22 — and the conformance tests
enforce both rules over every label the declarations carry, including the
acceptance scenarios.