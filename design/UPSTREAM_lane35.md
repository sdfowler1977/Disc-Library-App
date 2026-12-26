# Lane 35 — Dazzle upstream manifest (drive health and network delivery widgets)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.drive-health.dzv3` | `widget.disc-library.drive-health` | `slot_catalog.widget` schema 2 | 14 | `sha256:dcaf50f35538d7421e4b42e9f5b2f39eb30c14a1061d55d3a86b226cc01026e9` |
| `design/widgets/widget.disc-library.network-delivery.dzv3` | `widget.disc-library.network-delivery` | `slot_catalog.widget` schema 2 | 9 | `sha256:67922a187d17c7a802697643655a0f41bc8c3b5c0af279e088d1350b7fca84fc` |

File digests for the intake record:

```
1eab831474cadb95b543321b259279011e1fc8e1b62674bd5f9cb2442cb44126  widget.disc-library.drive-health.dzv3
eda1682238b840b857aa0df565e33f16078c958bd9b9209a31ba0f34716dd9a9  widget.disc-library.network-delivery.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised with sorted keys and compact separators. The program's conformance
layer (`src/design_widgets.rs`, which the binding in `src/dazzle_drive_widgets.rs`
reuses rather than duplicating) recomputes it on every read and refuses the
declaration when it does not match, so a declaration that reaches Dazzle with a
stale digest is refused there rather than rendered wrong.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lanes' manifests name
(`design/DAZZLE_UPSTREAM_lane8.md`,
`design/DAZZLE_UPSTREAM_lane28.md`) and it matches the convention the Dazzle
tree uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.dzv3`, one folder per domain group.
The `disc-library` group is created by the sibling lanes' intake; this lane's
copy lands in the same folder:

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.drive-health.dzv3 \
   design/widgets/widget.disc-library.network-delivery.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
registries beside the widget folder, and a declaration that is present but not
registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.drive-health` and `widget.disc-library.network-delivery`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `drive.health.measurements`
on the health widget and `network.delivery.receipt` on the delivery widget —
are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a data contract it has never seen.

## Every widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

### Drive health — `widget.disc-library.drive-health.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| D1 | A condition gauge that reports the disc's health as the measurement derives it — sound, watch, degraded or failing — with the read count, the retry count and the sector that took the most attempts. A session with no readings reports the unmeasured state rather than a guess. | `content.disc-library.drive-health.condition` | `catalog/widgets/disc-library/widget.disc-library.drive-health.dzv3` |
| D2 | A retry profile list that shows, per attempt count, how many reads needed that many attempts, so the retry behaviour of the drive is visible as measured. | `content.disc-library.drive-health.retry_profile` | same file |
| D3 | A read-rate readout that shows the slowest window, the mean rate in milli-sectors per second and the sample count. | `content.disc-library.drive-health.read_rate` | same file |
| D4 | A bounded region heatmap — thirty-two bins over the recorded sector range — that shows, per region, the sectors covered, the failed sectors, the retried sectors and the bin severity. | `content.disc-library.drive-health.region_heatmap` | same file |
| D5 | A splice gap list that shows every run of consecutive unreadable sectors with its length and severity, and an honest empty state when no run is recorded. | `content.disc-library.drive-health.splice_gaps` | same file |
| D6 | A ranked care advice list — each row carries its urgency, the part of the product it addresses, the action and the evidence — so the operator acts on what the measurement supports. | `content.disc-library.drive-health.care_advice` | same file |
| D7 | A status surface with declared empty, unmeasured and error states, so a session that has not been measured reports nothing rather than a guess. | `status.disc-library.drive-health` | same file |
| D8 | Drive health actions — record a read, record a rate sample, render the health report and clear the measurement — each wired to a handler in the binding. | `actions.disc-library.drive-health.record_read`, `.record_rate`, `.report`, `.clear` | same file |
| D9 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.drive-health.panel` | same file |
| D10 | Exact runtime geometry at every required target: 50 to 400 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

Object tree:

- `widget.disc-library.drive-health` (root)
  - `widget.disc-library.drive-health.decoration.panel` — slot `decoration`;
    carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.drive-health.content` — slot `content`; the content
    group
    - `widget.disc-library.drive-health.content.condition` — condition gauge;
      fields `condition`, `reads`, `retries`, `worst_sector`
    - `widget.disc-library.drive-health.content.retry_profile` — list; fields
      `attempts`, `reads`
    - `widget.disc-library.drive-health.content.read_rate` — readout; fields
      `slowest_window`, `average_rate`, `samples`; unit
      `milli_sectors_per_second`
    - `widget.disc-library.drive-health.content.region_heatmap` — list; fields
      `region`, `sectors`, `failed`, `retried`, `severity`
    - `widget.disc-library.drive-health.content.splice_gaps` — list; fields
      `run`, `length`, `severity`; empty state declared
    - `widget.disc-library.drive-health.content.care_advice` — list; fields
      `priority`, `area`, `summary`, `detail`; empty state declared
  - `widget.disc-library.drive-health.status` — slot `status`; state surface
    with the declared `empty_state`, `unmeasured_state` and `error_state`
  - `widget.disc-library.drive-health.actions.record_read` — slot `actions`,
    command `record_read`
  - `widget.disc-library.drive-health.actions.record_rate` — slot `actions`,
    command `record_rate`
  - `widget.disc-library.drive-health.actions.report` — slot `actions`,
    command `report`
  - `widget.disc-library.drive-health.actions.clear` — slot `actions`,
    command `clear`

Acceptance scenarios:

- `acceptance.widget.drive_health.empty_reports_no_readings` — A fresh session
  reports that no readings are recorded, and the lists stay empty.
- `acceptance.widget.drive_health.first_pass_read_is_counted` — A read that
  completed on its first attempt raises the read count and nothing else.
- `acceptance.widget.drive_health.retried_read_raises_the_condition` — A read
  that needed retries raises the retry count and the condition moves with it.
- `acceptance.widget.drive_health.repeated_failed_read_degrades` — A run of
  failed reads pushes the condition down and the gap list carries the run.
- `acceptance.widget.drive_health.rate_samples_feed_the_profile` — Rate
  samples feed the profile: the slowest window, the mean rate and the sample
  count come from the samples.
- `acceptance.widget.drive_health.gaps_and_heatmap_are_bounded` — The heatmap
  stays bounded to its thirty-two bins and the gap list stays bounded to the
  recorded runs.
- `acceptance.widget.drive_health.report_renders_the_measurement` — The report
  command renders the measurement the session holds.
- `acceptance.widget.drive_health.clear_resets_the_session` — Clearing the
  measurement starts a new session and the unmeasured state returns.

### Network delivery — `widget.disc-library.network-delivery.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| N1 | A destination readout that classifies the destination drive as local or network and names the network root when there is one, so the operator sees where the bytes went. | `content.disc-library.network-delivery.destination` | `catalog/widgets/disc-library/widget.disc-library.network-delivery.dzv3` |
| N2 | A delivery receipt list — job, destination, size, digest, chunk count, attempts and the resumed flag — so every delivered file is proven by the receipt the engine issued, never by a claim. | `content.disc-library.network-delivery.receipts` | same file |
| N3 | A recovery report list — job, the action recovery took and the reason — so every interrupted job is resolved visibly: confirmed, completed, cleaned or lost. | `content.disc-library.network-delivery.recoveries` | same file |
| N4 | A status surface with a declared empty state, so a folder with no delivery records reports nothing rather than a guess. | `status.disc-library.network-delivery` | same file |
| N5 | Delivery actions — deliver one file and run recovery at a destination — each wired to a handler in the binding. | `actions.disc-library.network-delivery.deliver`, `.recover` | same file |
| N6 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.network-delivery.panel` | same file |
| N7 | Exact runtime geometry at every required target, same contract as the health widget. | `target_contract` | same file |

Object tree:

- `widget.disc-library.network-delivery` (root)
  - `widget.disc-library.network-delivery.decoration.panel` — slot
    `decoration`; carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.network-delivery.content` — slot `content`; the
    content group
    - `widget.disc-library.network-delivery.content.destination` — readout;
      fields `kind`, `network_root`; values `local` and `network`
    - `widget.disc-library.network-delivery.content.receipts` — list; fields
      `job`, `destination`, `size`, `digest`, `chunks`, `attempts`, `resumed`;
      empty state declared
    - `widget.disc-library.network-delivery.content.recoveries` — list; fields
      `job`, `action`, `note`; empty state declared
  - `widget.disc-library.network-delivery.status` — slot `status`; state
    surface with the declared `empty_state`
  - `widget.disc-library.network-delivery.actions.deliver` — slot `actions`,
    command `deliver`
  - `widget.disc-library.network-delivery.actions.recover` — slot `actions`,
    command `recover`

Acceptance scenarios:

- `acceptance.widget.network_delivery.destination_is_classified` — The
  destination drive is classified as local or network and the network root is
  named when there is one.
- `acceptance.widget.network_delivery.receipt_follows_the_verified_copy` — A
  receipt appears only after the delivered bytes verified, and carries the
  engine's own figures.
- `acceptance.widget.network_delivery.free_space_is_checked_before_the_copy` —
  The free-space preflight runs before the first byte moves.
- `acceptance.widget.network_delivery.recovery_reports_every_job` — Every
  journaled job is resumed, confirmed, cleaned or reported lost, and the
  recovery report names what it found for each job.
- `acceptance.widget.network_delivery.empty_state_reports_no_delivery` — A
  destination with no delivery records reports the empty state honestly.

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

## Deliberately not upstreamed

`src/dazzle_drive_widgets.rs` is this product's reader for the two
declarations: it binds them to the disc drive health measurement and the
network delivery engine, exposes the view models the widgets draw, and wires
every declared command to a handler. It is product code and stays in `src/`.
Upstreaming it would put this product's engine into the Dazzle tree, which the
standing rule reserves for the declarations, tokens, standards and pages.

## Proof status

Verified on this machine:

- Both declarations parse through `src/design_widgets.rs` — the same
  conformance layer the sibling lanes' bindings reuse — and both pass the
  strict widget contract of `src/dazzle_scaling_widgets.rs`
  (`validate_widget`): the slot catalog claim, the slot array, the command
  set, the data contract, the state matrix, the acceptance scenarios, the
  user-text rules and the target range
  (`src/dazzle_drive_widgets.rs` unit tests).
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
- The drive health binding reproduces the engine's measurements: a session of
  twelve failed reads over a twelve-sector run, ninety first-pass reads and
  one retried read derives the failing condition, the medium-severity gap,
  the ranked care advice and the rendered report; an empty session reports no
  readings.
- The network delivery binding delivers a real file through the engine and
  reports the receipt's digest, chunk count and attempts; recovery confirms an
  intact delivery and reports a lost one, and an empty destination reports
  nothing.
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
change, because they carry their own catalog claim and digest.