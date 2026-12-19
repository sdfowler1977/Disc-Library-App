# Lane 28 — Dazzle upstream manifest (batch queue and scene review widgets)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.batch-queue.dzv3` | `widget.disc-library.batch-queue` | `slot_catalog.widget` schema 2 | 13 | `sha256:ac85d938bcaaf8e2ff797a8fe92900cca546f55e3ec72b97e1edb1cb8c797d25` |
| `design/widgets/widget.disc-library.scene-qc.dzv3` | `widget.disc-library.scene-qc` | `slot_catalog.widget` schema 2 | 10 | `sha256:283af28b99a293011f752a11286ab878c38d6d902e6dec255bedace4b42449f` |

File digests for the intake record:

```
18619da9eb9437db43067a3250f35ab72728dc0e1919265389978fec133e5476  widget.disc-library.batch-queue.dzv3
59761b54246567015936122fcfea565cdca607b9115607e16d257ff293953a49  widget.disc-library.scene-qc.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised with sorted keys and compact separators. The program's conformance
layer (`src/design_widgets.rs`, which the binding in `src/dazzle_queue_widgets.rs`
reuses rather than duplicating) recomputes it on every read and refuses the
declaration when it does not match, so a declaration that reaches Dazzle with a
stale digest is refused there rather than rendered wrong.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lanes' manifests name
(`design/DAZZLE_UPSTREAM_lane8.md`,
`/home/shawn/Disc-Library-App/design/DAZZLE_UPSTREAM_lane19.md`) and it matches
the convention the Dazzle tree uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.dzv3`, one folder per domain group.
The `disc-library` group does not exist yet, so the copy creates it:

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.batch-queue.dzv3 \
   design/widgets/widget.disc-library.scene-qc.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
registries beside the widget folder, and a declaration that is present but not
registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.batch-queue` and `widget.disc-library.scene-qc`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The capabilities the two declarations declare — `batch.queue` and
`batch.progress` on the queue widget, `scene.review` and `scene.timeline` on
the review widget — are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a capability it has never seen.

## Every widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

### Batch queue — `widget.disc-library.batch-queue.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| Q1 | A multi-disc and file queue list that shows the queued work in dispatch order, with the title, the origin, the phase, the priority and the progress of every item. | `content.disc-library.batch_queue.queue_list` | `catalog/widgets/disc-library/widget.disc-library.batch-queue.dzv3` |
| Q2 | Per-row priority controls that move a title one place earlier or later in the dispatch order, and a hold control that keeps one title out of dispatch until it is released. | `control.disc-library.batch_queue.row_priority_raise`, `.row_priority_lower`, `.row_hold`, `.row_remove` | same file |
| Q3 | A save-verification badge with three declared states — pending, verified, failed — so the verification state of every saved copy is reported from the queue's own phases instead of guessed. | `content.disc-library.batch_queue.save_badge` | same file |
| Q4 | A progress status surface whose fields are the queue's measured telemetry: estimated time remaining, throughput, completed count, failed count and the paused state. A measurement the telemetry cannot support reads as unknown rather than as a guess. | `status.disc-library.batch_queue.progress` | same file |
| Q5 | Queue-level actions — add titles, pause, resume and clear finished — each wired to a handler in the binding. | `action.disc-library.batch_queue.add_titles`, `.pause`, `.resume`, `.clear_finished` | same file |
| Q6 | The panel geometry tokens — row, badge, heading, summary and gap sizes — so the queue draws at the declared geometry at every required target. | `decoration.disc-library.batch_queue.panel` | same file |
| Q7 | Exact runtime geometry at every required target: 100 to 300 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

Object tree:

- `widget.disc-library.batch-queue` (root)
  - `decoration.disc-library.batch_queue.panel` — slot `decoration`; carries
    the row, badge, heading, summary and gap geometry tokens
  - `content.disc-library.batch_queue.queue_list` — slot `content`; fields
    `title`, `origin`, `phase`, `priority`, `progress`, `saved_copy`
    - `control.disc-library.batch_queue.row_priority_raise` — command
      `priority_raise`
    - `control.disc-library.batch_queue.row_priority_lower` — command
      `priority_lower`
    - `control.disc-library.batch_queue.row_hold` — command `hold_release`
    - `control.disc-library.batch_queue.row_remove` — command `remove`
  - `content.disc-library.batch_queue.save_badge` — slot `content`; states
    `pending`, `verified`, `failed`
  - `status.disc-library.batch_queue.progress` — slot `status`; fields
    `estimated_time_remaining`, `throughput`, `completed`, `failed`, `paused`
  - `action.disc-library.batch_queue.add_titles` — slot `actions`, command
    `add_titles`
  - `action.disc-library.batch_queue.pause` — slot `actions`, command `pause`
  - `action.disc-library.batch_queue.resume` — slot `actions`, command `resume`
  - `action.disc-library.batch_queue.clear_finished` — slot `actions`, command
    `clear_finished`

Acceptance scenarios:

- `acceptance.widget.batch_queue.rows_follow_the_queue` — The list shows the
  queued discs and files in dispatch order.
- `acceptance.widget.batch_queue.priority_moves_a_title` — Raising a title's
  priority puts it ahead of the titles behind it.
- `acceptance.widget.batch_queue.progress_is_honest` — The progress line
  reports the queue's own telemetry.
- `acceptance.widget.batch_queue.save_badge_verifies` — The badge reports the
  verification of each saved copy.
- `acceptance.widget.batch_queue.controls_are_scoped` — Every control acts on
  the queue and nothing else.

### Scene review — `widget.disc-library.scene-qc.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| S1 | A visual quality flag list that shows each defect the check measured, the run of pictures it ran over, and the one-line receipt the finding carries. | `content.disc-library.scene_qc.flag_list` | `catalog/widgets/disc-library/widget.disc-library.scene-qc.dzv3` |
| S2 | An artifact timeline with three declared marker kinds — scene start, title card, chapter marker — so the boundaries a review puts in force appear at the pictures they were measured at. | `content.disc-library.scene_qc.timeline` | same file |
| S3 | A before and after review strip that pairs the source and the restored picture at every pair of the sequence, with back and forward controls that clamp at the ends. | `content.disc-library.scene_qc.review_strip`, `.strip_back`, `.strip_forward` | same file |
| S4 | A review summary status surface whose fields are what the review measured: findings, scenes, title cards, chapters and the crop. A review that has not run reports nothing rather than a guess. | `status.disc-library.scene_qc.summary` | same file |
| S5 | Review actions — run the review and apply the crop — each wired to a handler in the binding; the crop is the border measurement the check found, never a runtime guess. | `action.disc-library.scene_qc.run_review`, `.apply_crop` | same file |
| S6 | The panel geometry tokens — marker track, marker width, strip frame, gap and summary sizes — so the review draws at the declared geometry at every required target. | `decoration.disc-library.scene_qc.panel` | same file |
| S7 | Exact runtime geometry at every required target, same contract as the queue widget. | `target_contract` | same file |

Object tree:

- `widget.disc-library.scene-qc` (root)
  - `decoration.disc-library.scene_qc.panel` — slot `decoration`; carries the
    marker track, strip frame, gap and summary geometry tokens
  - `content.disc-library.scene_qc.flag_list` — slot `content`; fields
    `finding`, `frames`, `receipt`
  - `content.disc-library.scene_qc.timeline` — slot `content`; marker kinds
    `scene_start`, `title_card`, `chapter_marker`
  - `content.disc-library.scene_qc.review_strip` — slot `content`; labels
    `Source` and `Restored`, fields `pair_position`, `pair_count`
    - `control.disc-library.scene_qc.strip_back` — command `strip_back`
    - `control.disc-library.scene_qc.strip_forward` — command `strip_forward`
  - `status.disc-library.scene_qc.summary` — slot `status`; fields `findings`,
    `scenes`, `title_cards`, `chapters`, `crop`
  - `action.disc-library.scene_qc.run_review` — slot `actions`, command
    `run_review`
  - `action.disc-library.scene_qc.apply_crop` — slot `actions`, command
    `apply_crop`

Acceptance scenarios:

- `acceptance.widget.scene_qc.flags_carry_the_findings` — The flags carry the
  findings the check measured, each with its receipt.
- `acceptance.widget.scene_qc.markers_follow_the_measurement` — The markers
  sit at the boundaries the measurement found.
- `acceptance.widget.scene_qc.strip_pairs_the_pictures` — The strip pairs the
  source and the restored picture and steps through the sequence.
- `acceptance.widget.scene_qc.crop_comes_from_the_measurement` — The crop is
  the border measurement, never a runtime guess.
- `acceptance.widget.scene_qc.summary_is_honest` — The summary reports only
  what the review measured.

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

`src/dazzle_queue_widgets.rs` is this product's reader for the two
declarations: it binds them to the batch queue and the scene quality
measurement, exposes the view models the widgets draw, and wires every declared
command to a handler. It is product code and stays in `src/`. Upstreaming it
would put this product's engine into the Dazzle tree, which the standing rule
reserves for the declarations, tokens, standards and pages.

## Proof status

Verified on this machine:

- Both declarations parse through `src/design_widgets.rs` — the same conformance
  layer the sibling lanes' bindings reuse — and refuse a document outside their
  catalog, a mismatched digest, and a non-object body
  (`src/dazzle_queue_widgets.rs` unit tests).
- Every node binds to a declared slot and carries an identifier and a type;
  every command a declaration carries is wired to a handler and back, in both
  directions (`declared_commands` pinned against the command tables).
- Neither declaration draws a forbidden label or a version number in
  user-facing text — product rules R15 and R22 — enforced over every label the
  declarations carry, including the acceptance scenarios.
- The save-verification badge states and the timeline marker kinds are the
  exact state and kind names the declarations declare.
- No HTML or WebView, and no `unsafe` code in the new sources.
- `design/pages/*.dzv3`, `src/ui.rs` and the lane 8, 17, 19 and 23 widget
  files carry no change in this lane.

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