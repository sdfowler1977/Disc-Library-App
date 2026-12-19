# Lane 50 — Dazzle upstream manifest (subtitles and chapters, audio mastering widgets)

## What this lane adds

Two Dazzle `.dzv3` widget declarations under `design/widgets/`, and the Rust
binding that reads them.

| Declaration | Root identity | Catalog claimed | Nodes | Content digest |
|---|---|---|---|---|
| `design/widgets/widget.disc-library.subtitles-chapters.dzv3` | `widget.disc-library.subtitles-chapters` | `slot_catalog.widget` schema 2 | 14 | `sha256:11f465af3e0a2b0448fb2ebf58f2f4337bb167f1e640ea16262f99f8578b374e` |
| `design/widgets/widget.disc-library.audio-mastering.dzv3` | `widget.disc-library.audio-mastering` | `slot_catalog.widget` schema 2 | 13 | `sha256:dac08f18fb2fac434aec58de7035d78e7d52b7256829c78a69fdb7997466fdbd` |

File digests for the intake record:

```
86b16de989cb25525717a3a78eef1cd7941a92683d103218b056a860fd5d0927  widget.disc-library.subtitles-chapters.dzv3
1dcd66be697a5a810e73f187baec9d973f3b4f8648bfc42c5fae9b8d22b64a1c  widget.disc-library.audio-mastering.dzv3
```

Both documents self-verify: `content_digest` is the `sha256:` prefix followed by
the digest of the whole JSON document with the `content_digest` key removed,
serialised with sorted keys and compact separators. The program's conformance
layer (`src/design_widgets.rs`, which the binding in `src/dazzle_audio_sub_widgets.rs`
reuses rather than duplicating) recomputes it on every read and refuses the
declaration when it does not match, so a declaration that reaches Dazzle with a
stale digest is refused there rather than rendered wrong.

## Exact target folder in `/home/shawn/Dazzle`

```
/home/shawn/Dazzle/catalog/widgets/disc-library/
```

This is the folder the sibling lanes' manifests name
(`design/DAZZLE_UPSTREAM_lane35.md`, `design/DAZZLE_UPSTREAM_lane34.md`) and it
matches the convention the Dazzle tree uses: widget declarations are filed as
`catalog/widgets/<domain-group>/<widget>.dzv3`, one folder per domain group.
The `disc-library` group is created by the sibling lanes' intake; this lane's
copy lands in the same folder:

```sh
mkdir -p /home/shawn/Dazzle/catalog/widgets/disc-library
cp design/widgets/widget.disc-library.subtitles-chapters.dzv3 \
   design/widgets/widget.disc-library.audio-mastering.dzv3 \
   /home/shawn/Dazzle/catalog/widgets/disc-library/
```

The copy is **not** finished by putting the files there. The catalog carries
registries beside the widget folder, and a declaration that is present but not
registered is invisible to the catalog:

| Registry | Path | What intake must add |
|---|---|---|
| Catalog index | `/home/shawn/Dazzle/catalog/index.json` | One entry per declaration, keyed on the root identity `widget.disc-library.subtitles-chapters` and `widget.disc-library.audio-mastering`, pointing at the folder above. |
| File digests | `/home/shawn/Dazzle/catalog/file_digests.dzcatalog` | The two file digests printed above, so the catalog can prove the declaration it serves is the declaration this lane authored. |

The data contracts the two declarations declare — `disc-library.chapters` on
the subtitles and chapters widget and `disc-library.loudness` on the audio
mastering widget — are new to the `disc-library` domain and must be added to
`/home/shawn/Dazzle/catalog/capability_matrix.dzcatalog` if the catalog gates a
widget on a data contract it has never seen.

## Every widget improvement, and where it goes

Target folder for every row: `/home/shawn/Dazzle/catalog/widgets/disc-library/`.

### Subtitles and chapters — `widget.disc-library.subtitles-chapters.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| S1 | A chapter list that shows, per measured chapter, its span, the boundary kind it opens on and the name it carries — the list the chapter measurement built, never a claim. A session with no measurement reports that no chapters are marked yet. | `content.disc-library.subtitles-chapters.chapter_list` | `catalog/widgets/disc-library/widget.disc-library.subtitles-chapters.dzv3` |
| S2 | A trim list that shows every range the measurement marked for trimming — its first frame, its length and the reason the range sits in black or in silence — with an honest empty state when no trim is recorded. | `content.disc-library.subtitles-chapters.trim_marks` | same file |
| S3 | An audio summary that states whether an audio track was decoded, how many frames the measurement holds and how many silent runs separate the chapters, so the operator knows what the chapter list stands on. | `content.disc-library.subtitles-chapters.audio_summary` | same file |
| S4 | A subtitle stream list that shows, per stream the title offers, the stream number, the language and the channel count, with the stream in force marked, and an honest empty state when the title offers none. | `content.disc-library.subtitles-chapters.subtitle_tracks` | same file |
| S5 | A status surface with the chapter count and the subtitle selection in force, with declared states for every point of the widget's state matrix, so a session that has not been measured reports nothing rather than a guess. | `status.disc-library.subtitles-chapters` | same file |
| S6 | Subtitles and chapters actions — name the chapters, select a subtitle stream by number, step to the next and previous stream, turn subtitles off and export the chapter list — each wired to a handler in the binding. | `actions.disc-library.subtitles-chapters.name_chapters`, `.select_subtitle`, `.next_subtitle`, `.previous_subtitle`, `.subtitles_off`, `.export_chapters` | same file |
| S7 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.subtitles-chapters.panel` | same file |
| S8 | Exact runtime geometry at every required target: 50 to 400 percent DPI, light, dark, high-contrast and reduced-motion modes, both text directions. | `target_contract` | same file |

Object tree:

- `widget.disc-library.subtitles-chapters` (root)
  - `widget.disc-library.subtitles-chapters.decoration.panel` — slot `decoration`;
    carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.subtitles-chapters.content` — slot `content`; the
    content group
    - `widget.disc-library.subtitles-chapters.content.chapter_list` — bounded
      collection; fields `start`, `end`, `kind`, `name`; ordering
      `ascending_start`; empty state declared
    - `widget.disc-library.subtitles-chapters.content.trim_marks` — list;
      fields `first`, `frames`, `reason`; empty state declared
    - `widget.disc-library.subtitles-chapters.content.audio_summary` —
      readout; fields `available`, `frames`, `gaps`, `note`; empty state
      declared
    - `widget.disc-library.subtitles-chapters.content.subtitle_tracks` — list;
      fields `number`, `language`, `channels`, `selected`; ordering
      `ascending_number`; empty state declared
  - `widget.disc-library.subtitles-chapters.status` — slot `status`; state
    surface with the fields `chapters`, `subtitles`, `state` and the declared
    states of the state matrix
  - `widget.disc-library.subtitles-chapters.actions.name_chapters` — slot
    `actions`, command `name_chapters`
  - `widget.disc-library.subtitles-chapters.actions.select_subtitle` — slot
    `actions`, command `select_subtitle`, parameter `number`
  - `widget.disc-library.subtitles-chapters.actions.next_subtitle` — slot
    `actions`, command `next_subtitle`
  - `widget.disc-library.subtitles-chapters.actions.previous_subtitle` — slot
    `actions`, command `previous_subtitle`
  - `widget.disc-library.subtitles-chapters.actions.subtitles_off` — slot
    `actions`, command `subtitles_off`
  - `widget.disc-library.subtitles-chapters.actions.export_chapters` — slot
    `actions`, command `export_chapters`

Acceptance scenarios:

- `acceptance.widget.subtitles_chapters.empty_reports_no_chapters` — Opening
  the widget before any picture is measured reports that no chapters are
  marked yet, and the trim list and the audio summary stay unshown.
- `acceptance.widget.subtitles_chapters.measured_chapters_are_listed` — A
  recording with cut, fade and black boundaries lists one row per measured
  chapter, each carrying its span, its kind and its name.
- `acceptance.widget.subtitles_chapters.trim_marks_follow_the_measurement` —
  A recording with black at its head and tail carries both trim ranges, each
  showing its first frame, its length and the reason.
- `acceptance.widget.subtitles_chapters.audio_summary_states_the_measurement`
  — The audio summary says whether audio was decoded and counts the silent
  runs that separate chapters.
- `acceptance.widget.subtitles_chapters.naming_keeps_the_measurement` — With
  no peer reachable, naming the chapters keeps the list as measured and the
  receipt says the list stands without a peer.
- `acceptance.widget.subtitles_chapters.subtitle_selection_follows_the_streams`
  — The selected stream follows the select, step and off commands, and an
  unknown stream number is refused with its reason.
- `acceptance.widget.subtitles_chapters.export_renders_the_list` — The export
  command renders the chapter list as one typed document carrying the
  chapters, the trims and the audio summary.

### Audio mastering — `widget.disc-library.audio-mastering.dzv3`

| # | Improvement | Local source | Dazzle target |
|---|---|---|---|
| A1 | A loudness readout that carries the integrated loudness, the true peak and the loudness range of the held soundtrack, with the seconds it measured over, and reports that nothing is measured yet before the first measurement. | `content.disc-library.audio-mastering.measurement` | `catalog/widgets/disc-library/widget.disc-library.audio-mastering.dzv3` |
| A2 | A target readout that carries the mastering target in force — the target loudness, the peak ceiling, the arrangement and the low-frequency routing — so the operator sees what the next mastering pass follows. | `content.disc-library.audio-mastering.target` | same file |
| A3 | A result readout that carries the applied gain, whether the peak ceiling had to be held and the finished loudness, with an honest state before the first mastering. | `content.disc-library.audio-mastering.result` | same file |
| A4 | A status surface with the measurement, the target and the result in one line each, with declared states for every point of the widget's state matrix. | `status.disc-library.audio-mastering` | same file |
| A5 | Audio mastering actions — measure the loudness, select the arrangement, select the low-frequency routing, set the target loudness, apply the mastering and export the report — each wired to a handler in the binding. | `actions.disc-library.audio-mastering.measure_loudness`, `.select_arrangement`, `.select_low_frequency`, `.set_target_loudness`, `.apply_mastering`, `.export_report` | same file |
| A6 | The panel geometry tokens — row height and gap — so the widget draws at the declared geometry at every required target. | `decoration.disc-library.audio-mastering.panel` | same file |
| A7 | Exact runtime geometry at every required target, same contract as the subtitles and chapters widget. | `target_contract` | same file |

Object tree:

- `widget.disc-library.audio-mastering` (root)
  - `widget.disc-library.audio-mastering.decoration.panel` — slot `decoration`;
    carries the `row_height_dip` and `gap_dip` geometry tokens
  - `widget.disc-library.audio-mastering.content` — slot `content`; the
    content group
    - `widget.disc-library.audio-mastering.content.measurement` — readout
      `loudness_measurement`; fields `integrated_loudness`, `true_peak`,
      `loudness_range`, `state`; honest-unmeasured declared
    - `widget.disc-library.audio-mastering.content.target` — readout
      `mastering_target`; fields `target_loudness`, `peak_ceiling`,
      `arrangement`, `low_frequency`
    - `widget.disc-library.audio-mastering.content.result` — readout
      `mastering_result`; fields `gain`, `limited`, `state`;
      honest-unmeasured declared
  - `widget.disc-library.audio-mastering.status` — slot `status`; state
    surface with the fields `measurement`, `target`, `result` and the declared
    states of the state matrix
  - `widget.disc-library.audio-mastering.actions.measure_loudness` — slot
    `actions`, command `measure_loudness`
  - `widget.disc-library.audio-mastering.actions.select_arrangement` — slot
    `actions`, command `select_arrangement`, parameter `arrangement`
  - `widget.disc-library.audio-mastering.actions.select_low_frequency` — slot
    `actions`, command `select_low_frequency`, parameter `routing`
  - `widget.disc-library.audio-mastering.actions.set_target_loudness` — slot
    `actions`, command `set_target_loudness`, parameter `target_loudness`
  - `widget.disc-library.audio-mastering.actions.apply_mastering` — slot
    `actions`, command `apply_mastering`
  - `widget.disc-library.audio-mastering.actions.export_report` — slot
    `actions`, command `export_report`

Acceptance scenarios:

- `acceptance.widget.audio_mastering.empty_reports_no_measurement` — Opening
  the widget before anything is measured reports that nothing is measured and
  nothing is mastered yet.
- `acceptance.widget.audio_mastering.measurement_reports_loudness` — Measuring
  the held soundtrack carries the integrated loudness, the true peak and the
  loudness range, and states the seconds it measured.
- `acceptance.widget.audio_mastering.target_states_the_request_in_force` — The
  target panel carries the arrangement in force and the low-frequency routing
  follows the command.
- `acceptance.widget.audio_mastering.unknown_arrangement_is_refused` — An
  arrangement that is not a mastering arrangement is refused, and the refusal
  names the arrangement.
- `acceptance.widget.audio_mastering.mastering_brings_the_soundtrack_to_target`
  — Applying the mastering after the measurement carries the applied gain and
  whether the ceiling was held, and the finished soundtrack measures at the
  target.
- `acceptance.widget.audio_mastering.empty_soundtrack_is_refused` — Applying
  the mastering to a soundtrack that holds no samples is refused, and the
  refusal names the empty soundtrack.
- `acceptance.widget.audio_mastering.export_renders_the_report` — The export
  command renders the mastering report carrying the before and after
  measurement and the applied gain.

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

`src/dazzle_audio_sub_widgets.rs` is this product's reader for the two
declarations: it binds the subtitles and chapters widget to the chapter
measurement of `src/scene_chapters.rs` and the subtitle selection of
`src/dvd_nav.rs`, and the audio mastering widget to the loudness and mastering
chain of `src/audio_mastering.rs`. It exposes the view models the widgets draw
and wires every declared command to a handler. It is product code and stays in
`src/`. Upstreaming it would put this product's engine into the Dazzle tree,
which the standing rule reserves for the declarations, tokens, standards and
pages.

## Proof status

Verified on this machine:

- Both declarations parse through `src/design_widgets.rs` — the same
  conformance layer the sibling lanes' bindings reuse — and both pass the
  strict widget contract of `src/dazzle_scaling_widgets.rs`
  (`validate_widget`): the slot catalog claim, the slot array, the command
  set, the data contract, the state matrix, the acceptance scenarios, the
  user-text rules and the target range
  (`src/dazzle_audio_sub_widgets.rs` unit tests).
- Every node binds to a declared slot and carries an identifier, a stable
  identifier and a type; every command a declaration carries is wired to a
  handler and back, in both directions (`declared_commands` pinned against the
  command tables).
- The declarations compiled into the program with `include_str!` match the
  files on disk byte for byte.
- Neither declaration draws a forbidden label or a version number in
  user-facing text — product rules R15 and R22 — enforced over every label the
  declarations carry, including the acceptance scenarios, by the binding's own
  user-text scan and label check.
- A tampered title is refused by the digest, and a broken stable identifier is
  refused by the identifier rule; both refusals are named in the tests.
- The subtitles and chapters binding reproduces the engine's measurement: a
  recorded fixture of a black head, three scenes and a silent tail, with an
  audio reading that carries the silence, derives two chapters (a `start` and
  a `cut`, the close cuts merged under the minimum chapter length), the head
  trim, the tail trim, the audio summary with its frame count and silent-run
  count, and the exported typed document; naming the
  chapters with no peer keeps the measurement and the receipt says the list
  stands without a peer; the subtitle selection follows the select, step and
  off commands, and an unknown stream number is refused with the engine's own
  reason.
- The audio mastering binding measures a held tone, follows the arrangement,
  routing and target commands, applies the mastering through the engine and
  exports the report with its before and after measurements and the applied
  gain; an unknown arrangement and an empty soundtrack are each refused with
  the engine's own reason.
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