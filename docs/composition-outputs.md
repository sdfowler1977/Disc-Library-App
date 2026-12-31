# Composition outputs

A **composition** is a named picture of the Studio. Every composition carries
its own streaming destination, its own recording destination, its own preview
sink and its own resource budget, so one show can be delivered to several
places at once from the same sources. Choose **Operations → Composition
outputs** to name a composition, bind its destinations and start it.

The same source can feed more than one composition: two compositions may render
the same scene, and each delivers it wherever it is bound. Starting, stopping or
restarting one composition touches that composition alone. The others keep
delivering, and the shared preview and the shared program output stay available
whatever any one composition does, because no composition owns them.

**Add** creates a composition. **Bind** gives it a destination of one kind,
replacing whatever it already delivered to that kind. **Unbind** takes one
destination off it and leaves the other two alone. **Budget** sets the figures
that composition spends on its own picture. **Start**, **Stop** and **Restart**
act on one composition and report what the others kept doing. **Check** reports
every composition and every conflict without changing anything.

Two compositions on one destination fight over the encoder. The report names
each of them rather than picking a winner, and a composition that is running
with no destination at all is reported too.

## Commands

The CLI takes a JSON object, with the action either in that object or as a
separate argument. The served tool is `composition_outputs` and accepts the
same object. Every composition is named by its `id`, which is 1 to 64 letters,
digits, dots, underscores or hyphens and is never `program`.

```sh
disc-library --composition-outputs '{"action":"status"}'
disc-library --composition-outputs add '{"id":"main","name":"Main delivery","scene":"Main"}'
disc-library --composition-outputs bind '{"id":"main","kind":"streaming","target":"rtmp://live.example/main"}'
disc-library --composition-outputs bind '{"id":"main","kind":"recording","target":"C:\\Shows\\main.mp4"}'
disc-library --composition-outputs budget '{"id":"main","width":1280,"height":720,"frame_rate":30,"video_bitrate_kbps":4000}'
disc-library --composition-outputs start '{"id":"main"}'
disc-library --composition-outputs restart '{"id":"main"}'
disc-library --composition-outputs check
```

The response carries `action`, `format`, `count`, the shared `preview` and
`program`, one entry per composition and the `warnings` of the whole show. Each
entry names its `id`, `name`, `scene`, whether it is `enabled`, whether it is
`state` running or stopped, how many times it has been `runs` started, its
`streaming`, `recording` and `preview` destinations, its `budget`, the
`workers` its own budget resolves to and its own `warnings`. A `start`, `stop`
or `restart` response also carries a `receipt`
with the `id` it acted on, the new `state`, the `runs` count, every other
composition under `untouched` and what it kept doing, and the `shared` outputs
that stayed available.

## Destinations and budgets

A streaming destination is an ingest URL: one of `rtmp://`, `rtmps://`,
`srt://`, `rist://` or `rist+udp://`, naming a host. A recording destination
ends in `.mp4`, `.mkv`, `.mov`, `.ts` or `.mxf`. A preview sink is one of
`viewport`, `multiview`, `virtual_camera`, `monitor` or `program`.

The shared outputs are set with `shared_preview` and `shared_program` on a
read-only action, and they belong to the show rather than to any composition.

| Field | Default | Meaning |
| --- | --- | --- |
| `workers` | 0 | Encoding workers the composition may hold: 0 asks for the whole host, 1 to 64 names a count |
| `width` | 1920 | Canvas width in pixels, 16 to 7680 and even |
| `height` | 1080 | Canvas height in pixels, 16 to 7680 and even |
| `frame_rate` | 30 | Frames per second, 1 to 240 |
| `video_bitrate_kbps` | 6000 | Picture bitrate in kilobits per second, up to 200000 |
| `audio_bitrate_kbps` | 160 | Sound bitrate in kilobits per second, up to 1536 |
| `sample_rate` | 48000 | One of 0, 22050, 32000, 44100, 48000, 88200 or 96000 hertz |
| `buffer_frames` | 4 | Frames held between the show and the destinations, 1 to 900 |

The application stores the compositions in `composition-outputs.json` in the
data folder. Publication uses a staged copy that is flushed, synced and renamed
over the previous document, so a cancelled or failed request preserves the last
saved show and a stranger document is refused rather than trusted. A missing
document is an empty show. The shared preview and program are `viewport` and
unset until the show sets them.

## Method notes

Compositions are derived from the scenes of an existing show with
`CompositionOutputs::from_compositor`, which takes the canvas of the show as
the default budget of every composition and the program of the show as the
shared program. `CompositionOutputs::sync_compositor` then puts a scene in the
show for every composition that renders one the show does not hold yet, and
leaves the shared preview and the shared program where they are. Nothing else
in the Studio is changed by an composition action.

A composition spends CPU through `ResourceBudget::worker_count`, which is the
only place a worker figure is read. A budget of 0 is the default and resolves
to `std::thread::available_parallelism`, so an untouched composition is spread
over every core the process may use; a budget that names a count is returned
unchanged. The resolved figure is what the report publishes as `workers`, so
the report never presents a bare 0 as a worker count. The figure is bounded by
`ResourceBudget::valid`, which accepts 0 through 64, and every composition is
budgeted on its own: configuring one leaves the others on theirs.