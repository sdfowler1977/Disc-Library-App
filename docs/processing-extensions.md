# Processing extensions

Open **Operations → Processing extensions**. Install an extension from a manifest, enable and order the ones you want, then run a chain over pictures and sound. The panel keeps the extensions you installed between runs, so you install once and reuse.

An extension is a shared library that exports one C symbol. It supplies either a **frame source** that generates pictures, a **video filter** that transforms pictures, or an **audio filter** that transforms sound. There is no scripting runtime and no plugin framework: the product loads the library itself and calls a plain C function table.

Every extension runs in its own worker process. A crash, a hang or a bad pointer inside an extension ends that worker and leaves the run going: the extension is reported as `faulted` and the pictures and sound it should have changed are passed through unchanged. Recording and preview are never taken down by an extension.

## What the product ships

Three in-house examples install with the product and are used by the tests. Each one is written against exactly the C table a user-installed library exports, so they exercise the real interface rather than a shortcut.

| Identifier | Kind | What it does |
| --- | --- | --- |
| `pattern_source` | Frame source | Generates colour bars, a gradient, a checker, a ramp or a solid field |
| `scanline_filter` | Video filter | Darkens every other band of rows |
| `gain_filter` | Audio filter | Applies a gain and a linear fade at the start and the end of a block |

A manifest describing a shipped example carries the identifier and the payload.
Write that one line into a file of your own and name it:

```json
{"id": "pattern_source", "payload": "builtin"}
```

```sh
disc-library --processing-extensions install '{"manifest":"pattern_source.json"}'
```

## Installing your own extension

A manifest describing a library names the library file and declares the runtime settings the extension reads:

```json
{
  "id": "my_filter",
  "name": "My filter",
  "kind": "video_filter",
  "payload": "library",
  "library": "my_filter.dll",
  "abi": 1,
  "parameters": [
    {"name": "amount", "kind": "float", "default": 0.5, "minimum": 0.0, "maximum": 1.0,
     "unit": "ratio", "description": "How far the effect is applied"}
  ]
}
```

```sh
disc-library --processing-extensions install '{"manifest":"my_filter.json"}'
```

The product copies both files into its data directory under `processing_extensions`, so an extension keeps working after the folder you built it in is moved. The library is named as a bare file sitting beside the manifest, never as a path. The identifier is 1 to 64 characters of lower-case letters, digits, `_` and `-`. `kind` is `frame_source`, `video_filter` or `audio_filter`. A manifest for a different revision of the interface is refused before any of its code runs.

## Writing an extension

An extension exports this symbol:

```c
const struct DiscExtensionAbi *disc_extension_entry(void);
```

The table the symbol returns:

```c
struct DiscExtensionAbi {
    uint32_t abi_version;   /* 1 */
    uint32_t table_size;    /* sizeof(struct DiscExtensionAbi) */
    uint32_t kind;          /* 0 frame source, 1 video filter, 2 audio filter */
    uint32_t reserved[5];
    int (*open)(const struct DiscExtensionParameter *parameters, uint32_t count,
                void **instance);
    int (*process_video)(void *instance, const struct DiscExtensionFrame *frame);
    int (*process_audio)(void *instance, const struct DiscExtensionAudio *audio);
    int (*produce_frame)(void *instance, struct DiscExtensionFrame *frame);
    void (*close)(void *instance);
};
```

```c
struct DiscExtensionParameter { const uint8_t *name; uint32_t kind; double value; };
struct DiscExtensionFrame {
    uint32_t width, height, format; uint64_t index; int64_t pts_nanos;
    const uint8_t *pixels;
};
struct DiscExtensionAudio {
    uint32_t channels, sample_rate, format; uint64_t frames; int64_t pts_nanos;
    const float *samples;
};
```

`open` receives every runtime setting the extension declares, NUL-terminated names included, and stores an instance pointer. `pixels` holds `width * height` RGBA8 bytes in row-major order with no row padding, top row first; a filter writes them in place. `samples` holds `frames * channels` float32 samples in the closed interval −1.0 to 1.0, interleaved by channel. `produce_frame` fills a frame for a frame source.

Return `0` when the frame or block is handled, `1` to reject it (the host bypasses the extension), or `2` when you do not implement the entry point. `close` releases an instance. Every entry point is optional: leave one out and the host treats it as a refusal rather than a crash. The product reads the table one field at a time and never reads past the `table_size` the library reported, so a table written against a smaller revision of the interface stays usable.

## Command line and served requests

```sh
disc-library --processing-extensions list
disc-library --processing-extensions install '{"manifest":"my_filter.json"}'
disc-library --processing-extensions enable '{"id":"my_filter"}'
disc-library --processing-extensions order '{"ids":["pattern_source","my_filter"]}'
disc-library --processing-extensions save '{"id":"my_filter","parameters":{"amount":0.75}}'
disc-library --processing-extensions process '{"ids":["pattern_source","my_filter"],
  "output":"filtered.discri","pattern":"checker","width":640,"height":360,"frames":100}'
```

The served tool `processing_extensions` accepts the same object directly or under `input`. The action is optional and defaults to `list`. Use `--settings-set processing_extensions.workers=4` for a standing preference. Explicit request values override saved values. The operation name, the action and the output paths travel with the request, so they stay out of saved defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `action` | `list` | `list`, `install`, `remove`, `enable`, `disable`, `order`, `save` or `process` |
| `manifest` | Empty | Path to the manifest `install` reads |
| `id` | Empty | The extension `remove`, `enable`, `disable` and `save` act on |
| `ids` | Empty | Comma-separated or listed identifiers, in run order |
| `parameters` | Empty | Runtime settings to save, as an object or as JSON text |
| `source` | Empty | Picture sequence the chain reads |
| `output` | Empty | Processed picture sequence to write |
| `audio` | Empty | Sound the audio filters process |
| `audio_output` | Empty | Processed sound to write |
| `width` | 640 | Width of a generated sequence; zero keeps the source size |
| `height` | 360 | Height of a generated sequence; zero keeps the source size |
| `frames` | 16 | How many pictures a generated sequence holds |
| `frame_rate` | 25 | Clock a generated sequence runs on |
| `pattern` | `bars` | The pattern the shipped frame source generates |
| `intensity` | 1 | How far that pattern swings away from mid grey |
| `workers` | 0 | Isolated worker processes. Zero means every available core |
| `timeout_ms` | 30000 | Budget one worker gets before the extension is bypassed |
| `overwrite` | false | Replace an existing destination |

`order` must name every installed extension exactly once. `save` refuses a setting the extension does not declare, a value outside its declared range, and a non-whole number for an integer setting.

## Reading the result

A run reports one entry per extension:

- **`applied`** — the extension changed what it was given.
- **`bypassed`** — the extension was disabled, or it did not implement the entry point the run needed. What it should have changed is unchanged.
- **`faulted`** — the worker exited, timed out or returned something the interface cannot read. The `message` carries the reason and the affected pictures or sound are left exactly as they arrived.

A disabled or bypassed extension preserves the original frames and audio byte for byte. A fault never changes the exit status of a run that produced its output, so a broken extension degrades one step of a chain rather than ending it.

## Files

The installed extensions, their manifests and the store of saved settings live under `processing_extensions` inside the product data directory. `store.json` is the document the panel and the command line read and write; it holds each extension's enabled state, its position in the chain and the runtime settings the user saved. Delete the folder to start from a clean store.

Pictures the operation writes are raw RGBA8 sequences with a `DISCRGBA` header naming their width, height and frame count. Sound is written as a WAVE file at the sample rate and bit depth the source carried.