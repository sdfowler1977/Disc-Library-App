# Frame accelerator

The accelerator accepts concatenated planar channels. A P6 PPM benchmark separates red, green, and blue into one three-channel scheduler call and writes a P6 `frame.ppm`. Scale 1 applies the denoise kernel; scale 2 produces twice the width and height. The benchmark accepts an eight-bit P6 file with LF or CRLF header separators. The input must be a regular file. Output is created with no overwrite, so an existing `frame.ppm` causes an error and remains intact.

## Command line

```text
--accel-probe [--accelerator auto|npu|gpu|cpu|dsp]
--accel-bench INPUT.ppm --out DIRECTORY [--scale 1|2]
--accelerator auto|npu|gpu|cpu|dsp
--accel-tile N
--accel-halo N
--accel-budget-ms MS
```

The selection and geometry flags work with the normal pipeline commands as well as the benchmark, and may precede the command. The benchmark defaults to scale 2. The default selection is `auto`, tile size is 256 pixels, halo is 16 pixels, and frame budget is 16.667 ms. Selection, tile size, halo, and budget can also come from the app settings (`accelerator`, `accelerator_tile`, `accelerator_halo`, `accelerator_budget_ms`). Command-line overrides apply to the current process.

Probe returns JSON with the requested and selected routes, availability and reason, adapter information, and active settings. Benchmark returns the actual backend, measured elapsed microseconds, tile count, output path, output dimensions, per-channel execution details, device tile counts, measured NPU p95 when available, and fallback errors. `backend` is `mixed` when execution routes differ. A CPU fallback is reported as CPU execution; a requested device is not reported as used merely because it was discovered.

## Local JSON-RPC

`--serve [PORT]` starts the product's MCP HTTP endpoint at `/mcp` (default port 18767). By default it binds loopback. Configured remote sharing uses a private overlay address. Requests require the server's bearer token; use the product's pairing flow to obtain access. The server validates the HTTP host and authorization before dispatch. These operations are available as direct JSON-RPC methods and through MCP `tools/call`:

```json
{"jsonrpc":"2.0","id":1,"method":"accelerator.probe","params":{}}
{"jsonrpc":"2.0","id":2,"method":"accelerator.select","params":{"accelerator":"cpu","tile":256,"halo":16,"budget_ms":16.667}}
{"jsonrpc":"2.0","id":3,"method":"accelerator.bench","params":{"input":"/path/to/input.ppm","out":"/path/to/output","scale":2}}
```

`accelerator.probe` also accepts omitted parameters. `accelerator.select` changes this server process only and returns the resulting status. The benchmark accepts `scale` 1 or 2 and defaults to 2. It writes only the new frame in the requested output directory. A malformed frame, invalid configuration, or output collision fails that request without changing server readiness.

## Hardware verification

Inspect `requested`, `selected`, `backend`, per-device tile counts, and `fallback_errors` together. Device discovery alone does not prove execution. To verify a hardware route, select it, process a real frame, confirm that its device tile count is positive and the actual backend reports that route, then inspect the output frame. On a host without that route, the scheduler uses the deterministic CPU path and reports the fallback. `p95_tile_ms` is the measured NPU tile latency percentile; `p95_estimated_frame_ms` estimates a frame from that tile value; `p95_frame_elapsed_ms` is the measured complete frame percentile. The legacy `p95_ms` field aliases `p95_tile_ms`. These remain null until their respective measurements exist. No fixed device speed or availability is assumed.

The CDSP path is explicit (`dsp`); CPU, GPU, and NPU selection does not open it. The [published FastRPC control header](https://android.googlesource.com/platform/external/fastrpc/+/refs/heads/sdk-release/inc/remote.h) assigns unsigned-module session control request **2**. Request **8** is associated with PD dump control in the header used for this integration, so it is not used as an unsigned-module request. A successful control request establishes only that the request was accepted; a real dispatch receipt and output are required to claim DSP execution.
