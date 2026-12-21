# Frame accelerator

The accelerator accepts concatenated planar channels. A P6 PPM benchmark separates red, green, and blue into one three-channel scheduler call and writes a P6 `frame.ppm`. Scale 1 applies the denoise kernel; every larger positive integer multiplies both dimensions. Scales above 2 use the multicore CPU bicubic implementation. The benchmark checks arithmetic, addressability and the measured Standard memory budget before allocating the enlarged frame. The benchmark accepts an eight-bit P6 file with LF or CRLF header separators. The input must be a regular file. Output is created with no overwrite, so an existing `frame.ppm` causes an error and remains intact.

## Command line

```text
--accel-probe [--accelerator auto|npu|gpu|cpu|dsp|gpu:ID|npu:ID]
--accel-bench INPUT.ppm --out DIRECTORY [--scale N] [--backend auto|cpu|gpu|npu|dsp|gpu:ID|npu:ID]
--accelerator auto|npu|gpu|cpu|dsp|gpu:ID|npu:ID
--accel-tile N
--accel-halo N
--accel-budget-ms MS
--upscale INPUT.rgb OUTPUT.rgb WxH OWxOH [--weights FILE] [--grain-mode off|remove|preserve|synthesize]
--denoise-grain INPUT.rgba OUTPUT.rgba WxH off|remove|preserve|synthesize
```

The Settings tab groups the device, tile size, halo and frame budget under Picture accelerator. Its device control includes verified available exact `gpu:ID` and `npu:ID` entries alongside backend classes; the discovery name is displayed and the ID is saved. Select a numeric value beside its steppers and type a replacement, such as 192 for the tile. Enter accepts the draft, Escape cancels it, and Apply validates and saves the choices for subsequent runs. Invalid saved policy values are reported with their keys and retained until explicitly corrected. Use `--settings-set accelerator_tile=192` to repair just that entry. The same settings are available through `--settings-get` and `--settings-set KEY=VALUE`. Grain handling uses the key `denoise_grain.mode` and defaults to `off`. The command-line grain override affects the current upscale only.

The file upscaler uses packed RGB bytes. A loaded model supplies its own convolution weights to the selected device. Windows GPU and NPU convolutions use FP16 tensors; Linux GPU and Windows DSP convolutions use FP32 tensors. Bias, activation, channel rearrangement and residual addition run on the host. Model receipts separate `device_dispatches` from `cpu_dispatches`; a device convolution does not imply the entire model ran there. A device that cannot run a layer falls back to the same calibrated CPU precision used for local execution, except an exact pinned device selection fails if its convolution fails. If the loaded model cannot produce a frame, the software resampler takes over and the processing note records the failure. Model operator counts describe layer dispatches and are separate from benchmark tile counts.

Without model weights, exact twofold enlargement can use clamped Catmull–Rom bicubic interpolation on the device. The host benchmark keeps its original twofold reference filter. The regular software upscaler retains its own resampler. An explicitly supplied weight file must exist and be readable. Choosing a device alone never requests denoising. The standalone grain operation reads one packed RGBA frame, preserves alpha and writes a new file.

`--accelerator` sets process selection for normal pipeline commands, probe, and benchmark. `--backend` is a probe/benchmark alias and may precede the command. Supplying both selection flags in one invocation is a duplicate. Probe accepts backend classes and exact IDs; the actual exact ID values are host-specific and must come from its available `devices` entries. An unavailable exact device is an error rather than a silent substitution. The benchmark defaults to scale 2. The default selection is `auto`, tile size is 256 pixels, halo is 16 pixels, and frame budget is 16.667 ms. Selection, tile size, halo, and budget can also come from the app settings (`accelerator`, `accelerator_tile`, `accelerator_halo`, `accelerator_budget_ms`). Command-line overrides apply to the current process.

Probe returns JSON with the requested and selected routes, availability and reason, adapter information, and active settings. Benchmark returns the actual backend, measured elapsed microseconds, tile count, output path, output dimensions, per-channel execution details, device tile counts, measured NPU p95 when available, and fallback errors. It compares emitted eight-bit RGB samples to the CPU reference and reports `max_pixel_error`, `mse`, `psnr_db`, and `within_tolerance` (`max_pixel_error <= 1`). Exact equality yields `mse = 0` and `psnr_db = null`. These comparison metrics alone do not prove device execution. `backend` is `mixed` when execution routes differ. A CPU fallback is reported as CPU execution; a requested device is not reported as used merely because it was discovered.

## Device discovery

Windows x64 and ARM64 use DXCore adapter discovery. The GPU route uses D3D12 compute and the system DirectML graph interface. The Windows NPU route loads an installed OS QNN execution provider package and uses its HTP graph interface. It requires compatible NPU hardware, that OS package, and a verified installed CDSP FastRPC driver (`libcdsprpc.dll`). HTP does not require a separate product CDSP shell, module, or catalog. QNN runtime diagnostics write to stderr at error level by default and direct C stdout stage output from HTP graph preparation is silenced so stdout remains pure JSON and piped-stderr callers never block; set `DISC_LIBRARY_QNN_LOG=verbose` to opt into verbose QNN trace lines and native HTP preparation output. The explicit `dsp` route additionally requires the installed unsigned shell and a product CDSP module with its matching catalog, supplied as a pair. A device must return correct denoise and bicubic samples before selection. Linux uses the optional installed GPU driver interface (`libcuda.so.1`) with product-owned kernels. It requires no toolkit or separate compute runtime. Empty `CUDA_VISIBLE_DEVICES` disables that route. Linux has no NPU or DSP dispatch path here. Other targets use CPU processing.

`devices` lists the backend, identity, availability, and dedicated and shared memory in bytes. Null means the capacity was unavailable. Copy a full available `gpu:ID` or `npu:ID` from this inventory for exact selection. The server offers only available device IDs in its configuration schema. Each successful device tile adds a `device_operators` entry with the channel, tile, backend, `device_id`, API, operation, elapsed time, maximum pixel error, input dimensions and scale. `fallback_reason` explains selection or dispatch fallback. `fallback_errors` lists individual execution failures.

## Local JSON-RPC

Enable MCP in Connections before starting `--serve [PORT]`. The HTTP endpoint is `/mcp` and the default port is 18767. By default it binds loopback. Configured remote sharing uses a private overlay address. Use the pairing flow to obtain the server's bearer token. The server validates the HTTP host and authorization before dispatch. The following operations are available as direct JSON-RPC methods and through MCP `tools/call`.

```json
{"jsonrpc":"2.0","id":1,"method":"accelerator.probe","params":{}}
{"jsonrpc":"2.0","id":2,"method":"accelerator.select","params":{"accelerator":"cpu","tile":256,"halo":16,"budget_ms":16.667}}
{"jsonrpc":"2.0","id":3,"method":"accelerator.bench","params":{"input":"/path/to/input.ppm","out":"/path/to/output","scale":2,"backend":"npu"}}
{"jsonrpc":"2.0","id":4,"method":"denoise_grain.process","params":{"width":2,"height":1,"rgba":"707070ff808080ff","mode":"remove"}}
```

`accelerator.probe` also accepts omitted parameters. `accelerator.select` saves the validated policy to the shared settings file before publishing it to the running server. A restart retains the policy. `accelerator.bench` accepts a request-scoped `backend` or `accelerator` selector, including a verified exact device ID; it does not save that selector or replace the current policy's probe counters. Supplying both keys is an error. The benchmark accepts any positive integer `scale` that fits the frame geometry and available memory and defaults to 2. It writes only the new frame in the requested output directory. A malformed frame, invalid configuration, or output collision fails that request without changing server readiness. `denoise_grain.process` takes and returns hexadecimal RGBA bytes in row order.

## Hardware verification

On a Windows ARM64 host with both verified GPU and NPU devices, use the prebuilt release binary from the cross-build under `bloat/`. Supply a real eight-bit P6 photograph and run from the repository root. This headless check uses 256-pixel scheduler tiles and exercises denoise (`scale 1`) and twofold upscale (`scale 2`) on each exact probe-derived device ID. Each benchmark writes into a fresh directory under `bloat/`. It does not claim execution on a host where the commands have not run.

```powershell
$app = '.\bloat\target\aarch64-pc-windows-msvc\release\disc-library.exe'
if (-not (Test-Path $app)) { throw "Prebuilt Windows ARM64 release binary is missing" }
$inventory = & $app --accel-probe | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Probe failed" }
$inventory.npu
$inventory.devices | Select-Object id,backend,name,available
$gpu = @($inventory.devices | Where-Object { $_.backend -eq 'gpu' -and $_.available }) | Select-Object -First 1
$npu = @($inventory.devices | Where-Object { $_.backend -eq 'npu' -and $_.available }) | Select-Object -First 1
if (-not $gpu -or -not $npu) { throw "Verified GPU and NPU are required for this check" }
foreach ($device in @($gpu, $npu)) {
    foreach ($scale in @(1, 2)) {
        $out = Join-Path '.\bloat' ([guid]::NewGuid().ToString())
        $r = & $app --accel-bench input.ppm --out $out --scale $scale --accel-tile 256 --backend $device.id | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for $($device.id), scale $scale" }
        $r | Select-Object requested,selected,backend,active_backend,device_tile_count,cpu_tile_count,npu_tiles,gpu_tiles,max_pixel_error,mse,psnr_db,within_tolerance,fallback_errors
        $r.device_operators
        if ($r.backend -ne $device.backend -or $r.device_tile_count -le 0 -or
            $(if ($device.backend -eq 'npu') { $r.npu_tiles } else { $r.gpu_tiles }) -le 0 -or
            $r.max_pixel_error -gt 1 -or -not $r.within_tolerance -or
            $r.device_operators.Count -ne $r.device_tile_count -or
            $r.tiles -ne ($r.device_tile_count + $r.cpu_tile_count) -or
            @($r.device_operators | Where-Object { $_.device_id -ne $device.id }).Count -ne 0) {
            throw "Device execution or output check failed for $($device.id), scale $scale"
        }
    }
}
```

Read the **benchmark** response to verify execution. Each tile represents one region of one colour plane. `device_tile_count` sums `npu_tiles`, `gpu_tiles` and `dsp_tiles`. Adding `cpu_tile_count` must give `tiles`. A positive device count establishes hardware work. For NPU proof require `npu_tiles > 0` as well, since the GPU can take over. `active_backend` identifies the actual route or `mixed`. A fresh probe reports `none` and zero frame tiles until a frame runs. In the same server process, a subsequent probe reports the last frame for the current selection. Changing the selection clears those counts.

To inspect the local server inventory, enable MCP in Connections, start `& $app --serve 18767`, pair a client to obtain its bearer token, then call `accelerator.probe` at `/mcp`. Inspect `devices` and, after a frame request in the same process, `device_operators`; `device_id`, `backend`, `operation`, and tile counts must agree. The server's `accelerator.bench` accepts a scoped `backend` value while `accelerator.select` persists a policy for later requests.

Inspect `requested`, `selected`, `backend`, per-device tile counts, and `fallback_errors` together. Device discovery alone does not prove execution. To verify a hardware route, select it, process a real frame, confirm that its device tile count is positive and the actual backend reports that route, then inspect the output frame. On a host without that route, the scheduler uses the deterministic CPU path and reports the fallback. `p95_tile_ms` is the measured NPU tile latency percentile; `p95_estimated_frame_ms` estimates a frame from that tile value; `p95_frame_elapsed_ms` is the measured complete frame percentile. The legacy `p95_ms` field aliases `p95_tile_ms`. These remain null until their respective measurements exist. No fixed device speed or availability is assumed.

The product CDSP module route may be selected explicitly with `dsp` or by `auto` when eligible. NPU HTP loads the verified installed CDSP transport library but does not open the product CDSP module. The [published FastRPC control header](https://android.googlesource.com/platform/external/fastrpc/+/refs/heads/sdk-release/inc/remote.h) assigns unsigned-module session control request **2**. Request **8** is associated with PD dump control in the header used for this integration, so it is not used as an unsigned-module request. A successful control request establishes only that the request was accepted; a real dispatch receipt and output are required to claim DSP execution.

## Photographic comparison

Set `QUALITY_PHOTO_PPM` to an eight-bit RGB photograph with a three-line P6 header, LF separators and even width. Run `cargo test --test quality -- --ignored --nocapture`. The test averages complete two-by-two blocks, reconstructs the original extent and reports RGB PSNR and global SSIM for the old filter, the bicubic weights with FP16 transfers, and full-precision bicubic. The FP16 calculation runs on the host and cannot establish device execution. Set `QUALITY_DEVICE` to `npu`, `gpu` or `dsp` to additionally run the binary, require that device for every tile, and measure its actual output against the photograph. The test compares each output sample to bicubic with one 8-bit level of quantization tolerance.
