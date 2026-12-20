# Frame accelerator

The accelerator accepts concatenated planar channels. A P6 PPM benchmark separates red, green, and blue into one three-channel scheduler call and writes a P6 `frame.ppm`. Scale 1 applies the denoise kernel; every larger positive integer multiplies both dimensions. Scales above 2 use the multicore CPU bicubic implementation. The benchmark checks arithmetic, addressability and the measured Standard memory budget before allocating the enlarged frame. The benchmark accepts an eight-bit P6 file with LF or CRLF header separators. The input must be a regular file. Output is created with no overwrite, so an existing `frame.ppm` causes an error and remains intact.

## Command line

```text
--accel-probe [--accelerator auto|npu|gpu|cpu|dsp]
--accel-bench INPUT.ppm --out DIRECTORY [--scale N] [--backend auto|npu|gpu|cpu|dsp]
--accelerator auto|npu|gpu|cpu|dsp
--accel-tile N
--accel-halo N
--accel-budget-ms MS
--upscale INPUT.rgb OUTPUT.rgb WxH OWxOH [--weights FILE] [--grain-mode off|remove|preserve|synthesize]
--denoise-grain INPUT.rgba OUTPUT.rgba WxH off|remove|preserve|synthesize
```

The Settings tab groups the device, tile size, halo and frame budget under Picture accelerator. Select a numeric value beside its steppers and type a replacement, such as 192 for the tile. Enter accepts the draft, Escape cancels it, and Apply validates and saves the choices for subsequent runs. Invalid saved policy values are reported with their keys and retained until explicitly corrected. Use `--settings-set accelerator_tile=192` to repair just that entry. The same settings are available through `--settings-get` and `--settings-set KEY=VALUE`. Grain handling uses the key `denoise_grain.mode` and defaults to `off`. The command-line grain override affects the current upscale only.

The file upscaler uses packed RGB bytes. A loaded model supplies its own convolution weights to the selected device. Windows GPU and NPU convolutions use FP16 tensors. Linux GPU and DSP convolutions use FP32 tensors. Bias, activation, channel rearrangement and residual addition run on the host. A device that cannot run a layer falls back to the same calibrated CPU precision used for local execution. If the loaded model cannot produce a frame, the software resampler takes over and the processing note records the failure. Model operator counts describe layer dispatches and are separate from benchmark tile counts.

Without model weights, exact twofold enlargement can use clamped Catmull–Rom bicubic interpolation on the device. The host benchmark keeps its original twofold reference filter. The regular software upscaler retains its own resampler. An explicitly supplied weight file must exist and be readable. Choosing a device alone never requests denoising. The standalone grain operation reads one packed RGBA frame, preserves alpha and writes a new file.

For the probe and benchmark, `--backend` is an alias for `--accelerator`. Supply only one. The selection and geometry flags work with the normal pipeline commands as well as the benchmark, and may precede the command. The benchmark defaults to scale 2. The default selection is `auto`, tile size is 256 pixels, halo is 16 pixels, and frame budget is 16.667 ms. Selection, tile size, halo, and budget can also come from the app settings (`accelerator`, `accelerator_tile`, `accelerator_halo`, `accelerator_budget_ms`). Command-line overrides apply to the current process.

Probe returns JSON with the requested and selected routes, availability and reason, adapter information, and active settings. Benchmark returns the actual backend, measured elapsed microseconds, tile count, output path, output dimensions, per-channel execution details, device tile counts, measured NPU p95 when available, and fallback errors. `backend` is `mixed` when execution routes differ. A CPU fallback is reported as CPU execution; a requested device is not reported as used merely because it was discovered.

## Device discovery

Windows x64 and ARM64 use DXCore adapter discovery, D3D12 compute and the system DirectML graph interface. A device must return correct denoise and bicubic samples before selection. The Windows DSP path additionally requires compatible hardware, its installed FastRPC driver and unsigned shell, and the product signal module. Linux uses the optional installed GPU driver interface (`libcuda.so.1`) with product-owned kernels. It requires no toolkit or separate compute runtime. Empty `CUDA_VISIBLE_DEVICES` disables that route. Linux has no NPU or DSP dispatch path here. Other targets use CPU processing.

On Windows, `adapter_diagnostics` separates PnP presence, DXCore hardware class and workload attributes, device creation, and failed graph readbacks. A PnP entry alone cannot earn a tile. The [DXCore hardware classes](https://learn.microsoft.com/windows/win32/dxcore/dxcore-adapter-attribute-guids) are independent of Direct3D support. The scan accepts a dedicated neural adapter or a recognized non-graphics neural identity with a compute or ML attribute. It checks IsHardware and tries the generic and core feature levels. The queue and command lists are compute lists. A failed spatial graph can use a signed 3×3 convolution on the same NPU with host phase interleaving. Neither path loads a separate ML runtime. [Driver support for graphs](https://blogs.windows.com/windowsdeveloper/2024/08/29/directml-expands-npu-support-to-copilot-pcs-and-webnn/) varies. The presence of HTP preparation, stub and user-mode driver files does not establish an application-facing graph API. This build uses DirectML for NPU work and counts CDSP work separately.

`devices` lists the backend, identity, availability, and dedicated and shared memory in bytes. Null means the capacity was unavailable. The server offers only available device IDs in its configuration schema. Each successful device tile adds a `device_operators` entry with the channel, tile, backend, operation, input dimensions and scale. `fallback_reason` explains selection or dispatch fallback. `fallback_errors` lists individual execution failures.

## Local JSON-RPC

Enable MCP in Connections before starting `--serve [PORT]`. The HTTP endpoint is `/mcp` and the default port is 18767. By default it binds loopback. Configured remote sharing uses a private overlay address. Use the pairing flow to obtain the server's bearer token. The server validates the HTTP host and authorization before dispatch. The following operations are available as direct JSON-RPC methods and through MCP `tools/call`.

```json
{"jsonrpc":"2.0","id":1,"method":"accelerator.probe","params":{}}
{"jsonrpc":"2.0","id":2,"method":"accelerator.select","params":{"accelerator":"cpu","tile":256,"halo":16,"budget_ms":16.667}}
{"jsonrpc":"2.0","id":3,"method":"accelerator.bench","params":{"input":"/path/to/input.ppm","out":"/path/to/output","scale":2}}
{"jsonrpc":"2.0","id":4,"method":"denoise_grain.process","params":{"width":2,"height":1,"rgba":"707070ff808080ff","mode":"remove"}}
```

`accelerator.bench` accepts one optional `backend` or `accelerator` string for just that request. It preserves the saved selection. `accelerator.probe` also accepts omitted parameters. `accelerator.select` saves the validated policy to the shared settings file before publishing it to the running server. A restart retains the policy. The benchmark accepts any positive integer `scale` that fits the frame geometry and available memory and defaults to 2. It writes only the new frame in the requested output directory. A malformed frame, invalid configuration, or output collision fails that request without changing server readiness. `denoise_grain.process` takes and returns hexadecimal RGBA bytes in row order.

## Hardware verification

On the Windows ARM64 host, use a developer console with the ARM64 toolchain and SDK libraries available. The following commands create an eight-bit P6 image and fresh output directories. Run from the repository root.

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
cargo build --release --target aarch64-pc-windows-msvc --bin disc-library
if ($LASTEXITCODE) { throw "Build failed" }
$app = ".\target\aarch64-pc-windows-msvc\release\disc-library.exe"
$root = Join-Path (Join-Path $PWD "bloat") ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Force $root | Out-Null
$picture = Join-Path $root "input.ppm"
[byte[]]$rgb = 0..12287 | ForEach-Object { ($_ * 71 + 19) % 256 }
[IO.File]::WriteAllBytes($picture, [Text.Encoding]::ASCII.GetBytes("P6`n64 64`n255`n") + $rgb)
& $app --accel-probe
& $app --accel-probe --accelerator dsp
foreach ($mode in "cpu","gpu","npu","dsp") {
    foreach ($scale in 1,2) {
        $out = Join-Path $root "$mode-$scale"
        $r = & $app --accel-bench $picture --backend $mode --out $out --scale $scale | ConvertFrom-Json
        if ($LASTEXITCODE) { throw "Benchmark failed" }
        $r | ConvertTo-Json -Depth 10
        if ($r.tiles -ne ($r.cpu_tiles + $r.npu_tiles + $r.gpu_tiles + $r.dsp_tiles) -or
            $r.device_operators.Count -ne $r.device_tile_count) { throw "Inconsistent counts" }
        if ($r."${mode}_tiles" -le 0) { Write-Warning "$mode execution unproven" }
        $actual = [IO.File]::ReadAllBytes($r.output)
        $expected = [IO.File]::ReadAllBytes((Join-Path $root "cpu-$scale\frame.ppm"))
        if ($actual.Length -ne $expected.Length) { throw "Frame length mismatch" }
        for ($i=0; $i -lt $actual.Length; $i++) {
            if ([Math]::Abs([int]$actual[$i] - [int]$expected[$i]) -gt 1) { throw "Pixel mismatch at $i" }
        }
    }
}
```

Each successful Windows device operator reports its `device`, `device_id`, `api` and benchmark `max_pixel_error`. The benchmark compares every published sample with the CPU calculation before crediting the tile. When the difference exceeds one eight-bit code value, the CPU result replaces the tile and the error is reported. Frame times include this comparison. The check uses the live input and requires no external reference file.

Read the **benchmark** response to verify execution. Each tile represents one region of one colour plane. `device_tile_count` sums `npu_tiles`, `gpu_tiles` and `dsp_tiles`. Adding `cpu_tile_count` must give `tiles`. A positive device count establishes hardware work. For NPU proof require `npu_tiles > 0` as well, since the GPU can take over. `active_backend` identifies the actual route or `mixed`. A fresh probe reports `none` and zero frame tiles until a frame runs. In the same server process, a subsequent probe reports the last frame for the current selection. Changing the selection clears those counts.

Inspect `requested`, `selected`, `backend`, per-device tile counts, and `fallback_errors` together. Device discovery alone does not prove execution. To verify a hardware route, select it, process a real frame, confirm that its device tile count is positive and the actual backend reports that route, then inspect the output frame. On a host without that route, the scheduler uses the deterministic CPU path and reports the fallback. `p95_tile_ms` is the measured NPU tile latency percentile; `p95_estimated_frame_ms` estimates a frame from that tile value; `p95_frame_elapsed_ms` is the measured complete frame percentile. The legacy `p95_ms` field aliases `p95_tile_ms`. These remain null until their respective measurements exist. No fixed device speed or availability is assumed.

The CDSP path is explicit (`dsp`); CPU, GPU, and NPU selection does not open it. The [published FastRPC control header](https://android.googlesource.com/platform/external/fastrpc/+/refs/heads/sdk-release/inc/remote.h) assigns unsigned-module session control request **2**. Request **8** is associated with PD dump control in the header used for this integration, so it is not used as an unsigned-module request. A successful control request establishes only that the request was accepted; a real dispatch receipt and output are required to claim DSP execution.

## Photographic comparison

Set `QUALITY_PHOTO_PPM` to an eight-bit RGB photograph with a three-line P6 header, LF separators and even width. Run `cargo test --test quality -- --ignored --nocapture`. The test averages complete two-by-two blocks, reconstructs the original extent and reports RGB PSNR and global SSIM for the old filter, the bicubic weights with FP16 transfers, and full-precision bicubic. The FP16 calculation runs on the host and cannot establish device execution. Set `QUALITY_DEVICE` to `npu`, `gpu` or `dsp` to additionally run the binary, require that device for every tile, and measure its actual output against the photograph. The test compares each output sample to bicubic with one 8-bit level of quantization tolerance.
