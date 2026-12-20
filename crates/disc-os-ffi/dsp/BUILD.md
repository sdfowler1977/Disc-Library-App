# Signal kernel build

`src/lib.rs` is a freestanding Rust Hexagon V73 arithmetic kernel. `signal.c`
is the minimal FastRPC and optional queue ABI shim. The ABI in `signal.h`
accepts a 16-byte request, row-major FP16 input, and row-major FP16 output.
Scale 1 applies the separable `[1, 6, 1] / 8` filter. Scale 2 applies
phase filters `[1, 3, 0] / 4` and `[0, 3, 1] / 4` on both axes, then writes
the four phases in depth-to-space order. Inputs are clamped at tile edges.
The output is clamped to `[0, 1]`. Error is `-1`; success is `0`.

Method four executes FP32 learned 3x3 convolution with scalar `0x04030100`.
The same 16-byte request carries width, height, input channels in `scale`,
and output channels in `reserved`. Buffers are CHW input, OIHW weights, and
CHW output. Convolution is cross correlation with zero padding, signed
accumulation, and no activation, bias, or clamping. The C shim validates
all buffer sizes before calling the Rust kernel.

Build the shared object offline with Rust, upstream LLVM Clang and the installed
LLVM linker:

```sh
build_dir=$(mktemp -d)
RUSTC_BOOTSTRAP=1 RUSTFLAGS='-C target-cpu=hexagonv73' \
  CUDA_VISIBLE_DEVICES="" nice -n 19 cargo build -Z build-std=core \
  --manifest-path crates/disc-os-ffi/dsp/Cargo.toml \
  --target hexagon-unknown-none-elf --release --offline \
  --target-dir "$build_dir/kernel"
clang --target=hexagon -mcpu=hexagonv73 -mhvx -mhvx-length=128b \
  -O2 -ffreestanding -fPIC -ffunction-sections -fdata-sections \
  -fvisibility=hidden -Wall -Wextra -Werror \
  -c crates/disc-os-ffi/dsp/signal.c -o "$build_dir/signal-hexagon.o"
"$(rustc --print sysroot)/lib/rustlib/x86_64-unknown-linux-gnu/bin/rust-lld" \
  -flavor gnu -shared --gc-sections --strip-all --exclude-libs ALL \
  -T crates/disc-os-ffi/dsp/sections.ld \
  -o crates/disc-os-ffi/dsp/disc_signal.so "$build_dir/signal-hexagon.o" \
  "$build_dir/kernel/hexagon-unknown-none-elf/release/libdisc_signal_kernel.a"
```

FastRPC method zero opens the module, method one closes it. Method two
executes the mapped-buffer kernel with scalar `0x02020100`: request, input
pixels, and output pixels. Method three optionally executes through a
device queue with scalar `0x03020100`: queue ID, input pixels, output pixels.
The host writes the 16-byte request message before invocation. The DSP reads
it with a one-second timeout and writes a four-byte signed completion status.
The queue functions are weak symbols so their absence leaves method two usable.

The repository contains the resulting `disc_signal.so`: an ELF32 Hexagon V73
shared object with only its skeleton entry point exported and no required library dependencies. Its optional queue
symbols are weak references. This is not
an installed FastRPC service. The host opens
`file:///disc_signal.so?disc_signal_skel_handle_invoke&_modver=1.0&_dom=cdsp`.
The Windows build stages the object beside the executable. The driver library
comes from the present compute device's package or the present FastRPC
service's device package. Its dependencies resolve beside that DLL or in
the system directory. The unsigned shell can be in the same package or
a matching CDSP extension package for the chip and architecture. During
each serialized session, the process sets `ADSP_LIBRARY_PATH` to the
product module and shell directories, then restores the previous value.

The probe requests unsigned module support for domain 3 and checks a real
impulse readback. The shell file alone does not establish firmware permission
to load the module. A rejected open reports the driver code and attempted
DLL and shell paths. The host uses ordinary synchronous FastRPC buffers
when explicit mappings are unavailable. Uncertain ownership after submission
retires DSP submissions instead of retrying that work. The benchmark's
twofold bicubic path uses method four on four shifted planes. Method two's
twofold linear filter is a different operation. See
[hardware verification](../../../docs/accelerator.md#hardware-verification)
for the execution checks. CPU tests and a matching ELF do not establish
device execution.

The Rust build uses the locally installed Rust source to compile `core` for
Hexagon. The C file is limited to the target's FastRPC ABI boundary.
