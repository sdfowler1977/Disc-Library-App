// Safe wrappers around `disc_os_ffi::simd` runtime-dispatched CPU SIMD kernels
// (Arm64 NEON, x86_64 AVX2/SSE2, deterministic scalar fallback). All unsafe
// intrinsics live exclusively inside `crates/disc-os-ffi/src/simd.rs`.

fn active_simd_isa() -> &'static str {
    disc_os_ffi::simd::active_simd_isa()
}

fn reduce_rgb8_band(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut RowAccum) {
    let mut r = disc_os_ffi::simd::Rgb8Reduction {
        squared: [acc.squared[0], acc.squared[1], acc.squared[2]],
        absolute: [acc.absolute[0], acc.absolute[1], acc.absolute[2]],
        peak: acc.peak,
        worst: acc.worst,
        changed: acc.changed,
    };
    disc_os_ffi::simd::reduce_rgb8_band(a, b, base_pixel, &mut r);
    for c in 0..3 {
        acc.squared[c] = r.squared[c];
        acc.absolute[c] = r.absolute[c];
    }
    acc.peak = r.peak;
    acc.worst = r.worst;
    acc.changed = r.changed;
}

fn rgb24_to_bgra_row(src_rgb: &[u8], dst_bgra: &mut [u8]) {
    disc_os_ffi::simd::rgb24_to_bgra_row(src_rgb, dst_bgra);
}

fn absdiff_bytes_row(a: &[u8], b: &[u8], dst: &mut [u8]) {
    disc_os_ffi::simd::absdiff_bytes_row(a, b, dst);
}

