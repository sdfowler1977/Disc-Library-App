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

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn simd_rgb8_reduction_is_bit_exact_with_scalar_across_odd_and_wide_lengths() {
        for pixels in [1usize, 3, 7, 15, 16, 17, 31, 32, 33, 64, 129, 257] {
            let mut a = Vec::with_capacity(pixels * 3);
            let mut b = Vec::with_capacity(pixels * 3);
            for i in 0..pixels * 3 {
                a.push(((i * 37 + 11) % 256) as u8);
                b.push(((i * 53 + 7) % 256) as u8);
            }
            let mut scalar = disc_os_ffi::simd::Rgb8Reduction::default();
            let mut simd = RowAccum::default();
            disc_os_ffi::simd::reduce_rgb8_scalar(&a, &b, 100, &mut scalar);
            reduce_rgb8_band(&a, &b, 100, &mut simd);
            assert_eq!(&simd.squared[..3], &scalar.squared[..], "squared mismatch at pixels={pixels}");
            assert_eq!(&simd.absolute[..3], &scalar.absolute[..], "absolute mismatch at pixels={pixels}");
            assert_eq!(simd.peak, scalar.peak, "peak mismatch at pixels={pixels}");
            assert_eq!(simd.worst, scalar.worst, "worst mismatch at pixels={pixels}");
            assert_eq!(simd.changed, scalar.changed, "changed mismatch at pixels={pixels}");

            let mut bgra_simd = vec![0u8; pixels * 4];
            rgb24_to_bgra_row(&a, &mut bgra_simd);
            for x in 0..pixels {
                assert_eq!(bgra_simd[x * 4], a[x * 3 + 2]);
                assert_eq!(bgra_simd[x * 4 + 1], a[x * 3 + 1]);
                assert_eq!(bgra_simd[x * 4 + 2], a[x * 3]);
                assert_eq!(bgra_simd[x * 4 + 3], 255);
            }

            let mut diff_simd = vec![0u8; pixels * 3];
            absdiff_bytes_row(&a, &b, &mut diff_simd);
            for i in 0..pixels * 3 {
                assert_eq!(diff_simd[i], a[i].abs_diff(b[i]));
            }
        }
    }
}
