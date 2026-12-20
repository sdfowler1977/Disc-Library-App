#![no_std]

use core::panic::PanicInfo;

#[path = "../../src/compute/half.rs"]
mod half;

#[panic_handler]
fn panic(_: &PanicInfo<'_>) -> ! {
    loop {}
}

#[repr(C)]
pub struct Request {
    width: u32,
    height: u32,
    scale: u32,
    reserved: u32,
}

fn clamp(i: i64, len: usize) -> usize {
    i.max(0).min(len as i64 - 1) as usize
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn disc_signal_process(
    request: *const Request,
    input: *const u16,
    output: *mut u16,
) -> i32 {
    if request.is_null() || input.is_null() || output.is_null() {
        return -1;
    }
    let r = unsafe { &*request };
    let (w, h, s) = (r.width as usize, r.height as usize, r.scale as usize);
    if w == 0
        || h == 0
        || !matches!(s, 1 | 2)
        || r.reserved != 0
        || w.checked_mul(h)
            .and_then(|p| p.checked_mul(s * s))
            .is_none_or(|p| p > 0x3fff_ffff)
    {
        return -1;
    }
    for y in 0..h {
        for x in 0..w {
            for py in 0..s {
                for px in 0..s {
                    let mut sum = 0.0f32;
                    for ky in -1i64..=1 {
                        for kx in -1i64..=1 {
                            let wy = if s == 1 {
                                if ky == 0 { 6 } else { 1 }
                            } else if ky == 0 {
                                3
                            } else if (py == 0 && ky == -1) || (py == 1 && ky == 1) {
                                1
                            } else {
                                0
                            };
                            let wx = if s == 1 {
                                if kx == 0 { 6 } else { 1 }
                            } else if kx == 0 {
                                3
                            } else if (px == 0 && kx == -1) || (px == 1 && kx == 1) {
                                1
                            } else {
                                0
                            };
                            let iy = clamp(y as i64 + ky, h);
                            let ix = clamp(x as i64 + kx, w);
                            sum += half::from_f16(unsafe { *input.add(iy * w + ix) })
                                .clamp(0.0, 1.0)
                                * (wy * wx) as f32;
                        }
                    }
                    let result = sum * if s == 1 { 1.0 / 64.0 } else { 1.0 / 16.0 };
                    unsafe {
                        *output.add((y * s + py) * (w * s) + x * s + px) =
                            half::to_f16(result.clamp(0.0, 1.0));
                    }
                }
            }
        }
    }
    0
}

/// FP32 CHW input and OIHW 3x3 weights. The caller validates buffer lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn disc_signal_convolve(
    request: *const Request,
    input: *const f32,
    weights: *const f32,
    output: *mut f32,
) -> i32 {
    if request.is_null() || input.is_null() || weights.is_null() || output.is_null() {
        return -1;
    }
    let r = unsafe { &*request };
    let (w, h, ic, oc) = (r.width as usize, r.height as usize, r.scale as usize, r.reserved as usize);
    if w == 0 || h == 0 || ic == 0 || oc == 0 ||
        w.checked_mul(h).and_then(|n| n.checked_mul(ic)).and_then(|n| n.checked_mul(4)).is_none() ||
        w.checked_mul(h).and_then(|n| n.checked_mul(oc)).and_then(|n| n.checked_mul(4)).is_none() ||
        ic.checked_mul(oc).and_then(|n| n.checked_mul(9)).and_then(|n| n.checked_mul(4)).is_none() {
        return -1;
    }
    for o in 0..oc {
        for y in 0..h {
            for x in 0..w {
                let mut sum = 0.0f32;
                for i in 0..ic {
                    for ky in 0..3 {
                        let Some(iy) = y.checked_add(ky).and_then(|n| n.checked_sub(1)) else { continue };
                        if iy >= h { continue; }
                        for kx in 0..3 {
                            let Some(ix) = x.checked_add(kx).and_then(|n| n.checked_sub(1)) else { continue };
                            if ix >= w { continue; }
                            let p = unsafe { *input.add((i * h + iy) * w + ix) };
                            let k = unsafe { *weights.add(((o * ic + i) * 3 + ky) * 3 + kx) };
                            sum += p * k;
                        }
                    }
                }
                unsafe { *output.add((o * h + y) * w + x) = sum; }
            }
        }
    }
    0
}
