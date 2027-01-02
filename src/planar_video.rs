//! Packed picture samples shared by precision movie I/O and the playback viewport.
use crate::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};

/// FourCC tag for an uncompressed 16-bit planar YCbCr/monochrome mezzanine track.
pub fn yuv16_fourcc(chroma: ChromaSubsampling) -> [u8; 4] {
    match chroma {
        ChromaSubsampling::Yuv400 => *b"Y016",
        ChromaSubsampling::Yuv420 => *b"P016",
        ChromaSubsampling::Yuv422 => *b"Y216",
        ChromaSubsampling::Yuv444 => *b"Y416",
    }
}

/// Map a 16-bit planar YCbCr/monochrome FourCC (`Y016`, `P016`, `Y216`, `Y416`) to its chroma subsampling.
pub fn yuv16_chroma_for_fourcc(fourcc: &[u8]) -> Option<ChromaSubsampling> {
    match fourcc {
        b"Y016" | b"y016" | b"Y16 " | b"y16 " => Some(ChromaSubsampling::Yuv400),
        b"P016" | b"p016" => Some(ChromaSubsampling::Yuv420),
        b"Y216" | b"y216" => Some(ChromaSubsampling::Yuv422),
        b"Y416" | b"y416" => Some(ChromaSubsampling::Yuv444),
        _ => None,
    }
}

/// Pack a planar YCbCr picture into uncompressed 16-bit little-endian planar YUV
/// (`P016` for 4:2:0, `Y216` for 4:2:2, `Y416` for 4:4:4) with zero precision loss.
pub fn pack_yuv16(frame: &YuvPicture) -> Result<([u8; 4], Vec<u8>), String> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    if w == 0 || h == 0 {
        return Err("yuv16 requires nonzero width and height".into());
    }
    let converted;
    let src = if frame.bit_depth() == 16 {
        frame
    } else {
        converted = frame.convert(16, frame.chroma());
        &converted
    };
    let (cw_u, ch_u) = src.chroma_dimensions();
    let total_samples = w
        .checked_mul(h)
        .and_then(|luma| {
            (cw_u as usize)
                .checked_mul(ch_u as usize)?
                .checked_mul(2)?
                .checked_add(luma)
        })
        .ok_or("yuv16 frame size overflow")?;
    let mut out = Vec::with_capacity(total_samples * 2);
    for &v in src.y() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in src.cb() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for &v in src.cr() {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok((yuv16_fourcc(src.chroma()), out))
}

/// Unpack an uncompressed 16-bit little-endian planar YCbCr frame (`P016`, `Y216`,
/// or `Y416`) back into a 16-bit `YuvPicture`.
pub fn unpack_yuv16(
    data: &[u8],
    width: usize,
    height: usize,
    chroma: ChromaSubsampling,
    color: ColorMetadata,
) -> Result<YuvPicture, String> {
    if width == 0 || height == 0 {
        return Err("yuv16 requires nonzero width and height".into());
    }
    let (sub_w, sub_h) = match chroma {
        ChromaSubsampling::Yuv400 => (1usize, 1usize),
        ChromaSubsampling::Yuv420 => (2usize, 2usize),
        ChromaSubsampling::Yuv422 => (2usize, 1usize),
        ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    if width % sub_w != 0 || height % sub_h != 0 {
        return Err("yuv16 dimensions do not align with chroma subsampling".into());
    }
    let y_len = width.checked_mul(height).ok_or("yuv16 luma overflow")?;
    let c_len = if chroma == ChromaSubsampling::Yuv400 {
        0
    } else {
        (width / sub_w)
            .checked_mul(height / sub_h)
            .ok_or("yuv16 chroma overflow")?
    };
    let expected = y_len
        .checked_add(c_len.checked_mul(2).ok_or("yuv16 size overflow")?)
        .and_then(|n| n.checked_mul(2))
        .ok_or("yuv16 byte length overflow")?;
    if data.len() < expected {
        return Err(format!(
            "Truncated yuv16 frame ({} bytes, expected {expected})",
            data.len()
        ));
    }
    let y_end = y_len * 2;
    let cb_end = y_end + c_len * 2;
    let cr_end = cb_end + c_len * 2;
    let y: Vec<u16> = data[..y_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let cb: Vec<u16> = data[y_end..cb_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let cr: Vec<u16> = data[cb_end..cr_end]
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    YuvPicture::new(
        width as u32,
        height as u32,
        16,
        chroma,
        color,
        y,
        cb,
        cr,
        None,
    )
    .map_err(|e| e.to_string())
}
