//! Quality and restoration choices are independent. Do all cleanup on the
//! source pixel grid, before resizing, with the same settings across a shot.
use crate::{disc::R, media};
use std::path::Path;
pub use crate::restoration::*;
/// Encode a source into an MP4 file with the in-process pipeline.
///
/// The pictures are decoded, cleaned up, scaled and encoded to H.264 without
/// any external program being started. The finished file is read back and
/// checked before it is accepted.
pub fn encode(
    input: &Path,
    out: &Path,
    info: &media::Info,
    height: u32,
    q: Quality,
    detail: bool,
    progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    encode_with_upscale_mode(input, out, info, height, q, detail, None, progress)
}

/// Encode a source into an MP4 file with an optional explicit AI upscale mode
/// override (`fast`, `temporal_ai`, `deep_ai`, or `auto`).
pub fn encode_with_upscale_mode(
    input: &Path,
    out: &Path,
    info: &media::Info,
    height: u32,
    q: Quality,
    detail: bool,
    upscale_mode_override: Option<&str>,
    progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    encode_with_options(
        input,
        out,
        info,
        height,
        q,
        detail,
        upscale_mode_override,
        None,
        None,
        None,
        progress,
    )
}

/// Encode a source into an MP4 file with full explicit Premiere-ingest and
/// upscale options (rate-control mode including full-file 2-pass VBR, target
/// and peak bitrate, CRF/CQP/CBR/Lossless, All-Intra mezzanine, and CFR rate).
#[allow(clippy::too_many_arguments)]
pub fn encode_with_options(
    input: &Path,
    out: &Path,
    info: &media::Info,
    height: u32,
    q: Quality,
    detail: bool,
    upscale_mode_override: Option<&str>,
    bitrate_override_kbps: Option<u32>,
    encode_override: Option<crate::media_pipeline::VideoEncodeOverride>,
    frame_rate_override: Option<(u32, u32)>,
    mut progress: impl FnMut(f32) -> R<()>,
) -> R<String> {
    let (w, h) = media::target(info, height)?;
    let block = if q.cleanup() && info.size.0 >= 320 && info.size.1 >= 240 {
        crate::media_pipeline::calibrate_block(input)?
    } else {
        0
    };
    let mut cleanup = crate::media_pipeline::cleanup::Cleanup::from_settings(q.texture(), block);
    // No sharpening of noisy film, even when the detail pass is selected.
    if q.grain() {
        cleanup.sharpen = 0.0;
    }
    let extra = crate::overrides::load_extra_settings();
    let upscale_mode_cfg = upscale_mode_override
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| crate::overrides::resolve_upscale_mode(&extra).value);
    let upscaling = h > info.size.1 || w > info.size.0;
    let hw_workers = if upscaling
        && !upscale_mode_cfg.eq_ignore_ascii_case("fast")
        && !upscale_mode_cfg.eq_ignore_ascii_case("fast_sota")
    {
        crate::sr_engine::ModelBackend::parallel_workers()
    } else {
        Vec::new()
    };
    let resolved_tier =
        crate::temporal_vsr::resolve_effective_mode(&upscale_mode_cfg, &hw_workers);
    let weights = if upscaling && resolved_tier != crate::temporal_vsr::ResolvedUpscaleMode::Fast {
        crate::temporal_vsr::ProTuning::load_active()
            .weights_path
            .or_else(crate::planner::optional_model_weights)
    } else {
        None
    };
    let ai_backend = crate::overrides::resolve_upscale_ai_backend(&extra).value;
    let ai_denoise = crate::overrides::resolve_upscale_denoise(&extra).value;
    let ai_sharpen = crate::overrides::resolve_upscale_sharpen(&extra).value;
    let parallel_pool = match weights.as_deref() {
        Some(wp) => crate::upscale_rust::ParallelNeuralPool::try_open_with_mode(
            &ai_backend,
            Some(wp),
            ai_denoise,
            ai_sharpen,
            &upscale_mode_cfg,
        )
        .ok()
        .flatten(),
        None => None,
    };
    let mut neural_engine: Option<crate::upscale_rust::Engine> = None;
    let mut neural_plan: Option<crate::upscale_rust::Plan> = None;
    let mut neural_fn = |rgb: &[u8], sw: usize, sh: usize, tw: usize, th: usize| -> R<Vec<u8>> {
        let weights_path = weights
            .as_deref()
            .ok_or_else(|| "Built-in AI model weights are unavailable".to_string())?;
        let plan = crate::upscale_rust::Plan::validate(sw as u64, sh as u64, tw as u64, th as u64)?;
        if neural_plan != Some(plan) {
            neural_engine = Some(crate::upscale_rust::Engine::open(
                &ai_backend,
                Some(weights_path),
                plan,
                ai_denoise,
                ai_sharpen,
            )?);
            neural_plan = Some(plan);
        }
        neural_engine
            .as_mut()
            .ok_or_else(|| "The AI enhancement engine did not open".to_string())?
            .upscale_frame(rgb)
    };
    let use_neural_callback = parallel_pool.is_none() && weights.is_some();
    let use_neural = parallel_pool.is_some() || use_neural_callback;
    let target_bitrate = bitrate_override_kbps
        .filter(|&k| k > 0)
        .unwrap_or_else(|| q.kbps(h, false));
    let mut request = crate::media_pipeline::EncodeRequest {
        source: input,
        output: out,
        height,
        bitrate_kbps: target_bitrate,
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup,
        target: None,
        neural: if use_neural_callback {
            Some(&mut neural_fn)
        } else {
            None
        },
        deinterlace: None,
        resampler: if q.grain() {
            crate::media_pipeline::scale::Resampler::Bicubic
        } else {
            crate::media_pipeline::scale::Resampler::Lanczos
        },
        frame_rate: frame_rate_override,
        detail: (detail || (upscaling && resolved_tier == crate::temporal_vsr::ResolvedUpscaleMode::Fast))
            && !q.grain()
            && !use_neural,
        // The clean-up debands on the grid of the source and the scale
        // quantises the picture again at the size it is delivered at, so the
        // grainy film choice runs the delivery-size deband, grain and dither
        // over the picture the viewer sees.
        grain: q.grain().then(crate::grain_dither::Settings::default),
        audio_stream: None,
        audio_out: None,
        pad: None,
        encode_override,
        progress: &mut progress,
    };
    let pipeline_desc = match parallel_pool.as_ref() {
        Some(pool) => crate::media_pipeline::encode_with_neural_pool(&mut request, pool)?,
        None => crate::media_pipeline::encode(&mut request)?,
    };
    drop(request);
    drop(neural_fn);
    let pictures = check(out, info, w, h)?;
    let ai_suffix = if parallel_pool.is_some() || neural_engine.is_some() {
        "  ·  AI enhanced"
    } else {
        ""
    };
    let rc_suffix = if pipeline_desc.contains("2-pass VBR") {
        "  ·  2-pass VBR"
    } else if encode_override.is_some_and(|o| o.intraframe) {
        "  ·  All-Intra"
    } else {
        ""
    };
    Ok(format!(
        "{w} × {h}  ·  {}  ·  {} Mbps target  ·  Checked {pictures} frames{rc_suffix}{ai_suffix}  ·  in process",
        TEXTURE_LABELS[q.texture_id],
        target_bitrate as f32 / 1000.,
    ))
}

/// Read the finished file back and check that it holds what was asked for.
///
/// The number of pictures in the file is returned.
fn check(out: &Path, info: &media::Info, w: u32, h: u32) -> R<u64> {
    let tracks = crate::media_pipeline::mp4::read_tracks(out)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The encoded file has no video track")?;
    if video.codec != "avc1" {
        return Err("The encoded file does not hold H.264 video".into());
    }
    if video.width != w || video.height != h {
        return Err("Check video dimensions, tracks or runtime".into());
    }
    if video.sizes.is_empty() {
        return Err("The encoded file holds no pictures".into());
    }
    if let Some(audio) = tracks.iter().find(|t| !t.is_video()) {
        if !audio.is_ac3 && audio.codec != "mp4a" {
            return Err("The encoded file does not hold a supported soundtrack".into());
        }
    } else if info.audio > 0 {
        return Err("The encoded file has no audio track".into());
    }
    let ticks = (video.sizes.len() as u64 - 1) * u64::from(video.sample_delta) * 10_000_000
        / u64::from(video.timescale.max(1));
    if info.ticks > 0 && ticks.abs_diff(info.ticks) > 15_000_000 {
        return Err("Check video dimensions, tracks or runtime".into());
    }
    Ok(video.sizes.len() as u64)
}
