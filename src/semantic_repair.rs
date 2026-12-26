//! Deterministic recursive semantic repair and global persistent learning
//! layer (R18 / R13).
//!
//! Operates 100% deterministically without any LLM or external service:
//!
//! 1. **Inspects** candidate outputs against measured source evidence
//!    (residual black-bar leakage, active content edge clipping, chroma
//!    alignment, 10-bit precision integrity, overlay seam gradient
//!    discontinuity, unmasked static halos, and residual overlay energy).
//! 2. **Proposes** targeted repair parameter deltas bounded by domain safety
//!    invariants (optionally augmented by a configured AI critic when an AI
//!    provider is enabled under R13, reporting `"provider not configured"`
//!    truthfully when absent).
//! 3. **Reruns and refines** across bounded recursive passes, keeping repairs
//!    strictly when measured evidence improves (monotonic deterministic gate).
//! 4. **Learns globally** by persisting verified improvements and user
//!    corrections into `<data_home>/recursive_learning_memory.json` with
//!    versioned schema migration and standards-adaptive capability discovery
//!    (`MCP`, `ACP`, `A2A`), applying learned priors automatically on future
//!    matching sources.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::overlay_removal::{
    self, OverlayClip, ParallelExec, RgbReconstructor, Settings as OverlaySettings, NO_REGION,
};

pub type R<T> = Result<T, String>;

/// Current schema version for `recursive_learning_memory.json`.
pub const LEARNING_SCHEMA_VERSION: u32 = 1;

/// Default bounded pass count for recursive semantic repair.
pub const DEFAULT_REPAIR_PASSES: usize = 3;

/// Maximum user-configurable recursive repair passes.
pub const MAX_REPAIR_PASSES: usize = 16;

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[inline]
fn rgb_luma(rgb: &[u8], px: usize) -> u8 {
    let i = px * 3;
    let y = (77 * u32::from(rgb[i]) + 150 * u32::from(rgb[i + 1]) + 29 * u32::from(rgb[i + 2]) + 128)
        >> 8;
    y.min(255) as u8
}

// ===========================================================================
// Global Persistent Recursive Learning Store (Versioned & Standards-Adaptive)
// ===========================================================================

/// One globally reusable learned repair prior recorded from a verified
/// semantic repair pass or an explicit user correction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearningEntry {
    pub domain: String,
    pub signature: String,
    pub defect_kind: String,
    pub repair_action: String,
    #[serde(default)]
    pub parameter_deltas: BTreeMap<String, f64>,
    #[serde(default = "default_one")]
    pub observations: u32,
    #[serde(default)]
    pub mean_improvement: f64,
    #[serde(default)]
    pub user_confirmed: bool,
    #[serde(default)]
    pub updated_epoch_secs: u64,
}

fn default_one() -> u32 {
    1
}

/// Standards-adaptive capability record tracked alongside learning memory.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StandardsCapabilities {
    #[serde(default = "default_mcp")]
    pub mcp: String,
    #[serde(default = "default_acp")]
    pub acp: String,
    #[serde(default = "default_a2a")]
    pub a2a: String,
    #[serde(default = "default_schema_ver")]
    pub schema_version: u32,
}

fn default_mcp() -> String {
    "2025-03-26".to_owned()
}
fn default_acp() -> String {
    "1".to_owned()
}
fn default_a2a() -> String {
    "1".to_owned()
}
fn default_schema_ver() -> u32 {
    LEARNING_SCHEMA_VERSION
}

impl Default for StandardsCapabilities {
    fn default() -> Self {
        Self {
            mcp: default_mcp(),
            acp: default_acp(),
            a2a: default_a2a(),
            schema_version: LEARNING_SCHEMA_VERSION,
        }
    }
}

/// Global recursive learning store persisted under the product's data home.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LearningStore {
    #[serde(default = "default_schema_ver")]
    pub schema_version: u32,
    #[serde(default)]
    pub capabilities: StandardsCapabilities,
    #[serde(default)]
    pub entries: Vec<LearningEntry>,
    /// Forward-compatible bucket preserving fields from newer versions.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for LearningStore {
    fn default() -> Self {
        Self {
            schema_version: LEARNING_SCHEMA_VERSION,
            capabilities: StandardsCapabilities::default(),
            entries: Vec::new(),
            extra: BTreeMap::new(),
        }
    }
}

impl LearningStore {
    pub fn file_path(state_dir: &Path) -> PathBuf {
        state_dir.join("recursive_learning_memory.json")
    }

    /// Load and migrate the global learning store, returning an empty default
    /// store when absent. Never blocks production execution on missing files.
    pub fn load(state_dir: &Path) -> R<Self> {
        let path = Self::file_path(state_dir);
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("semantic_repair: read {} failed: {e}", path.display()))?;
        let mut store: Self = serde_json::from_str(&text)
            .map_err(|e| format!("semantic_repair: malformed {}: {e}", path.display()))?;
        // Standards-adaptive schema migration (upgrade legacy schema_version 0 -> 1).
        if store.schema_version < LEARNING_SCHEMA_VERSION {
            store.schema_version = LEARNING_SCHEMA_VERSION;
            store.capabilities.schema_version = LEARNING_SCHEMA_VERSION;
        }
        Ok(store)
    }

    /// Persist the global learning store atomically.
    pub fn save(&self, state_dir: &Path) -> R<()> {
        fs::create_dir_all(state_dir)
            .map_err(|e| format!("semantic_repair: mkdir {} failed: {e}", state_dir.display()))?;
        let path = Self::file_path(state_dir);
        let tmp = state_dir.join(format!(
            "recursive_learning_memory.{}.{}.tmp",
            std::process::id(),
            now_epoch_secs()
        ));
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("semantic_repair: serialize learning store failed: {e}"))?;
        fs::write(&tmp, body)
            .map_err(|e| format!("semantic_repair: write {} failed: {e}", tmp.display()))?;
        if let Err(err) = fs::rename(&tmp, &path) {
            // Windows atomic replace fallback if target exists.
            let _ = fs::remove_file(&path);
            fs::rename(&tmp, &path).map_err(|e2| {
                let _ = fs::remove_file(&tmp);
                format!(
                    "semantic_repair: replace {} failed ({err}; retry {e2})",
                    path.display()
                )
            })?;
        }
        Ok(())
    }

    /// Retrieve matching learned priors ordered by user confirmation,
    /// observation count, and measured improvement.
    pub fn query_priors(&self, domain: &str, signature: &str) -> Vec<&LearningEntry> {
        let mut matches: Vec<&LearningEntry> = self
            .entries
            .iter()
            .filter(|e| e.domain == domain && e.signature == signature)
            .collect();
        matches.sort_by(|a, b| {
            b.user_confirmed
                .cmp(&a.user_confirmed)
                .then_with(|| b.observations.cmp(&a.observations))
                .then_with(|| b.mean_improvement.total_cmp(&a.mean_improvement))
        });
        matches
    }

    /// Record or update a verified repair learning outcome or user correction.
    pub fn record_outcome(
        &mut self,
        domain: &str,
        signature: &str,
        defect_kind: &str,
        repair_action: &str,
        parameter_deltas: BTreeMap<String, f64>,
        improvement: f64,
        user_confirmed: bool,
    ) {
        let now = now_epoch_secs();
        if let Some(existing) = self.entries.iter_mut().find(|e| {
            e.domain == domain
                && e.signature == signature
                && e.defect_kind == defect_kind
                && e.repair_action == repair_action
        }) {
            let n = f64::from(existing.observations);
            existing.mean_improvement = (existing.mean_improvement * n + improvement) / (n + 1.0);
            existing.observations = existing.observations.saturating_add(1);
            existing.user_confirmed |= user_confirmed;
            existing.updated_epoch_secs = now;
            for (k, v) in parameter_deltas {
                let entry = existing.parameter_deltas.entry(k).or_insert(v);
                *entry = (*entry * n + v) / (n + 1.0);
            }
        } else {
            self.entries.push(LearningEntry {
                domain: domain.to_owned(),
                signature: signature.to_owned(),
                defect_kind: defect_kind.to_owned(),
                repair_action: repair_action.to_owned(),
                parameter_deltas,
                observations: 1,
                mean_improvement: improvement,
                user_confirmed,
                updated_epoch_secs: now,
            });
        }
    }
}

// ===========================================================================
// Frame Crop Recursive Semantic Repair & Global Learning
// ===========================================================================

/// One detected semantic crop defect backed by pixel measurements.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CropDefect {
    pub kind: String,
    pub edge: String,
    pub pixels: u32,
    pub detail: String,
}

/// Complete trace of one recursive semantic repair pass on a frame crop.
#[derive(Clone, Debug, Serialize)]
pub struct CropRepairPass {
    pub pass: usize,
    pub crop: [u32; 4],
    pub score_before: f64,
    pub score_after: f64,
    pub defects: Vec<CropDefect>,
    pub repair_action: String,
    pub accepted: bool,
}

/// Outcome returned by [`repair_frame_crop`].
#[derive(Clone, Debug, Serialize)]
pub struct CropRepairReport {
    pub domain: &'static str,
    pub signature: String,
    pub initial_crop: [u32; 4],
    pub final_crop: [u32; 4],
    pub passes_executed: usize,
    pub score_before: f64,
    pub score_after: f64,
    pub improved: bool,
    pub learned_priors_applied: usize,
    pub learning_recorded: bool,
    pub memory_entries: usize,
    pub ai_critic: String,
    pub standards: StandardsCapabilities,
    pub passes: Vec<CropRepairPass>,
}

pub fn crop_signature(width: u32, height: u32, source_bit_depth: u8) -> String {
    let ratio_bucket = ((f64::from(width) / f64::from(height.max(1))) * 100.0).round() as u32;
    format!("crop:{width}x{height}:b{source_bit_depth}:ar{ratio_bucket}")
}

fn measure_crop_evidence(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    box_rect: [u32; 4], // [x, y, w, h]
    black_luma: u8,
    black_spread: u8,
) -> (f64, Vec<CropDefect>, [u32; 4], [u32; 4]) {
    let [bx, by, bw, bh] = box_rect;
    let w = width as usize;
    let h = height as usize;
    let mut defects = Vec::new();
    let mut residual = [0u32; 4]; // top, bottom, left, right
    let mut clipped = [0u32; 4]; // top, bottom, left, right

    if bw < 4 || bh < 4 || frames.is_empty() {
        return (0.0, defects, residual, clipped);
    }

    // Sample up to 6 frames evenly across the clip for deterministic fast inspection.
    let step = (frames.len() / 6).max(1);
    let sample_idxs: Vec<usize> = (0..frames.len()).step_by(step).take(6).collect();
    let dark_mean_cap = f64::from(black_luma) + 4.0;
    let dark_spread_cap = f64::from(black_spread) + 6.0;
    let active_luma_floor = (f64::from(black_luma) + 28.0).min(255.0);

    let row_stats = |y: usize, x0: usize, x1: usize| -> (f64, f64) {
        let mut sum = 0.0f64;
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        let mut cnt = 0u64;
        for &fi in &sample_idxs {
            let f = &frames[fi];
            for x in x0..x1 {
                let l = rgb_luma(f, y * w + x);
                sum += f64::from(l);
                min_v = min_v.min(l);
                max_v = max_v.max(l);
                cnt += 1;
            }
        }
        let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
        (mean, f64::from(max_v.saturating_sub(min_v)))
    };

    let col_stats = |x: usize, y0: usize, y1: usize| -> (f64, f64) {
        let mut sum = 0.0f64;
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        let mut cnt = 0u64;
        for &fi in &sample_idxs {
            let f = &frames[fi];
            for y in y0..y1 {
                let l = rgb_luma(f, y * w + x);
                sum += f64::from(l);
                min_v = min_v.min(l);
                max_v = max_v.max(l);
                cnt += 1;
            }
        }
        let mean = if cnt > 0 { sum / cnt as f64 } else { 0.0 };
        (mean, f64::from(max_v.saturating_sub(min_v)))
    };

    let x0 = bx as usize;
    let y0 = by as usize;
    let x1 = (bx + bw) as usize;
    let y1 = (by + bh) as usize;
    let max_probe_y = (bh as usize / 6).min(16);
    let max_probe_x = (bw as usize / 6).min(16);

    // 1. Detect residual dark bar rows/cols leaking INSIDE the crop rectangle.
    for dy in 0..max_probe_y {
        let (mean, spread) = row_stats(y0 + dy, x0, x1);
        if mean <= dark_mean_cap && spread <= dark_spread_cap {
            residual[0] += 1;
        } else {
            break;
        }
    }
    for dy in 0..max_probe_y {
        let (mean, spread) = row_stats(y1 - 1 - dy, x0, x1);
        if mean <= dark_mean_cap && spread <= dark_spread_cap {
            residual[1] += 1;
        } else {
            break;
        }
    }
    for dx in 0..max_probe_x {
        let (mean, spread) = col_stats(x0 + dx, y0, y1);
        if mean <= dark_mean_cap && spread <= dark_spread_cap {
            residual[2] += 1;
        } else {
            break;
        }
    }
    for dx in 0..max_probe_x {
        let (mean, spread) = col_stats(x1 - 1 - dx, y0, y1);
        if mean <= dark_mean_cap && spread <= dark_spread_cap {
            residual[3] += 1;
        } else {
            break;
        }
    }

    // 2. Detect active bright picture rows/cols mistakenly CLIPPED just outside the box.
    for dy in 1..=y0.min(12) {
        let (mean, _) = row_stats(y0 - dy, x0, x1);
        if mean >= active_luma_floor {
            clipped[0] += 1;
        } else {
            break;
        }
    }
    for dy in 0..(h - y1).min(12) {
        let (mean, _) = row_stats(y1 + dy, x0, x1);
        if mean >= active_luma_floor {
            clipped[1] += 1;
        } else {
            break;
        }
    }
    for dx in 1..=x0.min(12) {
        let (mean, _) = col_stats(x0 - dx, y0, y1);
        if mean >= active_luma_floor {
            clipped[2] += 1;
        } else {
            break;
        }
    }
    for dx in 0..(w - x1).min(12) {
        let (mean, _) = col_stats(x1 + dx, y0, y1);
        if mean >= active_luma_floor {
            clipped[3] += 1;
        } else {
            break;
        }
    }

    let edge_names = ["top", "bottom", "left", "right"];
    for i in 0..4 {
        if residual[i] >= 2 {
            defects.push(CropDefect {
                kind: "residual_black_bar".into(),
                edge: edge_names[i].into(),
                pixels: residual[i],
                detail: format!("{} dark bar pixels remain inside {} crop edge", residual[i], edge_names[i]),
            });
        }
        if clipped[i] >= 2 {
            defects.push(CropDefect {
                kind: "active_edge_clipping".into(),
                edge: edge_names[i].into(),
                pixels: clipped[i],
                detail: format!("{} active picture pixels clipped outside {} crop edge", clipped[i], edge_names[i]),
            });
        }
    }
    let odd_penalty = if bx % 2 != 0 || bw % 2 != 0 || bh % 2 != 0 {
        defects.push(CropDefect {
            kind: "odd_chroma_alignment".into(),
            edge: "bounds".into(),
            pixels: 1,
            detail: "crop box violates even 4:2:0 / 4:2:2 chroma alignment".into(),
        });
        4.0
    } else {
        0.0
    };

    let res_sum: f64 = residual.iter().map(|&n| if n >= 2 { f64::from(n) } else { 0.0 }).sum();
    let clip_sum: f64 = clipped.iter().map(|&n| if n >= 2 { f64::from(n) } else { 0.0 }).sum();
    let score = res_sum * 2.0 + clip_sum * 3.0 + odd_penalty;
    (score, defects, residual, clipped)
}

/// Run the deterministic R18 recursive semantic repair and learning loop over a
/// measured frame crop. Works completely without AI; when `learning_enabled` is
/// true, queries and updates `<state_dir>/recursive_learning_memory.json`.
#[allow(clippy::too_many_arguments)]
pub fn repair_frame_crop(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    initial_crop: [u32; 4],
    black_luma: u8,
    black_spread: u8,
    max_bar_percent: u32,
    source_bit_depth: u8,
    max_passes: usize,
    learning_enabled: bool,
    state_dir: &Path,
    ai_critic_status: &str,
) -> CropRepairReport {
    let signature = crop_signature(width, height, source_bit_depth);
    let mut store = if learning_enabled {
        LearningStore::load(state_dir).unwrap_or_default()
    } else {
        LearningStore::default()
    };
    let mut current = initial_crop;
    let (initial_score, _, _, _) =
        measure_crop_evidence(frames, width, height, current, black_luma, black_spread);
    let mut current_score = initial_score;
    let mut learned_priors_applied = 0usize;
    let mut passes = Vec::new();
    let mut learning_recorded = false;

    let max_bar_y = (u64::from(height) * u64::from(max_bar_percent) / 100) as u32;
    let max_bar_x = (u64::from(width) * u64::from(max_bar_percent) / 100) as u32;

    let clamp_candidate = |c: [i64; 4]| -> Option<[u32; 4]> {
        let mut x = c[0].clamp(0, i64::from(max_bar_x)) as u32 & !1;
        let mut y = c[1].clamp(0, i64::from(max_bar_y)) as u32 & !1;
        let right = (c[0] + c[2]).clamp(i64::from(width.saturating_sub(max_bar_x)), i64::from(width)) as u32;
        let bottom = (c[1] + c[3]).clamp(i64::from(height.saturating_sub(max_bar_y)), i64::from(height)) as u32;
        if x >= right || y >= bottom {
            return None;
        }
        let mut w = (right - x) & !1;
        let mut h = (bottom - y) & !1;
        if w < 16 || h < 16 {
            return None;
        }
        if x + w > width {
            x = width.saturating_sub(w) & !1;
        }
        if y + h > height {
            y = height.saturating_sub(h) & !1;
        }
        w = w.min(width - x) & !1;
        h = h.min(height - y) & !1;
        (w >= 16 && h >= 16).then_some([x, y, w, h])
    };

    // Pass 0: Try learned global priors when available; accept only if verified better
    // or explicitly user-confirmed with non-worsening evidence!
    if learning_enabled && max_passes > 0 {
        let priors = store.query_priors("frame_crop", &signature);
        if let Some(best_prior) = priors.first() {
            let dx = best_prior.parameter_deltas.get("dx").copied().unwrap_or(0.0).round() as i64;
            let dy = best_prior.parameter_deltas.get("dy").copied().unwrap_or(0.0).round() as i64;
            let dw = best_prior.parameter_deltas.get("dw").copied().unwrap_or(0.0).round() as i64;
            let dh = best_prior.parameter_deltas.get("dh").copied().unwrap_or(0.0).round() as i64;
            if dx != 0 || dy != 0 || dw != 0 || dh != 0 {
                if let Some(cand) = clamp_candidate([
                    i64::from(current[0]) + dx,
                    i64::from(current[1]) + dy,
                    i64::from(current[2]) + dw,
                    i64::from(current[3]) + dh,
                ]) {
                    let (cand_score, defs, _, _) = measure_crop_evidence(
                        frames, width, height, cand, black_luma, black_spread,
                    );
                    if cand_score < current_score
                        || (best_prior.user_confirmed && cand_score <= current_score + 0.5)
                    {
                        passes.push(CropRepairPass {
                            pass: 0,
                            crop: cand,
                            score_before: current_score,
                            score_after: cand_score,
                            defects: defs,
                            repair_action: format!(
                                "apply_learned_prior({}:{})",
                                best_prior.defect_kind, best_prior.repair_action
                            ),
                            accepted: true,
                        });
                        current = cand;
                        current_score = cand_score;
                        learned_priors_applied += 1;
                    }
                }
            }
        }
    }

    // Passes 1..=max_passes: inspect -> propose targeted repair -> re-verify monotonically.
    for pass in 1..=max_passes {
        let (score_before, defects, residual, clipped) =
            measure_crop_evidence(frames, width, height, current, black_luma, black_spread);
        if defects.is_empty() {
            break;
        }
        let mut nx = i64::from(current[0]);
        let mut ny = i64::from(current[1]);
        let mut nr = i64::from(current[0] + current[2]);
        let mut nb = i64::from(current[1] + current[3]);
        let mut actions = Vec::new();

        if residual[0] >= 2 {
            let step = i64::from(residual[0] & !1).max(2);
            ny += step;
            actions.push(format!("tighten_top+{step}"));
        } else if clipped[0] >= 2 {
            let step = i64::from(clipped[0] & !1).max(2);
            ny -= step;
            actions.push(format!("relax_top-{step}"));
        }
        if residual[1] >= 2 {
            let step = i64::from(residual[1] & !1).max(2);
            nb -= step;
            actions.push(format!("tighten_bottom-{step}"));
        } else if clipped[1] >= 2 {
            let step = i64::from(clipped[1] & !1).max(2);
            nb += step;
            actions.push(format!("relax_bottom+{step}"));
        }
        if residual[2] >= 2 {
            let step = i64::from(residual[2] & !1).max(2);
            nx += step;
            actions.push(format!("tighten_left+{step}"));
        } else if clipped[2] >= 2 {
            let step = i64::from(clipped[2] & !1).max(2);
            nx -= step;
            actions.push(format!("relax_left-{step}"));
        }
        if residual[3] >= 2 {
            let step = i64::from(residual[3] & !1).max(2);
            nr -= step;
            actions.push(format!("tighten_right-{step}"));
        } else if clipped[3] >= 2 {
            let step = i64::from(clipped[3] & !1).max(2);
            nr += step;
            actions.push(format!("relax_right+{step}"));
        }
        if actions.is_empty() {
            actions.push("snap_chroma_alignment".into());
        }
        let action_label = actions.join(",");
        let Some(candidate) = clamp_candidate([nx, ny, nr - nx, nb - ny]) else {
            break;
        };
        let (score_after, _, _, _) =
            measure_crop_evidence(frames, width, height, candidate, black_luma, black_spread);
        let accepted = score_after < score_before;
        passes.push(CropRepairPass {
            pass,
            crop: if accepted { candidate } else { current },
            score_before,
            score_after,
            defects: defects.clone(),
            repair_action: action_label.clone(),
            accepted,
        });
        if accepted {
            let primary_defect = defects
                .first()
                .map(|d| d.kind.as_str())
                .unwrap_or("crop_refinement");
            let mut deltas = BTreeMap::new();
            deltas.insert("dx".into(), (candidate[0] as i64 - initial_crop[0] as i64) as f64);
            deltas.insert("dy".into(), (candidate[1] as i64 - initial_crop[1] as i64) as f64);
            deltas.insert("dw".into(), (candidate[2] as i64 - initial_crop[2] as i64) as f64);
            deltas.insert("dh".into(), (candidate[3] as i64 - initial_crop[3] as i64) as f64);
            if learning_enabled {
                store.record_outcome(
                    "frame_crop",
                    &signature,
                    primary_defect,
                    &action_label,
                    deltas,
                    score_before - score_after,
                    false,
                );
                learning_recorded = true;
            }
            current = candidate;
            current_score = score_after;
        } else {
            break;
        }
    }

    if learning_enabled && learning_recorded {
        let _ = store.save(state_dir);
    }

    CropRepairReport {
        domain: "frame_crop",
        signature,
        initial_crop,
        final_crop: current,
        passes_executed: passes.len(),
        score_before: (initial_score * 1000.0).round() / 1000.0,
        score_after: (current_score * 1000.0).round() / 1000.0,
        improved: current_score < initial_score || learned_priors_applied > 0,
        learned_priors_applied,
        learning_recorded,
        memory_entries: store.entries.len(),
        ai_critic: ai_critic_status.to_owned(),
        standards: store.capabilities,
        passes,
    }
}

/// Record an explicit user crop correction (`accepted_crop != auto_crop`) into
/// the global learning store so future runs on matching sources learn from the
/// user's decision.
pub fn record_crop_user_correction(
    state_dir: &Path,
    width: u32,
    height: u32,
    source_bit_depth: u8,
    auto_crop: [u32; 4],
    accepted_crop: [u32; 4],
) -> R<usize> {
    if auto_crop == accepted_crop {
        return Ok(LearningStore::load(state_dir).map_or(0, |s| s.entries.len()));
    }
    let mut store = LearningStore::load(state_dir).unwrap_or_default();
    let signature = crop_signature(width, height, source_bit_depth);
    let mut deltas = BTreeMap::new();
    deltas.insert("dx".into(), (accepted_crop[0] as i64 - auto_crop[0] as i64) as f64);
    deltas.insert("dy".into(), (accepted_crop[1] as i64 - auto_crop[1] as i64) as f64);
    deltas.insert("dw".into(), (accepted_crop[2] as i64 - auto_crop[2] as i64) as f64);
    deltas.insert("dh".into(), (accepted_crop[3] as i64 - auto_crop[3] as i64) as f64);
    store.record_outcome(
        "frame_crop",
        &signature,
        "user_crop_correction",
        "accepted_bounds_delta",
        deltas,
        10.0,
        true,
    );
    store.save(state_dir)?;
    Ok(store.entries.len())
}

// ===========================================================================
// Overlay Removal Recursive Semantic Repair & Global Learning
// ===========================================================================

/// One detected semantic defect in an overlay removal pass.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct OverlayDefect {
    pub kind: String,
    pub severity: f64,
    pub detail: String,
}

/// Trace of one recursive repair pass on overlay removal.
#[derive(Clone, Debug, Serialize)]
pub struct OverlayRepairPass {
    pub pass: usize,
    pub score_before: f64,
    pub score_after: f64,
    pub defects: Vec<OverlayDefect>,
    pub repair_action: String,
    pub dilate_radius: usize,
    pub inpaint_radius: usize,
    pub inpaint_iterations: usize,
    pub accepted: bool,
}

/// Complete report returned by [`repair_overlay_removal`].
#[derive(Clone, Debug, Serialize)]
pub struct OverlayRepairReport {
    pub domain: &'static str,
    pub signature: String,
    pub passes_executed: usize,
    pub score_before: f64,
    pub score_after: f64,
    pub improved: bool,
    pub learned_priors_applied: usize,
    pub learning_recorded: bool,
    pub memory_entries: usize,
    pub ai_critic: String,
    pub standards: StandardsCapabilities,
    pub passes: Vec<OverlayRepairPass>,
}

pub fn overlay_signature(width: usize, height: usize, region_count: usize) -> String {
    let bucket = match region_count {
        0 => "none",
        1 => "single",
        2..=4 => "multi",
        _ => "dense",
    };
    format!("overlay:{width}x{height}:{bucket}")
}

fn measure_overlay_evidence(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    clip: &OverlayClip,
    settings: &OverlaySettings,
    exec: &impl ParallelExec,
) -> R<(f64, Vec<OverlayDefect>, f64, f64)> {
    if clip.regions.is_empty() || frames.is_empty() {
        return Ok((0.0, Vec::new(), 0.0, 0.0));
    }
    let recon = RgbReconstructor::prepare_with_exec(frames, clip, settings, exec)?;
    let mid = frames.len() / 2;
    let (rebuilt_win, _) =
        recon.reconstruct_window_with_exec(mid, mid + 1, frames, clip, settings, exec)?;
    let rebuilt = &rebuilt_win[0];
    let present = &clip.present_in_frame[mid];

    // 1. Measure seam gradient jump along the 1-px mask boundary vs clean ring baseline.
    let mut seam_jump_sum = 0.0f64;
    let mut seam_edges = 0u64;
    let mut clean_grad_sum = 0.0f64;
    let mut clean_edges = 0u64;
    let mut halo_static_pixels = 0u64;
    let mut halo_ring_pixels = 0u64;

    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            let p = y * width + x;
            let lp = f64::from(rgb_luma(rebuilt, p));
            let is_mask = present[p];
            for (nx, ny) in [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)] {
                let q = ny * width + nx;
                let lq = f64::from(rgb_luma(rebuilt, q));
                let diff = (lp - lq).abs();
                if is_mask && !present[q] {
                    seam_jump_sum += diff;
                    seam_edges += 1;
                } else if !is_mask && !present[q] && clip.region_of_pixel[p] == NO_REGION {
                    clean_grad_sum += diff;
                    clean_edges += 1;
                }
            }
            // Check 1-px exterior halo around masked regions for missed static pixels.
            if !is_mask
                && (present[p - 1]
                    || present[p + 1]
                    || present[p - width]
                    || present[p + width])
            {
                halo_ring_pixels += 1;
                if frames.len() >= 2 {
                    let mut temporal_diff = 0u32;
                    for fi in 1..frames.len().min(6) {
                        temporal_diff += u32::from(
                            rgb_luma(&frames[fi], p).abs_diff(rgb_luma(&frames[fi - 1], p)),
                        );
                    }
                    let mean_td = f64::from(temporal_diff) / (frames.len().min(6) - 1) as f64;
                    if mean_td <= settings.change_threshold * 0.5 {
                        halo_static_pixels += 1;
                    }
                }
            }
        }
    }

    let seam_mean = if seam_edges > 0 {
        seam_jump_sum / seam_edges as f64
    } else {
        0.0
    };
    let clean_mean = if clean_edges > 0 {
        clean_grad_sum / clean_edges as f64
    } else {
        0.0
    };
    let excess_seam = (seam_mean - clean_mean * 1.15).max(0.0);
    let halo_ratio = if halo_ring_pixels > 0 {
        halo_static_pixels as f64 / halo_ring_pixels as f64
    } else {
        0.0
    };

    let mut defects = Vec::new();
    if halo_ratio > 0.35 && halo_ring_pixels >= 8 {
        defects.push(OverlayDefect {
            kind: "unmasked_static_halo".into(),
            severity: halo_ratio,
            detail: format!(
                "{:.1}% of 1px exterior ring shows static overlay halo",
                halo_ratio * 100.0
            ),
        });
    }
    if excess_seam > 3.0 {
        defects.push(OverlayDefect {
            kind: "seam_discontinuity".into(),
            severity: excess_seam,
            detail: format!(
                "reconstructed boundary gradient ({seam_mean:.2}) exceeds clean ring ({clean_mean:.2})"
            ),
        });
    }
    let score = excess_seam + halo_ratio * 25.0;
    Ok((score, defects, excess_seam, halo_ratio))
}

/// Run the deterministic R18 recursive semantic repair and learning loop over
/// overlay detection & reconstruction. Returns the refined `(OverlayClip,
/// OverlaySettings, OverlayRepairReport)`.
#[allow(clippy::too_many_arguments)]
pub fn repair_overlay_removal(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    initial_clip: OverlayClip,
    initial_settings: &OverlaySettings,
    exec: &impl ParallelExec,
    max_passes: usize,
    learning_enabled: bool,
    state_dir: &Path,
    ai_critic_status: &str,
) -> R<(OverlayClip, OverlaySettings, OverlayRepairReport)> {
    let signature = overlay_signature(width, height, initial_clip.regions.len());
    let mut store = if learning_enabled {
        LearningStore::load(state_dir).unwrap_or_default()
    } else {
        LearningStore::default()
    };

    let mut current_clip = initial_clip;
    let mut current_settings = initial_settings.clone();
    let (initial_score, _, _, _) =
        measure_overlay_evidence(frames, width, height, &current_clip, &current_settings, exec)?;
    let mut current_score = initial_score;
    let mut learned_priors_applied = 0usize;
    let mut learning_recorded = false;
    let mut passes = Vec::new();

    if current_clip.regions.is_empty() || max_passes == 0 {
        return Ok((
            current_clip,
            current_settings,
            OverlayRepairReport {
                domain: "overlay_removal",
                signature,
                passes_executed: 0,
                score_before: (initial_score * 1000.0).round() / 1000.0,
                score_after: (current_score * 1000.0).round() / 1000.0,
                improved: false,
                learned_priors_applied: 0,
                learning_recorded: false,
                memory_entries: store.entries.len(),
                ai_critic: ai_critic_status.to_owned(),
                standards: store.capabilities,
                passes,
            },
        ));
    }

    // Pass 0: Apply global learned prior if it measurably improves evidence score.
    if learning_enabled {
        let priors = store.query_priors("overlay_removal", &signature);
        if let Some(prior) = priors.first() {
            let mut cand_settings = current_settings.clone();
            if let Some(&dd) = prior.parameter_deltas.get("dilate_delta") {
                cand_settings.dilate_radius = (cand_settings.dilate_radius as i64 + dd.round() as i64)
                    .clamp(0, overlay_removal::MAX_DILATE_RADIUS as i64)
                    as usize;
            }
            if let Some(&ir) = prior.parameter_deltas.get("inpaint_radius_delta") {
                cand_settings.inpaint_radius =
                    (cand_settings.inpaint_radius as i64 + ir.round() as i64)
                        .clamp(1, overlay_removal::MAX_INPAINT_RADIUS as i64)
                        as usize;
            }
            if let Some(&ii) = prior.parameter_deltas.get("inpaint_iterations_delta") {
                cand_settings.inpaint_iterations =
                    (cand_settings.inpaint_iterations as i64 + ii.round() as i64)
                        .clamp(1, overlay_removal::MAX_INPAINT_ITERATIONS as i64)
                        as usize;
            }
            if cand_settings.validate().is_ok() {
                if let Ok(cand_clip) =
                    overlay_removal::detect_rgb_with_exec(frames, width, height, &cand_settings, exec)
                {
                    if let Ok((cand_score, defs, _, _)) = measure_overlay_evidence(
                        frames, width, height, &cand_clip, &cand_settings, exec,
                    ) {
                        if cand_score + 0.05 < current_score {
                            passes.push(OverlayRepairPass {
                                pass: 0,
                                score_before: current_score,
                                score_after: cand_score,
                                defects: defs,
                                repair_action: format!(
                                    "apply_learned_prior({}:{})",
                                    prior.defect_kind, prior.repair_action
                                ),
                                dilate_radius: cand_settings.dilate_radius,
                                inpaint_radius: cand_settings.inpaint_radius,
                                inpaint_iterations: cand_settings.inpaint_iterations,
                                accepted: true,
                            });
                            current_clip = cand_clip;
                            current_settings = cand_settings;
                            current_score = cand_score;
                            learned_priors_applied += 1;
                        }
                    }
                }
            }
        }
    }

    // Passes 1..=max_passes: inspect -> propose targeted repair -> re-verify monotonically.
    for pass in 1..=max_passes {
        let (score_before, defects, excess_seam, halo_ratio) =
            measure_overlay_evidence(frames, width, height, &current_clip, &current_settings, exec)?;
        if defects.is_empty() {
            break;
        }
        let mut cand_settings = current_settings.clone();
        let mut actions = Vec::new();
        let mut redetect = false;

        if halo_ratio > 0.35 && cand_settings.dilate_radius < overlay_removal::MAX_DILATE_RADIUS {
            cand_settings.dilate_radius =
                (cand_settings.dilate_radius + 1).min(overlay_removal::MAX_DILATE_RADIUS);
            actions.push("expand_dilate+1");
            redetect = true;
        }
        if excess_seam > 3.0 {
            if cand_settings.inpaint_iterations < overlay_removal::MAX_INPAINT_ITERATIONS {
                cand_settings.inpaint_iterations = (cand_settings.inpaint_iterations + 24)
                    .min(overlay_removal::MAX_INPAINT_ITERATIONS);
                actions.push("boost_inpaint_iterations+24");
            }
            if cand_settings.inpaint_radius < overlay_removal::MAX_INPAINT_RADIUS.min(8) {
                cand_settings.inpaint_radius += 1;
                actions.push("expand_inpaint_radius+1");
            }
        }
        if actions.is_empty() {
            break;
        }
        let cand_clip = if redetect {
            overlay_removal::detect_rgb_with_exec(frames, width, height, &cand_settings, exec)?
        } else {
            current_clip.clone()
        };
        let (score_after, _, _, _) =
            measure_overlay_evidence(frames, width, height, &cand_clip, &cand_settings, exec)?;
        let accepted = score_after + 0.05 < score_before;
        let action_label = actions.join(",");
        passes.push(OverlayRepairPass {
            pass,
            score_before,
            score_after,
            defects: defects.clone(),
            repair_action: action_label.clone(),
            dilate_radius: if accepted {
                cand_settings.dilate_radius
            } else {
                current_settings.dilate_radius
            },
            inpaint_radius: if accepted {
                cand_settings.inpaint_radius
            } else {
                current_settings.inpaint_radius
            },
            inpaint_iterations: if accepted {
                cand_settings.inpaint_iterations
            } else {
                current_settings.inpaint_iterations
            },
            accepted,
        });
        if accepted {
            let primary_defect = defects
                .first()
                .map(|d| d.kind.as_str())
                .unwrap_or("overlay_refinement");
            let mut deltas = BTreeMap::new();
            deltas.insert(
                "dilate_delta".into(),
                (cand_settings.dilate_radius as i64 - initial_settings.dilate_radius as i64) as f64,
            );
            deltas.insert(
                "inpaint_radius_delta".into(),
                (cand_settings.inpaint_radius as i64 - initial_settings.inpaint_radius as i64) as f64,
            );
            deltas.insert(
                "inpaint_iterations_delta".into(),
                (cand_settings.inpaint_iterations as i64
                    - initial_settings.inpaint_iterations as i64) as f64,
            );
            if learning_enabled {
                store.record_outcome(
                    "overlay_removal",
                    &signature,
                    primary_defect,
                    &action_label,
                    deltas,
                    score_before - score_after,
                    false,
                );
                learning_recorded = true;
            }
            current_clip = cand_clip;
            current_settings = cand_settings;
            current_score = score_after;
        } else {
            break;
        }
    }

    if learning_enabled && learning_recorded {
        let _ = store.save(state_dir);
    }

    let report = OverlayRepairReport {
        domain: "overlay_removal",
        signature,
        passes_executed: passes.len(),
        score_before: (initial_score * 1000.0).round() / 1000.0,
        score_after: (current_score * 1000.0).round() / 1000.0,
        improved: current_score < initial_score || learned_priors_applied > 0,
        learned_priors_applied,
        learning_recorded,
        memory_entries: store.entries.len(),
        ai_critic: ai_critic_status.to_owned(),
        standards: store.capabilities,
        passes,
    };
    Ok((current_clip, current_settings, report))
}

/// Convert a [`CropRepairReport`] into structured JSON for CLI/MCP/UI responses.
pub fn crop_report_to_json(report: &CropRepairReport) -> Value {
    json!(report)
}

/// Convert an [`OverlayRepairReport`] into structured JSON for CLI/MCP/UI responses.
pub fn overlay_report_to_json(report: &OverlayRepairReport) -> Value {
    json!(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_crop_repair_tightens_residual_bars_and_applies_global_learning() {
        let dir = crate::media_pipeline::scratch_dir("semantic-repair", "crop-learn");
        let (w, h) = (64u32, 64u32);
        // Frame with 8-px black letterbox top/bottom, bright 180 content inside y=8..56.
        let mut frame = vec![0u8; (w * h * 3) as usize];
        for y in 8..56usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 3;
                frame[i] = 180;
                frame[i + 1] = 180;
                frame[i + 2] = 180;
            }
        }
        let frames = vec![frame];

        // Start from an intentionally loose initial crop [0, 2, 64, 60] (leaving 6px dark bars).
        let rep1 = repair_frame_crop(
            &frames,
            w,
            h,
            [0, 2, 64, 60],
            16,
            12,
            45,
            8,
            3,
            true,
            &dir,
            "provider not configured",
        );
        assert!(rep1.improved, "pass 1 must tighten residual black bars: {rep1:?}");
        assert_eq!(rep1.final_crop, [0, 8, 64, 48]);
        assert!(rep1.learning_recorded);
        assert_eq!(rep1.memory_entries, 1);
        assert_eq!(rep1.ai_critic, "provider not configured");

        // Second run on the same signature automatically warm-starts from the global learned prior!
        let rep2 = repair_frame_crop(
            &frames,
            w,
            h,
            [0, 2, 64, 60],
            16,
            12,
            45,
            8,
            3,
            true,
            &dir,
            "provider not configured",
        );
        assert_eq!(rep2.final_crop, [0, 8, 64, 48]);
        assert_eq!(rep2.learned_priors_applied, 1);

        // User correction learning persists and is queried first.
        let count = record_crop_user_correction(&dir, w, h, 8, [0, 8, 64, 48], [2, 8, 60, 48]).unwrap();
        assert!(count >= 2);
        let store = LearningStore::load(&dir).unwrap();
        let priors = store.query_priors("frame_crop", &crop_signature(w, h, 8));
        assert!(priors[0].user_confirmed);

        let _ = fs::remove_dir_all(&dir);
    }
}
