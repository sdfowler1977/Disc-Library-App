//! Shared studio engines used by the desktop, command and integration surfaces.
pub mod timeline_edl;
pub mod video_filters;
pub mod capture_playbooks;
pub mod transport_srt;
pub mod streaming_outputs;
pub mod multicam_sync;
pub mod studio_audio_mixer;
pub mod hotkey_macros;
pub mod proxy_smartrender;
pub mod time_remap;
pub mod keyframe_motion;
pub mod interchange_atoms;
pub mod media_organizer;
pub mod settings_registry;
pub mod scene_transitions;
pub mod dazzle_studio_mixer_widgets;
pub mod motion_graphics;
pub mod audio_restoration;
pub mod render_queue;
#[path = "dvd_nav/title_set.rs"]
pub mod title_set;

/// Resolve shortcut profiles identically for live controls and media edits.
/// Run actions in engine order so a macro delay separates the actual actions.
pub fn dispatch_shortcut(
    input: &serde_json::Value,
    mut act: impl FnMut(hotkey_macros::Operation) -> Result<serde_json::Value, String>,
) -> Result<Vec<serde_json::Value>, String> {
    use hotkey_macros::{Binding, Engine, KeyEvent, KeyStroke, Operation, Profile};
    let stroke = KeyStroke::parse(input["stroke"].as_str().ok_or("Provide a stroke")?)?;
    let engine = if let Some(path) = input["profile"].as_str() {
        Engine::load(std::path::Path::new(path))?
    } else {
        let mut profile = Profile::default();
        for (key, operation) in input["bindings"].as_object().ok_or("Provide bindings or a profile")? {
            profile.bindings.push(Binding {
                stroke: KeyStroke::parse(key)?,
                operation: Operation::from_json(operation)?,
            });
        }
        Engine::new(profile)?
    };
    let mut results = Vec::new();
    let mut failure = None;
    let stopped = std::cell::Cell::new(false);
    engine.dispatch(
        &KeyEvent { pressed: input["pressed"].as_bool().unwrap_or(true), stroke },
        &mut |operation| {
            if !stopped.get() {
                match act(operation) {
                    Ok(result) => results.push(result),
                    Err(error) => {
                        stopped.set(true);
                        failure = Some(error);
                    }
                }
            }
        },
        &mut |delay| {
            if !stopped.get() {
                std::thread::sleep(std::time::Duration::from_millis(delay));
            }
        },
    )?;
    failure.map_or(Ok(results), Err)
}
