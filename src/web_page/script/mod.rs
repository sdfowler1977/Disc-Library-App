//! In-house pure-Rust JavaScript execution and live DOM engine for the web page source.
//!
//! Executes inline and external `<script>` elements (honoring `defer`,
//! `DOMContentLoaded`, `load`, Promises/microtasks, deterministic timers,
//! `requestAnimationFrame`, DOM/CSSOM mutations, and Canvas2D drawing) while
//! respecting the same local directory confinement, public-network safety,
//! and Standard/Performance/YOLO resource limits as the rest of `web_page`.

mod canvas;
mod dom;
mod eval;
mod lexer;
mod parser;
mod peer_transport;

use std::time::Duration;

use crate::web_page::{
    child_resource_with_limits, resolve_reference, Document, EffectiveResourceLimits, Picture,
};

use dom::DomArena;
use eval::Runtime;

/// Per-item byte footprint of a [`JsValue`] for workspace-proportional iterable defaults.
pub(crate) fn js_value_byte_footprint() -> usize {
    eval::js_value_byte_footprint()
}

/// Runtime configuration for executing scripts on one document.
#[derive(Clone, Debug)]
pub struct ScriptConfig {
    pub base_url: String,
    pub viewport_width: u32,
    pub viewport_height: u32,
    pub fps: u32,
    pub limits: EffectiveResourceLimits,
    pub max_ops: Option<u64>,
    pub timeout: Option<Duration>,
    pub time_advance_ms: u64,
}

/// The result of running a document's scripts against its live DOM.
pub struct ScriptOutcome {
    pub document: Document,
    pub scripts_executed: usize,
    pub script_errors: Vec<String>,
    pub console_logs: Vec<String>,
    pub warnings: Vec<String>,
    pub canvas_draws: Vec<(Vec<usize>, Picture)>,
    pub(super) canvas_leases: Vec<crate::memory_budget::DispatchLease>,
}

/// Execute every runnable inline and external `<script>` in `document`, apply
/// all DOM/CSSOM/Canvas2D mutations, fire `DOMContentLoaded` and `load`, and
/// run deterministic timers/RAF callbacks up to `config.time_advance_ms`.
pub fn execute_document_scripts(document: &Document, config: &ScriptConfig) -> ScriptOutcome {
    let arena = DomArena::from_document(document);
    let scripts = arena.collect_inline_and_external_scripts();

    // Fast path: if the document has no scripts and no body onload attribute,
    // return it unchanged with zero overhead.
    let has_body_onload = arena
        .find_first_tag(arena.root, "body")
        .and_then(|b| arena.get_attribute(b, "onload"))
        .is_some_and(|v| !v.trim().is_empty());

    if scripts.is_empty() && !has_body_onload {
        return ScriptOutcome {
            document: document.clone(),
            scripts_executed: 0,
            script_errors: Vec::new(),
            console_logs: Vec::new(),
            warnings: Vec::new(),
            canvas_draws: Vec::new(),
            canvas_leases: Vec::new(),
        };
    }

    let mut rt = Runtime::new(
        arena,
        config.base_url.clone(),
        config.viewport_width,
        config.viewport_height,
        config.fps,
        config.limits,
        config.max_ops,
        config.timeout,
    );

    let mut scripts_executed = 0usize;
    let mut script_errors = Vec::new();
    let mut deferred: Vec<(Option<String>, String)> = Vec::new();

    for (_nid, src, body, is_defer) in scripts {
        if is_defer {
            deferred.push((src, body));
            continue;
        }
        run_one_script(
            &mut rt,
            src.as_deref(),
            &body,
            config,
            &mut scripts_executed,
            &mut script_errors,
        );
    }

    for (src, body) in deferred {
        run_one_script(
            &mut rt,
            src.as_deref(),
            &body,
            config,
            &mut scripts_executed,
            &mut script_errors,
        );
    }

    rt.ready_state = "interactive".into();
    if let Err(err) = rt.dispatch_lifecycle_event("DOMContentLoaded") {
        script_errors.push(err);
    }

    rt.ready_state = "complete".into();
    if let Err(err) = rt.dispatch_lifecycle_event("load") {
        script_errors.push(err);
    }

    if let Err(err) = rt.run_timers_until(config.time_advance_ms) {
        script_errors.push(err);
    }

    let mut warnings = rt.warnings;
    for err in &script_errors {
        warnings.push(format!("script execution: {err}"));
    }
    let console_logs = rt.console_logs;
    let (updated_doc, canvases) = rt.arena.to_document(&document.unknown_elements);
    let mut canvas_leases = Vec::new();
    let canvas_draws = canvases
        .into_iter()
        .filter_map(|(path, id)| {
            let canvas = rt.arena.nodes[id.0].canvas.take()?;
            Some((path, canvas.into_picture(&mut canvas_leases)?))
        })
        .collect();

    ScriptOutcome {
        document: updated_doc,
        scripts_executed,
        script_errors,
        console_logs,
        warnings,
        canvas_draws,
        canvas_leases,
    }
}

fn run_one_script(
    rt: &mut Runtime,
    src: Option<&str>,
    inline_body: &str,
    config: &ScriptConfig,
    scripts_executed: &mut usize,
    script_errors: &mut Vec<String>,
) {
    let source = if let Some(src_attr) = src {
        let resolved = resolve_reference(&config.base_url, src_attr);
        match child_resource_with_limits(&config.base_url, &resolved, &config.limits) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).to_string(),
            Err(err) => {
                script_errors.push(format!("the script {resolved} was not read: {err}"));
                return;
            }
        }
    } else {
        inline_body.to_string()
    };

    if source.trim().is_empty() {
        return;
    }
    *scripts_executed += 1;
    if let Err(err) = rt.eval_script(&source) {
        script_errors.push(err);
    }
}
