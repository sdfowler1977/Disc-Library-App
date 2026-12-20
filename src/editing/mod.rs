//! The editing engines that read real media and write real MP4 files.
//!
//! Every engine here works on files that exist: the pictures come out of a
//! decoder, the sound comes out of the samples in the file and the result is
//! written as an MP4 file that carries its own chapters. The engines are
//! reached from the command line, from the bridge and from the studio, and
//! they all read the same settings.

pub mod markers;
pub mod media;
pub mod multicam;
pub mod proxy;
pub mod retime;
pub mod sequence;

use serde_json::Value;

/// Read a field of the caller's input as text.
pub fn text(x: &Value, key: &str) -> Option<String> {
    x.get(key)
        .and_then(|value| value.as_str())
        .map(|value| value.to_string())
        .filter(|value| !value.is_empty())
}

/// Read a field of the caller's input as a number.
pub fn number(x: &Value, key: &str) -> Option<f64> {
    x.get(key).and_then(|value| value.as_f64())
}

/// Run one editing operation by the name the settings registry knows it by.
///
/// The list of the operations the engine knows is the reachability map of
/// the engine, and a name that is not on it is refused before the work
/// starts.
pub fn operation(name: &str, x: &Value) -> Result<Value, String> {
    if !operations().contains(&name) {
        return Err(format!(
            "The operation {name} is not one the editing engine knows"
        ));
    }
    match name {
        "multicam_sync" => multicam::sync(x),
        "multicam_render" => multicam::render(x),
        "sequence_nest" => sequence::nest(x),
        "retime_apply" => retime::apply(x),
        "markers_add" => markers::add(x),
        "markers_list" => markers::list(x),
        "markers_move" => markers::move_mark(x),
        "markers_rename" => markers::rename(x),
        "markers_remove" => markers::remove(x),
        "chapters_from_markers" => markers::chapters_from_markers(x),
        "chapters_read" => markers::read_chapters(x),
        "proxy_generate" => proxy::generate(x),
        other => Err(format!(
            "The operation {other} is not one the editing engine knows"
        )),
    }
}

/// Every operation the editing engine knows, in a stable order.
///
/// The list is the reachability map of the engine: a surface that reaches an
/// operation by name can be checked against it.
pub fn operations() -> Vec<&'static str> {
    vec![
        "multicam_sync",
        "multicam_render",
        "sequence_nest",
        "retime_apply",
        "markers_add",
        "markers_list",
        "markers_move",
        "markers_rename",
        "markers_remove",
        "chapters_from_markers",
        "chapters_read",
        "proxy_generate",
    ]
}

/// The name the bridge knows an editing operation by.
pub fn rpc_name(name: &str) -> Option<&'static str> {
    Some(match name {
        "multicam.sync" => "multicam_sync",
        "multicam.render" => "multicam_render",
        "sequence.nest" => "sequence_nest",
        "retime.apply" => "retime_apply",
        "markers.add" => "markers_add",
        "markers.list" => "markers_list",
        "markers.move" => "markers_move",
        "markers.rename" => "markers_rename",
        "markers.remove" => "markers_remove",
        "chapters.from_markers" => "chapters_from_markers",
        "chapters.read" => "chapters_read",
        "proxy.generate" => "proxy_generate",
        _ => return None,
    })
}

/// Run one editing operation by the name the bridge knows it by.
pub fn rpc(name: &str, x: &Value) -> Result<Value, String> {
    match rpc_name(name) {
        Some(known) => operation(known, x),
        None => Err(format!(
            "The request {name} is not one the editing engine knows"
        )),
    }
}
