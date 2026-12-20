//! The editing widget declaration and the bindings that carry it.
//!
//! The declaration says what the editing surface holds: the panels that show
//! the camera angles, the sequences, the retiming controls, the marks and the
//! chapters, and the buttons that run the editing engines. The bindings
//! below give every button the operation it runs and let the surface
//! dispatch it, so the declaration and the engines cannot drift apart.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use serde_json::Value;

use crate::design_widgets::{self, Declaration};

/// The editing widget declaration.
const EDITING_SOURCE: &str = include_str!("../design/widgets/widget.disc-library.editing.dzv3");

/// The identifier the editing declaration carries.
pub const EDITING_ID: &str = "widget.disc-library.editing";

/// Every command the editing widget declares, with the editing operation it
/// runs.
pub const COMMAND_OPERATIONS: [(&str, &str); 10] = [
    ("sync_angles", "multicam_sync"),
    ("switch_angle", "multicam_render"),
    ("open_sequence", "sequence_nest"),
    ("apply_retime", "retime_apply"),
    ("add_marker", "markers_add"),
    ("rename_marker", "markers_rename"),
    ("move_marker", "markers_move"),
    ("remove_marker", "markers_remove"),
    ("write_chapters", "chapters_from_markers"),
    ("make_proxy", "proxy_generate"),
];

/// The operations the surface reads its rows from.
pub const READING_OPERATIONS: [&str; 2] = ["markers_list", "chapters_read"];

/// The editing declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn editing_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        design_widgets::parse(
            EDITING_SOURCE,
            &design_widgets::WIDGET,
            design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the editing declaration is unreadable: {error}"))
    })
}

/// Every command the declaration carries, as the node that declares it and
/// the command name, in a stable order.
pub fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = declaration
        .nodes
        .iter()
        .filter_map(|node| {
            node.text("command")
                .map(|command| (node.id.clone(), command.to_owned()))
        })
        .collect();
    out.sort();
    out
}

/// The editing operation a command runs.
///
/// A command whose operation the editing engine no longer knows is not
/// offered, so the surface cannot run a name that leads nowhere.
pub fn operation_of(command: &str) -> Option<&'static str> {
    COMMAND_OPERATIONS
        .iter()
        .find(|(name, _)| *name == command)
        .map(|(_, operation)| *operation)
        .filter(|operation| crate::editing::operations().contains(operation))
}

/// The fields a command takes, as the declaration names them.
pub fn parameters_of(declaration: &Declaration, command: &str) -> Vec<String> {
    declaration
        .nodes
        .iter()
        .find(|node| node.text("command") == Some(command))
        .and_then(|node| node.properties.get("parameters"))
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(|value| value.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

/// What the engine reported, in one line.
fn summary_of(result: &Value) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(items) = result.get("items").and_then(Value::as_array) {
        parts.push(format!("{} row", items.len()));
    }
    for key in [
        "count",
        "chapters",
        "frames",
        "duration_ms",
        "added",
        "renamed",
        "moved",
        "removed",
        "output",
    ] {
        if let Some(value) = result.get(key) {
            match value {
                Value::String(text) => parts.push(format!("{key} {text}")),
                other => parts.push(format!("{key} {other}")),
            }
        }
    }
    if parts.is_empty() {
        "done".to_string()
    } else {
        parts.join(", ")
    }
}

/// The editing surface: the rows the widget shows and the commands it runs.
///
/// The surface holds nothing of its own. Every row it shows is what an
/// editing engine reported, and every command it runs is one of the editing
/// operations, so the surface cannot show a thing the engines did not do.
pub struct EditingSurface {
    declaration: &'static Declaration,
    results: BTreeMap<String, Value>,
    status: String,
}

impl Default for EditingSurface {
    fn default() -> Self {
        Self::new()
    }
}

impl EditingSurface {
    /// A surface over the editing declaration with nothing measured yet.
    pub fn new() -> Self {
        Self {
            declaration: editing_declaration(),
            results: BTreeMap::new(),
            status: "Nothing has been measured yet".to_string(),
        }
    }

    /// The declaration the surface reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// Every command the declaration carries, in a stable order.
    pub fn commands(&self) -> Vec<String> {
        declared_commands(self.declaration)
            .into_iter()
            .map(|(_, command)| command)
            .collect()
    }

    /// The editing operation a command runs.
    pub fn operation_of(&self, command: &str) -> Option<&'static str> {
        operation_of(command)
    }

    /// The fields a command takes, as the declaration names them.
    pub fn parameters_of(&self, command: &str) -> Vec<String> {
        parameters_of(self.declaration, command)
    }

    /// Run a command against the editing engines and keep what it reported.
    pub fn dispatch(&mut self, command: &str, payload: Value) -> Result<Value, String> {
        let operation = operation_of(command)
            .ok_or_else(|| format!("The command {command} is not one this widget declares"))?;
        match crate::editing::operation(operation, &payload) {
            Ok(result) => {
                self.status = format!("{operation}: {}", summary_of(&result));
                self.results.insert(command.to_string(), result.clone());
                Ok(result)
            }
            Err(error) => {
                self.status = format!("{operation} refused: {error}");
                Err(error)
            }
        }
    }

    /// Read the rows of a list the surface shows.
    pub fn read(&mut self, operation: &str, payload: Value) -> Result<Value, String> {
        if !READING_OPERATIONS.contains(&operation) {
            return Err(format!(
                "The operation {operation} is not one the surface reads"
            ));
        }
        let result = crate::editing::operation(operation, &payload)?;
        self.results.insert(operation.to_string(), result.clone());
        Ok(result)
    }

    /// The rows of the last read of a list.
    pub fn rows(&self, operation: &str) -> Vec<Value> {
        self.results
            .get(operation)
            .and_then(|result| result.get("items"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    }

    /// What the last command reported.
    pub fn result(&self, command: &str) -> Option<&Value> {
        self.results.get(command)
    }

    /// What the surface says about the last thing that happened.
    pub fn status(&self) -> &str {
        &self.status
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// A folder of its own for the files a test writes.
    fn scratch(name: &str) -> PathBuf {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "disc-editing-widget-{}-{name}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("the scratch folder can be made");
        path
    }

    #[test]
    fn the_declaration_conforms_to_the_widget_catalog() {
        let declaration = editing_declaration();
        assert_eq!(declaration.id, EDITING_ID);
        assert_eq!(declaration.surface_class, "widget");
        assert_eq!(declaration.catalog, design_widgets::WIDGET_CATALOG);
        assert_eq!(declaration.slots.len(), design_widgets::WIDGET.len());
        assert_eq!(declaration.root().slot, "root");
        assert!(!declaration.slot_children("actions").is_empty());
        assert!(!declaration.slot_children("content").is_empty());
        assert_eq!(declaration.slot_children("status").len(), 1);
        assert_eq!(declaration.slot_children("decoration").len(), 1);
    }

    #[test]
    fn every_command_the_declaration_carries_runs_an_operation() {
        let declaration = editing_declaration();
        let declared = declared_commands(declaration);
        assert_eq!(declared.len(), COMMAND_OPERATIONS.len());
        for (node, command) in declared {
            let operation = operation_of(&command)
                .unwrap_or_else(|| panic!("the node {node} declares a command with no operation"));
            assert!(
                crate::editing::operations().contains(&operation),
                "the command {command} runs {operation}, which is not an editing operation"
            );
        }
    }

    #[test]
    fn every_editing_operation_is_reached_from_the_surface() {
        let mut reached: Vec<&str> = COMMAND_OPERATIONS
            .iter()
            .map(|(_, operation)| *operation)
            .collect();
        reached.extend(READING_OPERATIONS.iter().copied());
        reached.sort();
        reached.dedup();
        let mut known = crate::editing::operations();
        known.sort();
        assert_eq!(reached, known);
    }

    #[test]
    fn the_labels_are_neutral_and_versionless() {
        for label in editing_declaration().labels() {
            assert!(
                design_widgets::forbidden_label(label).is_none(),
                "the label {label:?} names a thing the product does not say"
            );
            assert!(
                design_widgets::version_number(label).is_none(),
                "the label {label:?} carries a version"
            );
        }
    }

    #[test]
    fn the_declared_parameters_are_the_fields_the_engines_read() {
        let folder = scratch("parameters");
        let marks = folder.join("timeline.marks.json");
        let mut surface = EditingSurface::new();
        let parameters = surface.parameters_of("add_marker");
        assert!(parameters.contains(&"marks".to_string()));
        assert!(parameters.contains(&"name".to_string()));
        let mut payload = serde_json::Map::new();
        payload.insert("marks".to_string(), json!(marks.to_string_lossy()));
        payload.insert("name".to_string(), json!("Opening"));
        payload.insert("time_ms".to_string(), json!(1_000));
        payload.insert("color".to_string(), json!("#ffcc00"));
        payload.insert("comment".to_string(), json!("The first mark"));
        let result = surface
            .dispatch("add_marker", Value::Object(payload))
            .expect("the mark is added");
        assert_eq!(result.get("added").and_then(Value::as_str), Some("Opening"));
        assert!(marks.exists(), "the file of marks is written");

        let listed = surface
            .read("markers_list", json!({ "marks": marks.to_string_lossy() }))
            .expect("the marks are read");
        assert_eq!(listed.get("count").and_then(Value::as_u64), Some(1));
        assert_eq!(surface.rows("markers_list").len(), 1);
        assert!(surface.status().contains("markers_add"));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_refused_command_says_so() {
        let mut surface = EditingSurface::new();
        let error = surface
            .dispatch("add_marker", json!({}))
            .expect_err("a mark without a file of marks is refused");
        assert!(error.contains("file of marks"));
        assert!(surface.status().contains("refused"));
        assert!(surface.result("add_marker").is_none());
    }

    #[test]
    fn an_unknown_command_is_refused() {
        let mut surface = EditingSurface::new();
        let error = surface
            .dispatch("teleport", json!({}))
            .expect_err("a command the widget does not declare is refused");
        assert!(error.contains("teleport"));
    }
}
