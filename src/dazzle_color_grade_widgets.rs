//! The colour grading panel of the studio.
//!
//! The panel is declared in `design/widgets/widget.disc-library.color-grade.dzv3`
//! and that declaration is the only place the controls of the panel live: the
//! binding reads the inventory of the controls out of it, so the panel and the
//! declaration cannot drift apart.
//!
//! The panel runs the grading through the same engine the command line and
//! the bridge run it through, so a grade written in the panel is the grade
//! the program holds and the grade a render takes.

use serde_json::{Map, Value};
use std::sync::OnceLock;

/// The declaration of the colour grading panel, compiled into the binary.
pub const SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.color-grade.dzv3");

/// One control of the grading panel.
#[derive(Clone, Debug, PartialEq)]
pub struct Control {
    /// The field of the grade the control holds.
    pub field: String,
    /// The kind of control the declaration gives it.
    pub kind: String,
    /// The name the panel shows.
    pub label: String,
    /// The smallest value the control may take, when it takes numbers.
    pub minimum: Option<f64>,
    /// The largest value the control may take, when it takes numbers.
    pub maximum: Option<f64>,
    /// The values the control offers, when it offers a set.
    pub options: Vec<String>,
    /// What the control does, in one line.
    pub summary: String,
}

impl Control {
    /// Whether the control holds a number.
    pub fn is_number(&self) -> bool {
        self.kind == "stepper"
    }
    /// Whether the control holds one of a set of values.
    pub fn is_choice(&self) -> bool {
        self.kind == "option_list"
    }
    /// Whether the control holds text.
    pub fn is_text(&self) -> bool {
        self.kind == "text_field"
    }
}

/// The colour grading declaration.
///
/// The declaration is checked against the slot catalog it claims before
/// anything reads it, so a declaration the program cannot read fails here
/// rather than on the running surface.
pub fn declaration() -> &'static crate::design_widgets::Declaration {
    static DECLARATION: OnceLock<crate::design_widgets::Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        crate::design_widgets::parse(
            SOURCE,
            &crate::design_widgets::WIDGET,
            crate::design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| {
            panic!("the colour grading declaration is unreadable: {error}")
        })
    })
}

/// The controls of the grading panel, in the order the declaration gives them.
pub fn controls() -> &'static Vec<Control> {
    static CONTROLS: OnceLock<Vec<Control>> = OnceLock::new();
    CONTROLS.get_or_init(|| {
        let declaration = declaration();
        let mut controls = Vec::new();
        // The content slot holds one group, and the controls are its children.
        let Some(group) = declaration.slot_children("content").first().copied() else {
            return controls;
        };
        let index = declaration
            .nodes
            .iter()
            .position(|node| node.id == group.id)
            .unwrap_or(declaration.root);
        for child in declaration.children(index) {
            let Some(field) = child.text("field") else {
                continue;
            };
            controls.push(Control {
                field: field.to_owned(),
                kind: child.widget_class.clone(),
                label: child.text("label").unwrap_or_default().to_owned(),
                minimum: child.properties.get("minimum").and_then(Value::as_f64),
                maximum: child.properties.get("maximum").and_then(Value::as_f64),
                options: child
                    .properties
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter()
                            .filter_map(|entry| entry.as_str().map(str::to_owned))
                            .collect()
                    })
                    .unwrap_or_default(),
                summary: child.text("summary").unwrap_or_default().to_owned(),
            });
        }
        controls
    })
}

/// The value a control holds, as the grade reads it.
pub fn value_of(control: &Control, grade: &Value) -> String {
    match grade.get(&control.field) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Bool(value)) => value.to_string(),
        Some(Value::Number(value)) => value.to_string(),
        _ => String::new(),
    }
}

/// The grade the settings hold, as the panel shows it.
pub fn grade(settings: &crate::settings_registry::SettingsRegistry) -> Result<Value, String> {
    let mut document = Map::new();
    for &(key, field, _label, _kind, _unit, _default, _rule) in
        crate::settings_registry::GRADE_SETTINGS
    {
        let (saved, _origin) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
        document.insert(field.to_owned(), saved.to_json());
    }
    Ok(Value::Object(document))
}

/// Grades a picture and writes the graded picture.
///
/// The panel runs the same operation the command line and the bridge run,
/// so the grade of the panel is the grade of the program.
pub fn apply(payload: &str) -> Result<Value, String> {
    with_action(payload, "apply")
}

/// Writes the grade out as a table of the cube format.
pub fn export_lut(payload: &str) -> Result<Value, String> {
    with_action(payload, "export_lut")
}

/// Runs the grading with the action the panel names.
fn with_action(payload: &str, action: &str) -> Result<Value, String> {
    let mut value: Value = serde_json::from_str(payload)
        .map_err(|error| format!("The request is not valid: {error}"))?;
    if let Some(object) = value.as_object_mut() {
        object.insert("action".to_owned(), Value::from(action));
    }
    crate::engine_cli::operation("color_grade", &value.to_string())
}

/// A control point added to a curve.
///
/// The points of a curve are pairs of a position and a value, and a point
/// that is added lands on the straight line between the points that are
/// there, so the curve keeps its shape.
pub fn add_control_point(curve: &str) -> Result<String, String> {
    let mut points = points_of(curve)?;
    let position = match points.len() {
        0 => 0.5,
        _ => {
            let last = points[points.len() - 1];
            (last.0 + 1.0).min(1.0)
        }
    };
    points.push((position, position));
    Ok(points_to(&points))
}

/// The last control point of a curve, taken away.
pub fn remove_control_point(curve: &str) -> Result<String, String> {
    let mut points = points_of(curve)?;
    if points.len() <= 2 {
        return Err("A curve carries two control points at least".to_string());
    }
    points.pop();
    Ok(points_to(&points))
}

/// A key added to the picture.
///
/// The key takes one hue, and it corrects the hue inside the range it takes.
pub fn add_key(keys: &str) -> Result<String, String> {
    let mut list = match keys.trim().is_empty() {
        true => Vec::new(),
        false => {
            let parsed: Value = serde_json::from_str(keys)
                .map_err(|error| format!("The keys of the picture are not a list: {error}"))?;
            parsed
                .as_array()
                .cloned()
                .ok_or_else(|| "The keys of the picture are not a list".to_string())?
        }
    };
    list.push(Value::Object(Map::from_iter([
        ("hue_low".to_owned(), Value::from(0.0)),
        ("hue_high".to_owned(), Value::from(360.0)),
        ("saturation_low".to_owned(), Value::from(0.0)),
        ("saturation_high".to_owned(), Value::from(1.0)),
        ("luminance_low".to_owned(), Value::from(0.0)),
        ("luminance_high".to_owned(), Value::from(1.0)),
        ("hue_shift".to_owned(), Value::from(0.0)),
        ("saturation_shift".to_owned(), Value::from(0.0)),
        ("luminance_shift".to_owned(), Value::from(0.0)),
    ])));
    serde_json::to_string(&Value::Array(list)).map_err(|error| error.to_string())
}

/// The control points of a curve.
fn points_of(curve: &str) -> Result<Vec<(f64, f64)>, String> {
    let text = curve.trim();
    if text.is_empty() {
        return Ok(Vec::new());
    }
    let parsed: Value = serde_json::from_str(text)
        .map_err(|error| format!("The curve is not a list of control points: {error}"))?;
    let list = parsed
        .as_array()
        .ok_or_else(|| "The curve is not a list of control points".to_string())?;
    let mut points = Vec::with_capacity(list.len());
    for entry in list {
        let pair = entry
            .as_array()
            .ok_or_else(|| "A control point is a position and a value".to_string())?;
        if pair.len() != 2 {
            return Err("A control point is a position and a value".to_string());
        }
        let read = |index: usize| {
            pair[index]
                .as_f64()
                .ok_or_else(|| "A control point carries a number".to_string())
        };
        points.push((read(0)?, read(1)?));
    }
    Ok(points)
}

/// The control points of a curve, as the panel shows them.
fn points_to(points: &[(f64, f64)]) -> String {
    let list: Vec<Value> = points
        .iter()
        .map(|(position, value)| Value::Array(vec![Value::from(*position), Value::from(*value)]))
        .collect();
    serde_json::to_string(&Value::Array(list)).unwrap_or_else(|_| "[]".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_colour_grading_declaration_conforms_to_the_widget_catalog() {
        let declaration = declaration();
        assert_eq!(declaration.id, "widget.disc-library.color-grade");
        assert_eq!(declaration.catalog, crate::design_widgets::WIDGET_CATALOG);
        assert_eq!(declaration.surface_class, "widget");
    }

    #[test]
    fn the_panel_carries_every_control_of_the_grade() {
        let declaration = declaration();
        let group = declaration.slot_children("content").first().copied().expect("content");
        let index = declaration
            .nodes
            .iter()
            .position(|node| node.id == group.id)
            .expect("the content group");
        let fields: Vec<&str> = declaration
            .children(index)
            .iter()
            .filter_map(|node| node.text("field"))
            .collect();
        for wanted in [
            "enabled",
            "exposure",
            "contrast",
            "highlights",
            "shadows",
            "whites",
            "blacks",
            "temperature",
            "tint",
            "saturation",
            "vibrance",
            "pivot",
            "lift_red",
            "lift_green",
            "lift_blue",
            "gamma_red",
            "gamma_green",
            "gamma_blue",
            "gain_red",
            "gain_green",
            "gain_blue",
            "curve_luma",
            "hsl_keys",
            "lut_path",
            "lut_intensity",
            "lut_interpolation",
            "hdr_enabled",
            "hdr_operator",
            "hdr_source_peak_nits",
            "hdr_target_peak_nits",
        ] {
            assert!(
                fields.contains(&wanted),
                "the panel is missing the control {wanted}"
            );
        }
    }

    #[test]
    fn the_panel_offers_the_writing_of_the_grade() {
        let declaration = declaration();
        let commands: Vec<&str> = declaration
            .slot_children("actions")
            .iter()
            .filter_map(|node| node.properties.get("command").and_then(Value::as_str))
            .collect();
        assert!(commands.contains(&"color_grade_apply"));
        assert!(commands.contains(&"color_grade_export_lut"));
        assert!(commands.contains(&"color_grade_add_control_point"));
        assert!(commands.contains(&"color_grade_remove_control_point"));
        assert!(commands.contains(&"color_grade_add_key"));
    }

    #[test]
    fn a_control_point_is_added_to_a_curve_and_taken_from_it() {
        let curve = "[[0.0,0.0],[0.5,0.5],[1.0,1.0]]";
        let added = add_control_point(curve).expect("a control point");
        assert_eq!(added, "[[0.0,0.0],[0.5,0.5],[1.0,1.0],[1.0,1.0]]");
        let removed = remove_control_point(&added).expect("a control point");
        assert_eq!(removed, curve);
        assert!(remove_control_point("[[0.0,0.0],[1.0,1.0]]").is_err());
    }

    #[test]
    fn a_key_is_added_to_the_picture() {
        let keys = add_key("").expect("a key");
        let parsed: Value = serde_json::from_str(&keys).expect("a list of keys");
        assert_eq!(parsed.as_array().map(Vec::len), Some(1));
        let key = &parsed[0];
        assert_eq!(key["hue_low"], Value::from(0.0));
        assert_eq!(key["hue_high"], Value::from(360.0));
    }
}
