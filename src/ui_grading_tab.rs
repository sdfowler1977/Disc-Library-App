
// The Grading tab: the colour grade of the picture.
//
// The controls of the panel are declared in the widget declaration, and the
// panel runs the grading through the same engine the command line and the
// bridge run it through, so the grade of the panel is the grade of the
// program. Included inside ui.rs; matches the existing dark-slate
// PANEL/FIELD/CYAN/AMBER UI style.
use crate::dazzle_color_grade_widgets::{self, Control};
use serde_json::Value;
use std::collections::BTreeMap;

/// The grade the panel carries while it is open.
struct GradingPanel {
    /// The value of every control of the panel.
    fields: BTreeMap<String, String>,
    /// The picture the grade is applied to.
    source: String,
    /// The picture the graded picture is written to.
    output: String,
    /// Which field the keyboard types into.
    editing: String,
    /// What the last grading did.
    result: String,
    /// Whether a grading is running.
    running: bool,
    /// The answer of the grading that is running.
    receiver: Option<Receiver<Result<Value, String>>>,
}

impl Default for GradingPanel {
    fn default() -> Self {
        GradingPanel {
            fields: BTreeMap::new(),
            source: String::new(),
            output: String::new(),
            editing: String::new(),
            result: String::new(),
            running: false,
            receiver: None,
        }
    }
}

impl GradingPanel {
    /// The value a control carries.
    fn value(&self, control: &Control) -> String {
        match control.field.as_str() {
            "source" => self.source.clone(),
            "output" => self.output.clone(),
            _ => self.fields.get(&control.field).cloned().unwrap_or_default(),
        }
    }
    /// The value a field carries, by name.
    fn value_of(&self, field: &str) -> String {
        self.fields.get(field).cloned().unwrap_or_default()
    }
    /// The value a control carries, as the grade reads it.
    fn typed(&self, control: &Control) -> String {
        let value = self.value(control);
        if value.is_empty() {
            if control.is_number() {
                "0".to_string()
            } else if control.is_choice() {
                control.options.first().cloned().unwrap_or_default()
            } else {
                String::new()
            }
        } else {
            value
        }
    }
    /// The grade the panel carries, as the engine reads it.
    fn payload(&self, action: &str) -> Result<String, String> {
        let mut document = serde_json::Map::new();
        document.insert("action".into(), Value::from(action));
        if !self.source.is_empty() {
            document.insert("source".into(), Value::from(self.source.clone()));
        }
        if !self.output.is_empty() {
            document.insert("output".into(), Value::from(self.output.clone()));
        }
        for control in dazzle_color_grade_widgets::controls() {
            let value = self.typed(control);
            if value.is_empty() {
                continue;
            }
            let field = if control.is_number() {
                Value::from(value.parse::<f64>().map_err(|_| {
                    format!("The {} of the grade is not a number", control.label)
                })?)
            } else if control.is_choice() || control.is_text() {
                Value::from(value)
            } else if control.kind == "switch" {
                Value::from(value == "true" || value == "on")
            } else {
                Value::from(value)
            };
            document.insert(control.field.clone(), field);
        }
        serde_json::to_string(&Value::Object(document)).map_err(|error| error.to_string())
    }
    /// The grade the program holds, read into the panel.
    fn load(&mut self) {
        let Ok(settings) = crate::engine_cli::runtime_settings() else {
            return;
        };
        let Ok(grade) = dazzle_color_grade_widgets::grade(&settings) else {
            return;
        };
        for control in dazzle_color_grade_widgets::controls() {
            let value = dazzle_color_grade_widgets::value_of(control, &grade);
            self.fields.insert(control.field.clone(), value);
        }
    }
}

impl App {
    /// The action of the grading panel.
    fn grading_action(&mut self, key: &str) -> R<()> {
        if key == "grading_page" {
            self.grading.load();
            self.page = Page::Grading;
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("grade:field:") {
            self.grading.editing = field.to_owned();
            return Ok(());
        }
        if let Some(option) = key.strip_prefix("grade:option:") {
            let (field, value) = option.split_once(':').ok_or("The control names no value")?;
            self.grading
                .fields
                .insert(field.to_owned(), value.to_owned());
            self.grading.editing.clear();
            return Ok(());
        }
        if let Some(field) = key.strip_prefix("grade:path:") {
            self.grading.editing = field.to_owned();
            return Ok(());
        }
        match key {
            "grade:source" => {
                self.grading.editing = "source".into();
                return Ok(());
            }
            "grade:output" => {
                self.grading.editing = "output".into();
                return Ok(());
            }
            "grade:apply" | "grade:export" => {
                let action = if key == "grade:apply" { "apply" } else { "export_lut" };
                let payload = match self.grading.payload(action) {
                    Ok(payload) => payload,
                    Err(error) => {
                        self.grading.result = error;
                        return Ok(());
                    }
                };
                let (tx, rx) = mpsc::channel();
                self.grading.receiver = Some(rx);
                self.grading.running = true;
                self.grading.result = "Grading…".into();
                thread::spawn(move || {
                    let answer = match action {
                        "export_lut" => dazzle_color_grade_widgets::export_lut(&payload),
                        _ => dazzle_color_grade_widgets::apply(&payload),
                    };
                    let _ = tx.send(answer);
                });
                return Ok(());
            }
            "grade:add_point" => {
                let curve = self.grading.value_of("curve_luma");
                self.grading.fields.insert(
                    "curve_luma".into(),
                    dazzle_color_grade_widgets::add_control_point(&curve)?,
                );
                return Ok(());
            }
            "grade:remove_point" => {
                let curve = self.grading.value_of("curve_luma");
                self.grading.fields.insert(
                    "curve_luma".into(),
                    dazzle_color_grade_widgets::remove_control_point(&curve)?,
                );
                return Ok(());
            }
            "grade:add_key" => {
                let keys = self.grading.value_of("hsl_keys");
                self.grading.fields.insert(
                    "hsl_keys".into(),
                    dazzle_color_grade_widgets::add_key(&keys)?,
                );
                return Ok(());
            }
            _ => {}
        }
        Err("Unknown grading control".into())
    }
    /// The keyboard of the grading panel.
    fn grading_input(&mut self, s: &str) {
        let field = match self.grading.editing.as_str() {
            "source" => &mut self.grading.source,
            "output" => &mut self.grading.output,
            "" => return,
            name => match self.grading.fields.get_mut(name) {
                Some(field) => field,
                None => return,
            },
        };
        for ch in s.chars() {
            if ch == '\u{8}' {
                field.pop();
            } else if !ch.is_control() && field.len() < 400 {
                field.push(ch);
            }
        }
    }
    /// One control of the panel, drawn as a labelled field.
    fn grading_field(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, control: &Control) {
        let value = self.grading.value(control);
        c.txt(x, y, w, &control.label, 14, true, WHITE);
        let active = self.grading.editing == control.field;
        self.btn(
            c,
            x,
            y + 20,
            w,
            32,
            &format!("grade:field:{}", control.field),
            if value.is_empty() {
                "Click to enter"
            } else {
                &value
            },
            if active { 2 } else { 0 },
        );
    }
    /// One control of the panel that offers a set of values.
    fn grading_options(&mut self, c: &mut Canvas, x: i32, y: i32, w: i32, control: &Control) {
        let value = self.grading.value(control);
        c.txt(x, y, w, &control.label, 14, true, WHITE);
        let width = (w / control.options.len().max(1) as i32).max(60);
        for (index, option) in control.options.iter().enumerate() {
            self.btn(
                c,
                x + index as i32 * width,
                y + 20,
                width - 6,
                32,
                &format!("grade:option:{}:{}", control.field, option),
                option,
                if &value == option { 2 } else { 0 },
            );
        }
    }
    /// The grading panel, drawn.
    fn draw_grading_tab(&mut self, c: &mut Canvas, w: i32, h: i32) {
        if let Some(rx) = &self.grading.receiver {
            let answer = match rx.try_recv() {
                Ok(value) => Some(value),
                Err(mpsc::TryRecvError::Empty) => None,
                Err(mpsc::TryRecvError::Disconnected) => {
                    Some(Err("The grading stopped before it reported a result".into()))
                }
            };
            if let Some(answer) = answer {
                self.grading.running = false;
                self.grading.receiver = None;
                self.grading.result = match answer {
                    Ok(value) => value
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or("The grading finished")
                        .to_string(),
                    Err(error) => error,
                };
            }
        }
        let top = 118;
        let bottom = h - 56;
        let ph = bottom - 96 - top;
        let lw = 552;
        let rx = 24 + lw + 48;
        let rw = w - rx - 24;
        c.icon(33, top - 30, "controls", CYAN);
        c.txt(57, top - 42, 240, "Colour and Grading", 21, true, WHITE);
        self.btn(c, 320, top - 44, 104, 28, "close", "Back", 0);
        self.btn(c, w - 164, top - 44, 140, 28, "operations_page", "Operations", 0);
        // The primary correction and the three-way wheels.
        c.panel(24, top, lw, ph, 14, PANEL, LINE);
        let x = 48;
        let sw = lw - 48;
        c.txt(x, top + 14, sw, "Primary correction", 15, true, WHITE);
        let column = sw / 2;
        let mut row = top + 44;
        for (index, control) in dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| {
                matches!(
                    control.field.as_str(),
                    "enabled"
                        | "exposure"
                        | "contrast"
                        | "highlights"
                        | "shadows"
                        | "whites"
                        | "blacks"
                        | "temperature"
                        | "tint"
                        | "saturation"
                        | "vibrance"
                )
            })
            .enumerate()
        {
            let column_x = x + (index % 2) as i32 * column;
            let row_y = row + (index / 2) as i32 * 58;
            self.grading_field(c, column_x, row_y, column - 20, control);
        }
        row += 4 * 58;
        c.txt(x, row, sw, "Three-way wheels", 15, true, WHITE);
        row += 30;
        let wheels = dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| {
                matches!(
                    control.field.as_str(),
                    "lift_red"
                        | "lift_green"
                        | "lift_blue"
                        | "gamma_red"
                        | "gamma_green"
                        | "gamma_blue"
                        | "gain_red"
                        | "gain_green"
                        | "gain_blue"
                        | "pivot"
                )
            })
            .collect::<Vec<&Control>>();
        for (index, control) in wheels.iter().enumerate() {
            let column_x = x + (index % 3) as i32 * (sw / 3);
            let row_y = row + (index / 3) as i32 * 58;
            self.grading_field(c, column_x, row_y, sw / 3 - 16, control);
        }
        // The curves, the keys, the table and the tone mapping.
        c.panel(rx, top, rw, ph, 14, PANEL, LINE);
        let x2 = rx + 24;
        let sw2 = rw - 48;
        c.txt(x2, top + 14, sw2, "Tone curves and secondary keys", 15, true, WHITE);
        let mut row2 = top + 44;
        for control in dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| matches!(control.field.as_str(), "curve_luma" | "hsl_keys"))
        {
            self.grading_field(c, x2, row2, sw2, control);
            row2 += 78;
        }
        self.btn(c, x2, row2, 150, 34, "grade:add_point", "Add point", 0);
        self.btn(c, x2 + 160, row2, 150, 34, "grade:remove_point", "Remove point", 0);
        self.btn(c, x2 + 320, row2, 150, 34, "grade:add_key", "Add key", 0);
        row2 += 62;
        c.txt(x2, row2, sw2, "Cube table", 15, true, WHITE);
        row2 += 30;
        for control in dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| matches!(control.field.as_str(), "lut_path" | "lut_intensity"))
        {
            self.grading_field(c, x2, row2, sw2, control);
            row2 += 62;
        }
        for control in dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| control.field == "lut_interpolation")
        {
            self.grading_options(c, x2, row2, sw2, control);
            row2 += 62;
        }
        c.txt(x2, row2, sw2, "Tone mapping", 15, true, WHITE);
        row2 += 30;
        for control in dazzle_color_grade_widgets::controls()
            .iter()
            .filter(|control| {
                matches!(
                    control.field.as_str(),
                    "hdr_enabled" | "hdr_operator" | "hdr_source_peak_nits" | "hdr_target_peak_nits"
                )
            })
        {
            if control.is_choice() {
                self.grading_options(c, x2, row2, sw2, control);
            } else {
                self.grading_field(c, x2, row2, sw2, control);
            }
            row2 += 62;
        }
        // The picture that is graded and the picture that is written.
        c.txt(x2, row2, sw2, "Picture", 15, true, WHITE);
        row2 += 30;
        self.grading_field(c, x2, row2, sw2, &Control {
            field: "source".into(),
            kind: "text_field".into(),
            label: "Picture to grade".into(),
            minimum: None,
            maximum: None,
            options: Vec::new(),
            summary: String::new(),
        });
        row2 += 62;
        self.grading_field(c, x2, row2, sw2, &Control {
            field: "output".into(),
            kind: "text_field".into(),
            label: "Graded picture to write".into(),
            minimum: None,
            maximum: None,
            options: Vec::new(),
            summary: String::new(),
        });
        // The footer: the picture, the grade and the table.
        self.btn(c, 24, bottom - 60, 110, 40, "grade:source", "Picture", 0);
        self.btn(c, 142, bottom - 60, 200, 40, "grade:output", "Graded picture", 0);
        self.btn(
            c,
            350,
            bottom - 60,
            160,
            40,
            "grade:apply",
            "Apply grade",
            if self.grading.running { 3 } else { 1 },
        );
        self.btn(c, 518, bottom - 60, 150, 40, "grade:export", "Export table", 0);
        c.txt(
            680,
            bottom - 50,
            w - 704,
            &if self.grading.running {
                "Grading…".to_string()
            } else {
                self.grading.result.clone()
            },
            14,
            true,
            if self.grading.running { CYAN } else { SOFT },
        );
    }
}
