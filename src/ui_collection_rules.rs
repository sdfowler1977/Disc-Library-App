use crate::dynamic_collections::{self as collections, Rule as CollectionRule};

/// The draft stays separate from the operation until Apply. A path of child
/// indices allows nesting groups without a fixed number of controls or levels.
struct CollectionEditor {
    root: CollectionRule,
    path: Vec<usize>,
    page: usize,
}

impl CollectionEditor {
    fn current(&mut self) -> &mut CollectionRule {
        let mut node = &mut self.root;
        for &index in &self.path {
            match node {
                CollectionRule::All { rules } | CollectionRule::Any { rules } => {
                    node = &mut rules[index]
                }
                CollectionRule::Condition { .. } => unreachable!("conditions have no children"),
            }
        }
        node
    }
}

impl OperationPanel {
    fn collection_command(&mut self, command: &str) -> R<()> {
        use CollectionRule::*;
        if self.kind != collections::OPERATION || !matches!(self.action, "create" | "update") {
            return Err("Choose Create or Update to edit rules".into());
        }
        if command == "open" {
            let text = self.field("rules").trim();
            let root = if text.is_empty() {
                All { rules: Vec::new() }
            } else {
                let rule =
                    serde_json::from_str(text).map_err(|e| format!("Invalid rule tree: {e}"))?;
                match rule {
                    Condition { .. } => All { rules: vec![rule] },
                    group => group,
                }
            };
            self.collection_editor = Some(CollectionEditor {
                root,
                path: Vec::new(),
                page: 0,
            });
            self.result.clear();
            self.last_response = None;
        }
        self.editing = "";
        self.dynamic_editing.clear();
        let draft = self
            .collection_editor
            .as_mut()
            .ok_or("Open the rule editor first")?;
        match command {
            "open" => (),
            "cancel" | "apply" => {
                if command == "apply" {
                    let tree = serde_json::to_value(&draft.root).map_err(|e| e.to_string())?;
                    collections::validate_rule_tree(&tree)?;
                    self.fields.insert("rules".into(), tree.to_string());
                }
                self.collection_editor = None;
                self.result.clear();
            }
            "up" | "remove" => {
                let index = draft.path.pop().ok_or("This is the outer group")?;
                if command == "remove" {
                    if let All { rules } | Any { rules } = draft.current() {
                        rules.remove(index);
                    }
                }
                draft.page = 0;
            }
            "prev" => draft.page = draft.page.saturating_sub(1),
            "next" => draft.page += 1,
            _ => {
                let node = draft.current();
                match node {
                    All { rules } | Any { rules } => match command {
                        "all" | "any" => {
                            let rules = std::mem::take(rules);
                            *node = if command == "all" {
                                All { rules }
                            } else {
                                Any { rules }
                            };
                        }
                        _ => {
                            let index = match command {
                                "condition" => {
                                    rules.push(Condition {
                                        field: "title".into(),
                                        op: "contains".into(),
                                        value: String::new(),
                                    });
                                    rules.len() - 1
                                }
                                "group" => {
                                    rules.push(Any { rules: vec![] });
                                    rules.len() - 1
                                }
                                _ => command
                                    .parse::<usize>()
                                    .ok()
                                    .filter(|&i| i < rules.len())
                                    .ok_or("Choose a rule in this group")?,
                            };
                            if let Condition { value, .. } = &rules[index] {
                                self.fields.insert("rule_value".into(), value.clone());
                                self.dynamic_editing = "rule_value".into();
                            }
                            draft.path.push(index);
                            draft.page = 0;
                        }
                    },
                    Condition { field, op, .. } => {
                        if collections::FIELDS.contains(&command) {
                            *field = command.into();
                            let choices = collection_comparisons(field);
                            if !choices.contains(&op.as_str()) {
                                *op = choices[0].into();
                            }
                        } else if collection_comparisons(field).contains(&command) {
                            *op = command.into();
                        } else if command != "value" {
                            return Err("Choose a field or comparison".into());
                        }
                        self.dynamic_editing = "rule_value".into();
                    }
                }
            }
        }
        Ok(())
    }
}

fn collection_comparisons(field: &str) -> &'static [&'static str] {
    if collections::NUMERIC_FIELDS.contains(&field) {
        &collections::NUMERIC_OPS
    } else {
        &collections::TEXT_OPS
    }
}

impl App {
    fn draw_collection_rules(&mut self, c: &mut Canvas, x: i32, w: i32, h: i32) {
        use CollectionRule::*;
        let draft = self.operation.collection_editor.as_mut().unwrap();
        let depth = draft.path.len();
        let per_page = ((h - 430) / 44).max(1) as usize;
        let page = draft.page;
        let node = draft.current();
        c.txt(x, 108, w, "Collection rules", 24, true, WHITE);
        let mut buttons = Vec::new();
        match node {
            Condition { field, op, value } => {
                c.txt(x, 160, w, "Field", 15, true, SOFT);
                let col = w / 4;
                for (i, &key) in collections::FIELDS.iter().enumerate() {
                    let caption = match key {
                        "duration" => "Duration (s)".into(),
                        "size" => "Size (bytes)".into(),
                        _ => key.replace('_', " "),
                    };
                    buttons.push((
                        i as i32 % 4 * col,
                        185 + i as i32 / 4 * 42,
                        col - 6,
                        key.to_owned(),
                        caption,
                        key == field.as_str(),
                    ));
                }
                c.txt(x, 280, w, "Comparison", 15, true, SOFT);
                for (i, &key) in collection_comparisons(field).iter().enumerate() {
                    buttons.push((
                        i as i32 % 3 * (w / 3),
                        304 + i as i32 / 3 * 42,
                        w / 3 - 6,
                        key.to_owned(),
                        key.replace('_', " "),
                        key == op.as_str(),
                    ));
                }
                c.txt(x, 400, w, "Value", 15, true, SOFT);
                buttons.push((
                    0,
                    424,
                    w,
                    "value".into(),
                    if value.is_empty() {
                        "Type a value".into()
                    } else {
                        value.clone()
                    },
                    true,
                ));
            }
            _ => {
                let all = matches!(node, All { .. });
                let (All { rules } | Any { rules }) = node else {
                    unreachable!()
                };
                let pages = rules.len().div_ceil(per_page).max(1);
                let page = page.min(pages - 1);
                c.txt(
                    x,
                    154,
                    w,
                    &format!(
                        "Group level {}   ·   {} rules   ·   Page {} of {pages}",
                        depth + 1,
                        rules.len(),
                        page + 1
                    ),
                    15,
                    true,
                    SOFT,
                );
                for (i, key, label, active) in [
                    (0, "all", "All (AND)", all),
                    (1, "any", "Any (OR)", !all),
                    (2, "condition", "+ Condition", false),
                    (3, "group", "+ Group", false),
                ] {
                    buttons.push((
                        i * (w / 4),
                        188,
                        w / 4 - 6,
                        key.to_owned(),
                        label.to_owned(),
                        active,
                    ));
                }
                if rules.is_empty() {
                    c.txt(
                        x,
                        252,
                        w,
                        "Add a condition or nest another group here.",
                        15,
                        false,
                        SOFT,
                    );
                }
                for (i, rule) in rules
                    .iter()
                    .enumerate()
                    .skip(page * per_page)
                    .take(per_page)
                {
                    buttons.push((
                        0,
                        244 + (i % per_page) as i32 * 44,
                        w,
                        i.to_string(),
                        format!("{}    {}", i + 1, collections::rule_summary(rule)),
                        false,
                    ));
                }
                if page > 0 {
                    buttons.push((w - 168, 106, 78, "prev".into(), "Back".into(), false));
                }
                if page + 1 < pages {
                    buttons.push((w - 82, 106, 78, "next".into(), "Next".into(), false));
                }
                draft.page = page;
            }
        }
        if depth > 0 {
            buttons.push((0, h - 125, 146, "up".into(), "Parent group".into(), false));
            buttons.push((154, h - 125, 96, "remove".into(), "Remove".into(), false));
        }
        buttons.push((
            w - 222,
            h - 125,
            94,
            "cancel".into(),
            "Cancel".into(),
            false,
        ));
        buttons.push((
            w - 120,
            h - 125,
            120,
            "apply".into(),
            "Apply rules".into(),
            true,
        ));
        for (left, top, width, command, label, selected) in buttons {
            self.btn(
                c,
                x + left,
                top,
                width,
                36,
                &format!("op:rule:{command}"),
                &label,
                if selected { 2 } else { 0 },
            );
        }
        c.txt(x, h - 76, w, &self.operation.result, 14, false, AMBER);
    }
}
