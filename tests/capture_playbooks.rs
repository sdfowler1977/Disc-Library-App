//! Checks for the capture playbooks module: the runtime-configurable
//! bounds, the expression engine and the runner.
//!
//! The checks prove: the defaults are the product's starting point, not
//! fixed ceilings - every bound is a field of `PlaybookLimits` and no
//! artificial upper ceiling stands above a bound itself; an input the
//! defaults refuse is admitted when the bound is raised (variables, lines,
//! line length, triggers, actions, expression source length, nesting depth,
//! evaluation steps, table names, table values, table size and substituted
//! string length); the variable table enforces its configured bounds; and
//! a playbook runs - its conditions evaluated and its arguments substituted
//! - under the bounds it was configured with.
//!
//! The module is included by path so it is tested standalone, exactly as it
//! ships, without the product's module tree.

#[path = "../src/capture_playbooks.rs"]
mod capture_playbooks;

use capture_playbooks::{
    interpolate_with, run, Action, ActionExecutor, Expression, Playbook, PlaybookLimits,
    VariableTable, Value,
};

/// An executor that records the label of every action it runs.
struct Recorder(std::sync::Mutex<Vec<String>>);

impl Recorder {
    fn new() -> Self {
        Recorder(std::sync::Mutex::new(Vec::new()))
    }

    fn ran(&self) -> Vec<String> {
        self.0.lock().unwrap().clone()
    }
}

impl ActionExecutor for Recorder {
    fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
        self.0
            .lock()
            .unwrap()
            .push(format!("{}({})", action.command, action.arguments.len()));
        Ok(())
    }
}

/// An executor that records the first argument value of the action it runs.
struct Spy(std::sync::Mutex<Option<String>>);

impl ActionExecutor for Spy {
    fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
        *self.0.lock().unwrap() = action.arguments.first().map(|(_, v)| v.clone());
        Ok(())
    }
}

#[test]
fn the_default_bounds_are_the_products_starting_point() {
    let limits = PlaybookLimits::default();
    assert_eq!(limits.playbook_bytes, 1 << 20);
    assert_eq!(limits.playbook_lines, 4096);
    assert_eq!(limits.line_len, 8192);
    assert_eq!(limits.variables, 64);
    assert_eq!(limits.name_len, 64);
    assert_eq!(limits.value_len, 4096);
    assert_eq!(limits.triggers, 32);
    assert_eq!(limits.actions, 256);
    assert_eq!(limits.expression_len, 4096);
    assert_eq!(limits.ast_depth, 32);
    assert_eq!(limits.eval_steps, 100_000);
    assert_eq!(limits.string_len, 65_536);
}

#[test]
fn more_variables_than_the_default_bound_parse_when_the_bound_is_raised() {
    let mut source = String::from("# Many variables\n\n| Variable | Value |\n| --- | --- |\n");
    for i in 0..=64 {
        source.push_str(&format!("| v{i} | {i} |\n"));
    }

    // The sixty-fifth variable crosses the default count bound.
    let e = Playbook::parse(&source).unwrap_err();
    assert!(e.message.contains("variables"), "{}", e.message);

    // A configured bound admits it, and the playbook carries exactly the
    // bounds it was configured with.
    let limits = PlaybookLimits {
        variables: 128,
        ..PlaybookLimits::default()
    };
    let playbook = Playbook::parse_with(&source, &limits).unwrap();
    assert_eq!(playbook.variables.len(), 65);
    assert_eq!(
        playbook.variables.get("v64"),
        Some(&Value::Str("64".to_string()))
    );
    assert_eq!(*playbook.limits(), limits);
}

#[test]
fn more_lines_and_a_longer_line_parse_when_the_bounds_are_raised() {
    // More lines than the default count bound.
    let many = format!("{}\n", "x\n".repeat(4097));
    let e = Playbook::parse(&many).unwrap_err();
    assert!(e.message.contains("lines"), "{}", e.message);

    // One line longer than the default line bound.
    let long = format!("{}\n", "y".repeat(8193));
    let e = Playbook::parse(&long).unwrap_err();
    assert!(e.message.contains("line exceeds"), "{}", e.message);

    // A configured bound admits both.
    let limits = PlaybookLimits {
        playbook_lines: 8192,
        line_len: 16_384,
        ..PlaybookLimits::default()
    };
    let playbook = Playbook::parse_with(&many, &limits).unwrap();
    assert!(playbook.base_actions.is_empty());
    assert!(playbook.triggers.is_empty());
    let playbook = Playbook::parse_with(&long, &limits).unwrap();
    assert!(playbook.base_actions.is_empty());
}

#[test]
fn more_triggers_and_more_actions_parse_when_the_bounds_are_raised() {
    let mut many_triggers = String::from("# Many triggers\n");
    for i in 0..33 {
        many_triggers
            .push_str(&format!("\n```trigger\nname: t{i}\nwhen: true\n```\n"));
    }
    // More triggers than the default count bound.
    let e = Playbook::parse(&many_triggers).unwrap_err();
    assert!(e.message.contains("triggers"), "{}", e.message);

    let mut one_big_block = String::from("# Many actions\n\n```trigger\nwhen: true\n```\n\n```action\n");
    for _ in 0..257 {
        one_big_block.push_str("capture_start\n");
    }
    one_big_block.push_str("```\n");
    // More actions than the default count bound.
    let e = Playbook::parse(&one_big_block).unwrap_err();
    assert!(e.message.contains("actions"), "{}", e.message);

    // A configured bound admits both.
    let limits = PlaybookLimits {
        triggers: 64,
        actions: 512,
        ..PlaybookLimits::default()
    };
    let playbook = Playbook::parse_with(&many_triggers, &limits).unwrap();
    assert_eq!(playbook.triggers.len(), 33);
    let playbook = Playbook::parse_with(&one_big_block, &limits).unwrap();
    assert_eq!(playbook.triggers[0].actions.len(), 257);
}

#[test]
fn a_deeper_expression_parses_when_the_depth_bound_is_raised() {
    // Nesting deeper than the default depth bound is refused.
    let deep = format!("{}1{}", "(".repeat(40), ")".repeat(40));
    let e = Expression::parse(&deep).unwrap_err();
    assert!(e.message.contains("deeper"), "{}", e.message);

    // A configured depth admits nesting far beyond the default.
    let wide = format!("{}1{}", "(".repeat(300), ")".repeat(300));
    let limits = PlaybookLimits {
        ast_depth: 2000,
        ..PlaybookLimits::default()
    };
    let expr = Expression::parse_with(&wide, &limits).unwrap();
    assert_eq!(
        expr.eval_with(&VariableTable::new(), &limits).unwrap(),
        Value::Num(1.0)
    );
}

#[test]
fn a_longer_expression_parses_when_the_source_bound_is_raised() {
    // An expression longer than the default source bound, held at a shallow
    // tree depth by two long string literals.
    let source = format!("'{}' + '{}'", "a".repeat(3000), "b".repeat(3000));
    assert!(source.len() > PlaybookLimits::default().expression_len);
    let e = Expression::parse(&source).unwrap_err();
    assert!(e.message.contains("byte bound"), "{}", e.message);

    // A configured bound admits it, and it evaluates.
    let limits = PlaybookLimits {
        expression_len: 16_384,
        ..PlaybookLimits::default()
    };
    let expr = Expression::parse_with(&source, &limits).unwrap();
    assert_eq!(
        expr.eval_with(&VariableTable::new(), &limits).unwrap(),
        Value::Str(format!("{}{}", "a".repeat(3000), "b".repeat(3000)))
    );
}

#[test]
fn the_evaluation_walk_stops_at_the_configured_step_bound() {
    // A balanced chain of additions: 262_143 nodes, deep enough to cross
    // the default step bound at a shallow nesting depth.
    let mut source = String::from("1");
    for _ in 0..17 {
        source = format!("({source} + {source})");
    }
    assert!(source.len() > PlaybookLimits::default().expression_len);
    assert!(Expression::parse(&source).is_err());

    let limits = PlaybookLimits {
        expression_len: 1 << 20,
        ..PlaybookLimits::default()
    };
    let expr = Expression::parse_with(&source, &limits).unwrap();
    let empty = VariableTable::new();

    // The default step bound stops the walk.
    let e = expr.eval(&empty).unwrap_err();
    assert!(e.message.contains("step bound"), "{}", e.message);

    // A configured step bound admits the whole walk.
    let limits = PlaybookLimits {
        expression_len: 1 << 20,
        eval_steps: 400_000,
        ..PlaybookLimits::default()
    };
    let expr = Expression::parse_with(&source, &limits).unwrap();
    assert_eq!(
        expr.eval_with(&empty, &limits).unwrap(),
        Value::Num(131_072.0)
    );
}

#[test]
fn the_variable_table_enforces_its_configured_bounds() {
    let limits = PlaybookLimits {
        name_len: 8,
        value_len: 16,
        variables: 2,
        ..PlaybookLimits::default()
    };
    let mut table = VariableTable::with_limits(limits);

    // A name past the configured name bound.
    let e = table.insert("ninechars", Value::Num(1.0)).unwrap_err();
    assert!(e.message.contains("name exceeds"), "{}", e.message);

    // A value past the configured value bound.
    let e = table
        .insert("ok", Value::Str("x".repeat(17)))
        .unwrap_err();
    assert!(e.message.contains("byte bound"), "{}", e.message);

    // The table holds two entries; a third crosses the count bound.
    table.insert("a", Value::Num(1.0)).unwrap();
    table.insert("b", Value::Num(2.0)).unwrap();
    let e = table.insert("c", Value::Num(3.0)).unwrap_err();
    assert!(
        e.message.contains("more than 2 variables"),
        "{}",
        e.message
    );

    // Replacing an existing name does not grow the table.
    table.insert("a", Value::Num(9.0)).unwrap();
    assert_eq!(table.len(), 2);
    assert_eq!(table.get("a"), Some(&Value::Num(9.0)));

    // The default table bounds its entries at the default values.
    let mut defaults = VariableTable::new();
    assert!(defaults.insert(&"n".repeat(65), Value::Num(1.0)).is_err());
    assert!(defaults.insert("v", Value::Str("x".repeat(4097))).is_err());
    defaults.insert("v", Value::Str("x".repeat(4096))).unwrap();
    for i in 0..63 {
        defaults
            .insert(&format!("k{i}"), Value::Num(i as f64))
            .unwrap();
    }
    assert!(defaults.insert("overflow", Value::Num(1.0)).is_err());
}

#[test]
fn interpolation_stays_within_the_configured_string_bound() {
    let big = "z".repeat(40_000);

    // The default table refuses a value past its value bound.
    let mut defaults = VariableTable::new();
    assert!(defaults.insert("v", Value::Str(big.clone())).is_err());

    // A configured table holds it.
    let limits = PlaybookLimits {
        value_len: 65_536,
        ..PlaybookLimits::default()
    };
    let mut table = VariableTable::with_limits(limits);
    table.insert("v", Value::Str(big.clone())).unwrap();

    // The default string bound refuses the doubled substitution.
    let e = interpolate_with("{v}{v}", &table, &PlaybookLimits::default()).unwrap_err();
    assert!(
        e.message.contains("substituted text exceeds"),
        "{}",
        e.message
    );

    // A configured string bound admits it.
    let limits = PlaybookLimits {
        string_len: 200_000,
        ..PlaybookLimits::default()
    };
    let out = interpolate_with("{v}{v}", &table, &limits).unwrap();
    assert_eq!(out.len(), 80_000);
    assert_eq!(out, big.repeat(2));
}

#[test]
fn a_playbook_runs_its_condition_under_the_bounds_it_was_configured_with() {
    // A condition longer than the default expression source bound but
    // inside the default line bound.
    let condition = format!("{}true", "true and ".repeat(500));
    assert!(condition.len() > PlaybookLimits::default().expression_len);
    let source = format!(
        "# Long condition\n\n```trigger\nname: long\nwhen: {condition}\n```\n\n```action\ncapture_start\n```\n"
    );

    // The default expression bound refuses the condition at parse time.
    let e = Playbook::parse(&source).unwrap_err();
    assert!(e.message.contains("byte bound"), "{}", e.message);

    // A configured bound admits it, and the run evaluates the condition and
    // runs the trigger's actions under the configured bounds.
    let limits = PlaybookLimits {
        expression_len: 1 << 14,
        ..PlaybookLimits::default()
    };
    let playbook = Playbook::parse_with(&source, &limits).unwrap();
    let recorder = Recorder::new();
    let report = run(&playbook, &VariableTable::new(), &recorder).unwrap();
    assert_eq!(report.playbook, "Long condition");
    assert_eq!(report.triggers_fired, vec!["long".to_string()]);
    assert_eq!(report.actions_run, 1);
    assert!(report.failures.is_empty());
    assert_eq!(recorder.ran(), vec!["capture_start(0)".to_string()]);
}

#[test]
fn a_playbook_substitutes_its_arguments_under_its_configured_bounds() {
    let big = "z".repeat(100_000);
    let source = format!(
        "# Big substitution\n\n| Variable | Value |\n| --- | --- |\n| v | {big} |\n\n```trigger\nwhen: true\n```\n\n```action\nnote text=\"{{v}}\"\n```\n"
    );

    // The default line bound refuses the large table row at parse time.
    let e = Playbook::parse(&source).unwrap_err();
    assert!(e.message.contains("line exceeds"), "{}", e.message);

    // A configured bound admits it, and the run substitutes the whole value
    // into the action argument under the configured bounds.
    let limits = PlaybookLimits {
        line_len: 1 << 18,
        value_len: 150_000,
        string_len: 150_000,
        ..PlaybookLimits::default()
    };
    let playbook = Playbook::parse_with(&source, &limits).unwrap();
    let spy = Spy(std::sync::Mutex::new(None));
    let report = run(&playbook, &VariableTable::new(), &spy).unwrap();
    assert_eq!(report.actions_run, 1);
    assert!(report.failures.is_empty());
    assert_eq!(spy.0.lock().unwrap().as_deref(), Some(big.as_str()));
}

#[test]
fn no_artificial_ceiling_stands_above_any_bound() {
    // Every bound set to the largest value the type carries: no ceiling
    // stands above any of them.
    let limits = PlaybookLimits {
        playbook_bytes: usize::MAX,
        playbook_lines: usize::MAX,
        line_len: usize::MAX,
        variables: usize::MAX,
        name_len: usize::MAX,
        value_len: usize::MAX,
        triggers: usize::MAX,
        actions: usize::MAX,
        expression_len: usize::MAX,
        ast_depth: usize::MAX,
        eval_steps: usize::MAX,
        string_len: usize::MAX,
    };

    let mut source = String::from("# Ceiling-free\n\n| Variable | Value |\n| --- | --- |\n");
    for i in 0..200 {
        source.push_str(&format!("| v{i} | {i} |\n"));
    }
    for i in 0..3 {
        source.push_str(&format!(
            "\n```trigger\nname: t{i}\nwhen: true\n```\n\n```action\ncapture_start\n```\n"
        ));
    }
    let playbook = Playbook::parse_with(&source, &limits).unwrap();
    assert_eq!(playbook.variables.len(), 200);
    assert_eq!(playbook.triggers.len(), 3);
    // The playbook carries exactly the configured bounds: nothing clamps
    // or ceilings them on the way in.
    assert_eq!(*playbook.limits(), limits);

    // A deeply nested expression parses and evaluates under the configured
    // depth and step bounds.
    let deep = format!("{}1{}", "(".repeat(300), ")".repeat(300));
    let expr = Expression::parse_with(&deep, &limits).unwrap();
    assert_eq!(
        expr.eval_with(&VariableTable::new(), &limits).unwrap(),
        Value::Num(1.0)
    );
}