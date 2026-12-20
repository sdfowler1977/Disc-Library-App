use disc_library::capture_playbooks::{
    self, with_limits, Expression, Playbook, PlaybookLimits, Value, VariableTable,
};

struct FileExecutor;

impl capture_playbooks::ActionExecutor for FileExecutor {
    fn execute(
        &self,
        _action: &capture_playbooks::Action,
        _variables: &VariableTable,
    ) -> Result<(), String> {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(std::env::current_dir().map_err(|error| error.to_string())?)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }
}

#[test]
fn public_policy_controls_parse_and_eval_without_global_limits() {
    let limits = PlaybookLimits::from_json(&serde_json::json!({
        "playbook_lines": 2,
        "eval_steps": 1
    }))
    .unwrap();
    assert!(with_limits(&limits, || Playbook::parse("# Capture\ntext\nmore")).is_err());
    assert!(Playbook::parse("# Capture\ntext\nmore").is_ok());
    let expression = Expression::parse("1 + 2").unwrap();
    assert!(with_limits(&limits, || expression.eval(&VariableTable::new())).is_err());
    assert_eq!(
        expression.eval(&VariableTable::new()).unwrap(),
        Value::Num(3.0)
    );
}

#[test]
fn runner_reports_scoped_action_failure_with_source_line() {
    let playbook = Playbook::parse("# Capture\n```action\ncapture_start\n```\n").unwrap();
    let state = VariableTable::new();
    assert!(state.is_empty());
    assert_eq!(state.names().count(), 0);
    let report = capture_playbooks::run(&playbook, &state, &FileExecutor).unwrap();
    assert_eq!(report.playbook, "Capture");
    assert_eq!(report.failures.len(), 1);
    assert_eq!(report.failures[0].line, 3);
    assert!(!report.failures[0].error.is_empty());
    assert_eq!(Value::Str("text".into()).as_str(), Some("text"));
    assert_eq!(Expression::parse("true").unwrap().source(), "true");
}
