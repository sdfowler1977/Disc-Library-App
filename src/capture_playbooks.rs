//! Markdown playbooks: a parser, a runner and an expression engine.
//!
//! A playbook is a Markdown file that describes capture automation. It
//! carries a title, a table that names the variables the automation uses,
//! fenced `trigger` blocks that hold a condition, and fenced `action`
//! blocks that hold the steps a fired trigger runs. An action block that
//! follows a trigger belongs to that trigger; an action block that precedes
//! every trigger is the playbook's base steps and runs first, unconditionally.
//!
//! The file format is a subset of Markdown:
//!
//! - a heading names the playbook;
//! - a table with a header row, a separator row and data rows defines
//!   variables (`| name | value |`);
//! - a ```trigger block holds `name:` and `when:` lines; the condition is
//!   one line of expression;
//! - an ```action block holds one step per line: a command followed by
//!   `key=value` arguments, where a value may be quoted to carry spaces;
//! - every other line is prose and is kept, unread.
//!
//! The expression engine is deliberately not Turing complete. Its grammar
//! offers variables, comparisons, boolean logic, arithmetic and `{name}`
//! templates, and nothing else: there are no loops, no assignments and no
//! calls, so every evaluation is one walk of a finite tree. The walk is
//! optionally bounded by a caller's resource policy. Parsing also limits
//! recursive nesting to protect the thread stack; callers may tune that
//! limit for their execution environment. The result of a given expression over a given variable table is
//! always the same, on every run and on every platform.
//!
//! Validation errors carry the line that caused them. A malformed playbook
//! fails only itself: parsing returns an error for that file and touches
//! nothing else - not the studio, not the other playbooks.
//!
//! The module starts no external program, holds no unsafe code and depends
//! only on the standard library.

use std::collections::BTreeMap;
use std::fmt;

// ---------------------------------------------------------------------------
// Resource policy
// ---------------------------------------------------------------------------
/// Explicit resource limits for a playbook operation. `None` disables a
/// content limit. Nesting retains a stack-safety limit by default.
#[derive(Clone, Debug)]
pub struct PlaybookLimits {
    pub playbook_bytes: Option<usize>,
    pub playbook_lines: Option<usize>,
    pub line_len: Option<usize>,
    pub variables: Option<usize>,
    pub name_len: Option<usize>,
    pub value_len: Option<usize>,
    pub triggers: Option<usize>,
    pub actions: Option<usize>,
    pub expression_len: Option<usize>,
    pub ast_depth: Option<usize>,
    pub eval_steps: Option<usize>,
    pub string_len: Option<usize>,
}

impl Default for PlaybookLimits {
    fn default() -> Self {
        Self {
            playbook_bytes: None,
            playbook_lines: None,
            line_len: None,
            variables: None,
            name_len: None,
            value_len: None,
            triggers: None,
            actions: None,
            expression_len: None,
            ast_depth: None,
            eval_steps: None,
            string_len: None,
        }
    }
}

impl PlaybookLimits {
    /// Read optional per-operation resource limits from a settings object.
    /// Absent or null fields leave the corresponding limit disabled.
    pub fn from_json(value: &serde_json::Value) -> Result<Self, String> {
        let object = value
            .as_object()
            .ok_or("playbook limits must be an object")?;
        let mut limits = Self::default();
        for (key, value) in object {
            let parsed = if value.is_null() {
                None
            } else {
                let number = value
                    .as_u64()
                    .ok_or_else(|| format!("{key} must be a nonnegative integer or null"))?;
                Some(
                    usize::try_from(number)
                        .map_err(|_| format!("{key} exceeds this platform's address space"))?,
                )
            };
            match key.as_str() {
                "playbook_bytes" => limits.playbook_bytes = parsed,
                "playbook_lines" => limits.playbook_lines = parsed,
                "line_len" => limits.line_len = parsed,
                "variables" => limits.variables = parsed,
                "name_len" => limits.name_len = parsed,
                "value_len" => limits.value_len = parsed,
                "triggers" => limits.triggers = parsed,
                "actions" => limits.actions = parsed,
                "expression_len" => limits.expression_len = parsed,
                "ast_depth" => limits.ast_depth = parsed,
                "eval_steps" => limits.eval_steps = parsed,
                "string_len" => limits.string_len = parsed,
                _ => return Err(format!("unknown playbook limit: {key}")),
            }
        }
        Ok(limits)
    }
}

thread_local! {
    static ACTIVE_LIMITS: std::cell::RefCell<PlaybookLimits> =
        std::cell::RefCell::new(PlaybookLimits::default());
}

fn limit(select: impl FnOnce(&PlaybookLimits) -> Option<usize>) -> usize {
    ACTIVE_LIMITS.with(|cell| select(&cell.borrow()).unwrap_or(usize::MAX))
}

/// Run a parse or evaluation with explicit limits, restoring the prior policy
/// even if the operation panics. Policies are isolated per thread.
pub fn with_limits<T>(limits: &PlaybookLimits, operation: impl FnOnce() -> T) -> T {
    struct Restore(PlaybookLimits);
    impl Drop for Restore {
        fn drop(&mut self) {
            ACTIVE_LIMITS.with(|cell| *cell.borrow_mut() = self.0.clone());
        }
    }
    let prior = ACTIVE_LIMITS.with(|cell| cell.replace(limits.clone()));
    let _restore = Restore(prior);
    operation()
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// A validation failure at a known line of the playbook.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlaybookError {
    /// The one-based line that caused the failure.
    pub line: usize,
    /// What is wrong with that line.
    pub message: String,
}

impl fmt::Display for PlaybookError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "line {}: {}", self.line, self.message)
    }
}

impl std::error::Error for PlaybookError {}

/// The result of a playbook operation, with a line-numbered error.
pub type R<T> = Result<T, PlaybookError>;

fn err(line: usize, message: impl Into<String>) -> PlaybookError {
    PlaybookError {
        line,
        message: message.into(),
    }
}

// ---------------------------------------------------------------------------
// Values
// ---------------------------------------------------------------------------

/// The value types the expression engine works with.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// A boolean.
    Bool(bool),
    /// A number. The engine uses one fixed-precision type so that the same
    /// expression yields the same number on every platform.
    Num(f64),
    /// A string.
    Str(String),
}

impl Value {
    /// The name of this value's type.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Bool(_) => "true or false",
            Value::Num(_) => "a number",
            Value::Str(_) => "text",
        }
    }

    /// The text this value substitutes into when a `{name}` template
    /// resolves to it.
    pub fn display(&self) -> String {
        match self {
            Value::Bool(b) => b.to_string(),
            Value::Num(n) => format_number(*n),
            Value::Str(s) => s.clone(),
        }
    }

    /// This value as a boolean, when it is one.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// This value as a number, when it is one.
    pub fn as_num(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }

    /// This value as text, when it is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Format a number deterministically: whole numbers read as integers, and
/// everything else uses the shortest exact decimal form.
fn format_number(n: f64) -> String {
    if n.is_finite() && n.fract() == 0.0 && n.abs() < 1e15 {
        format!("{}", n as i64)
    } else {
        format!("{n}")
    }
}

// ---------------------------------------------------------------------------
// The variable table
// ---------------------------------------------------------------------------

/// The named values an expression evaluates against. Entries are held in a
/// map with a fixed order, so evaluation never depends on hash order.
#[derive(Clone, Debug, Default)]
pub struct VariableTable {
    entries: BTreeMap<String, Value>,
}

impl VariableTable {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the table holds no entry.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The value one name holds, when it is present.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.entries.get(name)
    }

    /// Every name, in fixed order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    /// Insert or replace one entry. The name must be a plain identifier -
    /// letters, digits, underscore and dot, starting with a letter or an
    /// underscore - and the value must fit the size bounds.
    pub fn insert(&mut self, name: &str, value: Value) -> R<()> {
        let max_value_len = limit(|p| p.value_len);
        let max_variables = limit(|p| p.variables);
        validate_name(name).map_err(|e| err(1, e))?;
        if let Value::Str(s) = &value {
            if s.len() > max_value_len {
                return Err(err(
                    1,
                    format!("the value of {name} exceeds the {max_value_len}-byte bound"),
                ));
            }
        }
        if !self.entries.contains_key(name) && self.entries.len() >= max_variables {
            return Err(err(1, format!("more than {max_variables} variables")));
        }
        self.entries.insert(name.to_owned(), value);
        Ok(())
    }

    /// Copy every entry of another table over this one. Runtime state wins
    /// over a playbook's own defaults: the table the runner builds starts
    /// from the playbook and then takes the live state.
    pub fn extend_from(&mut self, other: &VariableTable) {
        for (name, value) in &other.entries {
            self.entries.insert(name.clone(), value.clone());
        }
    }
}

/// Check that a name is a plain identifier within the bounds.
fn validate_name(name: &str) -> Result<(), String> {
    let max_name_len = limit(|p| p.name_len);
    if name.is_empty() {
        return Err("an empty name".to_string());
    }
    if name.len() > max_name_len {
        return Err(format!("the name exceeds the {max_name_len}-byte bound"));
    }
    let mut chars = name.chars();
    let first = chars.next().unwrap_or(' ');
    if !(first.is_ascii_alphabetic() || first == '_') {
        return Err(format!(
            "the name '{name}' does not start with a letter or underscore"
        ));
    }
    for c in chars {
        if !(c.is_ascii_alphanumeric() || c == '_' || c == '.') {
            return Err(format!("the name '{name}' carries an unexpected character"));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The expression engine
// ---------------------------------------------------------------------------

/// A comparison operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareOp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less.
    Lt,
    /// At most.
    Le,
    /// Greater.
    Gt,
    /// At least.
    Ge,
}

/// An arithmetic operator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithOp {
    /// Plus, or text concatenation.
    Add,
    /// Minus.
    Sub,
    /// Times.
    Mul,
    /// Divided by.
    Div,
    /// Remainder.
    Mod,
}

/// One node of the expression tree.
#[derive(Debug)]
pub enum Node {
    /// A literal value.
    Literal(Value),
    /// A variable by name.
    Variable(String),
    /// A `{name}` template, which resolves to the same value as the bare
    /// name but is kept distinct so a template misuse stays reportable.
    Template(String),
    /// Logical negation.
    Not(Box<Node>),
    /// Conjunction.
    And(Box<Node>, Box<Node>),
    /// Disjunction.
    Or(Box<Node>, Box<Node>),
    /// A comparison of two operands.
    Compare(CompareOp, Box<Node>, Box<Node>),
    /// An arithmetic operation over two operands.
    Arith(ArithOp, Box<Node>, Box<Node>),
}

impl Clone for Node {
    fn clone(&self) -> Self {
        let mut visit = vec![(self, false)];
        let mut built = Vec::new();
        while let Some((node, ready)) = visit.pop() {
            if !ready {
                visit.push((node, true));
                match node {
                    Node::Not(inner) => visit.push((inner, false)),
                    Node::And(left, right)
                    | Node::Or(left, right)
                    | Node::Compare(_, left, right)
                    | Node::Arith(_, left, right) => {
                        visit.push((right, false));
                        visit.push((left, false));
                    }
                    _ => {}
                }
                continue;
            }
            let copy = match node {
                Node::Literal(value) => Node::Literal(value.clone()),
                Node::Variable(name) => Node::Variable(name.clone()),
                Node::Template(name) => Node::Template(name.clone()),
                Node::Not(_) => Node::Not(Box::new(built.pop().unwrap())),
                Node::And(_, _) => {
                    let right = built.pop().unwrap();
                    let left = built.pop().unwrap();
                    Node::And(Box::new(left), Box::new(right))
                }
                Node::Or(_, _) => {
                    let right = built.pop().unwrap();
                    let left = built.pop().unwrap();
                    Node::Or(Box::new(left), Box::new(right))
                }
                Node::Compare(op, _, _) => {
                    let right = built.pop().unwrap();
                    let left = built.pop().unwrap();
                    Node::Compare(*op, Box::new(left), Box::new(right))
                }
                Node::Arith(op, _, _) => {
                    let right = built.pop().unwrap();
                    let left = built.pop().unwrap();
                    Node::Arith(*op, Box::new(left), Box::new(right))
                }
            };
            built.push(copy);
        }
        built.pop().unwrap()
    }
}

impl Drop for Node {
    fn drop(&mut self) {
        fn detach(node: &mut Node, pending: &mut Vec<Box<Node>>) {
            let empty = || Box::new(Node::Literal(Value::Bool(false)));
            match node {
                Node::Not(inner) => pending.push(std::mem::replace(inner, empty())),
                Node::And(left, right)
                | Node::Or(left, right)
                | Node::Compare(_, left, right)
                | Node::Arith(_, left, right) => {
                    pending.push(std::mem::replace(left, empty()));
                    pending.push(std::mem::replace(right, empty()));
                }
                _ => {}
            }
        }
        let mut pending = Vec::new();
        detach(self, &mut pending);
        while let Some(mut child) = pending.pop() {
            detach(&mut child, &mut pending);
        }
    }
}

/// A parsed expression. The tree is finite by construction: the grammar has
/// no loops, no assignments and no calls, and the parser bounds the source
/// length and the nesting depth.
#[derive(Clone, Debug)]
pub struct Expression {
    root: Node,
    source: String,
}

impl Expression {
    /// Parse one expression. The source is a single line; the parser
    /// bounds its length and refuses nesting deeper than the bound.
    pub fn parse(source: &str) -> R<Expression> {
        let max_expression_len = limit(|p| p.expression_len);
        if source.len() > max_expression_len {
            return Err(err(
                1,
                format!("the expression exceeds the {max_expression_len}-byte bound"),
            ));
        }
        let tokens = tokenize(source)?;
        let root = parse_tokens(tokens)?;
        Ok(Expression {
            root,
            source: source.to_owned(),
        })
    }

    /// The source this expression was parsed from.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Evaluate the expression against a variable table. Every evaluation
    /// is one walk of the finite tree, counted against the step bound, so
    /// the walk always ends.
    pub fn eval(&self, variables: &VariableTable) -> R<Value> {
        let mut steps = 0usize;
        eval_node(&self.root, variables, &mut steps)
    }

    /// Statically verify that this expression can produce a boolean trigger
    /// condition and contains no impossible literal arithmetic or division by zero.
    pub fn validate_condition(&self) -> Result<(), String> {
        validate_bool_node(&self.root)
    }
}

fn validate_value_node(node: &Node) -> Result<(), String> {
    match node {
        Node::Literal(_) | Node::Variable(_) | Node::Template(_) => Ok(()),
        Node::Not(inner) => validate_bool_node(inner),
        Node::And(l, r) | Node::Or(l, r) => {
            validate_bool_node(l)?;
            validate_bool_node(r)
        }
        Node::Compare(op, l, r) => {
            validate_value_node(l)?;
            validate_value_node(r)?;
            if !matches!(op, CompareOp::Eq | CompareOp::Ne) {
                if let (Node::Literal(lv), Node::Literal(rv)) = (l.as_ref(), r.as_ref()) {
                    compare(*op, lv, rv).map_err(|e| e.message)?;
                }
            }
            Ok(())
        }
        Node::Arith(op, l, r) => {
            validate_value_node(l)?;
            validate_value_node(r)?;
            if matches!(op, ArithOp::Div | ArithOp::Mod) {
                if let Node::Literal(Value::Num(n)) = r.as_ref() {
                    if *n == 0.0 {
                        return Err("division by zero".to_owned());
                    }
                }
            }
            if let (Node::Literal(lv), Node::Literal(rv)) = (l.as_ref(), r.as_ref()) {
                arithmetic(*op, lv, rv).map_err(|e| e.message)?;
            }
            Ok(())
        }
    }
}

fn validate_bool_node(node: &Node) -> Result<(), String> {
    match node {
        Node::Literal(Value::Bool(_)) => Ok(()),
        Node::Literal(other) => Err(format!(
            "trigger condition evaluates to {}, expected true or false",
            other.type_name()
        )),
        Node::Arith(_, _, _) => Err(
            "trigger condition evaluates to an arithmetic value, expected true or false".to_owned(),
        ),
        Node::Variable(_) | Node::Template(_) => Ok(()),
        Node::Not(inner) => validate_bool_node(inner),
        Node::And(l, r) | Node::Or(l, r) => {
            validate_bool_node(l)?;
            validate_bool_node(r)
        }
        Node::Compare(_, _, _) => validate_value_node(node),
    }
}

/// Evaluate without consuming the call stack, preserving short-circuit logic.
fn eval_node(root: &Node, variables: &VariableTable, steps: &mut usize) -> R<Value> {
    enum Task<'a> {
        Enter(&'a Node),
        Not,
        AndLeft(&'a Node),
        OrLeft(&'a Node),
        AndRight,
        OrRight,
        Compare(CompareOp),
        Arith(ArithOp),
    }
    let max_eval_steps = limit(|p| p.eval_steps);
    let mut tasks = vec![Task::Enter(root)];
    let mut values = Vec::new();
    while let Some(task) = tasks.pop() {
        match task {
            Task::Enter(node) => {
                *steps = steps.saturating_add(1);
                if *steps > max_eval_steps {
                    return Err(err(
                        1,
                        format!("the expression exceeds the {max_eval_steps}-step bound"),
                    ));
                }
                match node {
                    Node::Literal(value) => values.push(value.clone()),
                    Node::Variable(name) | Node::Template(name) => {
                        values.push(lookup(name, variables)?)
                    }
                    Node::Not(inner) => {
                        tasks.push(Task::Not);
                        tasks.push(Task::Enter(inner));
                    }
                    Node::And(left, right) => {
                        tasks.push(Task::AndLeft(right));
                        tasks.push(Task::Enter(left));
                    }
                    Node::Or(left, right) => {
                        tasks.push(Task::OrLeft(right));
                        tasks.push(Task::Enter(left));
                    }
                    Node::Compare(op, left, right) => {
                        tasks.push(Task::Compare(*op));
                        tasks.push(Task::Enter(right));
                        tasks.push(Task::Enter(left));
                    }
                    Node::Arith(op, left, right) => {
                        tasks.push(Task::Arith(*op));
                        tasks.push(Task::Enter(right));
                        tasks.push(Task::Enter(left));
                    }
                }
            }
            Task::Not => {
                let value: Value = values.pop().unwrap();
                let b = value.as_bool().ok_or_else(|| {
                    err(
                        1,
                        format!("not expects true or false, got {}", value.type_name()),
                    )
                })?;
                values.push(Value::Bool(!b));
            }
            Task::AndLeft(right) => {
                let value: Value = values.pop().unwrap();
                let b = value.as_bool().ok_or_else(|| {
                    err(
                        1,
                        format!("and expects true or false, got {}", value.type_name()),
                    )
                })?;
                if b {
                    tasks.push(Task::AndRight);
                    tasks.push(Task::Enter(right));
                } else {
                    values.push(Value::Bool(false));
                }
            }
            Task::OrLeft(right) => {
                let value: Value = values.pop().unwrap();
                let b = value.as_bool().ok_or_else(|| {
                    err(
                        1,
                        format!("or expects true or false, got {}", value.type_name()),
                    )
                })?;
                if b {
                    values.push(Value::Bool(true));
                } else {
                    tasks.push(Task::OrRight);
                    tasks.push(Task::Enter(right));
                }
            }
            Task::AndRight | Task::OrRight => {
                let value: Value = values.pop().unwrap();
                let word = if matches!(task, Task::AndRight) {
                    "and"
                } else {
                    "or"
                };
                let b = value.as_bool().ok_or_else(|| {
                    err(
                        1,
                        format!("{word} expects true or false, got {}", value.type_name()),
                    )
                })?;
                values.push(Value::Bool(b));
            }
            Task::Compare(op) => {
                let right = values.pop().unwrap();
                let left = values.pop().unwrap();
                values.push(compare(op, &left, &right)?);
            }
            Task::Arith(op) => {
                let right = values.pop().unwrap();
                let left = values.pop().unwrap();
                values.push(arithmetic(op, &left, &right)?);
            }
        }
    }
    Ok(values.pop().unwrap())
}

/// Look one name up in the variable table.
fn lookup(name: &str, variables: &VariableTable) -> R<Value> {
    variables
        .get(name)
        .cloned()
        .ok_or_else(|| err(1, format!("the variable '{name}' is not defined")))
}

/// Compare two values. Equality crosses types - a number is never equal to
/// text - while ordering requires both sides to carry the same type.
fn compare(op: CompareOp, left: &Value, right: &Value) -> R<Value> {
    let equal = match (left, right) {
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Num(a), Value::Num(b)) => a == b,
        (Value::Str(a), Value::Str(b)) => a == b,
        _ => false,
    };
    match op {
        CompareOp::Eq => Ok(Value::Bool(equal)),
        CompareOp::Ne => Ok(Value::Bool(!equal)),
        _ => {
            let ordering = match (left, right) {
                (Value::Num(a), Value::Num(b)) => a.partial_cmp(b),
                (Value::Str(a), Value::Str(b)) => Some(a.cmp(b)),
                (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
                _ => None,
            };
            let ordering = ordering.ok_or_else(|| {
                err(
                    1,
                    format!(
                        "cannot order {} against {}",
                        left.type_name(),
                        right.type_name()
                    ),
                )
            })?;
            Ok(Value::Bool(match op {
                CompareOp::Lt => ordering.is_lt(),
                CompareOp::Le => ordering.is_le(),
                CompareOp::Gt => ordering.is_gt(),
                CompareOp::Ge => ordering.is_ge(),
                _ => false,
            }))
        }
    }
}

/// Apply an arithmetic operator. Addition joins two numbers or two texts;
/// every other operator works on numbers, and a zero divisor fails with a
/// reportable error instead of an unbounded value.
fn arithmetic(op: ArithOp, left: &Value, right: &Value) -> R<Value> {
    let max_string_len = limit(|p| p.string_len);
    if op == ArithOp::Add {
        if let (Value::Str(a), Value::Str(b)) = (left, right) {
            let joined = format!("{a}{b}");
            if joined.len() > max_string_len {
                return Err(err(
                    1,
                    format!("the joined text exceeds the {max_string_len}-byte bound"),
                ));
            }
            return Ok(Value::Str(joined));
        }
    }
    let a = left.as_num().ok_or_else(|| {
        err(
            1,
            format!("arithmetic expects numbers, got {}", left.type_name()),
        )
    })?;
    let b = right.as_num().ok_or_else(|| {
        err(
            1,
            format!("arithmetic expects numbers, got {}", right.type_name()),
        )
    })?;
    let result = match op {
        ArithOp::Add => a + b,
        ArithOp::Sub => a - b,
        ArithOp::Mul => a * b,
        ArithOp::Div => {
            if b == 0.0 {
                return Err(err(1, "division by zero".to_string()));
            }
            a / b
        }
        ArithOp::Mod => {
            if b == 0.0 {
                return Err(err(1, "the remainder divisor is zero".to_string()));
            }
            a % b
        }
    };
    Ok(Value::Num(result))
}

// ---------------------------------------------------------------------------
// The expression tokenizer and parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Token {
    Num(f64),
    Str(String),
    Ident(String),
    Template(String),
    Op(Op),
    LParen,
    RParen,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    And,
    Or,
    Not,
}

impl Token {
    fn describe(&self) -> String {
        match self {
            Token::Num(n) => format!("the number {}", format_number(*n)),
            Token::Str(_) => "text".to_string(),
            Token::Ident(name) => format!("the name '{name}'"),
            Token::Template(name) => format!("the template {{{name}}}"),
            Token::Op(op) => format!("the operator {op:?}"),
            Token::LParen => "opening bracket".to_string(),
            Token::RParen => "closing bracket".to_string(),
        }
    }
}

impl fmt::Debug for Op {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Op::Eq => "==",
            Op::Ne => "!=",
            Op::Lt => "<",
            Op::Le => "<=",
            Op::Gt => ">",
            Op::Ge => ">=",
            Op::Add => "+",
            Op::Sub => "-",
            Op::Mul => "*",
            Op::Div => "/",
            Op::Mod => "%",
            Op::And => "and",
            Op::Or => "or",
            Op::Not => "not",
        };
        f.write_str(name)
    }
}

/// Split an expression source into tokens.
fn tokenize(source: &str) -> R<Vec<Token>> {
    let chars: Vec<char> = source.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut i = 0usize;
    let mut column = 0usize;
    let total = chars.len();
    while i < total {
        let c = chars[i];
        column += 1;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < total && chars[i].is_ascii_digit() {
                i += 1;
            }
            if i < total && chars[i] == '.' && i + 1 < total && chars[i + 1].is_ascii_digit() {
                i += 1;
                while i < total && chars[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let text: String = chars[start..i].iter().collect();
            let value: f64 = text.parse().map_err(|_| {
                err(
                    1,
                    format!("column {column}: the number '{text}' is malformed"),
                )
            })?;
            tokens.push(Token::Num(value));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < total
                && (chars[i].is_ascii_alphanumeric() || chars[i] == '_' || chars[i] == '.')
            {
                i += 1;
            }
            tokens.push(Token::Ident(chars[start..i].iter().collect()));
            continue;
        }
        if c == '{' {
            let start = i + 1;
            let mut j = start;
            while j < total
                && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '.')
            {
                j += 1;
            }
            if j == start {
                return Err(err(
                    1,
                    format!("column {column}: the template holds no name"),
                ));
            }
            if j >= total || chars[j] != '}' {
                return Err(err(
                    1,
                    format!("column {column}: the template is not closed"),
                ));
            }
            tokens.push(Token::Template(chars[start..j].iter().collect()));
            i = j + 1;
            column += 1;
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = c;
            let start = i + 1;
            let mut j = start;
            while j < total && chars[j] != quote {
                j += 1;
            }
            if j >= total {
                return Err(err(1, format!("column {column}: the text is not closed")));
            }
            tokens.push(Token::Str(chars[start..j].iter().collect()));
            i = j + 1;
            column += 1;
            continue;
        }
        if c == '(' {
            tokens.push(Token::LParen);
            i += 1;
            continue;
        }
        if c == ')' {
            tokens.push(Token::RParen);
            i += 1;
            continue;
        }
        // Operators, matched longest first.
        let two: Option<(Op, usize)> = if i + 1 < total {
            let pair = [chars[i], chars[i + 1]];
            match pair {
                ['=', '='] => Some((Op::Eq, 2)),
                ['!', '='] => Some((Op::Ne, 2)),
                ['<', '='] => Some((Op::Le, 2)),
                ['>', '='] => Some((Op::Ge, 2)),
                ['&', '&'] => Some((Op::And, 2)),
                ['|', '|'] => Some((Op::Or, 2)),
                _ => None,
            }
        } else {
            None
        };
        if let Some((op, width)) = two {
            tokens.push(Token::Op(op));
            i += width;
            column += width;
            continue;
        }
        let one = match c {
            '=' => return Err(err(1, format!("column {column}: use == for equality"))),
            '!' => Op::Not,
            '<' => Op::Lt,
            '>' => Op::Gt,
            '+' => Op::Add,
            '-' => Op::Sub,
            '*' => Op::Mul,
            '/' => Op::Div,
            '%' => Op::Mod,
            '}' => {
                return Err(err(
                    1,
                    format!("column {column}: a closing template brace without an opening one"),
                ))
            }
            '&' | '|' => {
                return Err(err(
                    1,
                    format!(
                        "column {column}: use {} twice",
                        if c == '&' { "and" } else { "or" }
                    ),
                ))
            }
            other => {
                return Err(err(
                    1,
                    format!("column {column}: the unexpected character '{other}'"),
                ))
            }
        };
        tokens.push(Token::Op(one));
        i += 1;
    }
    Ok(tokens)
}

#[derive(Clone, Copy)]
enum Pending {
    Open,
    Neg,
    Not,
    Binary(Op),
}

fn precedence(op: Pending) -> u8 {
    match op {
        Pending::Open => 0,
        Pending::Binary(Op::Or) => 1,
        Pending::Binary(Op::And) => 2,
        Pending::Binary(Op::Eq | Op::Ne | Op::Lt | Op::Le | Op::Gt | Op::Ge) => 3,
        Pending::Binary(Op::Add | Op::Sub) => 4,
        Pending::Binary(Op::Mul | Op::Div | Op::Mod) => 5,
        Pending::Neg | Pending::Not => 6,
        Pending::Binary(Op::Not) => unreachable!(),
    }
}

fn apply_pending(pending: Pending, nodes: &mut Vec<Node>) -> R<()> {
    let missing = || err(1, "an operator is missing an operand");
    match pending {
        Pending::Open => Err(err(1, "a closing bracket is missing")),
        Pending::Neg => {
            let right = nodes.pop().ok_or_else(missing)?;
            nodes.push(Node::Arith(
                ArithOp::Sub,
                Box::new(Node::Literal(Value::Num(0.0))),
                Box::new(right),
            ));
            Ok(())
        }
        Pending::Not => {
            let right = nodes.pop().ok_or_else(missing)?;
            nodes.push(Node::Not(Box::new(right)));
            Ok(())
        }
        Pending::Binary(op) => {
            let right = nodes.pop().ok_or_else(missing)?;
            let left = nodes.pop().ok_or_else(missing)?;
            let node = match op {
                Op::Or => Node::Or(Box::new(left), Box::new(right)),
                Op::And => Node::And(Box::new(left), Box::new(right)),
                Op::Eq => Node::Compare(CompareOp::Eq, Box::new(left), Box::new(right)),
                Op::Ne => Node::Compare(CompareOp::Ne, Box::new(left), Box::new(right)),
                Op::Lt => Node::Compare(CompareOp::Lt, Box::new(left), Box::new(right)),
                Op::Le => Node::Compare(CompareOp::Le, Box::new(left), Box::new(right)),
                Op::Gt => Node::Compare(CompareOp::Gt, Box::new(left), Box::new(right)),
                Op::Ge => Node::Compare(CompareOp::Ge, Box::new(left), Box::new(right)),
                Op::Add => Node::Arith(ArithOp::Add, Box::new(left), Box::new(right)),
                Op::Sub => Node::Arith(ArithOp::Sub, Box::new(left), Box::new(right)),
                Op::Mul => Node::Arith(ArithOp::Mul, Box::new(left), Box::new(right)),
                Op::Div => Node::Arith(ArithOp::Div, Box::new(left), Box::new(right)),
                Op::Mod => Node::Arith(ArithOp::Mod, Box::new(left), Box::new(right)),
                Op::Not => unreachable!(),
            };
            nodes.push(node);
            Ok(())
        }
    }
}

fn parse_tokens(tokens: Vec<Token>) -> R<Node> {
    let mut nodes = Vec::new();
    let mut operators: Vec<Pending> = Vec::new();
    let mut expect_operand = true;
    let mut nesting = 0usize;
    let depth_limit = limit(|p| p.ast_depth);
    for token in tokens {
        if expect_operand {
            match token {
                Token::Num(n) => {
                    nodes.push(Node::Literal(Value::Num(n)));
                    expect_operand = false;
                }
                Token::Str(s) => {
                    nodes.push(Node::Literal(Value::Str(s)));
                    expect_operand = false;
                }
                Token::Template(name) => {
                    nodes.push(Node::Template(name));
                    expect_operand = false;
                }
                Token::Ident(name) => match name.as_str() {
                    "true" => {
                        nodes.push(Node::Literal(Value::Bool(true)));
                        expect_operand = false;
                    }
                    "false" => {
                        nodes.push(Node::Literal(Value::Bool(false)));
                        expect_operand = false;
                    }
                    "not" => operators.push(Pending::Not),
                    "and" | "or" => {
                        return Err(err(
                            1,
                            format!("the word '{name}' is out of place in the expression"),
                        ))
                    }
                    _ => {
                        nodes.push(Node::Variable(name));
                        expect_operand = false;
                    }
                },
                Token::Op(Op::Not) => operators.push(Pending::Not),
                Token::Op(Op::Sub) => operators.push(Pending::Neg),
                Token::LParen => {
                    nesting += 1;
                    if nesting > depth_limit {
                        return Err(err(
                            1,
                            format!("the expression nests deeper than {depth_limit} levels"),
                        ));
                    }
                    operators.push(Pending::Open);
                }
                other => return Err(err(1, format!("unexpected {}", other.describe()))),
            }
        } else {
            let binary = match token {
                Token::Op(Op::Not) => return Err(err(1, "unexpected negation after an operand")),
                Token::Op(op) => Some(op),
                Token::Ident(ref name) if name == "and" => Some(Op::And),
                Token::Ident(ref name) if name == "or" => Some(Op::Or),
                Token::RParen => {
                    if nesting == 0 {
                        return Err(err(1, "unexpected closing bracket"));
                    }
                    while let Some(top) = operators.pop() {
                        if matches!(top, Pending::Open) {
                            break;
                        }
                        apply_pending(top, &mut nodes)?;
                    }
                    nesting -= 1;
                    None
                }
                other => {
                    return Err(err(
                        1,
                        format!("unexpected {} after the expression", other.describe()),
                    ))
                }
            };
            if let Some(op) = binary {
                let incoming = Pending::Binary(op);
                while let Some(&top) = operators.last() {
                    if precedence(top) < precedence(incoming) {
                        break;
                    }
                    apply_pending(operators.pop().unwrap(), &mut nodes)?;
                }
                operators.push(incoming);
                expect_operand = true;
            }
        }
    }
    if expect_operand {
        return Err(err(1, "unexpected the end of the expression"));
    }
    while let Some(top) = operators.pop() {
        apply_pending(top, &mut nodes)?;
    }
    if nodes.len() != 1 {
        return Err(err(1, "the expression is malformed"));
    }
    Ok(nodes.pop().unwrap())
}
/// Replace every `{name}` template in a text with the value the variable
/// table holds for it. A name with no entry fails with a reportable error;
/// a brace that opens no template stays literal text.
pub fn interpolate(text: &str, variables: &VariableTable) -> R<String> {
    let max_string_len = limit(|p| p.string_len);
    let mut out = String::with_capacity(text.len().min(max_string_len));
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '{' {
            let start = i + 1;
            let mut j = start;
            while j < chars.len()
                && (chars[j].is_ascii_alphanumeric() || chars[j] == '_' || chars[j] == '.')
            {
                j += 1;
            }
            if j > start && j < chars.len() && chars[j] == '}' {
                let name: String = chars[start..j].iter().collect();
                let value = lookup(&name, variables)?;
                out.push_str(&value.display());
                i = j + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    if out.len() > max_string_len {
        return Err(err(
            1,
            format!("the substituted text exceeds the {max_string_len}-byte bound"),
        ));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Playbooks
// ---------------------------------------------------------------------------

/// One step of a playbook: a command with its arguments. Argument values
/// are raw text and may carry `{name}` templates.
#[derive(Clone, Debug)]
pub struct Action {
    /// The line the action was written on.
    pub line: usize,
    /// The command name.
    pub command: String,
    /// The arguments, in the order they were written.
    pub arguments: Vec<(String, String)>,
}

/// One trigger: a named condition and the actions it runs when true.
#[derive(Clone, Debug)]
pub struct Trigger {
    /// The line the trigger block opens on.
    pub line: usize,
    /// The trigger's name, when it carries one.
    pub name: Option<String>,
    /// The condition.
    pub when: Expression,
    /// The actions this trigger runs, in order.
    pub actions: Vec<Action>,
}

/// A parsed playbook.
#[derive(Clone, Debug)]
pub struct Playbook {
    /// The playbook's name, taken from its first heading.
    pub name: String,
    /// The variables the table defines.
    pub variables: VariableTable,
    /// The action blocks that precede every trigger. They run first,
    /// unconditionally.
    pub base_actions: Vec<Action>,
    /// The triggers, in the order they were written.
    pub triggers: Vec<Trigger>,
}

impl Playbook {
    /// Parse a playbook. Every failure carries the line that caused it.
    pub fn parse(source: &str) -> R<Playbook> {
        let max_playbook_bytes = limit(|p| p.playbook_bytes);
        let max_playbook_lines = limit(|p| p.playbook_lines);
        let max_line_len = limit(|p| p.line_len);
        if source.len() > max_playbook_bytes {
            return Err(err(
                1,
                format!("the playbook exceeds the {max_playbook_bytes}-byte bound"),
            ));
        }
        let mut p = ParseState::default();
        for (index, raw) in source.lines().enumerate() {
            let line = index + 1;
            if line > max_playbook_lines {
                return Err(err(
                    line,
                    format!("the playbook exceeds {max_playbook_lines} lines"),
                ));
            }
            if raw.len() > max_line_len {
                return Err(err(
                    line,
                    format!("the line exceeds the {max_line_len}-byte bound"),
                ));
            }
            let trimmed = raw.trim();
            if p.fence.is_some() {
                fence_line(&mut p, line, trimmed)?;
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("```") {
                flush_table(&mut p)?;
                open_fence(&mut p, line, rest.trim())?;
                continue;
            }
            if trimmed.starts_with('|') {
                p.table.push((line, split_row(trimmed)));
                continue;
            }
            flush_table(&mut p)?;
            if let Some(heading) = trimmed.strip_prefix('#') {
                heading_line(&mut p, line, heading)?;
            }
        }
        if let Some((_, open)) = p.fence {
            return Err(err(open, "the block is never closed"));
        }
        flush_table(&mut p)?;
        Ok(Playbook {
            name: p.name.unwrap_or_else(|| "Untitled".to_string()),
            variables: p.variables,
            base_actions: p.base_actions,
            triggers: p.triggers,
        })
    }
}

#[derive(Default)]
struct ParseState {
    name: Option<String>,
    variables: VariableTable,
    base_actions: Vec<Action>,
    triggers: Vec<Trigger>,
    /// The index of the trigger the next action block binds to.
    last_trigger: Option<usize>,
    /// The open fence: its kind and the line it opened on.
    fence: Option<(&'static str, usize)>,
    /// The raw lines collected inside the open fence.
    block: Vec<(usize, String)>,
    /// The raw rows collected for a table.
    table: Vec<(usize, Vec<String>)>,
}

/// Open a fenced block. Only trigger and action blocks exist; any other
/// label is a defect in the playbook, not a hint to ignore the block.
fn open_fence(p: &mut ParseState, line: usize, label: &str) -> R<()> {
    let kind = match label.to_ascii_lowercase().as_str() {
        "trigger" => "trigger",
        "action" => "action",
        other => {
            return Err(err(
                line,
                format!("the unknown block type '{other}'; a block is either trigger or action"),
            ))
        }
    };
    p.fence = Some((kind, line));
    p.block.clear();
    Ok(())
}

/// Handle one line inside an open fence: either it closes the fence, or it
/// is collected for the block.
fn fence_line(p: &mut ParseState, line: usize, trimmed: &str) -> R<()> {
    let max_triggers = limit(|p| p.triggers);
    let max_actions = limit(|p| p.actions);
    if let Some(rest) = trimmed.strip_prefix("```") {
        if !rest.trim().is_empty() {
            return Err(err(
                line,
                "the closing fence carries a label; close the block with bare backticks",
            ));
        }
        let (kind, open) = match p.fence {
            Some(pair) => pair,
            None => return Ok(()),
        };
        p.fence = None;
        let block = std::mem::take(&mut p.block);
        match kind {
            "trigger" => {
                let trigger = build_trigger(open, &block)?;
                if p.triggers.len() >= max_triggers {
                    return Err(err(open, format!("more than {max_triggers} triggers")));
                }
                p.last_trigger = Some(p.triggers.len());
                p.triggers.push(trigger);
            }
            _ => {
                let actions = build_actions(&block)?;
                match p.last_trigger {
                    Some(index) => {
                        let trigger = &mut p.triggers[index];
                        if trigger.actions.len() + actions.len() > max_actions {
                            return Err(err(open, format!("more than {max_actions} actions")));
                        }
                        trigger.actions.extend(actions);
                    }
                    None => {
                        if p.base_actions.len() + actions.len() > max_actions {
                            return Err(err(open, format!("more than {max_actions} actions")));
                        }
                        p.base_actions.extend(actions);
                    }
                }
            }
        }
        return Ok(());
    }
    if trimmed.is_empty() || trimmed.starts_with('#') {
        // A blank line or a comment inside a block is kept, unread.
        return Ok(());
    }
    p.block.push((line, trimmed.to_owned()));
    Ok(())
}

/// Build one trigger from the lines of its block.
fn build_trigger(open: usize, block: &[(usize, String)]) -> R<Trigger> {
    let max_name_len = limit(|p| p.name_len);
    let mut name: Option<String> = None;
    let mut when_source: Option<String> = None;
    let mut when_line = open;
    for (line, text) in block {
        let (key, value) = text
            .split_once(':')
            .ok_or_else(|| err(*line, "the trigger line is not a key: value pair"))?;
        let key = key.trim();
        let value = value.trim();
        match key {
            "name" => {
                if name.is_some() {
                    return Err(err(*line, "the trigger names itself twice"));
                }
                if value.is_empty() {
                    return Err(err(*line, "the trigger name is empty"));
                }
                if value.len() > max_name_len {
                    return Err(err(
                        *line,
                        format!("the trigger name exceeds the {max_name_len}-byte bound"),
                    ));
                }
                name = Some(value.to_owned());
            }
            "when" => {
                if when_source.is_some() {
                    return Err(err(*line, "the trigger states its condition twice"));
                }
                if value.is_empty() {
                    return Err(err(*line, "the trigger condition is empty"));
                }
                when_source = Some(value.to_owned());
                when_line = *line;
            }
            other => {
                return Err(err(
                    *line,
                    format!(
                        "the unknown trigger key '{other}'; a trigger names a name and a condition"
                    ),
                ))
            }
        }
    }
    let when_source =
        when_source.ok_or_else(|| err(open, "the trigger block states no condition"))?;
    let when = Expression::parse(&when_source)
        .map_err(|e| err(when_line, format!("the condition: {}", e.message)))?;
    Ok(Trigger {
        line: open,
        name,
        when,
        actions: Vec::new(),
    })
}

/// Build the actions of one action block.
fn build_actions(block: &[(usize, String)]) -> R<Vec<Action>> {
    let mut actions = Vec::with_capacity(block.len());
    for (line, text) in block {
        actions.push(build_action(*line, text)?);
    }
    Ok(actions)
}

/// Build one action: a command followed by key=value arguments.
fn build_action(line: usize, text: &str) -> R<Action> {
    let max_value_len = limit(|p| p.value_len);
    let tokens = split_action_tokens(line, text)?;
    if tokens.is_empty() {
        return Err(err(line, "the action line is empty"));
    }
    let command = tokens[0].clone();
    validate_name(&command).map_err(|e| err(line, format!("the action command: {e}")))?;
    let mut arguments: Vec<(String, String)> = Vec::new();
    for token in &tokens[1..] {
        let (key, value) = token.split_once('=').ok_or_else(|| {
            err(
                line,
                format!("the argument '{token}' is not a key=value pair"),
            )
        })?;
        let key = key.trim();
        if key.is_empty() {
            return Err(err(line, "an argument key is empty"));
        }
        validate_name(key).map_err(|e| err(line, format!("the argument key: {e}")))?;
        if arguments.iter().any(|(k, _)| k == key) {
            return Err(err(line, format!("the argument '{key}' is given twice")));
        }
        if value.len() > max_value_len {
            return Err(err(
                line,
                format!("the argument '{key}' exceeds the {max_value_len}-byte bound"),
            ));
        }
        arguments.push((key.to_owned(), value.to_owned()));
    }
    Ok(Action {
        line,
        command: command.clone(),
        arguments,
    })
}

/// Split one action line into whitespace-separated tokens. A quote may
/// open at the start of a token or right after an `=`, and carries
/// everything up to its matching quote - spaces included - into the token.
/// A quote anywhere else in a token is a defect in the playbook.
fn split_action_tokens(line: usize, text: &str) -> R<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let mut tokens: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_whitespace() {
            i += 1;
            continue;
        }
        let mut current = String::new();
        let mut quote: Option<char> = None;
        while i < chars.len() {
            let c = chars[i];
            match quote {
                Some(q) => {
                    if c == q {
                        quote = None;
                    } else {
                        current.push(c);
                    }
                    i += 1;
                }
                None => {
                    if c == '"' || c == '\'' {
                        if !(current.is_empty() || current.ends_with('=')) {
                            return Err(err(line, "a quote appears in the middle of an argument"));
                        }
                        quote = Some(c);
                        i += 1;
                        continue;
                    }
                    if c.is_whitespace() {
                        break;
                    }
                    current.push(c);
                    i += 1;
                }
            }
        }
        if quote.is_some() {
            return Err(err(line, "a quoted argument is never closed"));
        }
        tokens.push(current);
    }
    Ok(tokens)
}

/// Split one table row into its cells. The outer pipes are the row's
/// delimiters, not cells of their own.
fn split_row(trimmed: &str) -> Vec<String> {
    let mut cells: Vec<String> = trimmed
        .split('|')
        .map(|cell| cell.trim().to_owned())
        .collect();
    if cells.first().map(String::is_empty) == Some(true) {
        cells.remove(0);
    }
    if cells.last().map(String::is_empty) == Some(true) {
        cells.pop();
    }
    cells
}

/// Check one separator cell: dashes, optionally with alignment colons.
fn is_separator_cell(cell: &str) -> bool {
    !cell.is_empty() && cell.chars().all(|c| c == '-' || c == ':') && cell.contains('-')
}

/// Turn a collected table into variables. The first row is the header, the
/// second the separator and every row after it a name and a value.
fn flush_table(p: &mut ParseState) -> R<()> {
    let max_value_len = limit(|p| p.value_len);
    if p.table.is_empty() {
        return Ok(());
    }
    let rows = std::mem::take(&mut p.table);
    if rows.len() < 3 {
        return Err(err(
            rows[0].0,
            "a table needs a header row, a separator row and at least one data row",
        ));
    }
    for (line, cells) in &rows {
        if cells.len() != 2 {
            return Err(err(*line, "every table row carries exactly two columns"));
        }
    }
    for cell in &rows[1].1 {
        if !is_separator_cell(cell) {
            return Err(err(rows[1].0, "the second table row is the separator row"));
        }
    }
    for (line, cells) in &rows[2..] {
        let name = cells[0].as_str();
        let value = cells[1].as_str();
        validate_name(name).map_err(|e| err(*line, format!("the table variable: {e}")))?;
        if value.len() > max_value_len {
            return Err(err(
                *line,
                format!("the value of '{name}' exceeds the {max_value_len}-byte bound"),
            ));
        }
        p.variables
            .insert(name, Value::Str(value.to_owned()))
            .map_err(|e| err(*line, format!("the table variable: {}", e.message)))?;
    }
    Ok(())
}

/// Take a heading. The first heading names the playbook; later headings are
/// prose separators and are kept, unread.
fn heading_line(p: &mut ParseState, line: usize, heading: &str) -> R<()> {
    let max_name_len = limit(|p| p.name_len);
    let title = heading.trim();
    if title.is_empty() {
        return Err(err(line, "the heading is empty"));
    }
    if title.len() > max_name_len {
        return Err(err(
            line,
            format!("the heading exceeds the {max_name_len}-byte bound"),
        ));
    }
    if p.name.is_none() {
        p.name = Some(title.to_owned());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

/// One action that failed while the playbook ran.
#[derive(Clone, Debug)]
pub struct ActionFailure {
    /// The line of the action that failed.
    pub line: usize,
    /// The command or trigger label that failed.
    pub command: String,
    /// What went wrong.
    pub error: String,
}

/// What a completed run did.
#[derive(Clone, Debug)]
pub struct RunReport {
    /// The name of the playbook that ran.
    pub playbook: String,
    /// The triggers whose condition held, in run order.
    pub triggers_fired: Vec<String>,
    /// The number of actions that ran to completion.
    pub actions_run: usize,
    /// The actions that failed, in run order.
    pub failures: Vec<ActionFailure>,
}

/// The side a playbook's actions run against. The studio implements this
/// and routes every command through its own control plane, so a playbook
/// drives the product the same way a controller does.
pub trait ActionExecutor {
    /// Run one action. The arguments have already had their `{name}`
    /// templates substituted.
    fn execute(&self, action: &Action, variables: &VariableTable) -> Result<(), String>;
}

/// Run a playbook. The base action blocks run first, then every trigger
/// whose condition holds runs its actions. A failing action stops the block
/// it belongs to and is recorded; the run continues with the next trigger,
/// so one bad step never takes the whole playbook down.
pub fn run(
    playbook: &Playbook,
    state: &VariableTable,
    executor: &dyn ActionExecutor,
) -> R<RunReport> {
    run_inner(playbook, state, executor, true)
}

/// Evaluate only a playbook's trigger blocks against live runtime variables.
/// Unconditional base action blocks are skipped so automatic event-stream
/// evaluation runs actions only when a trigger condition actually holds.
pub fn run_triggers(
    playbook: &Playbook,
    state: &VariableTable,
    executor: &dyn ActionExecutor,
) -> R<RunReport> {
    run_inner(playbook, state, executor, false)
}

fn run_inner(
    playbook: &Playbook,
    state: &VariableTable,
    executor: &dyn ActionExecutor,
    include_base: bool,
) -> R<RunReport> {
    let mut variables = playbook.variables.clone();
    variables.extend_from(state);
    let mut report = RunReport {
        playbook: playbook.name.clone(),
        triggers_fired: Vec::new(),
        actions_run: 0,
        failures: Vec::new(),
    };
    if include_base {
        run_block(&playbook.base_actions, &variables, executor, &mut report);
    }
    for trigger in &playbook.triggers {
        let label = trigger
            .name
            .clone()
            .unwrap_or_else(|| format!("the trigger at line {}", trigger.line));
        match trigger.when.eval(&variables) {
            Ok(Value::Bool(true)) => {
                report.triggers_fired.push(label);
                run_block(&trigger.actions, &variables, executor, &mut report);
            }
            Ok(Value::Bool(false)) => {}
            Ok(other) => report.failures.push(ActionFailure {
                line: trigger.line,
                command: label,
                error: format!(
                    "the condition is neither true nor false but {}",
                    other.type_name()
                ),
            }),
            Err(e) => report.failures.push(ActionFailure {
                line: trigger.line,
                command: label,
                error: e.message,
            }),
        }
    }
    Ok(report)
}

/// Run one block of actions. The first failure stops the block.
fn run_block(
    actions: &[Action],
    variables: &VariableTable,
    executor: &dyn ActionExecutor,
    report: &mut RunReport,
) {
    for action in actions {
        let mut resolved = Action {
            line: action.line,
            command: action.command.clone(),
            arguments: Vec::with_capacity(action.arguments.len()),
        };
        let mut failure = None;
        for (key, value) in &action.arguments {
            match interpolate(value, variables) {
                Ok(substituted) => resolved.arguments.push((key.clone(), substituted)),
                Err(e) => {
                    failure = Some(format!("the argument '{key}': {}", e.message));
                    break;
                }
            }
        }
        if let Some(error) = failure {
            report.failures.push(ActionFailure {
                line: action.line,
                command: action.command.clone(),
                error,
            });
            return;
        }
        match executor.execute(&resolved, variables) {
            Ok(()) => report.actions_run += 1,
            Err(error) => {
                report.failures.push(ActionFailure {
                    line: action.line,
                    command: action.command.clone(),
                    error,
                });
                return;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_VALUE_LEN: usize = 4096;
    const TEST_PLAYBOOK_BYTES: usize = 1 << 20;
    const TEST_PLAYBOOK_LINES: usize = 4096;
    const TEST_LINE_LEN: usize = 8192;
    const TEST_VARIABLES: usize = 64;
    const TEST_EXPRESSION_LEN: usize = 4096;
    const TEST_AST_DEPTH: usize = 32;

    fn test_limits() -> PlaybookLimits {
        PlaybookLimits {
            playbook_bytes: Some(TEST_PLAYBOOK_BYTES),
            playbook_lines: Some(TEST_PLAYBOOK_LINES),
            line_len: Some(TEST_LINE_LEN),
            variables: Some(TEST_VARIABLES),
            value_len: Some(TEST_VALUE_LEN),
            expression_len: Some(TEST_EXPRESSION_LEN),
            ast_depth: Some(TEST_AST_DEPTH),
            string_len: Some(65_536),
            ..PlaybookLimits::default()
        }
    }

    #[test]
    fn default_policy_accepts_content_beyond_former_fixed_limits() {
        let mut source = String::from("# Recording\n\n| Variable | Value |\n| --- | --- |\n");
        for index in 0..128 {
            source.push_str(&format!("| variable_{index} | {index} |\n"));
        }
        for _ in 0..4_200 {
            source.push_str("A prose line.\n");
        }
        source.push_str("```trigger\nname: scene\nwhen: variable_127 == '127'\n```\n");
        let parsed = Playbook::parse(&source).unwrap();
        assert_eq!(parsed.variables.len(), 128);
        assert_eq!(parsed.triggers.len(), 1);
        assert_eq!(
            parsed.triggers[0].when.eval(&parsed.variables).unwrap(),
            Value::Bool(true)
        );
    }

    #[test]
    fn deeply_nested_expression_uses_explicit_stacks() {
        let source = format!("{}1{}", "(".repeat(10_000), ")".repeat(10_000));
        let expression = Expression::parse(&source).unwrap();
        assert_eq!(
            expression.eval(&VariableTable::new()).unwrap(),
            Value::Num(1.0)
        );
        let unary = format!("{}true", "not ".repeat(10_000));
        let expression = Expression::parse(&unary).unwrap();
        assert_eq!(
            expression.eval(&VariableTable::new()).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            expression.clone().eval(&VariableTable::new()).unwrap(),
            Value::Bool(true)
        );
    }

    #[test]
    fn json_limits_are_explicit_and_reject_invalid_settings() {
        let limits = PlaybookLimits::from_json(&serde_json::json!({
            "playbook_lines": 2,
            "ast_depth": null
        }))
        .unwrap();
        assert_eq!(limits.playbook_lines, Some(2));
        assert_eq!(limits.ast_depth, None);
        assert!(with_limits(&limits, || Playbook::parse("# x\nprose\nmore")).is_err());
        assert!(PlaybookLimits::from_json(&serde_json::json!({"playbook_lines": -1})).is_err());
        assert!(PlaybookLimits::from_json(&serde_json::json!({"unknown": 2})).is_err());
    }

    /// A deterministic pseudo-random source, so a fuzz failure is always
    /// reproducible from its seed.
    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
    }

    fn table_with(pairs: &[(&str, Value)]) -> VariableTable {
        let mut t = VariableTable::new();
        for (name, value) in pairs {
            t.insert(name, value.clone()).unwrap();
        }
        t
    }

    fn eval(source: &str, variables: &VariableTable) -> Value {
        Expression::parse(source).unwrap().eval(variables).unwrap()
    }

    #[test]
    fn arithmetic_follows_precedence_and_reports_zero_divisors() {
        let empty = VariableTable::new();
        assert_eq!(eval("2 + 3 * 4", &empty), Value::Num(14.0));
        assert_eq!(eval("(2 + 3) * 4", &empty), Value::Num(20.0));
        assert_eq!(eval("10 % 4", &empty), Value::Num(2.0));
        assert_eq!(eval("7 / 2", &empty), Value::Num(3.5));
        assert_eq!(eval("-3 + 1", &empty), Value::Num(-2.0));
        assert_eq!(eval("2.5 * 2", &empty), Value::Num(5.0));
        let division = Expression::parse("1 / 0").unwrap().eval(&empty);
        assert_eq!(division, Err(err(1, "division by zero")));
        let remainder = Expression::parse("1 % 0").unwrap().eval(&empty);
        assert!(remainder.is_err());
    }

    #[test]
    fn comparisons_order_within_a_type_and_equality_crosses_it() {
        let empty = VariableTable::new();
        assert_eq!(eval("1 < 2", &empty), Value::Bool(true));
        assert_eq!(eval("2 <= 2", &empty), Value::Bool(true));
        assert_eq!(eval("3 > 4", &empty), Value::Bool(false));
        assert_eq!(eval("3 >= 4", &empty), Value::Bool(false));
        assert_eq!(eval("'a' == 'a'", &empty), Value::Bool(true));
        assert_eq!(eval("'a' != 'b'", &empty), Value::Bool(true));
        // Equality across types is false rather than an error; ordering
        // across types is an error.
        assert_eq!(eval("1 == true", &empty), Value::Bool(false));
        assert_eq!(eval("1 != true", &empty), Value::Bool(true));
        let mixed = Expression::parse("'a' < 1").unwrap().eval(&empty);
        assert!(mixed.is_err());
    }

    #[test]
    fn boolean_logic_short_circuits_and_reports_type_defects() {
        let empty = VariableTable::new();
        assert_eq!(eval("true and false", &empty), Value::Bool(false));
        assert_eq!(eval("true or false", &empty), Value::Bool(true));
        assert_eq!(eval("not true", &empty), Value::Bool(false));
        assert_eq!(eval("true && false", &empty), Value::Bool(false));
        assert_eq!(eval("true || false", &empty), Value::Bool(true));
        assert_eq!(eval("!true", &empty), Value::Bool(false));
        assert_eq!(eval("1 < 2 and 2 < 3", &empty), Value::Bool(true));
        // A short-circuited false conjunction never touches its right side,
        // so a defect there stays unreported - and the result is stable.
        assert_eq!(eval("false and (1 / 0 == 0)", &empty), Value::Bool(false));
        let bad = Expression::parse("1 and true").unwrap().eval(&empty);
        assert!(bad.is_err());
    }

    #[test]
    fn variables_and_templates_resolve_against_the_table() {
        let variables = table_with(&[
            ("scene", Value::Str("living-room".to_string())),
            ("capture.running", Value::Bool(false)),
            ("count", Value::Num(3.0)),
        ]);
        assert_eq!(
            eval("{scene} == \"living-room\"", &variables),
            Value::Bool(true)
        );
        assert_eq!(
            eval("scene", &variables),
            Value::Str("living-room".to_string())
        );
        assert_eq!(
            eval("capture.running == false", &variables),
            Value::Bool(true)
        );
        assert_eq!(eval("count + 1", &variables), Value::Num(4.0));
        let unknown = Expression::parse("{missing}").unwrap().eval(&variables);
        assert!(unknown.is_err());
    }

    #[test]
    fn string_joins_stay_within_the_bound() {
        with_limits(&test_limits(), || {
            let long = "x".repeat(TEST_VALUE_LEN);
            let mut variables = VariableTable::new();
            variables.insert("v", Value::Str(long.clone())).unwrap();
            // Sixteen copies of the largest allowed value stay inside the bound;
            // one more copy crosses it.
            let within = format!("{}v", "v + ".repeat(15));
            let joined = eval(&within, &variables);
            assert_eq!(joined, Value::Str(long.repeat(16)));
            let beyond = format!("{}v", "v + ".repeat(16));
            assert!(Expression::parse(&beyond)
                .unwrap()
                .eval(&variables)
                .is_err());
        });
    }

    #[test]
    fn interpolation_substitutes_and_reports_unknown_names() {
        let variables = table_with(&[("scene", Value::Str("studio".to_string()))]);
        assert_eq!(
            interpolate("scene={scene}", &variables).unwrap(),
            "scene=studio"
        );
        assert_eq!(
            interpolate("no templates here", &variables).unwrap(),
            "no templates here"
        );
        assert!(interpolate("scene={missing}", &variables).is_err());
    }

    #[test]
    fn a_valid_playbook_parses_into_variables_triggers_and_actions() {
        let source = "\
# Movie night

A playbook that starts the capture when the room scene is live.

| Variable | Value |
| --- | --- |
| scene | living-room |
| quality | high |

```trigger
name: movie-night
when: {scene} == \"living-room\" and capture.running == false
```

```action
capture_start
scene_switch scene=\"{scene}\"
audio_gain track=1 gain_db=\"-3\"
replay_save duration_seconds=90
```
";
        let playbook = Playbook::parse(source).unwrap();
        assert_eq!(playbook.name, "Movie night");
        assert_eq!(playbook.triggers.len(), 1);
        assert_eq!(playbook.triggers[0].name.as_deref(), Some("movie-night"));
        assert_eq!(playbook.triggers[0].actions.len(), 4);
        assert_eq!(
            playbook.triggers[0].actions[1].arguments[0],
            ("scene".to_string(), "{scene}".to_string())
        );
        assert!(playbook.base_actions.is_empty());
        assert_eq!(
            playbook.variables.get("scene"),
            Some(&Value::Str("living-room".to_string()))
        );
        assert_eq!(
            playbook.variables.get("quality"),
            Some(&Value::Str("high".to_string()))
        );
    }

    #[test]
    fn base_action_blocks_run_before_triggers() {
        let source = "\
# Base first

```action
capture_stop
```

```trigger
when: true
```

```action
capture_start
```
";
        let playbook = Playbook::parse(source).unwrap();
        assert_eq!(playbook.base_actions.len(), 1);
        assert_eq!(playbook.base_actions[0].command, "capture_stop");
        assert_eq!(playbook.triggers.len(), 1);
        assert_eq!(playbook.triggers[0].actions[0].command, "capture_start");
    }

    #[test]
    fn malformed_playbooks_fail_with_their_line_numbers() {
        // An unknown block type.
        let e = Playbook::parse("# x\n\n```rust\nfoo\n```\n").unwrap_err();
        assert_eq!(e.line, 3);
        assert!(e.message.contains("rust"), "{}", e.message);

        // A fence that never closes.
        let e = Playbook::parse("# x\n\n```action\ncapture_start\n").unwrap_err();
        assert_eq!(e.line, 3);

        // A trigger with no condition.
        let e = Playbook::parse("# x\n\n```trigger\nname: t\n```\n").unwrap_err();
        assert_eq!(e.line, 3);

        // A trigger that states its condition twice; the error names the
        // line of the second condition, the offending text.
        let e = Playbook::parse("# x\n\n```trigger\nwhen: true\nwhen: false\n```\n").unwrap_err();
        assert_eq!(e.line, 5);

        // A table row with the wrong number of columns.
        let e =
            Playbook::parse("# x\n\n| a | b | c |\n| --- | --- | --- |\n| a | b |\n").unwrap_err();
        assert_eq!(e.line, 3);

        // A separator row that is not a separator.
        let e = Playbook::parse("# x\n\n| a | b |\n| x | y |\n| a | b |\n").unwrap_err();
        assert_eq!(e.line, 4);

        // An action argument that is not a key=value pair.
        let e = Playbook::parse("# x\n\n```action\ncapture_start bare\n```\n").unwrap_err();
        assert_eq!(e.line, 4);

        // A duplicate argument key.
        let e = Playbook::parse(
            "# x\n\n```action\nreplay_save duration_seconds=1 duration_seconds=2\n```\n",
        )
        .unwrap_err();
        assert_eq!(e.line, 4);

        // A malformed expression inside a condition names the condition line.
        let e = Playbook::parse("# x\n\n```trigger\nwhen: 1 +\n```\n").unwrap_err();
        assert_eq!(e.line, 4);
    }

    #[test]
    fn oversized_playbooks_are_refused_at_every_bound() {
        with_limits(&test_limits(), || {
            // More bytes than the file bound, inside the line and count bounds.
            let mut big = String::from("# x\n");
            while big.len() <= TEST_PLAYBOOK_BYTES {
                big.push_str("x\n");
            }
            assert!(big.len() > TEST_PLAYBOOK_BYTES);
            let e = Playbook::parse(&big).unwrap_err();
            assert!(e.message.contains("byte bound"), "{}", e.message);

            // More lines than the line bound.
            let many = format!("{}\n", "x\n".repeat(TEST_PLAYBOOK_LINES + 1));
            let e = Playbook::parse(&many).unwrap_err();
            assert!(e.message.contains("lines"), "{}", e.message);

            // One line longer than the line bound.
            let long_line = format!("# {}\n", "y".repeat(TEST_LINE_LEN + 1));
            let e = Playbook::parse(&long_line).unwrap_err();
            assert!(e.message.contains("line exceeds"), "{}", e.message);

            // More variables than the variable bound.
            let mut many_variables = String::from("# x\n\n| Variable | Value |\n| --- | --- |\n");
            for i in 0..=TEST_VARIABLES {
                many_variables.push_str(&format!("| v{i} | {i} |\n"));
            }
            let e = Playbook::parse(&many_variables).unwrap_err();
            assert!(e.message.contains("variables"), "{}", e.message);
        });
    }

    #[test]
    fn expression_bounds_refuse_oversized_and_deep_input() {
        with_limits(&test_limits(), || {
            // An expression longer than the source bound.
            let long = format!("{}1", "1 + ".repeat(TEST_EXPRESSION_LEN / 4));
            assert!(long.len() > TEST_EXPRESSION_LEN);
            let e = Expression::parse(&long).unwrap_err();
            assert!(e.message.contains("byte bound"), "{}", e.message);

            // Nesting deeper than the depth bound is refused, not crashed on.
            let deep = format!(
                "{}1{}",
                "(".repeat(TEST_AST_DEPTH + 8),
                ")".repeat(TEST_AST_DEPTH + 8)
            );
            let e = Expression::parse(&deep).unwrap_err();
            assert!(e.message.contains("deeper"), "{}", e.message);
            // Every paren level costs one parser frame and the outermost frame
            // counts too, so one level short of the bound sits exactly at it.
            let at_bound = format!(
                "{}1{}",
                "(".repeat(TEST_AST_DEPTH - 1),
                ")".repeat(TEST_AST_DEPTH - 1)
            );
            assert_eq!(
                Expression::parse(&at_bound)
                    .unwrap()
                    .eval(&VariableTable::new())
                    .unwrap(),
                Value::Num(1.0)
            );

            // An unclosed template and an unclosed string are refused.
            assert!(Expression::parse("{scene").is_err());
            assert!(Expression::parse("'text").is_err());
        });
    }

    #[test]
    fn evaluation_is_deterministic() {
        let variables = table_with(&[("scene", Value::Str("studio".to_string()))]);
        let source = "{scene} == \"studio\" and 2 + 3 * 4 >= 14";
        let first = Expression::parse(source).unwrap().eval(&variables);
        for _ in 0..64 {
            let again = Expression::parse(source).unwrap().eval(&variables);
            assert_eq!(first, again);
        }
    }

    #[test]
    fn random_expression_soup_never_panics_and_stays_deterministic() {
        const POOL: &[&str] = &[
            "and",
            "or",
            "not",
            "true",
            "false",
            "(",
            ")",
            "{",
            "}",
            "==",
            "!=",
            "<=",
            ">=",
            "<",
            ">",
            "+",
            "-",
            "*",
            "/",
            "%",
            "&&",
            "||",
            "!",
            "1",
            "2.5",
            "'x'",
            "\"y\"",
            "scene",
            "capture.running",
            " ",
            "_v",
            "0",
            "abc",
        ];
        let variables = table_with(&[
            ("scene", Value::Str("s".to_string())),
            ("capture.running", Value::Bool(true)),
            ("_v", Value::Num(2.0)),
        ]);
        let mut rng = Rng(0x5eed_0000_0000_0001);
        for _ in 0..4000 {
            let count = 1 + rng.below(40);
            let mut source = String::new();
            for _ in 0..count {
                source.push_str(POOL[rng.below(POOL.len())]);
            }
            if source.len() > TEST_EXPRESSION_LEN {
                continue;
            }
            let first = Expression::parse(&source)
                .ok()
                .map(|e| e.eval(&variables).is_ok());
            let second = Expression::parse(&source)
                .ok()
                .map(|e| e.eval(&variables).is_ok());
            assert_eq!(first, second, "nondeterministic result for {source:?}");
        }
    }

    #[test]
    fn random_playbook_soup_never_panics() {
        const POOL: &[&str] = &[
            "#",
            "##",
            "```",
            "```trigger",
            "```action",
            "|",
            "| --- |",
            "name: x",
            "when: true",
            "capture_start",
            "scene_switch scene=\"a\"",
            "text prose",
            "",
            "  ",
            "# comment",
            "| a | b |",
            "| a | b | c |",
            "when:",
            "name:",
            "```rust",
        ];
        let mut rng = Rng(0xc0ffee_0000_0002);
        for _ in 0..4000 {
            let count = 1 + rng.below(30);
            let mut source = String::new();
            for _ in 0..count {
                source.push_str(POOL[rng.below(POOL.len())]);
                source.push('\n');
            }
            // Whatever the answer, it must be a decision, never a panic.
            let _ = Playbook::parse(&source);
        }
    }

    /// An executor that records what ran and can fail on demand.
    struct Recorder {
        ran: std::sync::Mutex<Vec<String>>,
        fail_on: std::sync::Mutex<Vec<String>>,
    }

    impl Recorder {
        fn new(fail_on: &[&str]) -> Self {
            Self {
                ran: std::sync::Mutex::new(Vec::new()),
                fail_on: std::sync::Mutex::new(fail_on.iter().map(|s| s.to_string()).collect()),
            }
        }

        fn ran(&self) -> Vec<String> {
            self.ran.lock().unwrap().clone()
        }
    }

    impl ActionExecutor for Recorder {
        fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
            let label = format!("{}({})", action.command, action.arguments.len());
            if self.fail_on.lock().unwrap().contains(&action.command) {
                return Err(format!("the executor refuses {}", action.command));
            }
            self.ran.lock().unwrap().push(label);
            Ok(())
        }
    }

    #[test]
    fn a_fired_trigger_runs_its_actions_and_a_false_one_does_not() {
        let source = "\
# Fire

| Variable | Value |
| --- | --- |
| fire | true |

```trigger
name: yes
when: {fire} == \"true\"
```

```action
capture_start
capture_stop
```

```trigger
name: no
when: {fire} == \"false\"
```

```action
replay_save duration_seconds=30
```
";
        let playbook = Playbook::parse(source).unwrap();
        let state = VariableTable::new();
        let recorder = Recorder::new(&[]);
        let report = run(&playbook, &state, &recorder).unwrap();
        assert_eq!(report.triggers_fired, vec!["yes".to_string()]);
        assert_eq!(report.actions_run, 2);
        assert!(report.failures.is_empty());
        assert_eq!(
            recorder.ran(),
            vec![
                "capture_start(0)".to_string(),
                "capture_stop(0)".to_string()
            ]
        );
    }

    #[test]
    fn a_failing_action_stops_its_block_and_the_run_continues() {
        let source = "\
# Keep going

```trigger
name: first
when: true
```

```action
capture_start
capture_stop
scene_switch scene=\"a\"
```

```trigger
name: second
when: true
```

```action
replay_save duration_seconds=30
```
";
        let playbook = Playbook::parse(source).unwrap();
        let recorder = Recorder::new(&["capture_stop"]);
        let report = run(&playbook, &VariableTable::new(), &recorder).unwrap();
        // The first block stops at capture_stop; the second trigger still runs.
        assert_eq!(
            report.triggers_fired,
            vec!["first".to_string(), "second".to_string()]
        );
        assert_eq!(report.actions_run, 2);
        assert_eq!(report.failures.len(), 1);
        assert_eq!(report.failures[0].command, "capture_stop");
        assert_eq!(
            recorder.ran(),
            vec!["capture_start(0)".to_string(), "replay_save(1)".to_string()]
        );
    }

    #[test]
    fn live_state_overrides_the_playbook_table() {
        let source = "\
# Override

| Variable | Value |
| --- | --- |
| scene | from-table |

```trigger
when: {scene} == \"from-state\"
```

```action
capture_start
```
";
        let playbook = Playbook::parse(source).unwrap();
        let mut state = VariableTable::new();
        state
            .insert("scene", Value::Str("from-state".to_string()))
            .unwrap();
        let recorder = Recorder::new(&[]);
        let report = run(&playbook, &state, &recorder).unwrap();
        assert_eq!(report.triggers_fired.len(), 1);
        assert_eq!(report.actions_run, 1);
    }

    #[test]
    fn action_arguments_have_their_templates_substituted() {
        let source = "\
# Substitute

| Variable | Value |
| --- | --- |
| scene | living-room |

```trigger
when: true
```

```action
scene_switch scene=\"{scene}\"
```
";
        let playbook = Playbook::parse(source).unwrap();
        struct Spy(std::sync::Mutex<Option<String>>);
        impl ActionExecutor for Spy {
            fn execute(&self, action: &Action, _variables: &VariableTable) -> Result<(), String> {
                *self.0.lock().unwrap() = action.arguments.first().map(|(_, v)| v.clone());
                Ok(())
            }
        }
        let spy = Spy(std::sync::Mutex::new(None));
        run(&playbook, &VariableTable::new(), &spy).unwrap();
        assert_eq!(spy.0.lock().unwrap().as_deref(), Some("living-room"));
    }

    #[test]
    fn an_unknown_command_is_a_defect_the_runner_reports() {
        let source = "\
# Unknown

```trigger
when: true
```

```action
command_that_does_not_exist
```
";
        let playbook = Playbook::parse(source).unwrap();
        struct Refuse;
        impl ActionExecutor for Refuse {
            fn execute(&self, _action: &Action, _variables: &VariableTable) -> Result<(), String> {
                Err("the studio does not know that command".to_string())
            }
        }
        let report = run(&playbook, &VariableTable::new(), &Refuse).unwrap();
        assert_eq!(report.actions_run, 0);
        assert_eq!(report.failures.len(), 1);
        assert!(report.failures[0].error.contains("does not know"));
    }

    #[test]
    fn run_triggers_skips_base_actions_and_fires_matching_triggers() {
        let source = "\
# Live Trigger

```action
capture_stop
```

```trigger
name: on-scene
when: scene == 'Studio' and video.mean_luma > 20
```

```action
audio_mute track=1 mute=true
```
";
        let playbook = Playbook::parse(source).unwrap();
        let recorder = Recorder::new(&[]);
        let mut quiet = VariableTable::new();
        quiet.insert("scene", Value::Str("Other".into())).unwrap();
        quiet.insert("video.mean_luma", Value::Num(5.0)).unwrap();
        let report = run_triggers(&playbook, &quiet, &recorder).unwrap();
        assert!(report.triggers_fired.is_empty());
        assert_eq!(report.actions_run, 0);
        assert!(recorder.ran().is_empty());

        let mut live = VariableTable::new();
        live.insert("scene", Value::Str("Studio".into())).unwrap();
        live.insert("video.mean_luma", Value::Num(80.0)).unwrap();
        let report = run_triggers(&playbook, &live, &recorder).unwrap();
        assert_eq!(report.triggers_fired, vec!["on-scene".to_string()]);
        assert_eq!(report.actions_run, 1);
        assert_eq!(recorder.ran(), vec!["audio_mute(2)".to_string()]);
    }
}
