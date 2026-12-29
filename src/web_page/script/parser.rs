//! Recursive-descent JavaScript parser producing a clean AST.

use super::lexer::{tokenize, TemplateChunk, Token, TokenKind};

#[derive(Clone, Debug)]
pub(crate) enum VarKind {
    Var,
    Let,
    Const,
}

#[derive(Clone, Debug)]
pub(crate) enum Pattern {
    Ident(String),
    Array(Vec<Option<Pattern>>, Option<Box<Pattern>>),
    Object(Vec<(String, Pattern, Option<Expr>)>),
}

#[derive(Clone, Debug)]
pub(crate) struct Param {
    pub pattern: Pattern,
    pub default: Option<Expr>,
    pub rest: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ClassMethod {
    pub name: String,
    pub is_static: bool,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub(crate) enum Stmt {
    Empty,
    Block(Vec<Stmt>),
    VarDecl {
        kind: VarKind,
        decls: Vec<(Pattern, Option<Expr>)>,
    },
    FuncDecl {
        name: String,
        params: Vec<Param>,
        body: Vec<Stmt>,
    },
    ClassDecl {
        name: String,
        super_class: Option<String>,
        methods: Vec<ClassMethod>,
    },
    Expr(Expr),
    If {
        cond: Expr,
        then_branch: Box<Stmt>,
        else_branch: Option<Box<Stmt>>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    DoWhile {
        body: Box<Stmt>,
        cond: Expr,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        update: Option<Expr>,
        body: Box<Stmt>,
    },
    ForOf {
        kind: Option<VarKind>,
        pattern: Pattern,
        iterable: Expr,
        body: Box<Stmt>,
    },
    ForIn {
        kind: Option<VarKind>,
        pattern: Pattern,
        object: Expr,
        body: Box<Stmt>,
    },
    Switch {
        discriminant: Expr,
        cases: Vec<(Option<Expr>, Vec<Stmt>)>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Throw(Expr),
    Try {
        try_block: Vec<Stmt>,
        catch_param: Option<String>,
        catch_block: Option<Vec<Stmt>>,
        finally_block: Option<Vec<Stmt>>,
    },
}

#[derive(Clone, Debug)]
pub(crate) enum ObjEntry {
    Prop { key: Expr, value: Expr },
    Spread(Expr),
}

#[derive(Clone, Debug)]
pub(crate) enum TemplatePart {
    Literal(String),
    Expr(Expr),
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) enum UnaryOp {
    Await,
    Neg,
    Pos,
    Not,
    BitNot,
    Typeof,
    Void,
    Delete,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) enum UpdateOp {
    Inc,
    Dec,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    Eq,
    NotEq,
    StrictEq,
    StrictNotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    In,
    Instanceof,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) enum LogicalOp {
    And,
    Or,
    Nullish,
}

#[derive(Clone, Debug, Copy, PartialEq, Eq)]
pub(crate) enum AssignOp {
    Assign,
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Pow,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Ushr,
    And,
    Or,
    Nullish,
}

#[derive(Clone, Debug)]
pub(crate) enum CallArg {
    Expr(Expr),
    Spread(Expr),
}

#[derive(Clone, Debug)]
pub(crate) enum Expr {
    Number(f64),
    String(String),
    Bool(bool),
    Null,
    Regex(String, String),
    Ident(String),
    This,
    Template(Vec<TemplatePart>),
    Array(Vec<CallArg>),
    Object(Vec<ObjEntry>),
    FuncExpr {
        name: Option<String>,
        params: Vec<Param>,
        body: Vec<Stmt>,
    },
    ArrowFunc {
        params: Vec<Param>,
        body: Vec<Stmt>,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Update {
        op: UpdateOp,
        prefix: bool,
        target: Box<Expr>,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Logical {
        op: LogicalOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Conditional {
        cond: Box<Expr>,
        then_expr: Box<Expr>,
        else_expr: Box<Expr>,
    },
    Assign {
        op: AssignOp,
        target: Box<Expr>,
        value: Box<Expr>,
    },
    Member {
        object: Box<Expr>,
        property: String,
        optional: bool,
    },
    Index {
        object: Box<Expr>,
        index: Box<Expr>,
        optional: bool,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<CallArg>,
        optional: bool,
    },
    New {
        callee: Box<Expr>,
        args: Vec<CallArg>,
    },
    Sequence(Vec<Expr>),
}

pub(crate) fn parse_program(source: &str) -> Result<Vec<Stmt>, String> {
    let tokens = tokenize(source)?;
    let mut parser = Parser { tokens, pos: 0 };
    parser.parse_stmt_list(false)
}

pub(crate) fn parse_expression_str(source: &str) -> Result<Expr, String> {
    let tokens = tokenize(source)?;
    let mut parser = Parser { tokens, pos: 0 };
    parser.parse_expr()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("tokens always end with Eof"))
    }

    fn peek_kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn peek_at(&self, offset: usize) -> &TokenKind {
        self.tokens
            .get(self.pos + offset)
            .map(|t| &t.kind)
            .unwrap_or(&TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.peek().clone();
        if self.pos < self.tokens.len().saturating_sub(1) {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.peek_kind() == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, kind: &TokenKind) -> Result<(), String> {
        if self.peek_kind() == kind {
            self.advance();
            Ok(())
        } else {
            Err(format!(
                "Expected {:?}, found {:?} at offset {}",
                kind,
                self.peek_kind(),
                self.peek().pos
            ))
        }
    }

    fn consume_semi(&mut self) {
        let _ = self.eat(&TokenKind::Semi);
    }

    fn parse_stmt_list(&mut self, stop_at_rbrace: bool) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while *self.peek_kind() != TokenKind::Eof {
            if stop_at_rbrace && *self.peek_kind() == TokenKind::RBrace {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect(&TokenKind::LBrace)?;
        let stmts = self.parse_stmt_list(true)?;
        self.expect(&TokenKind::RBrace)?;
        Ok(stmts)
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek_kind() {
            TokenKind::Semi => {
                self.advance();
                Ok(Stmt::Empty)
            }
            TokenKind::LBrace => Ok(Stmt::Block(self.parse_block()?)),
            TokenKind::Var | TokenKind::Let | TokenKind::Const => self.parse_var_decl(true),
            TokenKind::Async if matches!(self.peek_at(1), TokenKind::Function) => {
                self.advance();
                self.parse_func_decl()
            }
            TokenKind::Function => self.parse_func_decl(),
            TokenKind::Class => self.parse_class_decl(),
            TokenKind::If => self.parse_if(),
            TokenKind::While => self.parse_while(),
            TokenKind::Do => self.parse_do_while(),
            TokenKind::For => self.parse_for(),
            TokenKind::Switch => self.parse_switch(),
            TokenKind::Return => self.parse_return(),
            TokenKind::Break => {
                self.advance();
                if !self.peek().line_before {
                    if let TokenKind::Ident(_) = self.peek_kind() {
                        self.advance();
                    }
                }
                self.consume_semi();
                Ok(Stmt::Break)
            }
            TokenKind::Continue => {
                self.advance();
                if !self.peek().line_before {
                    if let TokenKind::Ident(_) = self.peek_kind() {
                        self.advance();
                    }
                }
                self.consume_semi();
                Ok(Stmt::Continue)
            }
            TokenKind::Throw => {
                self.advance();
                let expr = self.parse_expr()?;
                self.consume_semi();
                Ok(Stmt::Throw(expr))
            }
            TokenKind::Try => self.parse_try(),
            _ => {
                // Handle labeled statement `label: stmt` gracefully
                if matches!(self.peek_kind(), TokenKind::Ident(_))
                    && matches!(self.peek_at(1), TokenKind::Colon)
                {
                    self.advance();
                    self.advance();
                    return self.parse_stmt();
                }
                let expr = self.parse_expr()?;
                self.consume_semi();
                Ok(Stmt::Expr(expr))
            }
        }
    }

    fn parse_var_decl(&mut self, consume_trailing_semi: bool) -> Result<Stmt, String> {
        let kind = match self.advance().kind {
            TokenKind::Var => VarKind::Var,
            TokenKind::Let => VarKind::Let,
            TokenKind::Const => VarKind::Const,
            other => return Err(format!("Unexpected var keyword {other:?}")),
        };
        let mut decls = Vec::new();
        loop {
            let pattern = self.parse_pattern()?;
            let init = if self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            decls.push((pattern, init));
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        if consume_trailing_semi {
            self.consume_semi();
        }
        Ok(Stmt::VarDecl { kind, decls })
    }

    fn parse_pattern(&mut self) -> Result<Pattern, String> {
        match self.peek_kind().clone() {
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Pattern::Ident(name))
            }
            TokenKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                let mut rest = None;
                while *self.peek_kind() != TokenKind::RBracket && *self.peek_kind() != TokenKind::Eof
                {
                    if self.eat(&TokenKind::Comma) {
                        items.push(None);
                        continue;
                    }
                    if self.eat(&TokenKind::Ellipsis) {
                        rest = Some(Box::new(self.parse_pattern()?));
                        let _ = self.eat(&TokenKind::Comma);
                        break;
                    }
                    items.push(Some(self.parse_pattern()?));
                    // Ignore default value in array destructuring for simplicity
                    if self.eat(&TokenKind::Eq) {
                        let _ = self.parse_assign_expr()?;
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(Pattern::Array(items, rest))
            }
            TokenKind::LBrace => {
                self.advance();
                let mut entries = Vec::new();
                while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
                    if self.eat(&TokenKind::Ellipsis) {
                        let _ = self.parse_pattern()?;
                        let _ = self.eat(&TokenKind::Comma);
                        break;
                    }
                    let key = self.parse_prop_name()?;
                    let pat = if self.eat(&TokenKind::Colon) {
                        self.parse_pattern()?
                    } else {
                        Pattern::Ident(key.clone())
                    };
                    let default = if self.eat(&TokenKind::Eq) {
                        Some(self.parse_assign_expr()?)
                    } else {
                        None
                    };
                    entries.push((key, pat, default));
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBrace)?;
                Ok(Pattern::Object(entries))
            }
            other => Err(format!("Expected binding pattern, found {other:?}")),
        }
    }

    fn parse_prop_name(&mut self) -> Result<String, String> {
        match self.advance().kind {
            TokenKind::Ident(s) | TokenKind::String(s) => Ok(s),
            TokenKind::Number(n) => Ok(if n.fract() == 0.0 {
                format!("{}", n as i64)
            } else {
                format!("{n}")
            }),
            // Allow keywords as property names (e.g., obj.default, obj.in, obj.delete)
            other => keyword_to_ident(&other)
                .map(str::to_string)
                .ok_or_else(|| format!("Expected property name, found {other:?}")),
        }
    }

    fn parse_params(&mut self) -> Result<Vec<Param>, String> {
        self.expect(&TokenKind::LParen)?;
        let mut params = Vec::new();
        while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
            let rest = self.eat(&TokenKind::Ellipsis);
            let pattern = self.parse_pattern()?;
            let default = if !rest && self.eat(&TokenKind::Eq) {
                Some(self.parse_assign_expr()?)
            } else {
                None
            };
            params.push(Param {
                pattern,
                default,
                rest,
            });
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(params)
    }

    fn parse_func_decl(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Function)?;
        let _ = self.eat(&TokenKind::Star); // generator marker tolerated
        let name = self.parse_prop_name()?;
        let params = self.parse_params()?;
        let body = self.parse_block()?;
        Ok(Stmt::FuncDecl { name, params, body })
    }

    fn parse_class_decl(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Class)?;
        let name = self.parse_prop_name()?;
        let super_class = if self.eat(&TokenKind::Extends) {
            Some(self.parse_prop_name()?)
        } else {
            None
        };
        self.expect(&TokenKind::LBrace)?;
        let mut methods = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            if self.eat(&TokenKind::Semi) {
                continue;
            }
            let is_static = self.eat(&TokenKind::Static);
            let _ = self.eat(&TokenKind::Async);
            let mname = self.parse_prop_name()?;
            if *self.peek_kind() == TokenKind::LParen {
                let params = self.parse_params()?;
                let body = self.parse_block()?;
                methods.push(ClassMethod {
                    name: mname,
                    is_static,
                    params,
                    body,
                });
            } else if self.eat(&TokenKind::Eq) {
                let _ = self.parse_assign_expr()?;
                self.consume_semi();
            } else {
                self.consume_semi();
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Stmt::ClassDecl {
            name,
            super_class,
            methods,
        })
    }

    fn parse_if(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::If)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let then_branch = Box::new(self.parse_stmt()?);
        let else_branch = if self.eat(&TokenKind::Else) {
            Some(Box::new(self.parse_stmt()?))
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then_branch,
            else_branch,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::While { cond, body })
    }

    fn parse_do_while(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Do)?;
        let body = Box::new(self.parse_stmt()?);
        self.expect(&TokenKind::While)?;
        self.expect(&TokenKind::LParen)?;
        let cond = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.consume_semi();
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::For)?;
        self.expect(&TokenKind::LParen)?;

        // Check for `for (var/let/const pat of/in expr)`
        if matches!(self.peek_kind(), TokenKind::Var | TokenKind::Let | TokenKind::Const) {
            let saved = self.pos;
            let kind = match self.advance().kind {
                TokenKind::Var => VarKind::Var,
                TokenKind::Let => VarKind::Let,
                _ => VarKind::Const,
            };
            if let Ok(pattern) = self.parse_pattern() {
                if self.eat(&TokenKind::Of) {
                    let iterable = self.parse_expr()?;
                    self.expect(&TokenKind::RParen)?;
                    let body = Box::new(self.parse_stmt()?);
                    return Ok(Stmt::ForOf {
                        kind: Some(kind),
                        pattern,
                        iterable,
                        body,
                    });
                }
                if self.eat(&TokenKind::In) {
                    let object = self.parse_expr()?;
                    self.expect(&TokenKind::RParen)?;
                    let body = Box::new(self.parse_stmt()?);
                    return Ok(Stmt::ForIn {
                        kind: Some(kind),
                        pattern,
                        object,
                        body,
                    });
                }
            }
            self.pos = saved;
            let init = self.parse_var_decl(false)?;
            self.expect(&TokenKind::Semi)?;
            let cond = if *self.peek_kind() == TokenKind::Semi {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&TokenKind::Semi)?;
            let update = if *self.peek_kind() == TokenKind::RParen {
                None
            } else {
                Some(self.parse_expr()?)
            };
            self.expect(&TokenKind::RParen)?;
            let body = Box::new(self.parse_stmt()?);
            return Ok(Stmt::For {
                init: Some(Box::new(init)),
                cond,
                update,
                body,
            });
        }

        // Check for bare `for (x of expr)` or `for (x in expr)`
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if matches!(self.peek_at(1), TokenKind::Of) {
                self.advance();
                self.advance();
                let iterable = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForOf {
                    kind: None,
                    pattern: Pattern::Ident(name),
                    iterable,
                    body,
                });
            }
            if matches!(self.peek_at(1), TokenKind::In) {
                self.advance();
                self.advance();
                let object = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                let body = Box::new(self.parse_stmt()?);
                return Ok(Stmt::ForIn {
                    kind: None,
                    pattern: Pattern::Ident(name),
                    object,
                    body,
                });
            }
        }

        let init = if *self.peek_kind() == TokenKind::Semi {
            None
        } else {
            Some(Box::new(Stmt::Expr(self.parse_expr()?)))
        };
        self.expect(&TokenKind::Semi)?;
        let cond = if *self.peek_kind() == TokenKind::Semi {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::Semi)?;
        let update = if *self.peek_kind() == TokenKind::RParen {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.expect(&TokenKind::RParen)?;
        let body = Box::new(self.parse_stmt()?);
        Ok(Stmt::For {
            init,
            cond,
            update,
            body,
        })
    }

    fn parse_switch(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Switch)?;
        self.expect(&TokenKind::LParen)?;
        let discriminant = self.parse_expr()?;
        self.expect(&TokenKind::RParen)?;
        self.expect(&TokenKind::LBrace)?;
        let mut cases = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            let test = if self.eat(&TokenKind::Case) {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::Colon)?;
                Some(expr)
            } else if self.eat(&TokenKind::Default) {
                self.expect(&TokenKind::Colon)?;
                None
            } else {
                return Err(format!(
                    "Expected case or default in switch, found {:?}",
                    self.peek_kind()
                ));
            };
            let mut body = Vec::new();
            while !matches!(
                self.peek_kind(),
                TokenKind::Case | TokenKind::Default | TokenKind::RBrace | TokenKind::Eof
            ) {
                body.push(self.parse_stmt()?);
            }
            cases.push((test, body));
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Stmt::Switch {
            discriminant,
            cases,
        })
    }

    fn parse_return(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Return)?;
        if matches!(
            self.peek_kind(),
            TokenKind::Semi | TokenKind::RBrace | TokenKind::Eof
        ) || self.peek().line_before
        {
            self.consume_semi();
            return Ok(Stmt::Return(None));
        }
        let expr = self.parse_expr()?;
        self.consume_semi();
        Ok(Stmt::Return(Some(expr)))
    }

    fn parse_try(&mut self) -> Result<Stmt, String> {
        self.expect(&TokenKind::Try)?;
        let try_block = self.parse_block()?;
        let (catch_param, catch_block) = if self.eat(&TokenKind::Catch) {
            let param = if self.eat(&TokenKind::LParen) {
                let name = self.parse_prop_name()?;
                self.expect(&TokenKind::RParen)?;
                Some(name)
            } else {
                None
            };
            (param, Some(self.parse_block()?))
        } else {
            (None, None)
        };
        let finally_block = if self.eat(&TokenKind::Finally) {
            Some(self.parse_block()?)
        } else {
            None
        };
        Ok(Stmt::Try {
            try_block,
            catch_param,
            catch_block,
            finally_block,
        })
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        let first = self.parse_assign_expr()?;
        if !self.eat(&TokenKind::Comma) {
            return Ok(first);
        }
        let mut items = vec![first];
        loop {
            items.push(self.parse_assign_expr()?);
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        Ok(Expr::Sequence(items))
    }

    fn parse_assign_expr(&mut self) -> Result<Expr, String> {
        // Try arrow function first: `async? ident => ...` or `async? (params) => ...`
        if let Some(arrow) = self.try_parse_arrow()? {
            return Ok(arrow);
        }
        let left = self.parse_conditional_expr()?;
        let op = match self.peek_kind() {
            TokenKind::Eq => Some(AssignOp::Assign),
            TokenKind::PlusEq => Some(AssignOp::Add),
            TokenKind::MinusEq => Some(AssignOp::Sub),
            TokenKind::StarEq => Some(AssignOp::Mul),
            TokenKind::SlashEq => Some(AssignOp::Div),
            TokenKind::PercentEq => Some(AssignOp::Rem),
            TokenKind::StarStarEq => Some(AssignOp::Pow),
            TokenKind::AmpEq => Some(AssignOp::BitAnd),
            TokenKind::PipeEq => Some(AssignOp::BitOr),
            TokenKind::CaretEq => Some(AssignOp::BitXor),
            TokenKind::ShlEq => Some(AssignOp::Shl),
            TokenKind::ShrEq => Some(AssignOp::Shr),
            TokenKind::UshrEq => Some(AssignOp::Ushr),
            TokenKind::AndAndEq => Some(AssignOp::And),
            TokenKind::OrOrEq => Some(AssignOp::Or),
            TokenKind::NullishEq => Some(AssignOp::Nullish),
            _ => None,
        };
        if let Some(op) = op {
            self.advance();
            let value = self.parse_assign_expr()?;
            return Ok(Expr::Assign {
                op,
                target: Box::new(left),
                value: Box::new(value),
            });
        }
        Ok(left)
    }

    fn try_parse_arrow(&mut self) -> Result<Option<Expr>, String> {
        let saved = self.pos;
        let _ = self.eat(&TokenKind::Async);
        // Single identifier: `x => ...`
        if let TokenKind::Ident(name) = self.peek_kind().clone() {
            if matches!(self.peek_at(1), TokenKind::Arrow) {
                self.advance();
                self.advance();
                let body = self.parse_arrow_body()?;
                return Ok(Some(Expr::ArrowFunc {
                    params: vec![Param {
                        pattern: Pattern::Ident(name),
                        default: None,
                        rest: false,
                    }],
                    body,
                }));
            }
        }
        // Parenthesized params: `(a, b = 1, ...c) => ...`
        if *self.peek_kind() == TokenKind::LParen {
            if let Ok(params) = self.parse_params() {
                if self.eat(&TokenKind::Arrow) {
                    let body = self.parse_arrow_body()?;
                    return Ok(Some(Expr::ArrowFunc { params, body }));
                }
            }
        }
        self.pos = saved;
        Ok(None)
    }

    fn parse_arrow_body(&mut self) -> Result<Vec<Stmt>, String> {
        if *self.peek_kind() == TokenKind::LBrace {
            self.parse_block()
        } else {
            let expr = self.parse_assign_expr()?;
            Ok(vec![Stmt::Return(Some(expr))])
        }
    }

    fn parse_conditional_expr(&mut self) -> Result<Expr, String> {
        let cond = self.parse_nullish_expr()?;
        if self.eat(&TokenKind::Question) {
            let then_expr = self.parse_assign_expr()?;
            self.expect(&TokenKind::Colon)?;
            let else_expr = self.parse_assign_expr()?;
            return Ok(Expr::Conditional {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            });
        }
        Ok(cond)
    }

    fn parse_nullish_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_or_expr()?;
        while self.eat(&TokenKind::Nullish) {
            let right = self.parse_or_expr()?;
            left = Expr::Logical {
                op: LogicalOp::Nullish,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_or_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_and_expr()?;
        while self.eat(&TokenKind::OrOr) {
            let right = self.parse_and_expr()?;
            left = Expr::Logical {
                op: LogicalOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitor_expr()?;
        while self.eat(&TokenKind::AndAnd) {
            let right = self.parse_bitor_expr()?;
            left = Expr::Logical {
                op: LogicalOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_bitor_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitxor_expr()?;
        while self.eat(&TokenKind::Pipe) {
            let right = self.parse_bitxor_expr()?;
            left = Expr::Binary {
                op: BinOp::BitOr,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_bitxor_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_bitand_expr()?;
        while self.eat(&TokenKind::Caret) {
            let right = self.parse_bitand_expr()?;
            left = Expr::Binary {
                op: BinOp::BitXor,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_bitand_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_equality_expr()?;
        while self.eat(&TokenKind::Amp) {
            let right = self.parse_equality_expr()?;
            left = Expr::Binary {
                op: BinOp::BitAnd,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_equality_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_relational_expr()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::EqEq => BinOp::Eq,
                TokenKind::NotEq => BinOp::NotEq,
                TokenKind::EqEqEq => BinOp::StrictEq,
                TokenKind::NotEqEq => BinOp::StrictNotEq,
                _ => break,
            };
            self.advance();
            let right = self.parse_relational_expr()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_relational_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_shift_expr()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Lt => BinOp::Lt,
                TokenKind::LtEq => BinOp::LtEq,
                TokenKind::Gt => BinOp::Gt,
                TokenKind::GtEq => BinOp::GtEq,
                TokenKind::In => BinOp::In,
                TokenKind::Instanceof => BinOp::Instanceof,
                _ => break,
            };
            self.advance();
            let right = self.parse_shift_expr()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_shift_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_additive_expr()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Shl => BinOp::Shl,
                TokenKind::Shr => BinOp::Shr,
                TokenKind::Ushr => BinOp::Ushr,
                _ => break,
            };
            self.advance();
            let right = self.parse_additive_expr()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_additive_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_multiplicative_expr()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.advance();
            let right = self.parse_multiplicative_expr()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_multiplicative_expr(&mut self) -> Result<Expr, String> {
        let mut left = self.parse_exp_expr()?;
        loop {
            let op = match self.peek_kind() {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::Percent => BinOp::Rem,
                _ => break,
            };
            self.advance();
            let right = self.parse_exp_expr()?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_exp_expr(&mut self) -> Result<Expr, String> {
        let left = self.parse_unary_expr()?;
        if self.eat(&TokenKind::StarStar) {
            let right = self.parse_exp_expr()?;
            return Ok(Expr::Binary {
                op: BinOp::Pow,
                left: Box::new(left),
                right: Box::new(right),
            });
        }
        Ok(left)
    }

    fn parse_unary_expr(&mut self) -> Result<Expr, String> {
        match self.peek_kind() {
            TokenKind::Await => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Await,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Bang => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Minus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Plus => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Pos,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Tilde => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::BitNot,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Typeof => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Typeof,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Void => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Void,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::Delete => {
                self.advance();
                Ok(Expr::Unary {
                    op: UnaryOp::Delete,
                    expr: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::PlusPlus => {
                self.advance();
                Ok(Expr::Update {
                    op: UpdateOp::Inc,
                    prefix: true,
                    target: Box::new(self.parse_unary_expr()?),
                })
            }
            TokenKind::MinusMinus => {
                self.advance();
                Ok(Expr::Update {
                    op: UpdateOp::Dec,
                    prefix: true,
                    target: Box::new(self.parse_unary_expr()?),
                })
            }
            _ => self.parse_postfix_expr(),
        }
    }

    fn parse_postfix_expr(&mut self) -> Result<Expr, String> {
        let expr = self.parse_call_expr()?;
        if !self.peek().line_before {
            if self.eat(&TokenKind::PlusPlus) {
                return Ok(Expr::Update {
                    op: UpdateOp::Inc,
                    prefix: false,
                    target: Box::new(expr),
                });
            }
            if self.eat(&TokenKind::MinusMinus) {
                return Ok(Expr::Update {
                    op: UpdateOp::Dec,
                    prefix: false,
                    target: Box::new(expr),
                });
            }
        }
        Ok(expr)
    }

    fn parse_call_expr(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_new_expr()?;
        loop {
            match self.peek_kind() {
                TokenKind::Dot => {
                    self.advance();
                    let property = self.parse_prop_name()?;
                    expr = Expr::Member {
                        object: Box::new(expr),
                        property,
                        optional: false,
                    };
                }
                TokenKind::QuestionDot => {
                    self.advance();
                    if *self.peek_kind() == TokenKind::LBracket {
                        self.advance();
                        let index = self.parse_expr()?;
                        self.expect(&TokenKind::RBracket)?;
                        expr = Expr::Index {
                            object: Box::new(expr),
                            index: Box::new(index),
                            optional: true,
                        };
                    } else if *self.peek_kind() == TokenKind::LParen {
                        let args = self.parse_call_args()?;
                        expr = Expr::Call {
                            callee: Box::new(expr),
                            args,
                            optional: true,
                        };
                    } else {
                        let property = self.parse_prop_name()?;
                        expr = Expr::Member {
                            object: Box::new(expr),
                            property,
                            optional: true,
                        };
                    }
                }
                TokenKind::LBracket => {
                    self.advance();
                    let index = self.parse_expr()?;
                    self.expect(&TokenKind::RBracket)?;
                    expr = Expr::Index {
                        object: Box::new(expr),
                        index: Box::new(index),
                        optional: false,
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_call_args()?;
                    expr = Expr::Call {
                        callee: Box::new(expr),
                        args,
                        optional: false,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_new_expr(&mut self) -> Result<Expr, String> {
        if self.eat(&TokenKind::New) {
            let mut callee = self.parse_primary_expr()?;
            loop {
                match self.peek_kind() {
                    TokenKind::Dot => {
                        self.advance();
                        let property = self.parse_prop_name()?;
                        callee = Expr::Member {
                            object: Box::new(callee),
                            property,
                            optional: false,
                        };
                    }
                    TokenKind::LBracket => {
                        self.advance();
                        let index = self.parse_expr()?;
                        self.expect(&TokenKind::RBracket)?;
                        callee = Expr::Index {
                            object: Box::new(callee),
                            index: Box::new(index),
                            optional: false,
                        };
                    }
                    _ => break,
                }
            }
            let args = if *self.peek_kind() == TokenKind::LParen {
                self.parse_call_args()?
            } else {
                Vec::new()
            };
            return Ok(Expr::New {
                callee: Box::new(callee),
                args,
            });
        }
        self.parse_primary_expr()
    }

    fn parse_call_args(&mut self) -> Result<Vec<CallArg>, String> {
        self.expect(&TokenKind::LParen)?;
        let mut args = Vec::new();
        while *self.peek_kind() != TokenKind::RParen && *self.peek_kind() != TokenKind::Eof {
            if self.eat(&TokenKind::Ellipsis) {
                args.push(CallArg::Spread(self.parse_assign_expr()?));
            } else {
                args.push(CallArg::Expr(self.parse_assign_expr()?));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RParen)?;
        Ok(args)
    }

    fn parse_primary_expr(&mut self) -> Result<Expr, String> {
        match self.peek_kind().clone() {
            TokenKind::Number(n) => {
                self.advance();
                Ok(Expr::Number(n))
            }
            TokenKind::String(s) => {
                self.advance();
                Ok(Expr::String(s))
            }
            TokenKind::True => {
                self.advance();
                Ok(Expr::Bool(true))
            }
            TokenKind::False => {
                self.advance();
                Ok(Expr::Bool(false))
            }
            TokenKind::Null => {
                self.advance();
                Ok(Expr::Null)
            }
            TokenKind::Regex(p, f) => {
                self.advance();
                Ok(Expr::Regex(p, f))
            }
            TokenKind::This => {
                self.advance();
                Ok(Expr::This)
            }
            TokenKind::Ident(name) => {
                self.advance();
                Ok(Expr::Ident(name))
            }
            TokenKind::Template(chunks) => {
                self.advance();
                let mut parts = Vec::with_capacity(chunks.len());
                for chunk in chunks {
                    match chunk {
                        TemplateChunk::Literal(s) => parts.push(TemplatePart::Literal(s)),
                        TemplateChunk::Expr(src) => {
                            parts.push(TemplatePart::Expr(parse_expression_str(&src)?));
                        }
                    }
                }
                Ok(Expr::Template(parts))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::RParen)?;
                Ok(expr)
            }
            TokenKind::LBracket => {
                self.advance();
                let mut items = Vec::new();
                while *self.peek_kind() != TokenKind::RBracket && *self.peek_kind() != TokenKind::Eof
                {
                    if self.eat(&TokenKind::Comma) {
                        items.push(CallArg::Expr(Expr::Ident("undefined".into())));
                        continue;
                    }
                    if self.eat(&TokenKind::Ellipsis) {
                        items.push(CallArg::Spread(self.parse_assign_expr()?));
                    } else {
                        items.push(CallArg::Expr(self.parse_assign_expr()?));
                    }
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                }
                self.expect(&TokenKind::RBracket)?;
                Ok(Expr::Array(items))
            }
            TokenKind::LBrace => self.parse_object_literal(),
            TokenKind::Async if matches!(self.peek_at(1), TokenKind::Function) => {
                self.advance();
                self.parse_func_expr()
            }
            TokenKind::Function => self.parse_func_expr(),
            other => Err(format!(
                "Unexpected token {:?} in expression at offset {}",
                other,
                self.peek().pos
            )),
        }
    }

    fn parse_func_expr(&mut self) -> Result<Expr, String> {
        self.expect(&TokenKind::Function)?;
        let _ = self.eat(&TokenKind::Star);
        let name = if let TokenKind::Ident(n) = self.peek_kind().clone() {
            self.advance();
            Some(n)
        } else {
            None
        };
        let params = self.parse_params()?;
        let body = self.parse_block()?;
        Ok(Expr::FuncExpr { name, params, body })
    }

    fn parse_object_literal(&mut self) -> Result<Expr, String> {
        self.expect(&TokenKind::LBrace)?;
        let mut entries = Vec::new();
        while *self.peek_kind() != TokenKind::RBrace && *self.peek_kind() != TokenKind::Eof {
            if self.eat(&TokenKind::Ellipsis) {
                entries.push(ObjEntry::Spread(self.parse_assign_expr()?));
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                continue;
            }
            let key = if self.eat(&TokenKind::LBracket) {
                let k = self.parse_assign_expr()?;
                self.expect(&TokenKind::RBracket)?;
                k
            } else {
                let name = self.parse_prop_name()?;
                if *self.peek_kind() == TokenKind::LParen {
                    let params = self.parse_params()?;
                    let body = self.parse_block()?;
                    entries.push(ObjEntry::Prop {
                        key: Expr::String(name),
                        value: Expr::FuncExpr {
                            name: None,
                            params,
                            body,
                        },
                    });
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                if !matches!(self.peek_kind(), TokenKind::Colon) {
                    // Shorthand `{ x }`
                    entries.push(ObjEntry::Prop {
                        key: Expr::String(name.clone()),
                        value: Expr::Ident(name),
                    });
                    if !self.eat(&TokenKind::Comma) {
                        break;
                    }
                    continue;
                }
                Expr::String(name)
            };
            if *self.peek_kind() == TokenKind::LParen {
                let params = self.parse_params()?;
                let body = self.parse_block()?;
                entries.push(ObjEntry::Prop {
                    key,
                    value: Expr::FuncExpr {
                        name: None,
                        params,
                        body,
                    },
                });
            } else {
                self.expect(&TokenKind::Colon)?;
                let value = self.parse_assign_expr()?;
                entries.push(ObjEntry::Prop { key, value });
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
        }
        self.expect(&TokenKind::RBrace)?;
        Ok(Expr::Object(entries))
    }
}

fn keyword_to_ident(kind: &TokenKind) -> Option<&'static str> {
    Some(match kind {
        TokenKind::Var => "var",
        TokenKind::Let => "let",
        TokenKind::Const => "const",
        TokenKind::Function => "function",
        TokenKind::Return => "return",
        TokenKind::If => "if",
        TokenKind::Else => "else",
        TokenKind::For => "for",
        TokenKind::While => "while",
        TokenKind::Do => "do",
        TokenKind::Break => "break",
        TokenKind::Continue => "continue",
        TokenKind::Switch => "switch",
        TokenKind::Case => "case",
        TokenKind::Default => "default",
        TokenKind::Try => "try",
        TokenKind::Catch => "catch",
        TokenKind::Finally => "finally",
        TokenKind::Throw => "throw",
        TokenKind::New => "new",
        TokenKind::This => "this",
        TokenKind::Typeof => "typeof",
        TokenKind::Instanceof => "instanceof",
        TokenKind::In => "in",
        TokenKind::Of => "of",
        TokenKind::Delete => "delete",
        TokenKind::Void => "void",
        TokenKind::True => "true",
        TokenKind::False => "false",
        TokenKind::Null => "null",
        TokenKind::Class => "class",
        TokenKind::Extends => "extends",
        TokenKind::Super => "super",
        TokenKind::Static => "static",
        TokenKind::Async => "async",
        TokenKind::Await => "await",
        _ => return None,
    })
}
