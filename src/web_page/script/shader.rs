//! In-house GLSL ES (1.00 / 3.00 es) and WGSL compiler and software evaluator
//! for WebGL 1/2 and WebGPU vertex, fragment, and compute pipelines.
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

/// The operational limits a shader compile or evaluation runs under.
///
/// The limits reach the compiler from the runtime configuration, so a page can
/// raise or lower them without a rebuild. An absent limit means the run is
/// uncapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ShaderLimits {
    /// The interpreter step budget, or `None` when the run is uncapped.
    pub max_steps: Option<usize>,
    /// The expression nesting depth the parser accepts, or `None` when uncapped.
    pub max_parse_depth: Option<usize>,
}

impl Default for ShaderLimits {
    fn default() -> Self {
        Self {
            max_steps: Some(crate::web_page::DEFAULT_MAX_SHADER_STEPS),
            max_parse_depth: Some(crate::web_page::DEFAULT_MAX_SHADER_PARSE_DEPTH),
        }
    }
}

/// The interpreter steps a compile-time validation pass may spend on its own.
///
/// The validation pass only has to type- and reference-check the shader, so it
/// never spends the runtime step budget the page configured for execution.
const VALIDATION_STEP_BUDGET: usize = 50_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WrapMode {
    ClampToEdge,
    Repeat,
    MirroredRepeat,
}

#[derive(Clone, Debug)]
pub(super) struct Texture2d {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<[u8; 4]>,
    pub min_linear: bool,
    pub mag_linear: bool,
    pub wrap_s: WrapMode,
    pub wrap_t: WrapMode,
}

impl Default for Texture2d {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            pixels: vec![[0, 0, 0, 255]],
            min_linear: false,
            mag_linear: false,
            wrap_s: WrapMode::Repeat,
            wrap_t: WrapMode::Repeat,
        }
    }
}

impl Texture2d {
    fn wrap_coord(v: f32, mode: WrapMode) -> f32 {
        match mode {
            WrapMode::ClampToEdge => v.clamp(0.0, 1.0),
            WrapMode::Repeat => v.rem_euclid(1.0),
            WrapMode::MirroredRepeat => {
                let m = v.rem_euclid(2.0);
                if m <= 1.0 {
                    m
                } else {
                    2.0 - m
                }
            }
        }
    }

    fn fetch_clamped(&self, x: i32, y: i32) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let cx = x.clamp(0, self.width as i32 - 1) as usize;
        let cy = y.clamp(0, self.height as i32 - 1) as usize;
        let p = self.pixels[cy * self.width as usize + cx];
        [
            p[0] as f32 / 255.0,
            p[1] as f32 / 255.0,
            p[2] as f32 / 255.0,
            p[3] as f32 / 255.0,
        ]
    }

    pub(super) fn sample(&self, u: f32, v: f32) -> [f32; 4] {
        self.sample_with(u, v, self.mag_linear, self.wrap_s, self.wrap_t)
    }

    pub(super) fn sample_with(
        &self,
        u: f32,
        v: f32,
        linear: bool,
        wrap_s: WrapMode,
        wrap_t: WrapMode,
    ) -> [f32; 4] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0.0, 0.0, 0.0, 1.0];
        }
        let wu = Self::wrap_coord(if u.is_finite() { u } else { 0.0 }, wrap_s);
        let wv = Self::wrap_coord(if v.is_finite() { v } else { 0.0 }, wrap_t);
        if !linear {
            let x = ((wu * self.width as f32).floor() as i32).clamp(0, self.width as i32 - 1);
            let y = ((wv * self.height as f32).floor() as i32).clamp(0, self.height as i32 - 1);
            return self.fetch_clamped(x, y);
        }
        let fx = wu * self.width as f32 - 0.5;
        let fy = wv * self.height as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let wrap_idx = |i: i32, dim: i32, mode: WrapMode| -> i32 {
            match mode {
                WrapMode::ClampToEdge => i.clamp(0, dim - 1),
                WrapMode::Repeat => i.rem_euclid(dim),
                WrapMode::MirroredRepeat => {
                    let m = i.rem_euclid(dim * 2);
                    if m < dim {
                        m
                    } else {
                        dim * 2 - 1 - m
                    }
                }
            }
        };
        let ix0 = wrap_idx(x0, self.width as i32, wrap_s);
        let ix1 = wrap_idx(x0 + 1, self.width as i32, wrap_s);
        let iy0 = wrap_idx(y0, self.height as i32, wrap_t);
        let iy1 = wrap_idx(y0 + 1, self.height as i32, wrap_t);
        let c00 = self.fetch_clamped(ix0, iy0);
        let c10 = self.fetch_clamped(ix1, iy0);
        let c01 = self.fetch_clamped(ix0, iy1);
        let c11 = self.fetch_clamped(ix1, iy1);
        let mut out = [0.0f32; 4];
        for i in 0..4 {
            let top = c00[i] + (c10[i] - c00[i]) * tx;
            let bot = c01[i] + (c11[i] - c01[i]) * tx;
            out[i] = top + (bot - top) * ty;
        }
        out
    }

    pub(super) fn load(&self, x: i32, y: i32) -> [f32; 4] {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        self.fetch_clamped(x, y)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SamplerConfig {
    pub linear: bool,
    pub wrap_u: WrapMode,
    pub wrap_v: WrapMode,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            linear: false,
            wrap_u: WrapMode::ClampToEdge,
            wrap_v: WrapMode::ClampToEdge,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Val {
    Void,
    Bool(bool),
    Int(i32),
    Uint(u32),
    Float(f32),
    Vec2([f32; 2]),
    Vec3([f32; 3]),
    Vec4([f32; 4]),
    IVec2([i32; 2]),
    IVec3([i32; 3]),
    IVec4([i32; 4]),
    UVec2([u32; 2]),
    UVec3([u32; 3]),
    UVec4([u32; 4]),
    Mat2([f32; 4]),
    Mat3([f32; 9]),
    Mat4([f32; 16]),
    Array(Vec<Val>),
    Struct(String, BTreeMap<String, Val>),
    Sampler(usize),
    TextureRef(usize),
    SamplerRef(usize),
}

impl Val {
    pub(super) fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float(v) => Some(*v),
            Self::Int(v) => Some(*v as f32),
            Self::Uint(v) => Some(*v as f32),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    pub(super) fn as_i32(&self) -> Option<i32> {
        match self {
            Self::Int(v) => Some(*v),
            Self::Uint(v) => Some(*v as i32),
            Self::Float(v) => Some(*v as i32),
            Self::Bool(b) => Some(i32::from(*b)),
            _ => None,
        }
    }

    pub(super) fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Uint(v) => Some(*v),
            Self::Int(v) => Some(*v as u32),
            Self::Float(v) => Some(*v as u32),
            Self::Bool(b) => Some(u32::from(*b)),
            _ => None,
        }
    }

    pub(super) fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Uint(u) => *u != 0,
            Self::Float(f) => *f != 0.0,
            _ => false,
        }
    }

    pub(super) fn as_vec4(&self) -> Option<[f32; 4]> {
        match self {
            Self::Vec4(v) => Some(*v),
            Self::Vec3(v) => Some([v[0], v[1], v[2], 1.0]),
            Self::Vec2(v) => Some([v[0], v[1], 0.0, 1.0]),
            Self::Float(f) => Some([*f, 0.0, 0.0, 1.0]),
            _ => None,
        }
    }

    pub(super) fn flatten_floats(&self, out: &mut Vec<f32>) -> Result<(), String> {
        match self {
            Self::Float(v) => out.push(*v),
            Self::Int(v) => out.push(*v as f32),
            Self::Uint(v) => out.push(*v as f32),
            Self::Bool(b) => out.push(if *b { 1.0 } else { 0.0 }),
            Self::Vec2(v) => out.extend_from_slice(v),
            Self::Vec3(v) => out.extend_from_slice(v),
            Self::Vec4(v) => out.extend_from_slice(v),
            Self::IVec2(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::IVec3(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::IVec4(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::UVec2(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::UVec3(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::UVec4(v) => out.extend(v.iter().map(|&n| n as f32)),
            Self::Mat2(m) => out.extend_from_slice(m),
            Self::Mat3(m) => out.extend_from_slice(m),
            Self::Mat4(m) => out.extend_from_slice(m),
            _ => return Err("Cannot flatten value to floats".into()),
        }
        Ok(())
    }

    pub(super) fn default_for_type(ty: &str, structs: &BTreeMap<String, StructDef>) -> Val {
        let base = ty.trim();
        match base {
            "bool" => Val::Bool(false),
            "int" | "i32" => Val::Int(0),
            "uint" | "u32" => Val::Uint(0),
            "float" | "f32" => Val::Float(0.0),
            "vec2" | "vec2f" | "vec2<f32>" => Val::Vec2([0.0; 2]),
            "vec3" | "vec3f" | "vec3<f32>" => Val::Vec3([0.0; 3]),
            "vec4" | "vec4f" | "vec4<f32>" => Val::Vec4([0.0; 4]),
            "ivec2" | "vec2i" | "vec2<i32>" => Val::IVec2([0; 2]),
            "ivec3" | "vec3i" | "vec3<i32>" => Val::IVec3([0; 3]),
            "ivec4" | "vec4i" | "vec4<i32>" => Val::IVec4([0; 4]),
            "uvec2" | "vec2u" | "vec2<u32>" => Val::UVec2([0; 2]),
            "uvec3" | "vec3u" | "vec3<u32>" => Val::UVec3([0; 3]),
            "uvec4" | "vec4u" | "vec4<u32>" => Val::UVec4([0; 4]),
            "mat2" | "mat2x2f" | "mat2x2<f32>" => Val::Mat2([1.0, 0.0, 0.0, 1.0]),
            "mat3" | "mat3x3f" | "mat3x3<f32>" => {
                Val::Mat3([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
            }
            "mat4" | "mat4x4f" | "mat4x4<f32>" => Val::Mat4([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            "sampler2D" => Val::Sampler(0),
            other => {
                if let Some(def) = structs.get(other) {
                    let mut fields = BTreeMap::new();
                    for f in &def.fields {
                        fields.insert(f.name.clone(), Val::default_for_type(&f.ty, structs));
                    }
                    Val::Struct(other.into(), fields)
                } else {
                    Val::Float(0.0)
                }
            }
        }
    }

    pub(super) fn lerp(&self, b: &Val, c: &Val, w0: f32, w1: f32, w2: f32) -> Val {
        match (self, b, c) {
            (Val::Float(x), Val::Float(y), Val::Float(z)) => Val::Float(x * w0 + y * w1 + z * w2),
            (Val::Vec2(x), Val::Vec2(y), Val::Vec2(z)) => {
                Val::Vec2(std::array::from_fn(|i| x[i] * w0 + y[i] * w1 + z[i] * w2))
            }
            (Val::Vec3(x), Val::Vec3(y), Val::Vec3(z)) => {
                Val::Vec3(std::array::from_fn(|i| x[i] * w0 + y[i] * w1 + z[i] * w2))
            }
            (Val::Vec4(x), Val::Vec4(y), Val::Vec4(z)) => {
                Val::Vec4(std::array::from_fn(|i| x[i] * w0 + y[i] * w1 + z[i] * w2))
            }
            _ => self.clone(),
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct StructField {
    pub name: String,
    pub ty: String,
    pub location: Option<u32>,
    pub builtin: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct StructDef {
    pub fields: Vec<StructField>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UnaryOp {
    Plus,
    Neg,
    Not,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug)]
enum Expr {
    Lit(Val),
    Ident(String),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Ternary(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    Member(Box<Expr>, String),
    Index(Box<Expr>, Box<Expr>),
    Assign(AssignOp, Box<Expr>, Box<Expr>),
    Update {
        inc: bool,
        prefix: bool,
        target: Box<Expr>,
    },
}

#[derive(Clone, Debug)]
enum Stmt {
    Var {
        name: String,
        ty: Option<String>,
        init: Option<Expr>,
    },
    Expr(Expr),
    Block(Vec<Stmt>),
    If {
        cond: Expr,
        then_br: Box<Stmt>,
        else_br: Option<Box<Stmt>>,
    },
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Expr>,
        body: Box<Stmt>,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
    },
    Loop(Box<Stmt>),
    Return(Option<Expr>),
    Break,
    Continue,
    Discard,
}

#[derive(Clone, Debug)]
pub(super) struct ParamDecl {
    pub name: String,
    pub ty: String,
    pub location: Option<u32>,
    pub builtin: Option<String>,
}

#[derive(Clone, Debug)]
pub(super) struct FuncDecl {
    pub name: String,
    pub params: Vec<ParamDecl>,
    pub ret_builtin: Option<String>,
    pub stage: Option<String>,
    pub workgroup_size: [u32; 3],
    body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub(super) struct GlslVar {
    pub name: String,
    pub ty: String,
    pub location: Option<u32>,
}

#[derive(Clone, Debug)]
pub(super) struct GlslShader {
    pub is_vertex: bool,
    pub attributes: Vec<GlslVar>,
    pub uniforms: Vec<GlslVar>,
    pub varyings: Vec<GlslVar>,
    pub frag_output: String,
    pub structs: BTreeMap<String, StructDef>,
    /// The limits the shader was compiled under and runs under.
    pub limits: ShaderLimits,
    globals: Vec<Stmt>,
    functions: BTreeMap<String, FuncDecl>,
}

#[derive(Clone, Debug)]
pub(super) struct WgslBinding {
    pub group: u32,
    pub binding: u32,
    pub addr_space: String, // "uniform", "storage", "handle"
    pub access: String,     // "read", "read_write"
    pub name: String,
    pub ty: String,
}

#[derive(Clone, Debug)]
pub(super) struct WgslModule {
    pub structs: BTreeMap<String, StructDef>,
    pub bindings: Vec<WgslBinding>,
    pub functions: BTreeMap<String, FuncDecl>,
    /// The limits the module was compiled under and runs under.
    pub limits: ShaderLimits,
    globals: Vec<Stmt>,
}

// ---------------------------------------------------------------------------
// Tokenizer (shared by GLSL and WGSL)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
struct Token {
    text: String,
    is_ident: bool,
    is_number: bool,
}

fn tokenize(source: &str, strip_preprocessor: bool) -> Result<Vec<Token>, String> {
    let mut out = Vec::new();
    let bytes = source.as_bytes();
    let mut i = 0;
    let mut line_start = true;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\n' || b == b'\r' {
            line_start = true;
            i += 1;
            continue;
        }
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            let mut depth = 1usize;
            while i < bytes.len() && depth > 0 {
                if !strip_preprocessor && bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                return Err("Unterminated block comment".into());
            }
            continue;
        }
        if strip_preprocessor && line_start && b == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        line_start = false;

        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Token {
                text: source[start..i].to_string(),
                is_ident: true,
                is_number: false,
            });
            continue;
        }
        if b.is_ascii_digit()
            || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            if b == b'0' && matches!(bytes.get(i + 1), Some(b'x' | b'X')) {
                i += 2;
                while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
                    i += 1;
                }
            } else {
                let mut seen_dot = b == b'.';
                i += 1;
                while i < bytes.len() {
                    if bytes[i].is_ascii_digit() {
                        i += 1;
                    } else if bytes[i] == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                if matches!(bytes.get(i), Some(b'e' | b'E')) {
                    i += 1;
                    if matches!(bytes.get(i), Some(b'+' | b'-')) {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            if matches!(bytes.get(i), Some(b'f' | b'F' | b'u' | b'U' | b'i' | b'I')) {
                i += 1;
            }
            out.push(Token {
                text: source[start..i].to_string(),
                is_ident: false,
                is_number: true,
            });
            continue;
        }
        if !b.is_ascii() {
            return Err("Non-ASCII character in shader source".into());
        }
        let two = source.get(i..i + 2).unwrap_or("");
        if matches!(
            two,
            "->" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "+=" | "-=" | "*=" | "/=" | "++"
                | "--" | "<<" | ">>"
        ) {
            out.push(Token {
                text: two.to_string(),
                is_ident: false,
                is_number: false,
            });
            i += 2;
            continue;
        }
        out.push(Token {
            text: source[i..i + 1].to_string(),
            is_ident: false,
            is_number: false,
        });
        i += 1;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Shared recursive-descent parser
// ---------------------------------------------------------------------------

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    is_wgsl: bool,
    max_depth: Option<usize>,
}

impl Parser {
    fn new(tokens: Vec<Token>, is_wgsl: bool, max_depth: Option<usize>) -> Self {
        Self {
            tokens,
            pos: 0,
            is_wgsl,
            max_depth,
        }
    }

    /// Report whether the expression nesting depth budget is spent.
    fn depth_exceeded(&self, depth: usize) -> bool {
        self.max_depth.is_some_and(|max| depth >= max)
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_str(&self) -> Option<&str> {
        self.peek().map(|t| t.text.as_str())
    }

    fn peek_n(&self, offset: usize) -> Option<&str> {
        self.tokens.get(self.pos + offset).map(|t| t.text.as_str())
    }

    fn next(&mut self) -> Result<Token, String> {
        let tok = self
            .tokens
            .get(self.pos)
            .cloned()
            .ok_or_else(|| "Unexpected end of shader".to_string())?;
        self.pos += 1;
        Ok(tok)
    }

    fn eat(&mut self, expected: &str) -> bool {
        if self.peek_str() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &str) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!(
                "Expected '{expected}', found {:?}",
                self.peek_str()
            ))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        let tok = self.next()?;
        if tok.is_ident {
            Ok(tok.text)
        } else {
            Err(format!("Expected identifier, found '{}'", tok.text))
        }
    }

    fn parse_type_name(&mut self) -> Result<String, String> {
        let mut name = self.expect_ident()?;
        if self.eat("<") {
            name.push('<');
            let mut depth = 1usize;
            while depth > 0 {
                let tok = self.next()?;
                if tok.text == "<" {
                    depth += 1;
                } else if tok.text == ">" {
                    depth -= 1;
                }
                name.push_str(&tok.text);
            }
        }
        Ok(name)
    }

    fn parse_number(&self, text: &str) -> Result<Val, String> {
        if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
            let clean = hex.trim_end_matches(['u', 'U', 'i', 'I']);
            let val = u32::from_str_radix(clean, 16)
                .map_err(|_| format!("Invalid hex literal '{text}'"))?;
            return Ok(if text.ends_with(['u', 'U']) {
                Val::Uint(val)
            } else {
                Val::Int(val as i32)
            });
        }
        if text.ends_with(['u', 'U']) {
            let v = text[..text.len() - 1]
                .parse::<u32>()
                .map_err(|_| format!("Invalid uint literal '{text}'"))?;
            return Ok(Val::Uint(v));
        }
        if text.ends_with(['i', 'I']) {
            let v = text[..text.len() - 1]
                .parse::<i32>()
                .map_err(|_| format!("Invalid int literal '{text}'"))?;
            return Ok(Val::Int(v));
        }
        let is_float = text.contains('.')
            || text.contains('e')
            || text.contains('E')
            || text.ends_with(['f', 'F']);
        if !is_float {
            let radix = if text.starts_with('0') && text.len() > 1 && !self.is_wgsl {
                8
            } else {
                10
            };
            let v = i32::from_str_radix(text, radix)
                .map_err(|_| format!("Invalid int literal '{text}'"))?;
            return Ok(Val::Int(v));
        }
        let clean = text.trim_end_matches(['f', 'F']);
        let v = clean
            .parse::<f32>()
            .map_err(|_| format!("Invalid float literal '{text}'"))?;
        if !v.is_finite() {
            return Err(format!("Non-finite float literal '{text}'"));
        }
        Ok(Val::Float(v))
    }

    fn parse_expr(&mut self, depth: usize) -> Result<Expr, String> {
        if self.depth_exceeded(depth) {
            return Err("Shader expression nesting limit exceeded".into());
        }
        self.parse_assign(depth + 1)
    }

    fn parse_assign(&mut self, depth: usize) -> Result<Expr, String> {
        let left = self.parse_ternary(depth + 1)?;
        let op = match self.peek_str() {
            Some("=") => Some(AssignOp::Set),
            Some("+=") => Some(AssignOp::Add),
            Some("-=") => Some(AssignOp::Sub),
            Some("*=") => Some(AssignOp::Mul),
            Some("/=") => Some(AssignOp::Div),
            _ => None,
        };
        if let Some(op) = op {
            self.pos += 1;
            let right = self.parse_assign(depth + 1)?;
            return Ok(Expr::Assign(op, Box::new(left), Box::new(right)));
        }
        Ok(left)
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<Expr, String> {
        let cond = self.parse_binop(0, depth + 1)?;
        if self.eat("?") {
            let then_e = self.parse_expr(depth + 1)?;
            self.expect(":")?;
            let else_e = self.parse_ternary(depth + 1)?;
            return Ok(Expr::Ternary(
                Box::new(cond),
                Box::new(then_e),
                Box::new(else_e),
            ));
        }
        Ok(cond)
    }

    fn binop_prec(tok: &str) -> Option<(u8, BinOp)> {
        match tok {
            "||" => Some((1, BinOp::Or)),
            "&&" => Some((2, BinOp::And)),
            "|" => Some((3, BinOp::BitOr)),
            "^" => Some((4, BinOp::BitXor)),
            "&" => Some((5, BinOp::BitAnd)),
            "==" => Some((6, BinOp::Eq)),
            "!=" => Some((6, BinOp::Ne)),
            "<" => Some((7, BinOp::Lt)),
            "<=" => Some((7, BinOp::Le)),
            ">" => Some((7, BinOp::Gt)),
            ">=" => Some((7, BinOp::Ge)),
            "<<" => Some((8, BinOp::Shl)),
            ">>" => Some((8, BinOp::Shr)),
            "+" => Some((9, BinOp::Add)),
            "-" => Some((9, BinOp::Sub)),
            "*" => Some((10, BinOp::Mul)),
            "/" => Some((10, BinOp::Div)),
            "%" => Some((10, BinOp::Mod)),
            _ => None,
        }
    }

    fn parse_binop(&mut self, min_prec: u8, depth: usize) -> Result<Expr, String> {
        let mut left = self.parse_unary(depth + 1)?;
        loop {
            let Some(tok) = self.peek_str() else { break };
            let Some((prec, op)) = Self::binop_prec(tok) else {
                break;
            };
            if prec <= min_prec {
                break;
            }
            self.pos += 1;
            let right = self.parse_binop(prec, depth + 1)?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, String> {
        if self.depth_exceeded(depth) {
            return Err("Shader expression nesting limit exceeded".into());
        }
        match self.peek_str() {
            Some("+") => {
                self.pos += 1;
                Ok(Expr::Unary(UnaryOp::Plus, Box::new(self.parse_unary(depth + 1)?)))
            }
            Some("-") => {
                self.pos += 1;
                Ok(Expr::Unary(UnaryOp::Neg, Box::new(self.parse_unary(depth + 1)?)))
            }
            Some("!") => {
                self.pos += 1;
                Ok(Expr::Unary(UnaryOp::Not, Box::new(self.parse_unary(depth + 1)?)))
            }
            Some("++") => {
                self.pos += 1;
                Ok(Expr::Update {
                    inc: true,
                    prefix: true,
                    target: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            Some("--") => {
                self.pos += 1;
                Ok(Expr::Update {
                    inc: false,
                    prefix: true,
                    target: Box::new(self.parse_unary(depth + 1)?),
                })
            }
            _ => self.parse_postfix(depth + 1),
        }
    }

    fn parse_postfix(&mut self, depth: usize) -> Result<Expr, String> {
        let mut expr = self.parse_primary(depth + 1)?;
        loop {
            if self.eat(".") {
                let member = self.expect_ident()?;
                expr = Expr::Member(Box::new(expr), member);
            } else if self.eat("[") {
                let idx = self.parse_expr(depth + 1)?;
                self.expect("]")?;
                expr = Expr::Index(Box::new(expr), Box::new(idx));
            } else if self.eat("++") {
                expr = Expr::Update {
                    inc: true,
                    prefix: false,
                    target: Box::new(expr),
                };
            } else if self.eat("--") {
                expr = Expr::Update {
                    inc: false,
                    prefix: false,
                    target: Box::new(expr),
                };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, String> {
        if self.eat("(") {
            let inner = self.parse_expr(depth + 1)?;
            self.expect(")")?;
            return Ok(inner);
        }
        let tok = self.next()?;
        if tok.is_number {
            return Ok(Expr::Lit(self.parse_number(&tok.text)?));
        }
        if tok.text == "true" {
            return Ok(Expr::Lit(Val::Bool(true)));
        }
        if tok.text == "false" {
            return Ok(Expr::Lit(Val::Bool(false)));
        }
        if tok.is_ident {
            let mut name = tok.text;
            // Handle WGSL generic constructors like vec4<f32>(...) or array<vec2<f32>, 3>(...).
            if self.is_wgsl
                && matches!(
                    name.as_str(),
                    "vec2" | "vec3" | "vec4" | "mat2x2" | "mat3x3" | "mat4x4" | "array"
                )
                && self.peek_str() == Some("<")
            {
                let saved = self.pos;
                self.pos += 1;
                let mut generic = String::from("<");
                let mut angle_depth = 1usize;
                let mut ok = true;
                while angle_depth > 0 {
                    let Some(t) = self.tokens.get(self.pos) else {
                        ok = false;
                        break;
                    };
                    self.pos += 1;
                    if t.text == "<" {
                        angle_depth += 1;
                    } else if t.text == ">" {
                        angle_depth -= 1;
                    }
                    generic.push_str(&t.text);
                }
                if ok && self.peek_str() == Some("(") {
                    name.push_str(&generic);
                } else {
                    self.pos = saved;
                }
            }
            if self.eat("(") {
                let mut args = Vec::new();
                if !self.eat(")") {
                    loop {
                        args.push(self.parse_expr(depth + 1)?);
                        if self.eat(",") {
                            if self.eat(")") {
                                break;
                            }
                        } else {
                            self.expect(")")?;
                            break;
                        }
                    }
                }
                return Ok(Expr::Call(name, args));
            }
            return Ok(Expr::Ident(name));
        }
        Err(format!("Unexpected token '{}'", tok.text))
    }

    fn parse_block(&mut self, depth: usize) -> Result<Vec<Stmt>, String> {
        self.expect("{")?;
        let mut stmts = Vec::new();
        while !self.eat("}") {
            stmts.push(self.parse_stmt(depth + 1)?);
        }
        Ok(stmts)
    }

    fn looks_like_glsl_var_decl(&self) -> bool {
        if self.is_wgsl {
            return false;
        }
        let mut idx = self.pos;
        if self.tokens.get(idx).is_some_and(|t| t.text == "const") {
            idx += 1;
        }
        if self
            .tokens
            .get(idx)
            .is_some_and(|t| matches!(t.text.as_str(), "lowp" | "mediump" | "highp"))
        {
            idx += 1;
        }
        let Some(ty) = self.tokens.get(idx) else {
            return false;
        };
        if !ty.is_ident
            || matches!(
                ty.text.as_str(),
                "return" | "if" | "else" | "for" | "while" | "break" | "continue" | "discard"
            )
        {
            return false;
        }
        let Some(name) = self.tokens.get(idx + 1) else {
            return false;
        };
        name.is_ident
    }

    fn parse_stmt(&mut self, depth: usize) -> Result<Stmt, String> {
        if self.depth_exceeded(depth) {
            return Err("Shader statement nesting limit exceeded".into());
        }
        if self.eat(";") {
            return Ok(Stmt::Block(Vec::new()));
        }
        if self.peek_str() == Some("{") {
            return Ok(Stmt::Block(self.parse_block(depth + 1)?));
        }
        if self.eat("return") {
            let expr = if self.eat(";") {
                None
            } else {
                let e = self.parse_expr(depth + 1)?;
                self.expect(";")?;
                Some(e)
            };
            return Ok(Stmt::Return(expr));
        }
        if self.eat("break") {
            self.expect(";")?;
            return Ok(Stmt::Break);
        }
        if self.eat("continue") {
            self.expect(";")?;
            return Ok(Stmt::Continue);
        }
        if self.eat("discard") {
            self.expect(";")?;
            return Ok(Stmt::Discard);
        }
        if self.eat("if") {
            let paren = self.eat("(");
            let cond = self.parse_expr(depth + 1)?;
            if paren {
                self.expect(")")?;
            }
            let then_br = Box::new(self.parse_stmt(depth + 1)?);
            let else_br = if self.eat("else") {
                Some(Box::new(self.parse_stmt(depth + 1)?))
            } else {
                None
            };
            return Ok(Stmt::If {
                cond,
                then_br,
                else_br,
            });
        }
        if self.eat("while") {
            let paren = self.eat("(");
            let cond = self.parse_expr(depth + 1)?;
            if paren {
                self.expect(")")?;
            }
            let body = Box::new(self.parse_stmt(depth + 1)?);
            return Ok(Stmt::While { cond, body });
        }
        if self.is_wgsl && self.eat("loop") {
            let body = Box::new(Stmt::Block(self.parse_block(depth + 1)?));
            return Ok(Stmt::Loop(body));
        }
        if self.eat("for") {
            self.expect("(")?;
            let init = if self.eat(";") {
                None
            } else {
                Some(Box::new(self.parse_stmt(depth + 1)?))
            };
            let cond = if self.eat(";") {
                None
            } else {
                let c = self.parse_expr(depth + 1)?;
                self.expect(";")?;
                Some(c)
            };
            let step = if self.eat(")") {
                None
            } else {
                let s = self.parse_expr(depth + 1)?;
                self.expect(")")?;
                Some(s)
            };
            let body = Box::new(self.parse_stmt(depth + 1)?);
            return Ok(Stmt::For {
                init,
                cond,
                step,
                body,
            });
        }
        if self.is_wgsl && matches!(self.peek_str(), Some("let" | "var" | "const")) {
            let _kw = self.next()?;
            if self.eat("<") {
                while !self.eat(">") {
                    self.next()?;
                }
            }
            let name = self.expect_ident()?;
            let ty = if self.eat(":") {
                Some(self.parse_type_name()?)
            } else {
                None
            };
            let init = if self.eat("=") {
                Some(self.parse_expr(depth + 1)?)
            } else {
                None
            };
            self.expect(";")?;
            return Ok(Stmt::Var { name, ty, init });
        }
        if self.looks_like_glsl_var_decl() {
            let _ = self.eat("const");
            if matches!(self.peek_str(), Some("lowp" | "mediump" | "highp")) {
                self.pos += 1;
            }
            let ty = self.expect_ident()?;
            let name = self.expect_ident()?;
            let init = if self.eat("=") {
                Some(self.parse_expr(depth + 1)?)
            } else {
                None
            };
            self.expect(";")?;
            return Ok(Stmt::Var {
                name,
                ty: Some(ty),
                init,
            });
        }
        let expr = self.parse_expr(depth + 1)?;
        self.expect(";")?;
        Ok(Stmt::Expr(expr))
    }
}

// ---------------------------------------------------------------------------
// GLSL Parser
// ---------------------------------------------------------------------------

pub(super) fn parse_glsl(
    source: &str,
    is_vertex: bool,
    limits: ShaderLimits,
) -> Result<GlslShader, String> {
    let tokens = tokenize(source, true)?;
    let mut p = Parser::new(tokens, false, limits.max_parse_depth);
    let mut shader = GlslShader {
        is_vertex,
        attributes: Vec::new(),
        uniforms: Vec::new(),
        varyings: Vec::new(),
        frag_output: "gl_FragColor".into(),
        structs: BTreeMap::new(),
        limits,
        globals: Vec::new(),
        functions: BTreeMap::new(),
    };

    while p.peek().is_some() {
        if p.eat("precision") {
            let prec = p.expect_ident()?;
            if !matches!(prec.as_str(), "lowp" | "mediump" | "highp") {
                return Err(format!("Invalid precision qualifier '{prec}'"));
            }
            let _ty = p.expect_ident()?;
            p.expect(";")?;
            continue;
        }
        if p.eat("struct") {
            let name = p.expect_ident()?;
            p.expect("{")?;
            let mut fields = Vec::new();
            while !p.eat("}") {
                if matches!(p.peek_str(), Some("lowp" | "mediump" | "highp")) {
                    p.pos += 1;
                }
                let ty = p.expect_ident()?;
                let fname = p.expect_ident()?;
                p.expect(";")?;
                fields.push(StructField {
                    name: fname,
                    ty,
                    location: None,
                    builtin: None,
                });
            }
            p.expect(";")?;
            shader.structs.insert(name, StructDef { fields });
            continue;
        }

        let mut location: Option<u32> = None;
        if p.eat("layout") {
            p.expect("(")?;
            while !p.eat(")") {
                let key = p.expect_ident()?;
                if p.eat("=") {
                    let val = p.next()?;
                    if key == "location" {
                        location = val.text.parse::<u32>().ok();
                    }
                }
                let _ = p.eat(",");
            }
        }

        let mut qualifier: Option<String> = None;
        while let Some(q) = p.peek_str() {
            if matches!(
                q,
                "attribute" | "uniform" | "varying" | "in" | "out" | "const" | "flat" | "smooth"
            ) {
                if !matches!(q, "flat" | "smooth") {
                    qualifier = Some(q.to_string());
                }
                p.pos += 1;
            } else if matches!(q, "lowp" | "mediump" | "highp") {
                p.pos += 1;
            } else {
                break;
            }
        }

        let ty = p.expect_ident()?;
        let name = p.expect_ident()?;

        if p.eat("(") {
            let mut params = Vec::new();
            if !p.eat(")") {
                if p.peek_str() == Some("void") && p.peek_n(1) == Some(")") {
                    p.pos += 2;
                } else {
                    loop {
                        while matches!(
                            p.peek_str(),
                            Some("in" | "out" | "inout" | "const" | "lowp" | "mediump" | "highp")
                        ) {
                            p.pos += 1;
                        }
                        let pty = p.expect_ident()?;
                        let pname = p.expect_ident()?;
                        params.push(ParamDecl {
                            name: pname,
                            ty: pty,
                            location: None,
                            builtin: None,
                        });
                        if !p.eat(",") {
                            p.expect(")")?;
                            break;
                        }
                    }
                }
            }
            let body = p.parse_block(0)?;
            let _ = ty;
            shader.functions.insert(
                name.clone(),
                FuncDecl {
                    name,
                    params,
                    ret_builtin: None,
                    stage: None,
                    workgroup_size: [1, 1, 1],
                    body,
                },
            );
            continue;
        }

        let init = if p.eat("=") {
            Some(p.parse_expr(0)?)
        } else {
            None
        };
        p.expect(";")?;

        match qualifier.as_deref() {
            Some("attribute") => shader.attributes.push(GlslVar { name, ty, location }),
            Some("uniform") => shader.uniforms.push(GlslVar { name, ty, location }),
            Some("varying") => shader.varyings.push(GlslVar { name, ty, location }),
            Some("in") => {
                if is_vertex {
                    shader.attributes.push(GlslVar { name, ty, location });
                } else {
                    shader.varyings.push(GlslVar { name, ty, location });
                }
            }
            Some("out") => {
                if is_vertex {
                    shader.varyings.push(GlslVar { name, ty, location });
                } else {
                    shader.frag_output = name;
                }
            }
            _ => shader.globals.push(Stmt::Var {
                name,
                ty: Some(ty),
                init,
            }),
        }
    }

    if !shader.functions.contains_key("main") {
        return Err("GLSL shader missing main() entry point".into());
    }

    // Dry-run type/reference validation by executing a single zero-input test pass so
    // undefined identifiers, wrong constructor arities, and bad assignments fail compileShader().
    validate_glsl(&shader)?;
    Ok(shader)
}

fn validate_glsl(shader: &GlslShader) -> Result<(), String> {
    // The dry run is the compiler's own safety net, not a shader execution the
    // page asked for, so it keeps a step budget of its own instead of
    // spending the configured runtime budget. The budget stays bounded so a
    // shader that never terminates fails the compile instead of hanging it.
    let mut validation = shader.clone();
    validation.limits.max_steps = Some(
        validation
            .limits
            .max_steps
            .unwrap_or(0)
            .max(VALIDATION_STEP_BUDGET),
    );
    let shader = &validation;
    let textures = BTreeMap::new();
    let uniforms = BTreeMap::new();
    if shader.is_vertex {
        let attrs = BTreeMap::new();
        let _ = eval_glsl_vertex(shader, &attrs, &uniforms, &textures, 0, 0)?;
    } else {
        let varyings = BTreeMap::new();
        let _ = eval_glsl_fragment(
            shader,
            &varyings,
            &uniforms,
            &textures,
            [0.5, 0.5, 0.0, 1.0],
            true,
            [0.5, 0.5],
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// WGSL Parser
// ---------------------------------------------------------------------------

struct AttrMeta {
    stage: Option<String>,
    workgroup_size: [u32; 3],
    location: Option<u32>,
    builtin: Option<String>,
    group: Option<u32>,
    binding: Option<u32>,
}

fn parse_wgsl_attrs(p: &mut Parser) -> Result<AttrMeta, String> {
    let mut meta = AttrMeta {
        stage: None,
        workgroup_size: [1, 1, 1],
        location: None,
        builtin: None,
        group: None,
        binding: None,
    };
    while p.eat("@") {
        let attr = p.expect_ident()?;
        match attr.as_str() {
            "vertex" | "fragment" | "compute" => meta.stage = Some(attr),
            "location" => {
                p.expect("(")?;
                let n = p.next()?.text.trim_end_matches(['u', 'i']).parse::<u32>()
                    .map_err(|_| "Invalid @location")?;
                p.expect(")")?;
                meta.location = Some(n);
            }
            "builtin" => {
                p.expect("(")?;
                meta.builtin = Some(p.expect_ident()?);
                p.expect(")")?;
            }
            "group" => {
                p.expect("(")?;
                let n = p.next()?.text.trim_end_matches(['u', 'i']).parse::<u32>()
                    .map_err(|_| "Invalid @group")?;
                p.expect(")")?;
                meta.group = Some(n);
            }
            "binding" => {
                p.expect("(")?;
                let n = p.next()?.text.trim_end_matches(['u', 'i']).parse::<u32>()
                    .map_err(|_| "Invalid @binding")?;
                p.expect(")")?;
                meta.binding = Some(n);
            }
            "workgroup_size" => {
                p.expect("(")?;
                let mut dims = [1u32; 3];
                for slot in &mut dims {
                    let n = p.next()?.text.trim_end_matches(['u', 'i']).parse::<u32>()
                        .map_err(|_| "Invalid @workgroup_size")?;
                    *slot = n.max(1);
                    if !p.eat(",") {
                        break;
                    }
                    if p.peek_str() == Some(")") {
                        break;
                    }
                }
                p.expect(")")?;
                meta.workgroup_size = dims;
            }
            _ => {
                if p.eat("(") {
                    let mut depth = 1usize;
                    while depth > 0 {
                        let t = p.next()?;
                        if t.text == "(" {
                            depth += 1;
                        } else if t.text == ")" {
                            depth -= 1;
                        }
                    }
                }
            }
        }
    }
    Ok(meta)
}

pub(super) fn parse_wgsl(source: &str, limits: ShaderLimits) -> Result<WgslModule, String> {
    let tokens = tokenize(source, false)?;
    let mut p = Parser::new(tokens, true, limits.max_parse_depth);
    let mut module = WgslModule {
        structs: BTreeMap::new(),
        bindings: Vec::new(),
        functions: BTreeMap::new(),
        limits,
        globals: Vec::new(),
    };

    while p.peek().is_some() {
        let meta = parse_wgsl_attrs(&mut p)?;
        if p.eat("struct") {
            let name = p.expect_ident()?;
            p.expect("{")?;
            let mut fields = Vec::new();
            while !p.eat("}") {
                let fmeta = parse_wgsl_attrs(&mut p)?;
                let fname = p.expect_ident()?;
                p.expect(":")?;
                let fty = p.parse_type_name()?;
                let _ = p.eat(",");
                fields.push(StructField {
                    name: fname,
                    ty: fty,
                    location: fmeta.location,
                    builtin: fmeta.builtin,
                });
            }
            let _ = p.eat(";");
            module.structs.insert(name, StructDef { fields });
            continue;
        }
        if p.eat("fn") {
            let name = p.expect_ident()?;
            p.expect("(")?;
            let mut params = Vec::new();
            while !p.eat(")") {
                let pmeta = parse_wgsl_attrs(&mut p)?;
                let pname = p.expect_ident()?;
                p.expect(":")?;
                let pty = p.parse_type_name()?;
                let _ = p.eat(",");
                params.push(ParamDecl {
                    name: pname,
                    ty: pty,
                    location: pmeta.location,
                    builtin: pmeta.builtin,
                });
            }
            let mut ret_builtin = None;
            if p.eat("->") {
                let rmeta = parse_wgsl_attrs(&mut p)?;
                ret_builtin = rmeta.builtin;
                let _ = p.parse_type_name()?;
            }
            let body = p.parse_block(0)?;
            module.functions.insert(
                name.clone(),
                FuncDecl {
                    name,
                    params,
                    ret_builtin,
                    stage: meta.stage,
                    workgroup_size: meta.workgroup_size,
                    body,
                },
            );
            continue;
        }
        if matches!(p.peek_str(), Some("var" | "const" | "let" | "override")) {
            let kw = p.next()?.text;
            let mut addr_space = "handle".to_string();
            let mut access = "read".to_string();
            if p.eat("<") {
                addr_space = p.expect_ident()?;
                if p.eat(",") {
                    access = p.expect_ident()?;
                }
                p.expect(">")?;
            }
            let name = p.expect_ident()?;
            let ty = if p.eat(":") {
                Some(p.parse_type_name()?)
            } else {
                None
            };
            let init = if p.eat("=") {
                Some(p.parse_expr(0)?)
            } else {
                None
            };
            p.expect(";")?;
            if let (Some(group), Some(binding)) = (meta.group, meta.binding) {
                module.bindings.push(WgslBinding {
                    group,
                    binding,
                    addr_space,
                    access,
                    name,
                    ty: ty.unwrap_or_default(),
                });
            } else if kw == "const" || kw == "override" || kw == "let" || kw == "var" {
                module.globals.push(Stmt::Var { name, ty, init });
            }
            continue;
        }
        return Err(format!("Unexpected WGSL token {:?}", p.peek_str()));
    }
    Ok(module)
}

// ---------------------------------------------------------------------------
// Evaluator
// ---------------------------------------------------------------------------

enum Flow {
    Return(Val),
    Break,
    Continue,
    Discard,
    Err(String),
}

struct ExecCtx<'a> {
    scopes: Vec<BTreeMap<String, Val>>,
    functions: &'a BTreeMap<String, FuncDecl>,
    structs: &'a BTreeMap<String, StructDef>,
    textures: &'a BTreeMap<usize, Texture2d>,
    samplers: &'a BTreeMap<usize, SamplerConfig>,
    steps: usize,
    max_steps: Option<usize>,
}

impl<'a> ExecCtx<'a> {
    fn tick(&mut self) -> Result<(), Flow> {
        self.steps += 1;
        if self.max_steps.is_some_and(|max| self.steps > max) {
            return Err(Flow::Err("Shader execution step limit exceeded".into()));
        }
        Ok(())
    }

    fn get_var(&self, name: &str) -> Option<Val> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        None
    }

    fn define_var(&mut self, name: String, val: Val) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name, val);
        }
    }

    fn set_var(&mut self, name: &str, val: Val) -> Result<(), Flow> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                *slot = val;
                return Ok(());
            }
        }
        Err(Flow::Err(format!("Undefined shader variable '{name}'")))
    }

    fn exec_stmts(&mut self, stmts: &[Stmt]) -> Result<(), Flow> {
        for s in stmts {
            self.exec_stmt(s)?;
        }
        Ok(())
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Result<(), Flow> {
        self.tick()?;
        match stmt {
            Stmt::Var { name, ty, init } => {
                let val = match init {
                    Some(e) => {
                        let v = self.eval_expr(e)?;
                        if let Some(t) = ty {
                            coerce_type(t, v)?
                        } else {
                            v
                        }
                    }
                    None => ty
                        .as_deref()
                        .map(|t| Val::default_for_type(t, self.structs))
                        .unwrap_or(Val::Float(0.0)),
                };
                self.define_var(name.clone(), val);
                Ok(())
            }
            Stmt::Expr(e) => {
                let _ = self.eval_expr(e)?;
                Ok(())
            }
            Stmt::Block(stmts) => {
                self.scopes.push(BTreeMap::new());
                let res = self.exec_stmts(stmts);
                self.scopes.pop();
                res
            }
            Stmt::If {
                cond,
                then_br,
                else_br,
            } => {
                let c = self.eval_expr(cond)?.as_bool();
                if c {
                    self.exec_stmt(then_br)
                } else if let Some(eb) = else_br {
                    self.exec_stmt(eb)
                } else {
                    Ok(())
                }
            }
            Stmt::While { cond, body } => {
                while self.eval_expr(cond)?.as_bool() {
                    self.tick()?;
                    match self.exec_stmt(body) {
                        Ok(()) | Err(Flow::Continue) => {}
                        Err(Flow::Break) => break,
                        Err(other) => return Err(other),
                    }
                }
                Ok(())
            }
            Stmt::Loop(body) => {
                loop {
                    self.tick()?;
                    match self.exec_stmt(body) {
                        Ok(()) | Err(Flow::Continue) => {}
                        Err(Flow::Break) => break,
                        Err(other) => return Err(other),
                    }
                }
                Ok(())
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                self.scopes.push(BTreeMap::new());
                if let Some(i) = init {
                    if let Err(e) = self.exec_stmt(i) {
                        self.scopes.pop();
                        return Err(e);
                    }
                }
                let mut outcome = Ok(());
                loop {
                    if let Some(c) = cond {
                        match self.eval_expr(c) {
                            Ok(v) if v.as_bool() => {}
                            Ok(_) => break,
                            Err(e) => {
                                outcome = Err(e);
                                break;
                            }
                        }
                    }
                    if let Err(e) = self.tick() {
                        outcome = Err(e);
                        break;
                    }
                    match self.exec_stmt(body) {
                        Ok(()) | Err(Flow::Continue) => {}
                        Err(Flow::Break) => break,
                        Err(e) => {
                            outcome = Err(e);
                            break;
                        }
                    }
                    if let Some(s) = step {
                        if let Err(e) = self.eval_expr(s) {
                            outcome = Err(e);
                            break;
                        }
                    }
                }
                self.scopes.pop();
                outcome
            }
            Stmt::Return(expr) => {
                let val = match expr {
                    Some(e) => self.eval_expr(e)?,
                    None => Val::Void,
                };
                Err(Flow::Return(val))
            }
            Stmt::Break => Err(Flow::Break),
            Stmt::Continue => Err(Flow::Continue),
            Stmt::Discard => Err(Flow::Discard),
        }
    }

    fn eval_expr(&mut self, expr: &Expr) -> Result<Val, Flow> {
        self.tick()?;
        match expr {
            Expr::Lit(v) => Ok(v.clone()),
            Expr::Ident(name) => self
                .get_var(name)
                .ok_or_else(|| Flow::Err(format!("Undefined shader identifier '{name}'"))),
            Expr::Unary(op, inner) => {
                let v = self.eval_expr(inner)?;
                match op {
                    UnaryOp::Plus => Ok(v),
                    UnaryOp::Neg => apply_neg(v).map_err(Flow::Err),
                    UnaryOp::Not => Ok(Val::Bool(!v.as_bool())),
                }
            }
            Expr::Binary(BinOp::And, l, r) => {
                let lv = self.eval_expr(l)?.as_bool();
                if !lv {
                    return Ok(Val::Bool(false));
                }
                Ok(Val::Bool(self.eval_expr(r)?.as_bool()))
            }
            Expr::Binary(BinOp::Or, l, r) => {
                let lv = self.eval_expr(l)?.as_bool();
                if lv {
                    return Ok(Val::Bool(true));
                }
                Ok(Val::Bool(self.eval_expr(r)?.as_bool()))
            }
            Expr::Binary(op, l, r) => {
                let lv = self.eval_expr(l)?;
                let rv = self.eval_expr(r)?;
                apply_binop(*op, lv, rv).map_err(Flow::Err)
            }
            Expr::Ternary(c, t, f) => {
                if self.eval_expr(c)?.as_bool() {
                    self.eval_expr(t)
                } else {
                    self.eval_expr(f)
                }
            }
            Expr::Member(obj, member) => {
                let base = self.eval_expr(obj)?;
                read_member(&base, member).map_err(Flow::Err)
            }
            Expr::Index(obj, idx_expr) => {
                let base = self.eval_expr(obj)?;
                let idx = self
                    .eval_expr(idx_expr)?
                    .as_i32()
                    .ok_or_else(|| Flow::Err("Non-integer index".into()))?;
                read_index(&base, idx).map_err(Flow::Err)
            }
            Expr::Assign(op, target, value_expr) => {
                let rhs = self.eval_expr(value_expr)?;
                let final_val = if *op == AssignOp::Set {
                    rhs
                } else {
                    let cur = self.eval_expr(target)?;
                    let bin = match op {
                        AssignOp::Add => BinOp::Add,
                        AssignOp::Sub => BinOp::Sub,
                        AssignOp::Mul => BinOp::Mul,
                        AssignOp::Div => BinOp::Div,
                        AssignOp::Set => unreachable!(),
                    };
                    apply_binop(bin, cur, rhs).map_err(Flow::Err)?
                };
                self.assign_lvalue(target, final_val.clone())?;
                Ok(final_val)
            }
            Expr::Update {
                inc,
                prefix,
                target,
            } => {
                let cur = self.eval_expr(target)?;
                let delta = match cur {
                    Val::Int(_) => Val::Int(1),
                    Val::Uint(_) => Val::Uint(1),
                    _ => Val::Float(1.0),
                };
                let next = apply_binop(
                    if *inc { BinOp::Add } else { BinOp::Sub },
                    cur.clone(),
                    delta,
                )
                .map_err(Flow::Err)?;
                self.assign_lvalue(target, next.clone())?;
                Ok(if *prefix { next } else { cur })
            }
            Expr::Call(name, arg_exprs) => {
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval_expr(a)?);
                }
                self.eval_call(name, &args)
            }
        }
    }

    fn assign_lvalue(&mut self, target: &Expr, val: Val) -> Result<(), Flow> {
        match target {
            Expr::Ident(name) => {
                // Enforce vec4 assignment on gl_FragColor / gl_Position.
                if matches!(name.as_str(), "gl_FragColor" | "gl_Position")
                    && !matches!(val, Val::Vec4(_))
                {
                    return Err(Flow::Err(format!("{name} requires a vec4 value")));
                }
                self.set_var(name, val)
            }
            Expr::Member(base, field) => {
                let mut obj = self.eval_expr(base)?;
                write_member(&mut obj, field, val).map_err(Flow::Err)?;
                self.assign_lvalue(base, obj)
            }
            Expr::Index(base, idx_expr) => {
                let idx = self
                    .eval_expr(idx_expr)?
                    .as_i32()
                    .ok_or_else(|| Flow::Err("Non-integer index".into()))?;
                let mut obj = self.eval_expr(base)?;
                write_index(&mut obj, idx, val).map_err(Flow::Err)?;
                self.assign_lvalue(base, obj)
            }
            _ => Err(Flow::Err("Invalid assignment target".into())),
        }
    }

    fn eval_call(&mut self, name: &str, args: &[Val]) -> Result<Val, Flow> {
        if let Some(def) = self.structs.get(name) {
            if args.len() != def.fields.len() {
                return Err(Flow::Err(format!(
                    "Struct '{name}' expects {} arguments, got {}",
                    def.fields.len(),
                    args.len()
                )));
            }
            let mut map = BTreeMap::new();
            for (field, val) in def.fields.iter().zip(args.iter()) {
                map.insert(field.name.clone(), coerce_type(&field.ty, val.clone())?);
            }
            return Ok(Val::Struct(name.into(), map));
        }
        if let Some(func) = self.functions.get(name).cloned() {
            if args.len() != func.params.len() {
                return Err(Flow::Err(format!(
                    "Function '{name}' expects {} args, got {}",
                    func.params.len(),
                    args.len()
                )));
            }
            let mut frame = BTreeMap::new();
            for (param, val) in func.params.iter().zip(args.iter()) {
                frame.insert(param.name.clone(), val.clone());
            }
            self.scopes.push(frame);
            let res = self.exec_stmts(&func.body);
            self.scopes.pop();
            return match res {
                Ok(()) => Ok(Val::Void),
                Err(Flow::Return(v)) => Ok(v),
                Err(other) => Err(other),
            };
        }
        if name.starts_with("array") {
            return Ok(Val::Array(args.to_vec()));
        }
        eval_builtin(name, args, self.textures, self.samplers).map_err(Flow::Err)
    }
}

fn coerce_type(ty: &str, val: Val) -> Result<Val, Flow> {
    match ty {
        "float" | "f32" => val
            .as_f32()
            .map(Val::Float)
            .ok_or_else(|| Flow::Err(format!("Cannot convert to {ty}"))),
        "int" | "i32" => val
            .as_i32()
            .map(Val::Int)
            .ok_or_else(|| Flow::Err(format!("Cannot convert to {ty}"))),
        "uint" | "u32" => val
            .as_u32()
            .map(Val::Uint)
            .ok_or_else(|| Flow::Err(format!("Cannot convert to {ty}"))),
        "bool" => Ok(Val::Bool(val.as_bool())),
        _ => Ok(val),
    }
}

fn swizzle_idx(c: char) -> Option<usize> {
    match c {
        'x' | 'r' | 's' => Some(0),
        'y' | 'g' | 't' => Some(1),
        'z' | 'b' | 'p' => Some(2),
        'w' | 'a' | 'q' => Some(3),
        _ => None,
    }
}

fn read_member(val: &Val, member: &str) -> Result<Val, String> {
    if let Val::Struct(_, fields) = val {
        return fields
            .get(member)
            .cloned()
            .ok_or_else(|| format!("Unknown struct field '{member}'"));
    }
    let comps: Vec<f32> = match val {
        Val::Vec2(v) => v.to_vec(),
        Val::Vec3(v) => v.to_vec(),
        Val::Vec4(v) => v.to_vec(),
        Val::IVec2(v) => v.iter().map(|&n| n as f32).collect(),
        Val::IVec3(v) => v.iter().map(|&n| n as f32).collect(),
        Val::IVec4(v) => v.iter().map(|&n| n as f32).collect(),
        Val::UVec2(v) => v.iter().map(|&n| n as f32).collect(),
        Val::UVec3(v) => v.iter().map(|&n| n as f32).collect(),
        Val::UVec4(v) => v.iter().map(|&n| n as f32).collect(),
        _ => return Err(format!("Cannot access member '.{member}'")),
    };
    let indices: Vec<usize> = member
        .chars()
        .map(|c| {
            swizzle_idx(c)
                .filter(|&i| i < comps.len())
                .ok_or_else(|| format!("Invalid swizzle '.{member}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let is_uint = matches!(val, Val::UVec2(_) | Val::UVec3(_) | Val::UVec4(_));
    let is_int = matches!(val, Val::IVec2(_) | Val::IVec3(_) | Val::IVec4(_));
    match indices.len() {
        1 => {
            let v = comps[indices[0]];
            Ok(if is_uint {
                Val::Uint(v as u32)
            } else if is_int {
                Val::Int(v as i32)
            } else {
                Val::Float(v)
            })
        }
        2 => Ok(Val::Vec2([comps[indices[0]], comps[indices[1]]])),
        3 => Ok(Val::Vec3([
            comps[indices[0]],
            comps[indices[1]],
            comps[indices[2]],
        ])),
        4 => Ok(Val::Vec4([
            comps[indices[0]],
            comps[indices[1]],
            comps[indices[2]],
            comps[indices[3]],
        ])),
        _ => Err(format!("Invalid swizzle length '.{member}'")),
    }
}

fn write_member(obj: &mut Val, member: &str, val: Val) -> Result<(), String> {
    if let Val::Struct(_, fields) = obj {
        if !fields.contains_key(member) {
            return Err(format!("Unknown struct field '{member}'"));
        }
        fields.insert(member.into(), val);
        return Ok(());
    }
    let mut vals = Vec::new();
    val.flatten_floats(&mut vals)?;
    let slice: &mut [f32] = match obj {
        Val::Vec2(v) => v,
        Val::Vec3(v) => v,
        Val::Vec4(v) => v,
        _ => return Err(format!("Cannot assign to member '.{member}'")),
    };
    let indices: Vec<usize> = member
        .chars()
        .map(|c| {
            swizzle_idx(c)
                .filter(|&i| i < slice.len())
                .ok_or_else(|| format!("Invalid write swizzle '.{member}'"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() == 1 {
        for &i in &indices {
            slice[i] = vals[0];
        }
    } else if vals.len() == indices.len() {
        for (&i, &v) in indices.iter().zip(vals.iter()) {
            slice[i] = v;
        }
    } else {
        return Err("Swizzle assignment dimension mismatch".into());
    }
    Ok(())
}

fn read_index(val: &Val, idx: i32) -> Result<Val, String> {
    if idx < 0 {
        return Err("Negative shader array index".into());
    }
    let i = idx as usize;
    match val {
        Val::Array(arr) => arr
            .get(i)
            .cloned()
            .ok_or_else(|| "Shader array index out of bounds".into()),
        Val::Vec2(v) => v.get(i).copied().map(Val::Float).ok_or_else(|| "Index OOB".into()),
        Val::Vec3(v) => v.get(i).copied().map(Val::Float).ok_or_else(|| "Index OOB".into()),
        Val::Vec4(v) => v.get(i).copied().map(Val::Float).ok_or_else(|| "Index OOB".into()),
        Val::UVec2(v) => v.get(i).copied().map(Val::Uint).ok_or_else(|| "Index OOB".into()),
        Val::UVec3(v) => v.get(i).copied().map(Val::Uint).ok_or_else(|| "Index OOB".into()),
        Val::UVec4(v) => v.get(i).copied().map(Val::Uint).ok_or_else(|| "Index OOB".into()),
        Val::Mat2(m) if i < 2 => Ok(Val::Vec2([m[i * 2], m[i * 2 + 1]])),
        Val::Mat3(m) if i < 3 => Ok(Val::Vec3([m[i * 3], m[i * 3 + 1], m[i * 3 + 2]])),
        Val::Mat4(m) if i < 4 => Ok(Val::Vec4([
            m[i * 4],
            m[i * 4 + 1],
            m[i * 4 + 2],
            m[i * 4 + 3],
        ])),
        _ => Err("Value is not indexable".into()),
    }
}

fn write_index(obj: &mut Val, idx: i32, val: Val) -> Result<(), String> {
    if idx < 0 {
        return Err("Negative shader array index".into());
    }
    let i = idx as usize;
    match obj {
        Val::Array(arr) => {
            let slot = arr
                .get_mut(i)
                .ok_or_else(|| "Shader array index out of bounds".to_string())?;
            *slot = val;
            Ok(())
        }
        Val::Vec2(v) if i < 2 => {
            v[i] = val.as_f32().ok_or("Expected float")?;
            Ok(())
        }
        Val::Vec3(v) if i < 3 => {
            v[i] = val.as_f32().ok_or("Expected float")?;
            Ok(())
        }
        Val::Vec4(v) if i < 4 => {
            v[i] = val.as_f32().ok_or("Expected float")?;
            Ok(())
        }
        _ => Err("Target is not indexable".into()),
    }
}

fn apply_neg(v: Val) -> Result<Val, String> {
    Ok(match v {
        Val::Int(n) => Val::Int(n.wrapping_neg()),
        Val::Float(n) => Val::Float(-n),
        Val::Vec2(a) => Val::Vec2(a.map(|x| -x)),
        Val::Vec3(a) => Val::Vec3(a.map(|x| -x)),
        Val::Vec4(a) => Val::Vec4(a.map(|x| -x)),
        _ => return Err("Cannot negate shader value".into()),
    })
}

fn float_op(op: BinOp, a: f32, b: f32) -> Result<f32, String> {
    let r = match op {
        BinOp::Add => a + b,
        BinOp::Sub => a - b,
        BinOp::Mul => a * b,
        BinOp::Div => {
            if b == 0.0 {
                return Err("Division by zero in shader".into());
            }
            a / b
        }
        BinOp::Mod => a - b * (a / b).floor(),
        _ => return Err("Invalid float op".into()),
    };
    if !r.is_finite() {
        return Err("Non-finite shader arithmetic result".into());
    }
    Ok(r)
}

fn apply_binop(op: BinOp, l: Val, r: Val) -> Result<Val, String> {
    // Integer arithmetic preserves integer truncation (e.g., 1 / 2 == 0).
    if let (Val::Int(a), Val::Int(b)) = (&l, &r) {
        return Ok(match op {
            BinOp::Add => Val::Int(a.wrapping_add(*b)),
            BinOp::Sub => Val::Int(a.wrapping_sub(*b)),
            BinOp::Mul => Val::Int(a.wrapping_mul(*b)),
            BinOp::Div => {
                if *b == 0 {
                    return Err("Integer division by zero".into());
                }
                Val::Int(a.wrapping_div(*b))
            }
            BinOp::Mod => {
                if *b == 0 {
                    return Err("Integer modulo by zero".into());
                }
                Val::Int(a.wrapping_rem(*b))
            }
            BinOp::BitAnd => Val::Int(a & b),
            BinOp::BitOr => Val::Int(a | b),
            BinOp::BitXor => Val::Int(a ^ b),
            BinOp::Shl => Val::Int(a.wrapping_shl(*b as u32)),
            BinOp::Shr => Val::Int(a.wrapping_shr(*b as u32)),
            BinOp::Lt => Val::Bool(a < b),
            BinOp::Le => Val::Bool(a <= b),
            BinOp::Gt => Val::Bool(a > b),
            BinOp::Ge => Val::Bool(a >= b),
            BinOp::Eq => Val::Bool(a == b),
            BinOp::Ne => Val::Bool(a != b),
            _ => return Err("Unsupported int operator".into()),
        });
    }
    if let (Val::Uint(a), Val::Uint(b)) = (&l, &r) {
        return Ok(match op {
            BinOp::Add => Val::Uint(a.wrapping_add(*b)),
            BinOp::Sub => Val::Uint(a.wrapping_sub(*b)),
            BinOp::Mul => Val::Uint(a.wrapping_mul(*b)),
            BinOp::Div => {
                if *b == 0 {
                    return Err("Unsigned division by zero".into());
                }
                Val::Uint(a / b)
            }
            BinOp::Mod => {
                if *b == 0 {
                    return Err("Unsigned modulo by zero".into());
                }
                Val::Uint(a % b)
            }
            BinOp::BitAnd => Val::Uint(a & b),
            BinOp::BitOr => Val::Uint(a | b),
            BinOp::BitXor => Val::Uint(a ^ b),
            BinOp::Shl => Val::Uint(a.wrapping_shl(*b)),
            BinOp::Shr => Val::Uint(a.wrapping_shr(*b)),
            BinOp::Lt => Val::Bool(a < b),
            BinOp::Le => Val::Bool(a <= b),
            BinOp::Gt => Val::Bool(a > b),
            BinOp::Ge => Val::Bool(a >= b),
            BinOp::Eq => Val::Bool(a == b),
            BinOp::Ne => Val::Bool(a != b),
            _ => return Err("Unsupported uint operator".into()),
        });
    }

    // Matrix-vector and matrix-matrix multiplication (column-major).
    if op == BinOp::Mul {
        match (&l, &r) {
            (Val::Mat4(m), Val::Vec4(v)) => {
                let mut out = [0.0f32; 4];
                for row in 0..4 {
                    out[row] = m[row] * v[0]
                        + m[4 + row] * v[1]
                        + m[8 + row] * v[2]
                        + m[12 + row] * v[3];
                }
                return Ok(Val::Vec4(out));
            }
            (Val::Mat4(a), Val::Mat4(b)) => {
                let mut out = [0.0f32; 16];
                for col in 0..4 {
                    for row in 0..4 {
                        out[col * 4 + row] = a[row] * b[col * 4]
                            + a[4 + row] * b[col * 4 + 1]
                            + a[8 + row] * b[col * 4 + 2]
                            + a[12 + row] * b[col * 4 + 3];
                    }
                }
                return Ok(Val::Mat4(out));
            }
            (Val::Mat3(m), Val::Vec3(v)) => {
                let mut out = [0.0f32; 3];
                for row in 0..3 {
                    out[row] = m[row] * v[0] + m[3 + row] * v[1] + m[6 + row] * v[2];
                }
                return Ok(Val::Vec3(out));
            }
            (Val::Mat2(m), Val::Vec2(v)) => {
                return Ok(Val::Vec2([
                    m[0] * v[0] + m[2] * v[1],
                    m[1] * v[0] + m[3] * v[1],
                ]));
            }
            _ => {}
        }
    }

    // Comparisons on scalars.
    if matches!(
        op,
        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
    ) {
        if let (Some(a), Some(b)) = (l.as_f32(), r.as_f32()) {
            return Ok(Val::Bool(match op {
                BinOp::Lt => a < b,
                BinOp::Le => a <= b,
                BinOp::Gt => a > b,
                BinOp::Ge => a >= b,
                BinOp::Eq => a == b,
                BinOp::Ne => a != b,
                _ => unreachable!(),
            }));
        }
        return Ok(Val::Bool(match op {
            BinOp::Eq => l == r,
            BinOp::Ne => l != r,
            _ => return Err("Cannot compare non-scalar shader values".into()),
        }));
    }

    // Scalar-scalar float ops.
    if let (Some(a), Some(b)) = (l.as_f32(), r.as_f32()) {
        return Ok(Val::Float(float_op(op, a, b)?));
    }

    // Component-wise vector/scalar ops.
    let to_slice = |v: &Val| -> Result<(usize, [f32; 4]), String> {
        match v {
            Val::Float(f) => Ok((1, [*f; 4])),
            Val::Int(n) => Ok((1, [*n as f32; 4])),
            Val::Uint(n) => Ok((1, [*n as f32; 4])),
            Val::Vec2(a) => Ok((2, [a[0], a[1], 0.0, 0.0])),
            Val::Vec3(a) => Ok((3, [a[0], a[1], a[2], 0.0])),
            Val::Vec4(a) => Ok((4, *a)),
            _ => Err("Unsupported operand types in shader".into()),
        }
    };
    let (dl, lv) = to_slice(&l)?;
    let (dr, rv) = to_slice(&r)?;
    let dim = if dl == dr {
        dl
    } else if dl == 1 {
        dr
    } else if dr == 1 {
        dl
    } else {
        return Err("Vector dimension mismatch in shader".into());
    };
    let mut out = [0.0f32; 4];
    for i in 0..dim {
        out[i] = float_op(op, lv[i], rv[i])?;
    }
    Ok(match dim {
        2 => Val::Vec2([out[0], out[1]]),
        3 => Val::Vec3([out[0], out[1], out[2]]),
        4 => Val::Vec4(out),
        _ => Val::Float(out[0]),
    })
}

fn eval_builtin(
    name: &str,
    args: &[Val],
    textures: &BTreeMap<usize, Texture2d>,
    samplers: &BTreeMap<usize, SamplerConfig>,
) -> Result<Val, String> {
    let base_name = name.split('<').next().unwrap_or(name);
    let construct_vec = |dim: usize| -> Result<Val, String> {
        let mut flat = Vec::new();
        for a in args {
            a.flatten_floats(&mut flat)?;
        }
        let values = if flat.len() == 1 {
            vec![flat[0]; dim]
        } else if flat.len() == dim {
            flat
        } else {
            return Err(format!("Expected 1 or {dim} components for {name}, got {}", flat.len()));
        };
        Ok(match dim {
            2 => Val::Vec2([values[0], values[1]]),
            3 => Val::Vec3([values[0], values[1], values[2]]),
            4 => Val::Vec4([values[0], values[1], values[2], values[3]]),
            _ => unreachable!(),
        })
    };

    match base_name {
        "float" | "f32" => {
            let v = args.first().and_then(Val::as_f32).ok_or("f32() expects scalar")?;
            return Ok(Val::Float(v));
        }
        "int" | "i32" => {
            let v = args.first().and_then(Val::as_i32).ok_or("i32() expects scalar")?;
            return Ok(Val::Int(v));
        }
        "uint" | "u32" => {
            let v = args.first().and_then(Val::as_u32).ok_or("u32() expects scalar")?;
            return Ok(Val::Uint(v));
        }
        "bool" => return Ok(Val::Bool(args.first().is_some_and(Val::as_bool))),
        "vec2" | "vec2f" => return construct_vec(2),
        "vec3" | "vec3f" => return construct_vec(3),
        "vec4" | "vec4f" => return construct_vec(4),
        "vec2u" | "uvec2" => {
            let Val::Vec2(v) = construct_vec(2)? else { unreachable!() };
            return Ok(Val::UVec2([v[0] as u32, v[1] as u32]));
        }
        "vec3u" | "uvec3" => {
            let Val::Vec3(v) = construct_vec(3)? else { unreachable!() };
            return Ok(Val::UVec3([v[0] as u32, v[1] as u32, v[2] as u32]));
        }
        "vec4u" | "uvec4" => {
            let Val::Vec4(v) = construct_vec(4)? else { unreachable!() };
            return Ok(Val::UVec4([v[0] as u32, v[1] as u32, v[2] as u32, v[3] as u32]));
        }
        "mat2" | "mat2x2" | "mat2x2f" => {
            let mut flat = Vec::new();
            for a in args {
                a.flatten_floats(&mut flat)?;
            }
            let m = if flat.len() == 1 {
                [flat[0], 0.0, 0.0, flat[0]]
            } else if flat.len() == 4 {
                flat.try_into().unwrap()
            } else {
                return Err("Invalid mat2 constructor".into());
            };
            return Ok(Val::Mat2(m));
        }
        "mat3" | "mat3x3" | "mat3x3f" => {
            let mut flat = Vec::new();
            for a in args {
                a.flatten_floats(&mut flat)?;
            }
            let m = if flat.len() == 1 {
                [flat[0], 0.0, 0.0, 0.0, flat[0], 0.0, 0.0, 0.0, flat[0]]
            } else if flat.len() == 9 {
                flat.try_into().unwrap()
            } else {
                return Err("Invalid mat3 constructor".into());
            };
            return Ok(Val::Mat3(m));
        }
        "mat4" | "mat4x4" | "mat4x4f" => {
            let mut flat = Vec::new();
            for a in args {
                a.flatten_floats(&mut flat)?;
            }
            let m = if flat.len() == 1 {
                [
                    flat[0], 0.0, 0.0, 0.0, 0.0, flat[0], 0.0, 0.0, 0.0, 0.0, flat[0], 0.0, 0.0,
                    0.0, 0.0, flat[0],
                ]
            } else if flat.len() == 16 {
                flat.try_into().unwrap()
            } else {
                return Err("Invalid mat4 constructor".into());
            };
            return Ok(Val::Mat4(m));
        }
        "texture2D" | "texture" => {
            let unit = match args.first() {
                Some(Val::Sampler(u)) | Some(Val::TextureRef(u)) => *u,
                Some(Val::Int(i)) => *i as usize,
                _ => 0,
            };
            let uv = match args.get(1) {
                Some(Val::Vec2(v)) => *v,
                _ => return Err("texture2D requires vec2 coordinates".into()),
            };
            let c = textures
                .get(&unit)
                .map(|t| t.sample(uv[0], uv[1]))
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            return Ok(Val::Vec4(c));
        }
        "textureSample" => {
            let tex_id = match args.first() {
                Some(Val::TextureRef(u)) | Some(Val::Sampler(u)) => *u,
                _ => 0,
            };
            let samp_id = match args.get(1) {
                Some(Val::SamplerRef(u)) => *u,
                _ => 0,
            };
            let uv = match args.get(2) {
                Some(Val::Vec2(v)) => *v,
                _ => return Err("textureSample requires vec2 coordinates".into()),
            };
            let cfg = samplers.get(&samp_id).copied().unwrap_or_default();
            let c = textures
                .get(&tex_id)
                .map(|t| t.sample_with(uv[0], uv[1], cfg.linear, cfg.wrap_u, cfg.wrap_v))
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            return Ok(Val::Vec4(c));
        }
        "textureLoad" | "texelFetch" => {
            let tex_id = match args.first() {
                Some(Val::TextureRef(u)) | Some(Val::Sampler(u)) => *u,
                _ => 0,
            };
            let (x, y) = match args.get(1) {
                Some(Val::IVec2(v)) => (v[0], v[1]),
                Some(Val::UVec2(v)) => (v[0] as i32, v[1] as i32),
                Some(Val::Vec2(v)) => (v[0] as i32, v[1] as i32),
                _ => (0, 0),
            };
            let c = textures
                .get(&tex_id)
                .map(|t| t.load(x, y))
                .unwrap_or([0.0, 0.0, 0.0, 1.0]);
            return Ok(Val::Vec4(c));
        }
        "arrayLength" => {
            let n = match args.first() {
                Some(Val::Array(a)) => a.len() as u32,
                _ => 0,
            };
            return Ok(Val::Uint(n));
        }
        "dot" => {
            let mut a = Vec::new();
            let mut b = Vec::new();
            args.first().ok_or("dot missing arg 0")?.flatten_floats(&mut a)?;
            args.get(1).ok_or("dot missing arg 1")?.flatten_floats(&mut b)?;
            if a.len() != b.len() {
                return Err("dot dimension mismatch".into());
            }
            return Ok(Val::Float(a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()));
        }
        "length" => {
            let mut a = Vec::new();
            args.first().ok_or("length missing arg")?.flatten_floats(&mut a)?;
            return Ok(Val::Float(a.iter().map(|x| x * x).sum::<f32>().sqrt()));
        }
        "distance" => {
            let mut a = Vec::new();
            let mut b = Vec::new();
            args.first().ok_or("distance missing arg 0")?.flatten_floats(&mut a)?;
            args.get(1).ok_or("distance missing arg 1")?.flatten_floats(&mut b)?;
            if a.len() != b.len() {
                return Err("distance dimension mismatch".into());
            }
            let d = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y) * (x - y))
                .sum::<f32>()
                .sqrt();
            return Ok(Val::Float(d));
        }
        "normalize" => {
            let mut a = Vec::new();
            args.first().ok_or("normalize missing arg")?.flatten_floats(&mut a)?;
            let len = a.iter().map(|x| x * x).sum::<f32>().sqrt();
            let inv = if len > 0.0 { 1.0 / len } else { 0.0 };
            for x in &mut a {
                *x *= inv;
            }
            return Ok(match a.len() {
                1 => Val::Float(a[0]),
                2 => Val::Vec2([a[0], a[1]]),
                3 => Val::Vec3([a[0], a[1], a[2]]),
                4 => Val::Vec4([a[0], a[1], a[2], a[3]]),
                _ => return Err("normalize unsupported dimension".into()),
            });
        }
        "cross" => {
            let (Some(Val::Vec3(a)), Some(Val::Vec3(b))) = (args.first(), args.get(1)) else {
                return Err("cross requires two vec3 arguments".into());
            };
            return Ok(Val::Vec3([
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]));
        }
        "select" => {
            if args.len() != 3 {
                return Err("select expects 3 args".into());
            }
            return Ok(if args[2].as_bool() {
                args[1].clone()
            } else {
                args[0].clone()
            });
        }
        _ => {}
    }

    // Component-wise unary math functions.
    let unary_fn: Option<fn(f32) -> f32> = match base_name {
        "sin" => Some(f32::sin),
        "cos" => Some(f32::cos),
        "tan" => Some(f32::tan),
        "asin" => Some(f32::asin),
        "acos" => Some(f32::acos),
        "atan" if args.len() == 1 => Some(f32::atan),
        "radians" => Some(f32::to_radians),
        "degrees" => Some(f32::to_degrees),
        "exp" => Some(f32::exp),
        "log" => Some(f32::ln),
        "exp2" => Some(f32::exp2),
        "log2" => Some(f32::log2),
        "sqrt" => Some(f32::sqrt),
        "inversesqrt" | "inverseSqrt" => Some(|x| 1.0 / x.sqrt()),
        "abs" => Some(f32::abs),
        "sign" => Some(|x| if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }),
        "floor" => Some(f32::floor),
        "ceil" => Some(f32::ceil),
        "fract" => Some(|x| x - x.floor()),
        "saturate" => Some(|x| x.clamp(0.0, 1.0)),
        _ => None,
    };
    if let Some(f) = unary_fn {
        let arg0 = args.first().ok_or_else(|| format!("{base_name} missing argument"))?;
        return map_unary(arg0, f);
    }

    // Component-wise binary / ternary math functions.
    match base_name {
        "pow" => map_binary(args.first(), args.get(1), f32::powf),
        "min" => map_binary(args.first(), args.get(1), f32::min),
        "max" => map_binary(args.first(), args.get(1), f32::max),
        "mod" => map_binary(args.first(), args.get(1), |x, y| x - y * (x / y).floor()),
        "step" => map_binary(args.first(), args.get(1), |edge, x| if x < edge { 0.0 } else { 1.0 }),
        "atan" | "atan2" => map_binary(args.first(), args.get(1), f32::atan2),
        "clamp" => map_ternary(args.first(), args.get(1), args.get(2), |x, lo, hi| {
            x.clamp(lo, hi)
        }),
        "mix" => map_ternary(args.first(), args.get(1), args.get(2), |x, y, a| {
            x * (1.0 - a) + y * a
        }),
        "smoothstep" => map_ternary(args.first(), args.get(1), args.get(2), |e0, e1, x| {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        }),
        _ => Err(format!("Unknown shader function '{name}'")),
    }
}

fn map_unary(v: &Val, f: fn(f32) -> f32) -> Result<Val, String> {
    Ok(match v {
        Val::Float(_) | Val::Int(_) | Val::Uint(_) => Val::Float(f(v.as_f32().unwrap())),
        Val::Vec2(a) => Val::Vec2(a.map(f)),
        Val::Vec3(a) => Val::Vec3(a.map(f)),
        Val::Vec4(a) => Val::Vec4(a.map(f)),
        _ => return Err("Unsupported unary math operand".into()),
    })
}

fn unpack_vec(v: &Val) -> Result<(usize, [f32; 4]), String> {
    match v {
        Val::Float(x) => Ok((1, [*x; 4])),
        Val::Int(n) => Ok((1, [*n as f32; 4])),
        Val::Uint(n) => Ok((1, [*n as f32; 4])),
        Val::Vec2(a) => Ok((2, [a[0], a[1], 0.0, 0.0])),
        Val::Vec3(a) => Ok((3, [a[0], a[1], a[2], 0.0])),
        Val::Vec4(a) => Ok((4, *a)),
        _ => Err("Expected scalar or vector argument".into()),
    }
}

fn pack_vec(dim: usize, v: [f32; 4]) -> Val {
    match dim {
        1 => Val::Float(v[0]),
        2 => Val::Vec2([v[0], v[1]]),
        3 => Val::Vec3([v[0], v[1], v[2]]),
        _ => Val::Vec4(v),
    }
}

fn map_binary(a: Option<&Val>, b: Option<&Val>, f: fn(f32, f32) -> f32) -> Result<Val, String> {
    let (da, va) = unpack_vec(a.ok_or("Missing first argument")?)?;
    let (db, vb) = unpack_vec(b.ok_or("Missing second argument")?)?;
    let dim = da.max(db);
    let mut out = [0.0f32; 4];
    for i in 0..dim {
        out[i] = f(va[i], vb[i]);
    }
    Ok(pack_vec(dim, out))
}

fn map_ternary(
    a: Option<&Val>,
    b: Option<&Val>,
    c: Option<&Val>,
    f: fn(f32, f32, f32) -> f32,
) -> Result<Val, String> {
    let (da, va) = unpack_vec(a.ok_or("Missing first argument")?)?;
    let (db, vb) = unpack_vec(b.ok_or("Missing second argument")?)?;
    let (dc, vc) = unpack_vec(c.ok_or("Missing third argument")?)?;
    let dim = da.max(db).max(dc);
    let mut out = [0.0f32; 4];
    for i in 0..dim {
        out[i] = f(va[i], vb[i], vc[i]);
    }
    Ok(pack_vec(dim, out))
}

// ---------------------------------------------------------------------------
// GLSL Execution Entry Points
// ---------------------------------------------------------------------------

pub(super) fn eval_glsl_vertex(
    shader: &GlslShader,
    attrs: &BTreeMap<String, Val>,
    uniforms: &BTreeMap<String, Val>,
    textures: &BTreeMap<usize, Texture2d>,
    vertex_id: i32,
    instance_id: i32,
) -> Result<([f32; 4], BTreeMap<String, Val>, f32), String> {
    let mut global_scope = BTreeMap::new();
    for a in &shader.attributes {
        let val = attrs
            .get(&a.name)
            .cloned()
            .unwrap_or_else(|| Val::default_for_type(&a.ty, &shader.structs));
        global_scope.insert(a.name.clone(), val);
    }
    for u in &shader.uniforms {
        let val = uniforms
            .get(&u.name)
            .cloned()
            .unwrap_or_else(|| Val::default_for_type(&u.ty, &shader.structs));
        global_scope.insert(u.name.clone(), val);
    }
    for v in &shader.varyings {
        global_scope.insert(v.name.clone(), Val::default_for_type(&v.ty, &shader.structs));
    }
    global_scope.insert("gl_Position".into(), Val::Vec4([0.0, 0.0, 0.0, 1.0]));
    global_scope.insert("gl_PointSize".into(), Val::Float(1.0));
    global_scope.insert("gl_VertexID".into(), Val::Int(vertex_id));
    global_scope.insert("gl_InstanceID".into(), Val::Int(instance_id));

    let samplers = BTreeMap::new();
    let mut ctx = ExecCtx {
        scopes: vec![global_scope],
        functions: &shader.functions,
        structs: &shader.structs,
        textures,
        samplers: &samplers,
        steps: 0,
        max_steps: shader.limits.max_steps,
    };
    ctx.exec_stmts(&shader.globals).map_err(flow_to_err)?;
    let main = shader
        .functions
        .get("main")
        .ok_or("Missing vertex main()")?;
    match ctx.exec_stmts(&main.body) {
        Ok(()) | Err(Flow::Return(_)) => {}
        Err(other) => return Err(flow_to_err(other)),
    }
    let pos = ctx
        .get_var("gl_Position")
        .and_then(|v| v.as_vec4())
        .ok_or("gl_Position must be a vec4")?;
    let point_size = ctx
        .get_var("gl_PointSize")
        .and_then(|v| v.as_f32())
        .unwrap_or(1.0);
    let mut varyings = BTreeMap::new();
    for v in &shader.varyings {
        if let Some(val) = ctx.get_var(&v.name) {
            varyings.insert(v.name.clone(), val);
        }
    }
    Ok((pos, varyings, point_size))
}

pub(super) fn eval_glsl_fragment(
    shader: &GlslShader,
    varyings: &BTreeMap<String, Val>,
    uniforms: &BTreeMap<String, Val>,
    textures: &BTreeMap<usize, Texture2d>,
    frag_coord: [f32; 4],
    front_facing: bool,
    point_coord: [f32; 2],
) -> Result<Option<[f32; 4]>, String> {
    let mut global_scope = BTreeMap::new();
    for u in &shader.uniforms {
        let val = uniforms
            .get(&u.name)
            .cloned()
            .unwrap_or_else(|| Val::default_for_type(&u.ty, &shader.structs));
        global_scope.insert(u.name.clone(), val);
    }
    for v in &shader.varyings {
        let val = varyings
            .get(&v.name)
            .cloned()
            .unwrap_or_else(|| Val::default_for_type(&v.ty, &shader.structs));
        global_scope.insert(v.name.clone(), val);
    }
    global_scope.insert(shader.frag_output.clone(), Val::Vec4([0.0, 0.0, 0.0, 1.0]));
    global_scope.insert("gl_FragCoord".into(), Val::Vec4(frag_coord));
    global_scope.insert("gl_FrontFacing".into(), Val::Bool(front_facing));
    global_scope.insert("gl_PointCoord".into(), Val::Vec2(point_coord));

    let samplers = BTreeMap::new();
    let mut ctx = ExecCtx {
        scopes: vec![global_scope],
        functions: &shader.functions,
        structs: &shader.structs,
        textures,
        samplers: &samplers,
        steps: 0,
        max_steps: shader.limits.max_steps,
    };
    ctx.exec_stmts(&shader.globals).map_err(flow_to_err)?;
    let main = shader
        .functions
        .get("main")
        .ok_or("Missing fragment main()")?;
    match ctx.exec_stmts(&main.body) {
        Ok(()) | Err(Flow::Return(_)) => {}
        Err(Flow::Discard) => return Ok(None),
        Err(other) => return Err(flow_to_err(other)),
    }
    let color = ctx
        .get_var(&shader.frag_output)
        .and_then(|v| match v {
            Val::Vec4(c) => Some(c),
            _ => None,
        })
        .ok_or("Fragment output must be vec4")?;
    Ok(Some(color))
}

fn flow_to_err(f: Flow) -> String {
    match f {
        Flow::Err(s) => s,
        Flow::Break => "Unexpected break".into(),
        Flow::Continue => "Unexpected continue".into(),
        Flow::Discard => "Unexpected discard".into(),
        Flow::Return(_) => "Unexpected return".into(),
    }
}

// ---------------------------------------------------------------------------
// WGSL Buffer Packing / Unpacking & Execution
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(super) enum WgslResource {
    Buffer {
        bytes: Rc<RefCell<Vec<u8>>>,
        offset: usize,
        size: usize,
    },
    Texture(usize),
    Sampler(usize),
}

fn type_layout(ty: &str, structs: &BTreeMap<String, StructDef>) -> (usize, usize) {
    // Returns (size, align) in bytes following WGSL layout rules.
    let t = ty.trim();
    match t {
        "f32" | "i32" | "u32" => (4, 4),
        "vec2f" | "vec2i" | "vec2u" | "vec2<f32>" | "vec2<i32>" | "vec2<u32>" => (8, 8),
        "vec3f" | "vec3i" | "vec3u" | "vec3<f32>" | "vec3<i32>" | "vec3<u32>" => (12, 16),
        "vec4f" | "vec4i" | "vec4u" | "vec4<f32>" | "vec4<i32>" | "vec4<u32>" => (16, 16),
        "mat2x2f" | "mat2x2<f32>" => (16, 8),
        "mat3x3f" | "mat3x3<f32>" => (48, 16),
        "mat4x4f" | "mat4x4<f32>" => (64, 16),
        _ => {
            if let Some((elem, count)) = parse_array_type(t) {
                let (esize, ealign) = type_layout(elem, structs);
                let stride = align_up(esize, ealign);
                (stride * count.unwrap_or(1), ealign)
            } else if let Some(def) = structs.get(t) {
                let mut offset = 0usize;
                let mut max_align = 4usize;
                for f in &def.fields {
                    let (fs, fa) = type_layout(&f.ty, structs);
                    max_align = max_align.max(fa);
                    offset = align_up(offset, fa) + fs;
                }
                (align_up(offset, max_align), max_align)
            } else {
                (4, 4)
            }
        }
    }
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        v
    } else {
        (v + align - 1) & !(align - 1)
    }
}

fn parse_array_type(ty: &str) -> Option<(&str, Option<usize>)> {
    let inner = ty.strip_prefix("array<")?.strip_suffix('>')?;
    let mut depth = 0usize;
    let mut comma_pos = None;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => depth = depth.saturating_sub(1),
            ',' if depth == 0 => {
                comma_pos = Some(i);
                break;
            }
            _ => {}
        }
    }
    if let Some(pos) = comma_pos {
        let elem = inner[..pos].trim();
        let count_str = inner[pos + 1..].trim().trim_end_matches(['u', 'i']);
        Some((elem, count_str.parse::<usize>().ok()))
    } else {
        Some((inner.trim(), None))
    }
}

fn unpack_wgsl_val(
    ty: &str,
    bytes: &[u8],
    offset: usize,
    structs: &BTreeMap<String, StructDef>,
) -> Val {
    let t = ty.trim();
    let read_f32 = |o: usize| -> f32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(f32::from_le_bytes)
            .unwrap_or(0.0)
    };
    let read_u32 = |o: usize| -> u32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(u32::from_le_bytes)
            .unwrap_or(0)
    };
    let read_i32 = |o: usize| -> i32 {
        bytes
            .get(o..o + 4)
            .and_then(|s| s.try_into().ok())
            .map(i32::from_le_bytes)
            .unwrap_or(0)
    };
    match t {
        "f32" => Val::Float(read_f32(offset)),
        "u32" => Val::Uint(read_u32(offset)),
        "i32" => Val::Int(read_i32(offset)),
        "vec2f" | "vec2<f32>" => Val::Vec2([read_f32(offset), read_f32(offset + 4)]),
        "vec3f" | "vec3<f32>" => {
            Val::Vec3([read_f32(offset), read_f32(offset + 4), read_f32(offset + 8)])
        }
        "vec4f" | "vec4<f32>" => Val::Vec4([
            read_f32(offset),
            read_f32(offset + 4),
            read_f32(offset + 8),
            read_f32(offset + 12),
        ]),
        "vec2u" | "vec2<u32>" => Val::UVec2([read_u32(offset), read_u32(offset + 4)]),
        "vec3u" | "vec3<u32>" => {
            Val::UVec3([read_u32(offset), read_u32(offset + 4), read_u32(offset + 8)])
        }
        "vec4u" | "vec4<u32>" => Val::UVec4([
            read_u32(offset),
            read_u32(offset + 4),
            read_u32(offset + 8),
            read_u32(offset + 12),
        ]),
        "mat4x4f" | "mat4x4<f32>" => {
            let mut m = [0.0f32; 16];
            for (i, slot) in m.iter_mut().enumerate() {
                *slot = read_f32(offset + i * 4);
            }
            Val::Mat4(m)
        }
        _ => {
            if let Some((elem, fixed_count)) = parse_array_type(t) {
                let (esize, ealign) = type_layout(elem, structs);
                let stride = align_up(esize, ealign).max(4);
                let avail = bytes.len().saturating_sub(offset) / stride;
                let count = fixed_count.unwrap_or(avail).min(avail);
                let mut items = Vec::with_capacity(count);
                for i in 0..count {
                    items.push(unpack_wgsl_val(elem, bytes, offset + i * stride, structs));
                }
                Val::Array(items)
            } else if let Some(def) = structs.get(t) {
                let mut cur = offset;
                let mut map = BTreeMap::new();
                for f in &def.fields {
                    let (fs, fa) = type_layout(&f.ty, structs);
                    cur = align_up(cur, fa);
                    map.insert(f.name.clone(), unpack_wgsl_val(&f.ty, bytes, cur, structs));
                    cur += fs;
                }
                Val::Struct(t.into(), map)
            } else {
                Val::Float(read_f32(offset))
            }
        }
    }
}

fn pack_wgsl_val(
    ty: &str,
    val: &Val,
    bytes: &mut [u8],
    offset: usize,
    structs: &BTreeMap<String, StructDef>,
) {
    let t = ty.trim();
    let write_f32 = |buf: &mut [u8], o: usize, v: f32| {
        if let Some(s) = buf.get_mut(o..o + 4) {
            s.copy_from_slice(&v.to_le_bytes());
        }
    };
    let write_u32 = |buf: &mut [u8], o: usize, v: u32| {
        if let Some(s) = buf.get_mut(o..o + 4) {
            s.copy_from_slice(&v.to_le_bytes());
        }
    };
    let write_i32 = |buf: &mut [u8], o: usize, v: i32| {
        if let Some(s) = buf.get_mut(o..o + 4) {
            s.copy_from_slice(&v.to_le_bytes());
        }
    };
    match (t, val) {
        ("f32", v) => write_f32(bytes, offset, v.as_f32().unwrap_or(0.0)),
        ("u32", v) => write_u32(bytes, offset, v.as_u32().unwrap_or(0)),
        ("i32", v) => write_i32(bytes, offset, v.as_i32().unwrap_or(0)),
        ("vec2f" | "vec2<f32>", Val::Vec2(v)) => {
            write_f32(bytes, offset, v[0]);
            write_f32(bytes, offset + 4, v[1]);
        }
        ("vec3f" | "vec3<f32>", Val::Vec3(v)) => {
            write_f32(bytes, offset, v[0]);
            write_f32(bytes, offset + 4, v[1]);
            write_f32(bytes, offset + 8, v[2]);
        }
        ("vec4f" | "vec4<f32>", Val::Vec4(v)) => {
            for (i, &c) in v.iter().enumerate() {
                write_f32(bytes, offset + i * 4, c);
            }
        }
        ("vec4u" | "vec4<u32>", Val::UVec4(v)) => {
            for (i, &c) in v.iter().enumerate() {
                write_u32(bytes, offset + i * 4, c);
            }
        }
        _ => {
            if let (Some((elem, _)), Val::Array(items)) = (parse_array_type(t), val) {
                let (esize, ealign) = type_layout(elem, structs);
                let stride = align_up(esize, ealign).max(4);
                for (i, item) in items.iter().enumerate() {
                    pack_wgsl_val(elem, item, bytes, offset + i * stride, structs);
                }
            } else if let (Some(def), Val::Struct(_, map)) = (structs.get(t), val) {
                let mut cur = offset;
                for f in &def.fields {
                    let (fs, fa) = type_layout(&f.ty, structs);
                    cur = align_up(cur, fa);
                    if let Some(fv) = map.get(&f.name) {
                        pack_wgsl_val(&f.ty, fv, bytes, cur, structs);
                    }
                    cur += fs;
                }
            }
        }
    }
}

pub(super) fn find_wgsl_entry<'a>(
    module: &'a WgslModule,
    stage: &str,
    entry: Option<&str>,
) -> Option<&'a FuncDecl> {
    if let Some(name) = entry {
        return module
            .functions
            .get(name)
            .filter(|f| f.stage.as_deref() == Some(stage));
    }
    module
        .functions
        .values()
        .find(|f| f.stage.as_deref() == Some(stage))
}

fn load_wgsl_bindings(
    module: &WgslModule,
    resources: &BTreeMap<(u32, u32), WgslResource>,
    scope: &mut BTreeMap<String, Val>,
) {
    for b in &module.bindings {
        if let Some(res) = resources.get(&(b.group, b.binding)) {
            match res {
                WgslResource::Buffer {
                    bytes,
                    offset,
                    size,
                } => {
                    let buf = bytes.borrow();
                    let end = (*offset + *size).min(buf.len());
                    let slice = buf.get(*offset..end).unwrap_or(&[]);
                    scope.insert(
                        b.name.clone(),
                        unpack_wgsl_val(&b.ty, slice, 0, &module.structs),
                    );
                }
                WgslResource::Texture(id) => {
                    scope.insert(b.name.clone(), Val::TextureRef(*id));
                }
                WgslResource::Sampler(id) => {
                    scope.insert(b.name.clone(), Val::SamplerRef(*id));
                }
            }
        } else {
            scope.insert(
                b.name.clone(),
                Val::default_for_type(&b.ty, &module.structs),
            );
        }
    }
}

fn store_wgsl_bindings(
    module: &WgslModule,
    resources: &BTreeMap<(u32, u32), WgslResource>,
    ctx: &ExecCtx<'_>,
) {
    for b in &module.bindings {
        if b.addr_space == "storage" && b.access == "read_write" {
            if let (
                Some(WgslResource::Buffer {
                    bytes,
                    offset,
                    size,
                }),
                Some(val),
            ) = (resources.get(&(b.group, b.binding)), ctx.get_var(&b.name))
            {
                let mut buf = bytes.borrow_mut();
                let end = (*offset + *size).min(buf.len());
                if let Some(slice) = buf.get_mut(*offset..end) {
                    pack_wgsl_val(&b.ty, &val, slice, 0, &module.structs);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_wgsl_vertex(
    module: &WgslModule,
    entry: &FuncDecl,
    vertex_index: u32,
    instance_index: u32,
    locations: &BTreeMap<u32, Val>,
    resources: &BTreeMap<(u32, u32), WgslResource>,
    textures: &BTreeMap<usize, Texture2d>,
    samplers: &BTreeMap<usize, SamplerConfig>,
) -> Result<([f32; 4], BTreeMap<u32, Val>), String> {
    let mut scope = BTreeMap::new();
    load_wgsl_bindings(module, resources, &mut scope);
    let mut ctx = ExecCtx {
        scopes: vec![scope],
        functions: &module.functions,
        structs: &module.structs,
        textures,
        samplers,
        steps: 0,
        max_steps: module.limits.max_steps,
    };
    ctx.exec_stmts(&module.globals).map_err(flow_to_err)?;
    let mut frame = BTreeMap::new();
    for p in &entry.params {
        let val = if let Some(b) = &p.builtin {
            match b.as_str() {
                "vertex_index" => Val::Uint(vertex_index),
                "instance_index" => Val::Uint(instance_index),
                _ => Val::Uint(0),
            }
        } else if let Some(loc) = p.location {
            locations
                .get(&loc)
                .cloned()
                .unwrap_or_else(|| Val::default_for_type(&p.ty, &module.structs))
        } else if let Some(def) = module.structs.get(&p.ty) {
            let mut map = BTreeMap::new();
            for f in &def.fields {
                let fv = if let Some(b) = &f.builtin {
                    match b.as_str() {
                        "vertex_index" => Val::Uint(vertex_index),
                        "instance_index" => Val::Uint(instance_index),
                        _ => Val::Uint(0),
                    }
                } else if let Some(loc) = f.location {
                    locations
                        .get(&loc)
                        .cloned()
                        .unwrap_or_else(|| Val::default_for_type(&f.ty, &module.structs))
                } else {
                    Val::default_for_type(&f.ty, &module.structs)
                };
                map.insert(f.name.clone(), fv);
            }
            Val::Struct(p.ty.clone(), map)
        } else {
            Val::default_for_type(&p.ty, &module.structs)
        };
        frame.insert(p.name.clone(), val);
    }
    ctx.scopes.push(frame);
    let ret = match ctx.exec_stmts(&entry.body) {
        Ok(()) => Val::Void,
        Err(Flow::Return(v)) => v,
        Err(other) => return Err(flow_to_err(other)),
    };
    ctx.scopes.pop();

    let mut pos = [0.0f32, 0.0, 0.0, 1.0];
    let mut out_locs = BTreeMap::new();
    if entry.ret_builtin.as_deref() == Some("position") {
        pos = ret.as_vec4().ok_or("Vertex entry must return vec4f")?;
    } else if let Val::Struct(sname, fields) = ret {
        if let Some(def) = module.structs.get(&sname) {
            for f in &def.fields {
                if let Some(v) = fields.get(&f.name) {
                    if f.builtin.as_deref() == Some("position") {
                        pos = v.as_vec4().ok_or("Struct position must be vec4f")?;
                    } else if let Some(loc) = f.location {
                        out_locs.insert(loc, v.clone());
                    }
                }
            }
        }
    } else {
        return Err("Unsupported WGSL vertex return value".into());
    }
    Ok((pos, out_locs))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_wgsl_fragment(
    module: &WgslModule,
    entry: &FuncDecl,
    frag_coord: [f32; 4],
    front_facing: bool,
    locations: &BTreeMap<u32, Val>,
    resources: &BTreeMap<(u32, u32), WgslResource>,
    textures: &BTreeMap<usize, Texture2d>,
    samplers: &BTreeMap<usize, SamplerConfig>,
) -> Result<Option<[f32; 4]>, String> {
    let mut scope = BTreeMap::new();
    load_wgsl_bindings(module, resources, &mut scope);
    let mut ctx = ExecCtx {
        scopes: vec![scope],
        functions: &module.functions,
        structs: &module.structs,
        textures,
        samplers,
        steps: 0,
        max_steps: module.limits.max_steps,
    };
    ctx.exec_stmts(&module.globals).map_err(flow_to_err)?;
    let mut frame = BTreeMap::new();
    for p in &entry.params {
        let val = if let Some(b) = &p.builtin {
            match b.as_str() {
                "position" => Val::Vec4(frag_coord),
                "front_facing" => Val::Bool(front_facing),
                _ => Val::Float(0.0),
            }
        } else if let Some(loc) = p.location {
            locations
                .get(&loc)
                .cloned()
                .unwrap_or_else(|| Val::default_for_type(&p.ty, &module.structs))
        } else if let Some(def) = module.structs.get(&p.ty) {
            let mut map = BTreeMap::new();
            for f in &def.fields {
                let fv = if let Some(b) = &f.builtin {
                    match b.as_str() {
                        "position" => Val::Vec4(frag_coord),
                        "front_facing" => Val::Bool(front_facing),
                        _ => Val::Float(0.0),
                    }
                } else if let Some(loc) = f.location {
                    locations
                        .get(&loc)
                        .cloned()
                        .unwrap_or_else(|| Val::default_for_type(&f.ty, &module.structs))
                } else {
                    Val::default_for_type(&f.ty, &module.structs)
                };
                map.insert(f.name.clone(), fv);
            }
            Val::Struct(p.ty.clone(), map)
        } else {
            Val::default_for_type(&p.ty, &module.structs)
        };
        frame.insert(p.name.clone(), val);
    }
    ctx.scopes.push(frame);
    let ret = match ctx.exec_stmts(&entry.body) {
        Ok(()) => Val::Void,
        Err(Flow::Return(v)) => v,
        Err(Flow::Discard) => return Ok(None),
        Err(other) => return Err(flow_to_err(other)),
    };
    ctx.scopes.pop();

    let color = match ret {
        Val::Vec4(c) => c,
        Val::Struct(sname, fields) => {
            let def = module
                .structs
                .get(&sname)
                .ok_or("Unknown fragment output struct")?;
            let f0 = def
                .fields
                .iter()
                .find(|f| f.location == Some(0))
                .or_else(|| def.fields.first())
                .ok_or("Empty fragment output struct")?;
            fields
                .get(&f0.name)
                .and_then(Val::as_vec4)
                .ok_or("Fragment output location(0) must be vec4f")?
        }
        _ => return Err("Fragment shader must return vec4f".into()),
    };
    Ok(Some(color))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_wgsl_compute(
    module: &WgslModule,
    entry: &FuncDecl,
    global_id: [u32; 3],
    local_id: [u32; 3],
    workgroup_id: [u32; 3],
    num_workgroups: [u32; 3],
    resources: &BTreeMap<(u32, u32), WgslResource>,
    textures: &BTreeMap<usize, Texture2d>,
    samplers: &BTreeMap<usize, SamplerConfig>,
) -> Result<(), String> {
    let mut scope = BTreeMap::new();
    load_wgsl_bindings(module, resources, &mut scope);
    let mut ctx = ExecCtx {
        scopes: vec![scope],
        functions: &module.functions,
        structs: &module.structs,
        textures,
        samplers,
        steps: 0,
        max_steps: module.limits.max_steps,
    };
    ctx.exec_stmts(&module.globals).map_err(flow_to_err)?;
    let mut frame = BTreeMap::new();
    for p in &entry.params {
        let val = match p.builtin.as_deref() {
            Some("global_invocation_id") => Val::UVec3(global_id),
            Some("local_invocation_id") => Val::UVec3(local_id),
            Some("workgroup_id") => Val::UVec3(workgroup_id),
            Some("num_workgroups") => Val::UVec3(num_workgroups),
            Some("local_invocation_index") => {
                let [wx, wy, _] = entry.workgroup_size;
                Val::Uint(local_id[0] + local_id[1] * wx + local_id[2] * wx * wy)
            }
            _ => Val::default_for_type(&p.ty, &module.structs),
        };
        frame.insert(p.name.clone(), val);
    }
    ctx.scopes.push(frame);
    match ctx.exec_stmts(&entry.body) {
        Ok(()) | Err(Flow::Return(_)) => {}
        Err(other) => return Err(flow_to_err(other)),
    }
    ctx.scopes.pop();
    store_wgsl_bindings(module, resources, &ctx);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_frag(expr: &str) -> Option<[f32; 4]> {
        let src = format!("void main() {{ gl_FragColor = {expr}; }}");
        let sh = parse_glsl(&src, false, ShaderLimits::default()).ok()?;
        eval_glsl_fragment(
            &sh,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            [4.5, 2.5, 0.0, 1.0],
            true,
            [0.5, 0.5],
        )
        .ok()?
    }

    #[test]
    fn glsl_arithmetic_builtins_uniforms_varyings_and_swizzles() {
        assert_eq!(eval_frag("vec4(1.,0.,0.,1.) * 0.0"), Some([0.; 4]));
        assert_eq!(eval_frag("vec4(1/2,-3/2,1./2.,1)"), Some([0., -1., 0.5, 1.]));
        assert_eq!(
            eval_frag("vec4(2.,-1.,3e-1,1.) * .5 + vec4(-.25,1.,.1,.5)"),
            Some([0.75, 0.5, 0.25, 1.])
        );
        assert_eq!(eval_frag("mix(vec4(0.), vec4(1.), 0.5)"), Some([0.5; 4]));
        assert_eq!(eval_frag("vec4(0.25, 0.5, 0.75, 1.0).bgra"), Some([0.75, 0.5, 0.25, 1.0]));
        assert_eq!(eval_frag("vec4(gl_FragCoord.x / 9.0, 0., 0., 1.)"), Some([0.5, 0., 0., 1.]));
    }

    #[test]
    fn glsl_named_output_and_comments_work() {
        let source = "#version 300 es\nprecision highp float;
            // gl_FragColor = vec4(1.);
            layout(location=0) out vec4 tint;
            void main(void) { /* tint=vec4(0.); */ tint = vec4(.25) /*scale*/ * 2.; }";
        let sh = parse_glsl(source, false, ShaderLimits::default()).unwrap();
        let out = eval_glsl_fragment(
            &sh,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            [0.5, 0.5, 0.0, 1.0],
            true,
            [0.5, 0.5],
        )
        .unwrap();
        assert_eq!(out, Some([0.5; 4]));
    }

    #[test]
    fn malformed_glsl_fails_compilation() {
        for expression in [
            "vec4(1.) *",
            "vec4(0.,1.)",
            "vec4(1.) / 0.",
            "vec4(1e40)",
            "vec4(1. 0)",
            "vec4(1.) /*",
            "1.0",
            "undefined_symbol",
        ] {
            let src = format!("void main(){{gl_FragColor={expression};}}");
            assert!(
                parse_glsl(&src, false, ShaderLimits::default()).is_err(),
                "should fail: {expression}"
            );
        }
        assert!(parse_glsl(
            "// void main() { gl_FragColor=vec4(1.); }",
            false,
            ShaderLimits::default()
        )
        .is_err());
        assert!(parse_glsl(
            "void main(){gl_FragColor=vec4(1.);} junk",
            false,
            ShaderLimits::default()
        )
        .is_err());
        let nested = format!("{}vec4(1.){}", "(".repeat(1000), ")".repeat(1000));
        assert!(parse_glsl(
            &format!("void main(){{gl_FragColor={nested};}}"),
            false,
            ShaderLimits::default()
        )
        .is_err());
    }

    #[test]
    fn wgsl_vertex_fragment_and_compute_execute() {
        let src = "
            struct Out { @builtin(position) pos: vec4f, @location(0) col: vec4f }
            @vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
                let p = array<vec2<f32>,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
                return Out(vec4f(p[i], 0.0, 1.0), vec4f(0.25, 0.5, 0.75, 1.0));
            }
            @fragment fn fs(in: Out) -> @location(0) vec4f { return in.col; }
        ";
        let m = parse_wgsl(src, ShaderLimits::default()).unwrap();
        let vs = find_wgsl_entry(&m, "vertex", Some("vs")).unwrap();
        let (pos, locs) = eval_wgsl_vertex(
            &m,
            vs,
            1,
            0,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(pos, [3.0, -1.0, 0.0, 1.0]);
        let fs = find_wgsl_entry(&m, "fragment", Some("fs")).unwrap();
        let col = eval_wgsl_fragment(
            &m,
            fs,
            [0.5, 0.5, 0.0, 1.0],
            true,
            &locs,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(col, Some([0.25, 0.5, 0.75, 1.0]));

        let compute_src = "
            @group(0) @binding(0) var<storage, read_write> data: array<u32>;
            @compute @workgroup_size(4)
            fn main(@builtin(global_invocation_id) id: vec3u) {
                data[id.x] = data[id.x] * 3u + 1u;
            }
        ";
        let cm = parse_wgsl(compute_src, ShaderLimits::default()).unwrap();
        let cs = find_wgsl_entry(&cm, "compute", Some("main")).unwrap();
        let buf = Rc::new(RefCell::new(
            [1u32, 2, 3, 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<u8>>(),
        ));
        let mut res = BTreeMap::new();
        res.insert(
            (0, 0),
            WgslResource::Buffer {
                bytes: buf.clone(),
                offset: 0,
                size: 16,
            },
        );
        for x in 0..4u32 {
            eval_wgsl_compute(
                &cm,
                cs,
                [x, 0, 0],
                [x, 0, 0],
                [0, 0, 0],
                [1, 1, 1],
                &res,
                &BTreeMap::new(),
                &BTreeMap::new(),
            )
            .unwrap();
        }
        let result: Vec<u32> = buf
            .borrow()
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(result, vec![4, 7, 10, 13]);
    }

    #[test]
    fn shader_limits_follow_the_configured_budget_and_can_be_lifted() {
        // A source whose expression nests deeply enough that the configured
        // parse depth decides whether it compiles.
        let nested = format!(
            "void main() {{ gl_FragColor = {}vec4(1.){}; }}",
            "(".repeat(40),
            ")".repeat(40)
        );
        let capped = ShaderLimits {
            max_steps: None,
            max_parse_depth: Some(64),
        };
        assert!(parse_glsl(&nested, false, capped).is_err());
        // Lifting the cap at runtime lets the very same source compile.
        let lifted = ShaderLimits {
            max_steps: None,
            max_parse_depth: None,
        };
        assert!(parse_glsl(&nested, false, lifted).is_ok());

        // The step budget stops a long evaluation.
        let source = "void main() { float s = 0.0; float i = 0.0; while (i < 200.0) { s = s + 1.0; i = i + 1.0; } gl_FragColor = vec4(s); }";
        let starved = parse_glsl(
            source,
            false,
            ShaderLimits {
                max_steps: Some(10),
                max_parse_depth: None,
            },
        )
        .unwrap();
        let error = eval_glsl_fragment(
            &starved,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            [0.5, 0.5, 0.0, 1.0],
            true,
            [0.5, 0.5],
        )
        .unwrap_err();
        assert!(error.contains("step limit"), "{error}");

        // Lifting the step budget at runtime lets the very same evaluation
        // finish.
        let roomy = parse_glsl(
            source,
            false,
            ShaderLimits {
                max_steps: None,
                max_parse_depth: None,
            },
        )
        .unwrap();
        let out = eval_glsl_fragment(
            &roomy,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &BTreeMap::new(),
            [0.5, 0.5, 0.0, 1.0],
            true,
            [0.5, 0.5],
        )
        .unwrap();
        // `vec4(s)` splats the scalar across every component, so the loop
        // count reaches all four channels.
        assert_eq!(out, Some([200.0, 200.0, 200.0, 200.0]));
    }
}
