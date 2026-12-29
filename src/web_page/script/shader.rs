//! Constant colors for the CPU canvas. Parse the complete assignment before
//! converting to attachment bytes so no intermediate value is clamped.
#[derive(Clone, Copy)]
struct Source<'a>(&'a str);

impl<'a> Source<'a> {
    fn trivia(&mut self) -> Option<()> {
        loop {
            self.0 = self.0.trim_start();
            if let Some(rest) = self.0.strip_prefix("//") {
                self.0 = rest.split_once(['\n', '\r']).map_or("", |(_, tail)| tail);
            } else if let Some(rest) = self.0.strip_prefix("/*") {
                self.0 = rest.split_once("*/")?.1;
            } else {
                return Some(());
            }
        }
    }

    fn take(&mut self) -> Option<&'a str> {
        self.trivia()?;
        let bytes = self.0.as_bytes();
        let first = *bytes.first()?;
        let mut end = 1;
        if first.is_ascii_alphabetic() || first == b'_' {
            while bytes
                .get(end)
                .is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_')
            {
                end += 1;
            }
        } else if first.is_ascii_digit()
            || first == b'.' && bytes.get(1).is_some_and(u8::is_ascii_digit)
        {
            while bytes
                .get(end)
                .is_some_and(|b| b.is_ascii_digit() || *b == b'.')
            {
                end += 1;
            }
            if matches!(bytes.get(end), Some(b'e' | b'E')) {
                end += 1;
                if matches!(bytes.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
                while bytes.get(end).is_some_and(u8::is_ascii_digit) {
                    end += 1;
                }
            }
            if bytes.get(end) == Some(&b'f') {
                end += 1;
            }
        } else if !first.is_ascii() || matches!(first, b'+' | b'-') && bytes.get(1) == Some(&first)
        {
            return None;
        }
        let (word, rest) = self.0.split_at(end);
        self.0 = rest;
        Some(word)
    }

    fn eat(&mut self, word: &str) -> bool {
        let mut next = *self;
        if next.take() == Some(word) {
            *self = next;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, words: &[&str]) -> Option<()> {
        for &word in words {
            if self.take()? != word {
                return None;
            }
        }
        Some(())
    }

    fn name(&mut self) -> Option<&'a str> {
        let word = self.take()?;
        let first = word.as_bytes()[0];
        (first.is_ascii_alphabetic() || first == b'_').then_some(word)
    }

    fn finish(mut self) -> Option<()> {
        self.trivia()?;
        self.0.is_empty().then_some(())
    }

    fn precision(&mut self) -> bool {
        self.eat("lowp") || self.eat("mediump") || self.eat("highp")
    }

    fn gl_header(&mut self) -> Option<()> {
        if self.eat("#") {
            self.expect(&["version"])?;
            if !self.eat("100") {
                self.expect(&["300", "es"])?;
            }
        }
        while self.eat("precision") {
            self.precision().then_some(())?;
            matches!(self.take()?, "float" | "int").then_some(())?;
            self.expect(&[";"])?;
        }
        if self.eat("layout") {
            self.expect(&["(", "location", "=", "0", ")"])?;
        }
        Some(())
    }

    fn assignment(&mut self, output: &str) -> Option<()> {
        self.expect(&["void", "main", "("])?;
        self.eat("void");
        self.expect(&[")", "{", output, "="])
    }

    // Only parentheses, constructors and higher-precedence operands recurse.
    // Bound the parser stack even for untrusted, deeply nested page input.
    fn expression(&mut self, precedence: u8, depth: u8) -> Option<Constant> {
        let depth = depth.checked_sub(1)?;
        let mut value = match self.take()? {
            "(" => {
                let inner = self.expression(0, depth)?;
                self.expect(&[")"])?;
                inner
            }
            "vec4" => {
                self.expect(&["("])?;
                let first = self.expression(0, depth)?;
                let mut components = first.components();
                if self.eat(",") {
                    components[0] = first.scalar()?;
                    components[1] = self.expression(0, depth)?.scalar()?;
                    for slot in &mut components[2..] {
                        self.expect(&[","])?;
                        *slot = self.expression(0, depth)?.scalar()?;
                    }
                }
                self.expect(&[")"])?;
                Constant::Vector(components)
            }
            "+" => self.expression(3, depth)?,
            "-" => Constant::Integer(-1).apply("*", self.expression(3, depth)?)?,
            token if token.bytes().all(|b| b.is_ascii_digit()) => {
                let radix = if token.starts_with('0') { 8 } else { 10 };
                Constant::Integer(i32::from_str_radix(token, radix).ok()?)
            }
            token => Constant::Scalar(literal(token)?),
        };
        loop {
            let mut next = *self;
            let Some(op) = next.take() else { break };
            let level = match op {
                "+" | "-" => 1,
                "*" | "/" => 2,
                _ => break,
            };
            if level <= precedence {
                break;
            }
            *self = next;
            value = value.apply(op, self.expression(level, depth)?)?;
        }
        Some(value)
    }
}

fn literal(token: &str) -> Option<f32> {
    let value = token
        .strip_suffix('f')
        .unwrap_or(token)
        .parse::<f32>()
        .ok()?;
    value.is_finite().then_some(value)
}

#[derive(Clone, Copy)]
enum Constant {
    Integer(i32),
    Scalar(f32),
    Vector([f32; 4]),
}

impl Constant {
    fn scalar(self) -> Option<f32> {
        match self {
            Self::Integer(n) => Some(n as f32),
            Self::Scalar(n) => Some(n),
            Self::Vector(_) => None,
        }
    }

    fn components(self) -> [f32; 4] {
        match self {
            Self::Integer(n) => [n as f32; 4],
            Self::Scalar(n) => [n; 4],
            Self::Vector(v) => v,
        }
    }

    fn apply(self, op: &str, rhs: Self) -> Option<Self> {
        // Integer division inside a constructor truncates before conversion.
        if let (Self::Integer(a), Self::Integer(b)) = (self, rhs) {
            return Some(Self::Integer(match op {
                "+" => a.checked_add(b)?,
                "-" => a.checked_sub(b)?,
                "*" => a.checked_mul(b)?,
                "/" => a.checked_div(b)?,
                _ => return None,
            }));
        }
        let mut left = self.components();
        for (a, b) in left.iter_mut().zip(rhs.components()) {
            *a = match op {
                "+" => *a + b,
                "-" => *a - b,
                "*" => *a * b,
                "/" => *a / b,
                _ => return None,
            };
            if !a.is_finite() {
                return None;
            }
        }
        Some(if self.scalar().is_some() && rhs.scalar().is_some() {
            Self::Scalar(left[0])
        } else {
            Self::Vector(left)
        })
    }
}

pub(super) fn fragment(source: &str) -> Option<[f32; 4]> {
    let mut input = Source(source);
    input.gl_header()?;
    let output = if input.eat("out") {
        input.precision();
        input.expect(&["vec4"])?;
        let name = input.name()?;
        input.expect(&[";"])?;
        name
    } else {
        "gl_FragColor"
    };
    input.assignment(output)?;
    let Constant::Vector(value) = input.expression(0, 32)? else {
        return None;
    };
    input.expect(&[";", "}"])?;
    input.finish()?;
    Some(value)
}

// The rasterizer consumes the first two attribute components directly. Verify
// that the program really passes them through, with no ignored transforms.
pub(super) fn position(source: &str) -> Option<(&str, usize)> {
    let mut input = Source(source);
    input.gl_header()?;
    matches!(input.take()?, "in" | "attribute").then_some(())?;
    input.precision();
    let mut size = match input.take()? {
        "vec2" => 2,
        "vec3" => 3,
        "vec4" => 4,
        _ => return None,
    };
    let name = input.name()?;
    input.expect(&[";"])?;
    input.assignment("gl_Position")?;
    if input.eat("vec4") {
        input.expect(&["(", name])?;
        if input.eat(".") {
            if !input.eat("xy") {
                input.expect(&["x", ",", name, ".", "y"])?;
            }
            size = 2;
        }
        if size == 2 {
            input.expect(&[","])?;
            (literal(input.take()?)? == 0.).then_some(())?;
        }
        if size < 4 {
            input.expect(&[","])?;
            (literal(input.take()?)? == 1.).then_some(())?;
        }
        input.expect(&[")"])?;
    } else {
        (size == 4).then_some(())?;
        input.expect(&[name])?;
    }
    input.expect(&[";", "}"])?;
    input.finish()?;
    Some((name, size))
}

impl Source<'_> {
    fn float(&mut self) -> Option<f32> {
        let negative = self.eat("-");
        let value = literal(self.take()?)?;
        Some(if negative { -value } else { value })
    }

    fn vector_type(&mut self, ty: &str, alias: &str) -> Option<()> {
        if !self.eat(alias) {
            self.expect(&[ty])?;
            if self.eat("<") {
                self.expect(&["f32", ">"])?;
            }
        }
        Some(())
    }

    fn position_array(&mut self) -> Option<Option<usize>> {
        self.expect(&["array"])?;
        let mut length = None;
        if self.eat("<") {
            self.vector_type("vec2", "vec2f")?;
            if self.eat(",") {
                let token = self.take()?;
                length = Some(token.parse().ok()?);
                self.eat("u");
            }
            self.expect(&[">"])?;
        }
        Some(length)
    }
}

// Match a complete entry point, without joining tokens across whitespace or
// mistaking source inside a comment or a different stage for executable code.
fn stage<'a>(source: &'a str, kind: &str, entry: Option<&str>) -> Option<Source<'a>> {
    let mut input = Source(source);
    loop {
        input.expect(&["@"])?;
        let stage = input.take()?;
        input.expect(&["fn"])?;
        let name = input.name()?;
        if stage == kind && entry.is_none_or(|requested| requested == name) {
            return Some(input);
        }
        while !input.eat("{") {
            input.take()?;
        }
        let mut depth = 1usize;
        while depth > 0 {
            match input.take()? {
                "{" => depth += 1,
                "}" => depth -= 1,
                _ => {}
            }
        }
    }
}

pub(super) fn gpu_color(source: &str, entry: Option<&str>) -> Option<[f32; 4]> {
    let mut input = stage(source, "fragment", entry)?;
    input.expect(&["(", ")", "-", ">", "@", "location", "(", "0", ")"])?;
    input.vector_type("vec4", "vec4f")?;
    input.expect(&["{", "return"])?;
    input.vector_type("vec4", "vec4f")?;
    input.expect(&["("])?;
    let mut color = [input.float()?; 4];
    if input.eat(",") {
        color[1] = input.float()?;
        for component in &mut color[2..] {
            input.expect(&[","])?;
            *component = input.float()?;
        }
    }
    input.expect(&[")", ";", "}"])?;
    Some(color)
}

pub(super) fn gpu_positions(source: &str, entry: Option<&str>) -> Option<Vec<f32>> {
    let mut input = stage(source, "vertex", entry)?;
    input.expect(&["(", "@", "builtin", "(", "vertex_index", ")"])?;
    let index = input.name()?;
    input.expect(&[":", "u32"])?;
    input.eat(",");
    input.expect(&[")", "-", ">", "@", "builtin", "(", "position", ")"])?;
    input.vector_type("vec4", "vec4f")?;
    input.expect(&["{"])?;
    matches!(input.take()?, "let" | "var" | "const").then_some(())?;
    let array = input.name()?;
    let declared = if input.eat(":") {
        input.position_array()?
    } else {
        None
    };
    input.expect(&["="])?;
    let length = input.position_array()?;
    input.expect(&["("])?;
    let mut positions = Vec::new();
    loop {
        input.vector_type("vec2", "vec2f")?;
        input.expect(&["("])?;
        let x = input.float()?;
        input.expect(&[","])?;
        let y = input.float()?;
        input.expect(&[")"])?;
        positions.extend([x, y]);
        if !input.eat(",") {
            break;
        }
        input.trivia()?;
        if input.0.starts_with(')') {
            break;
        }
    }
    if [declared, length]
        .into_iter()
        .flatten()
        .any(|n| n != positions.len() / 2)
    {
        return None;
    }
    input.expect(&[")", ";", "return"])?;
    input.vector_type("vec4", "vec4f")?;
    input.expect(&["(", array, "[", index, "]", ","])?;
    (input.float()? == 0.).then_some(())?;
    input.expect(&[","])?;
    (input.float()? == 1.).then_some(())?;
    input.expect(&[")", ";", "}"])?;
    Some(positions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn color_arithmetic_preserves_intermediates_and_precedence() {
        let eval = |expression| fragment(&format!("void main(){{gl_FragColor={expression};}}"));
        assert_eq!(eval("vec4(1.,0.,0.,1.) * 0.0"), Some([0.; 4]));
        assert_eq!(eval("vec4(1/2,-3/2,1./2.,1)"), Some([0., -1., 0.5, 1.]));
        assert_eq!(
            eval("vec4(2.,-1.,3e-1,1.) * .5 + vec4(-.25,1.,.1,.5)"),
            Some([0.75, 0.5, 0.25, 1.])
        );
        assert_eq!(eval("1.0 - vec4(.5) / 2. * 3."), Some([0.25; 4]));
        assert_eq!(eval("-(vec4(2.) - 3.) * (1. / 2.)"), Some([0.5; 4]));
        assert_eq!(
            eval("vec4(1./4.,.5,1.,.5) * vec4(1.,2.,.5,0.)"),
            Some([0.25, 1., 0.5, 0.])
        );
    }

    #[test]
    fn named_output_and_comments_do_not_select_a_decoy() {
        let source = "#version 300 es\nprecision highp float;
            // gl_FragColor = vec4(1.);
            layout(location=0) out vec4 tint;
            void main(void) { /* tint=vec4(0.); */ tint = vec4(.25) /*scale*/ * 2.; }";
        assert_eq!(fragment(source), Some([0.5; 4]));
        assert_eq!(fragment(&source.replace("tint =", "other =")), None);
    }

    #[test]
    fn unsupported_or_ambiguous_shaders_never_compile_as_literal_colors() {
        for expression in [
            "vec4(1.) * gl_FragCoord.x",
            "mix(vec4(0.), vec4(1.), 0.5)",
            "vec4(1.); gl_FragColor=vec4(0.)",
            "vec4(1.); discard",
            "vec4(1.).bgra",
            "vec4(1.) *",
            "vec4(0.,1.)",
            "vec4(1.) / 0.",
            "vec4(1e40)",
            "vec4(1. 0)",
            "vec4(1.) /*",
            "1.0",
        ] {
            assert_eq!(
                fragment(&format!("void main(){{gl_FragColor={expression};}}")),
                None,
                "{expression}"
            );
        }
        assert_eq!(fragment("// void main() { gl_FragColor=vec4(1.); }"), None);
        assert_eq!(fragment("void main(){gl_FragColor=vec4(1.);} junk"), None);
        let nested = format!("{}vec4(1.){}", "(".repeat(1000), ")".repeat(1000));
        assert_eq!(
            fragment(&format!("void main(){{gl_FragColor={nested};}}")),
            None
        );
    }

    #[test]
    fn only_pass_through_vertex_expressions_compile() {
        let source = "attribute vec2 p; void main() { gl_Position = vec4(p,0.,1.); }";
        assert_eq!(position(source), Some(("p", 2)));
        assert_eq!(position(&source.replace("p,0.", "p * .5,0.")), None);
        assert_eq!(position(&source.replace("p,0.", "other,0.")), None);
        assert_eq!(
            position("in vec4 p; void main(){gl_Position=p;}"),
            Some(("p", 4))
        );
    }

    #[test]
    fn gpu_entries_consume_the_entire_return_expression() {
        let source = "@vertex fn vs(@builtin(vertex_index) i:u32) -> @builtin(position) vec4f {
            let p = array<vec2<f32>,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));
            return vec4f(p[i],0,1);
        }
        @fragment fn fs() -> @location(0) vec4f { return vec4<f32>(0.25f); }";
        assert_eq!(gpu_color(source, Some("fs")), Some([0.25; 4]));
        assert!(gpu_color(source, Some("other")).is_none());
        assert!(gpu_color(&source.replace("0.25f)", "0.25f) * vec4f(0.)"), None).is_none());
        assert_eq!(
            gpu_positions(source, Some("vs")),
            Some(vec![-1., -1., 3., -1., -1., 3.])
        );
        assert!(gpu_positions(&source.replace("p[i]", "p[0]"), None).is_none());
    }
}
