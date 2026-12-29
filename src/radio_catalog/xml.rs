//! In-house strict XML 1.0 DOM parser for RSS, Atom, OPML, XSPF, and station directories.

type R<T> = Result<T, String>;

const MAX_XML_DEPTH: usize = 256;

#[derive(Debug, Clone)]
pub(super) struct XmlDocument {
    pub root: XmlElement,
}

#[derive(Debug, Clone)]
pub(super) struct XmlElement {
    pub local_name: String,
    pub attrs: Vec<(String, String)>,
    pub children: Vec<XmlChild>,
}

#[derive(Debug, Clone)]
pub(super) enum XmlChild {
    Element(XmlElement),
    Text(String),
}

impl XmlElement {
    pub fn has_local_name(&self, name: &str) -> bool {
        self.local_name == name
    }

    pub fn attr(&self, key: &str) -> &str {
        self.attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .or_else(|| {
                self.attrs.iter().find(|(k, _)| {
                    k.rsplit_once(':')
                        .is_some_and(|(_, local)| local.eq_ignore_ascii_case(key))
                })
            })
            .map(|(_, v)| v.trim())
            .unwrap_or("")
    }

    pub fn xml_base(&self) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == "xml:base")
            .map(|(_, v)| v.trim())
            .filter(|v| !v.is_empty())
    }

    pub fn child_elements(&self) -> impl Iterator<Item = &XmlElement> {
        self.children.iter().filter_map(|c| match c {
            XmlChild::Element(el) => Some(el),
            XmlChild::Text(_) => None,
        })
    }

    pub fn text_content(&self) -> String {
        let mut out = String::new();
        self.collect_text(&mut out);
        out
    }

    fn collect_text(&self, out: &mut String) {
        for child in &self.children {
            match child {
                XmlChild::Text(t) => out.push_str(t),
                XmlChild::Element(el) => el.collect_text(out),
            }
        }
    }

    pub fn child_text(&self, names: &[&str]) -> String {
        for name in names {
            if let Some(el) = self
                .child_elements()
                .find(|c| c.local_name.eq_ignore_ascii_case(name))
            {
                let value = el.text_content();
                if !value.trim().is_empty() {
                    return value.trim().to_owned();
                }
            }
        }
        String::new()
    }
}

pub(super) fn parse(input: &str) -> R<XmlDocument> {
    let mut parser = Parser::new(input);
    parser.skip_prolog()?;
    let root = parser.parse_element(0)?;
    parser.skip_misc()?;
    if !parser.is_eof() {
        return Err("Invalid XML: unexpected trailing content".into());
    }
    Ok(XmlDocument { root })
}

struct Parser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        let src = input.strip_prefix('\u{feff}').unwrap_or(input);
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn peek(&self) -> Option<char> {
        self.rest().chars().next()
    }

    fn starts_with(&self, needle: &str) -> bool {
        self.rest().starts_with(needle)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.peek() {
            if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn skip_prolog(&mut self) -> R<()> {
        loop {
            self.skip_ws();
            if self.starts_with("<?") {
                self.skip_pi()?;
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else if self.starts_with("<!DOCTYPE") {
                self.skip_doctype()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_misc(&mut self) -> R<()> {
        loop {
            self.skip_ws();
            if self.starts_with("<?") {
                self.skip_pi()?;
            } else if self.starts_with("<!--") {
                self.skip_comment()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn skip_pi(&mut self) -> R<()> {
        self.pos += 2;
        let end = self
            .rest()
            .find("?>")
            .ok_or("Invalid XML: unterminated processing instruction")?;
        self.pos += end + 2;
        Ok(())
    }

    fn skip_comment(&mut self) -> R<()> {
        self.pos += 4;
        let end = self
            .rest()
            .find("-->")
            .ok_or("Invalid XML: unterminated comment")?;
        if self.rest()[..end].contains("--") {
            return Err("Invalid XML: '--' inside comment".into());
        }
        self.pos += end + 3;
        Ok(())
    }

    fn skip_doctype(&mut self) -> R<()> {
        self.pos += "<!DOCTYPE".len();
        let mut depth = 1usize;
        let mut quote: Option<u8> = None;
        let bytes = self.src.as_bytes();
        while self.pos < bytes.len() && depth > 0 {
            let b = bytes[self.pos];
            self.pos += 1;
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
            } else {
                match b {
                    b'"' | b'\'' => quote = Some(b),
                    b'<' => depth += 1,
                    b'>' => depth -= 1,
                    _ => {}
                }
            }
        }
        if depth != 0 {
            return Err("Invalid XML: unterminated DOCTYPE".into());
        }
        Ok(())
    }

    fn parse_name(&mut self) -> R<&'a str> {
        let start = self.pos;
        let mut first = true;
        while let Some(ch) = self.peek() {
            let ok = if first {
                ch.is_alphabetic() || matches!(ch, '_' | ':')
            } else {
                ch.is_alphanumeric() || matches!(ch, '_' | '-' | '.' | ':')
            };
            if ok {
                first = false;
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err("Invalid XML: expected name".into());
        }
        Ok(&self.src[start..self.pos])
    }

    fn parse_element(&mut self, depth: usize) -> R<XmlElement> {
        if depth > MAX_XML_DEPTH {
            return Err("Invalid XML: nesting depth exceeded".into());
        }
        if !self.starts_with("<") || self.starts_with("</") || self.starts_with("<!") {
            return Err("Invalid XML: expected opening tag".into());
        }
        self.pos += 1;
        let full_name = self.parse_name()?.to_owned();
        let local_name = full_name
            .rsplit_once(':')
            .map_or(full_name.as_str(), |(_, local)| local)
            .to_owned();
        let mut attrs: Vec<(String, String)> = Vec::new();
        let self_closing = loop {
            let before_ws = self.pos;
            self.skip_ws();
            if self.starts_with("/>") {
                self.pos += 2;
                break true;
            }
            if self.starts_with(">") {
                self.pos += 1;
                break false;
            }
            if self.pos == before_ws {
                return Err("Invalid XML: missing whitespace before attribute".into());
            }
            let key = self.parse_name()?.to_owned();
            self.skip_ws();
            if !self.starts_with("=") {
                return Err(format!("Invalid XML: expected '=' after attribute {key}"));
            }
            self.pos += 1;
            self.skip_ws();
            let quote = match self.peek() {
                Some('"') => '"',
                Some('\'') => '\'',
                _ => return Err(format!("Invalid XML: expected quoted value for {key}")),
            };
            self.pos += 1;
            let val_start = self.pos;
            let rel_end = self
                .rest()
                .find(quote)
                .ok_or_else(|| format!("Invalid XML: unterminated attribute {key}"))?;
            let raw_val = &self.src[val_start..val_start + rel_end];
            if raw_val.contains('<') {
                return Err("Invalid XML: '<' in attribute value".into());
            }
            self.pos = val_start + rel_end + 1;
            if attrs.iter().any(|(existing, _)| existing == &key) {
                return Err(format!("Invalid XML: duplicate attribute {key}"));
            }
            attrs.push((key, unescape_entities(raw_val)?));
        };

        let mut children = Vec::new();
        if !self_closing {
            loop {
                if self.is_eof() {
                    return Err(format!("Invalid XML: unclosed tag <{full_name}>"));
                }
                if self.starts_with("</") {
                    self.pos += 2;
                    let close_name = self.parse_name()?;
                    self.skip_ws();
                    if !self.starts_with(">") {
                        return Err("Invalid XML: expected '>' in closing tag".into());
                    }
                    self.pos += 1;
                    if close_name != full_name {
                        return Err(format!(
                            "Invalid XML: mismatched closing tag </{close_name}> for <{full_name}>"
                        ));
                    }
                    break;
                }
                if self.starts_with("<![CDATA[") {
                    self.pos += 9;
                    let end = self
                        .rest()
                        .find("]]>")
                        .ok_or("Invalid XML: unterminated CDATA section")?;
                    children.push(XmlChild::Text(self.rest()[..end].to_owned()));
                    self.pos += end + 3;
                } else if self.starts_with("<!--") {
                    self.skip_comment()?;
                } else if self.starts_with("<?") {
                    self.skip_pi()?;
                } else if self.starts_with("<") {
                    children.push(XmlChild::Element(self.parse_element(depth + 1)?));
                } else {
                    let end = self.rest().find('<').unwrap_or(self.rest().len());
                    let raw = &self.rest()[..end];
                    if raw.contains("]]>") {
                        return Err("Invalid XML: unexpected ']]>' in text".into());
                    }
                    self.pos += end;
                    children.push(XmlChild::Text(unescape_entities(raw)?));
                }
            }
        }
        Ok(XmlElement {
            local_name,
            attrs,
            children,
        })
    }
}

fn unescape_entities(raw: &str) -> R<String> {
    if !raw.contains('&') {
        return Ok(raw.to_owned());
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        let Some(semi) = after.find(';') else {
            return Err("Invalid XML: unterminated entity reference".into());
        };
        let entity = &after[..semi];
        match entity {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                let code = u32::from_str_radix(&entity[2..], 16)
                    .map_err(|_| format!("Invalid XML: bad hex entity &{entity};"))?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| format!("Invalid XML: invalid scalar &{entity};"))?;
                out.push(ch);
            }
            _ if entity.starts_with('#') => {
                let code = entity[1..]
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid XML: bad decimal entity &{entity};"))?;
                let ch = char::from_u32(code)
                    .ok_or_else(|| format!("Invalid XML: invalid scalar &{entity};"))?;
                out.push(ch);
            }
            _ => return Err(format!("Invalid XML: unknown entity &{entity};")),
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}
