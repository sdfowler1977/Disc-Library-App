//! Live mutable DOM arena, CSS selector matching, and Document serialization.

use std::collections::BTreeMap;

use super::canvas::Canvas2dContext;
use crate::web_page::{parse_html, Document, Element, Node, Picture};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct NodeId(pub usize);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum DomKind {
    Document,
    DocumentFragment,
    Element(String),
    Text(String),
}

pub(crate) struct DomNode {
    pub kind: DomKind,
    pub parent: Option<NodeId>,
    pub children: Vec<NodeId>,
    pub attributes: Vec<(String, String)>,
    pub canvas: Option<Canvas2dContext>,
}

pub(crate) struct DomArena {
    pub nodes: Vec<DomNode>,
    pub root: NodeId,
    pub document_title_override: Option<String>,
}

impl DomArena {
    pub fn from_document(doc: &Document) -> Self {
        let mut arena = Self {
            nodes: Vec::new(),
            root: NodeId(0),
            document_title_override: if doc.title.is_empty() {
                None
            } else {
                Some(doc.title.clone())
            },
        };
        let root_id = arena.import_element(&doc.root, None, true);
        arena.root = root_id;
        arena
    }

    fn import_element(&mut self, el: &Element, parent: Option<NodeId>, is_root: bool) -> NodeId {
        let id = NodeId(self.nodes.len());
        let kind = if is_root && el.name == "#document" {
            DomKind::Document
        } else {
            DomKind::Element(el.name.clone())
        };
        self.nodes.push(DomNode {
            kind,
            parent,
            children: Vec::new(),
            attributes: el.attributes.clone(),
            canvas: None,
        });
        let mut child_ids = Vec::with_capacity(el.children.len());
        for child in &el.children {
            match child {
                Node::Element(child_el) => {
                    let cid = self.import_element(child_el, Some(id), false);
                    child_ids.push(cid);
                }
                Node::Text(text) => {
                    let cid = self.create_text(text.clone());
                    self.nodes[cid.0].parent = Some(id);
                    child_ids.push(cid);
                }
            }
        }
        self.nodes[id.0].children = child_ids;
        id
    }

    pub fn create_element(&mut self, tag: &str) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DomNode {
            kind: DomKind::Element(tag.to_ascii_lowercase()),
            parent: None,
            children: Vec::new(),
            attributes: Vec::new(),
            canvas: None,
        });
        id
    }

    pub fn create_text(&mut self, text: String) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DomNode {
            kind: DomKind::Text(text),
            parent: None,
            children: Vec::new(),
            attributes: Vec::new(),
            canvas: None,
        });
        id
    }

    pub fn create_fragment(&mut self) -> NodeId {
        let id = NodeId(self.nodes.len());
        self.nodes.push(DomNode {
            kind: DomKind::DocumentFragment,
            parent: None,
            children: Vec::new(),
            attributes: Vec::new(),
            canvas: None,
        });
        id
    }

    pub fn tag_name(&self, id: NodeId) -> Option<&str> {
        match &self.nodes.get(id.0)?.kind {
            DomKind::Element(name) => Some(name.as_str()),
            _ => None,
        }
    }

    pub fn is_element(&self, id: NodeId) -> bool {
        matches!(
            self.nodes.get(id.0).map(|n| &n.kind),
            Some(DomKind::Element(_))
        )
    }

    pub fn get_attribute(&self, id: NodeId, name: &str) -> Option<String> {
        let key = name.to_ascii_lowercase();
        self.nodes
            .get(id.0)?
            .attributes
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v.clone())
    }

    pub fn has_attribute(&self, id: NodeId, name: &str) -> bool {
        let key = name.to_ascii_lowercase();
        self.nodes
            .get(id.0)
            .is_some_and(|n| n.attributes.iter().any(|(k, _)| *k == key))
    }

    pub fn set_attribute(&mut self, id: NodeId, name: &str, value: String) {
        let key = name.to_ascii_lowercase();
        let Some(node) = self.nodes.get_mut(id.0) else {
            return;
        };
        if let Some((_, existing)) = node.attributes.iter_mut().find(|(k, _)| *k == key) {
            *existing = value;
        } else {
            node.attributes.push((key, value));
        }
    }

    pub fn remove_attribute(&mut self, id: NodeId, name: &str) {
        let key = name.to_ascii_lowercase();
        if let Some(node) = self.nodes.get_mut(id.0) {
            node.attributes.retain(|(k, _)| *k != key);
        }
    }

    pub fn detach(&mut self, child: NodeId) {
        if let Some(old_parent) = self.nodes.get_mut(child.0).and_then(|n| n.parent.take()) {
            if let Some(parent_node) = self.nodes.get_mut(old_parent.0) {
                parent_node.children.retain(|&c| c != child);
            }
        }
    }

    pub fn contains(&self, ancestor: NodeId, mut candidate: NodeId) -> bool {
        if ancestor == candidate {
            return true;
        }
        let mut guard = 0usize;
        while let Some(parent) = self.nodes.get(candidate.0).and_then(|n| n.parent) {
            if parent == ancestor {
                return true;
            }
            candidate = parent;
            guard += 1;
            if guard > self.nodes.len() {
                break;
            }
        }
        false
    }

    pub fn append_child(&mut self, parent: NodeId, child: NodeId) -> NodeId {
        if parent == child || self.contains(child, parent) {
            return child;
        }
        if matches!(
            self.nodes.get(child.0).map(|n| &n.kind),
            Some(DomKind::DocumentFragment)
        ) {
            let moved = std::mem::take(&mut self.nodes[child.0].children);
            for item in moved {
                self.nodes[item.0].parent = Some(parent);
                self.nodes[parent.0].children.push(item);
            }
            return child;
        }
        self.detach(child);
        self.nodes[child.0].parent = Some(parent);
        self.nodes[parent.0].children.push(child);
        child
    }

    pub fn insert_before(
        &mut self,
        parent: NodeId,
        new_child: NodeId,
        ref_child: Option<NodeId>,
    ) -> NodeId {
        let Some(ref_id) = ref_child else {
            return self.append_child(parent, new_child);
        };
        if parent == new_child || self.contains(new_child, parent) {
            return new_child;
        }
        let Some(pos) = self.nodes[parent.0]
            .children
            .iter()
            .position(|&c| c == ref_id)
        else {
            return self.append_child(parent, new_child);
        };
        if matches!(
            self.nodes.get(new_child.0).map(|n| &n.kind),
            Some(DomKind::DocumentFragment)
        ) {
            let moved = std::mem::take(&mut self.nodes[new_child.0].children);
            for (offset, item) in moved.into_iter().enumerate() {
                self.nodes[item.0].parent = Some(parent);
                self.nodes[parent.0].children.insert(pos + offset, item);
            }
            return new_child;
        }
        self.detach(new_child);
        let insert_pos = self.nodes[parent.0]
            .children
            .iter()
            .position(|&c| c == ref_id)
            .unwrap_or(self.nodes[parent.0].children.len());
        self.nodes[new_child.0].parent = Some(parent);
        self.nodes[parent.0].children.insert(insert_pos, new_child);
        new_child
    }

    pub fn remove_child(&mut self, parent: NodeId, child: NodeId) -> NodeId {
        if self.nodes.get(child.0).and_then(|n| n.parent) == Some(parent) {
            self.detach(child);
        }
        child
    }

    pub fn replace_child(
        &mut self,
        parent: NodeId,
        new_child: NodeId,
        old_child: NodeId,
    ) -> NodeId {
        self.insert_before(parent, new_child, Some(old_child));
        self.remove_child(parent, old_child);
        old_child
    }

    pub fn clone_node(&mut self, id: NodeId, deep: bool) -> NodeId {
        let (kind, attrs, children) = {
            let node = &self.nodes[id.0];
            (
                node.kind.clone(),
                node.attributes.clone(),
                node.children.clone(),
            )
        };
        let new_id = NodeId(self.nodes.len());
        self.nodes.push(DomNode {
            kind,
            parent: None,
            children: Vec::new(),
            attributes: attrs,
            canvas: None,
        });
        if deep {
            for cid in children {
                let cloned = self.clone_node(cid, true);
                self.append_child(new_id, cloned);
            }
        }
        new_id
    }

    pub fn element_children(&self, id: NodeId) -> Vec<NodeId> {
        self.nodes
            .get(id.0)
            .map(|n| {
                n.children
                    .iter()
                    .copied()
                    .filter(|&c| self.is_element(c))
                    .collect()
            })
            .unwrap_or_default()
    }

    pub fn text_content(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.collect_text(id, &mut out);
        out
    }

    fn collect_text(&self, id: NodeId, out: &mut String) {
        let Some(node) = self.nodes.get(id.0) else {
            return;
        };
        match &node.kind {
            DomKind::Text(t) => out.push_str(t),
            _ => {
                for &c in &node.children {
                    self.collect_text(c, out);
                }
            }
        }
    }

    pub fn set_text_content(&mut self, id: NodeId, text: String) {
        if let Some(DomKind::Text(existing)) = self.nodes.get_mut(id.0).map(|n| &mut n.kind) {
            *existing = text;
            return;
        }
        let old_children = std::mem::take(&mut self.nodes[id.0].children);
        for c in old_children {
            self.nodes[c.0].parent = None;
        }
        if !text.is_empty() {
            let tid = self.create_text(text);
            self.nodes[tid.0].parent = Some(id);
            self.nodes[id.0].children.push(tid);
        }
    }

    pub fn parse_fragment_into(&mut self, html: &str) -> Vec<NodeId> {
        let parsed = parse_html(html);
        let mut out = Vec::new();
        for child in &parsed.root.children {
            match child {
                Node::Element(el) => {
                    let cid = self.import_element(el, None, false);
                    out.push(cid);
                }
                Node::Text(t) => {
                    out.push(self.create_text(t.clone()));
                }
            }
        }
        out
    }

    pub fn set_inner_html(&mut self, id: NodeId, html: &str) {
        let old_children = std::mem::take(&mut self.nodes[id.0].children);
        for c in old_children {
            self.nodes[c.0].parent = None;
        }
        let new_nodes = self.parse_fragment_into(html);
        for cid in new_nodes {
            self.append_child(id, cid);
        }
    }

    pub fn insert_adjacent_html(&mut self, id: NodeId, position: &str, html: &str) {
        let frag = self.parse_fragment_into(html);
        match position.to_ascii_lowercase().as_str() {
            "beforebegin" => {
                if let Some(parent) = self.nodes[id.0].parent {
                    for cid in frag {
                        self.insert_before(parent, cid, Some(id));
                    }
                }
            }
            "afterbegin" => {
                let first = self.nodes[id.0].children.first().copied();
                for cid in frag {
                    self.insert_before(id, cid, first);
                }
            }
            "beforeend" => {
                for cid in frag {
                    self.append_child(id, cid);
                }
            }
            "afterend" => {
                if let Some(parent) = self.nodes[id.0].parent {
                    let next = self.next_sibling(id);
                    for cid in frag {
                        self.insert_before(parent, cid, next);
                    }
                }
            }
            _ => {}
        }
    }

    pub fn inner_html(&self, id: NodeId) -> String {
        let mut out = String::new();
        if let Some(node) = self.nodes.get(id.0) {
            for &c in &node.children {
                self.serialize_node(c, &mut out);
            }
        }
        out
    }

    pub fn outer_html(&self, id: NodeId) -> String {
        let mut out = String::new();
        self.serialize_node(id, &mut out);
        out
    }

    fn serialize_node(&self, id: NodeId, out: &mut String) {
        let Some(node) = self.nodes.get(id.0) else {
            return;
        };
        match &node.kind {
            DomKind::Text(t) => out.push_str(t),
            DomKind::Element(tag) => {
                out.push('<');
                out.push_str(tag);
                for (k, v) in &node.attributes {
                    out.push(' ');
                    out.push_str(k);
                    out.push_str("=\"");
                    out.push_str(&v.replace('&', "&amp;").replace('"', "&quot;"));
                    out.push('"');
                }
                out.push('>');
                if !matches!(
                    tag.as_str(),
                    "area"
                        | "base"
                        | "br"
                        | "col"
                        | "embed"
                        | "hr"
                        | "img"
                        | "input"
                        | "link"
                        | "meta"
                        | "param"
                        | "source"
                        | "track"
                        | "wbr"
                ) {
                    for &c in &node.children {
                        self.serialize_node(c, out);
                    }
                    out.push_str("</");
                    out.push_str(tag);
                    out.push('>');
                }
            }
            DomKind::Document | DomKind::DocumentFragment => {
                for &c in &node.children {
                    self.serialize_node(c, out);
                }
            }
        }
    }

    pub fn next_sibling(&self, id: NodeId) -> Option<NodeId> {
        let parent = self.nodes.get(id.0)?.parent?;
        let siblings = &self.nodes[parent.0].children;
        let idx = siblings.iter().position(|&c| c == id)?;
        siblings.get(idx + 1).copied()
    }

    pub fn previous_sibling(&self, id: NodeId) -> Option<NodeId> {
        let parent = self.nodes.get(id.0)?.parent?;
        let siblings = &self.nodes[parent.0].children;
        let idx = siblings.iter().position(|&c| c == id)?;
        if idx == 0 {
            None
        } else {
            siblings.get(idx - 1).copied()
        }
    }

    pub fn next_element_sibling(&self, id: NodeId) -> Option<NodeId> {
        let mut cur = self.next_sibling(id);
        while let Some(nid) = cur {
            if self.is_element(nid) {
                return Some(nid);
            }
            cur = self.next_sibling(nid);
        }
        None
    }

    pub fn previous_element_sibling(&self, id: NodeId) -> Option<NodeId> {
        let mut cur = self.previous_sibling(id);
        while let Some(nid) = cur {
            if self.is_element(nid) {
                return Some(nid);
            }
            cur = self.previous_sibling(nid);
        }
        None
    }

    pub fn find_first_tag(&self, root: NodeId, tag: &str) -> Option<NodeId> {
        let want = tag.to_ascii_lowercase();
        for nid in self.descendants_elements(root, true) {
            if self.tag_name(nid) == Some(want.as_str()) {
                return Some(nid);
            }
        }
        None
    }

    pub fn descendants_elements(&self, root: NodeId, include_self: bool) -> Vec<NodeId> {
        let mut out = Vec::new();
        self.walk_elements(root, include_self, &mut out);
        out
    }

    fn walk_elements(&self, id: NodeId, include_self: bool, out: &mut Vec<NodeId>) {
        if include_self && self.is_element(id) {
            out.push(id);
        }
        if let Some(node) = self.nodes.get(id.0) {
            for &c in &node.children {
                self.walk_elements(c, true, out);
            }
        }
    }

    pub fn get_element_by_id(&self, id_str: &str) -> Option<NodeId> {
        for nid in self.descendants_elements(self.root, false) {
            if self.get_attribute(nid, "id").as_deref() == Some(id_str) {
                return Some(nid);
            }
        }
        None
    }

    pub fn get_elements_by_tag_name(&self, root: NodeId, tag: &str) -> Vec<NodeId> {
        let want = tag.to_ascii_lowercase();
        let all = want == "*";
        self.descendants_elements(root, false)
            .into_iter()
            .filter(|&nid| all || self.tag_name(nid) == Some(want.as_str()))
            .collect()
    }

    pub fn get_elements_by_class_name(&self, root: NodeId, classes: &str) -> Vec<NodeId> {
        let wanted: Vec<&str> = classes.split_whitespace().collect();
        if wanted.is_empty() {
            return Vec::new();
        }
        self.descendants_elements(root, false)
            .into_iter()
            .filter(|&nid| {
                let attr = self.get_attribute(nid, "class").unwrap_or_default();
                let held: Vec<&str> = attr.split_whitespace().collect();
                wanted.iter().all(|w| held.contains(w))
            })
            .collect()
    }

    pub fn query_selector_all(&self, root: NodeId, selector_list: &str) -> Vec<NodeId> {
        let selectors = split_selector_list(selector_list);
        if selectors.is_empty() {
            return Vec::new();
        }
        let mut matches = Vec::new();
        for nid in self.descendants_elements(root, false) {
            if selectors
                .iter()
                .any(|sel| self.matches_single_selector(nid, sel))
            {
                matches.push(nid);
            }
        }
        matches
    }

    pub fn query_selector(&self, root: NodeId, selector_list: &str) -> Option<NodeId> {
        let selectors = split_selector_list(selector_list);
        if selectors.is_empty() {
            return None;
        }
        for nid in self.descendants_elements(root, false) {
            if selectors
                .iter()
                .any(|sel| self.matches_single_selector(nid, sel))
            {
                return Some(nid);
            }
        }
        None
    }

    pub fn matches_selector(&self, id: NodeId, selector_list: &str) -> bool {
        let selectors = split_selector_list(selector_list);
        selectors
            .iter()
            .any(|sel| self.matches_single_selector(id, sel))
    }

    pub fn closest(&self, id: NodeId, selector_list: &str) -> Option<NodeId> {
        let mut cur = Some(id);
        while let Some(nid) = cur {
            if self.is_element(nid) && self.matches_selector(nid, selector_list) {
                return Some(nid);
            }
            cur = self.nodes.get(nid.0).and_then(|n| n.parent);
        }
        None
    }

    fn matches_single_selector(&self, id: NodeId, selector: &str) -> bool {
        let parts = parse_dom_selector_chain(selector);
        if parts.is_empty() {
            return false;
        }
        self.matches_chain(id, &parts, parts.len() - 1)
    }

    fn matches_chain(&self, id: NodeId, parts: &[(char, String)], idx: usize) -> bool {
        if !self.matches_compound(id, &parts[idx].1) {
            return false;
        }
        if idx == 0 {
            return true;
        }
        let combinator = parts[idx].0;
        match combinator {
            '>' => {
                if let Some(parent) = self.nodes.get(id.0).and_then(|n| n.parent) {
                    if self.is_element(parent) {
                        return self.matches_chain(parent, parts, idx - 1);
                    }
                }
                false
            }
            '+' => {
                if let Some(prev) = self.previous_element_sibling(id) {
                    return self.matches_chain(prev, parts, idx - 1);
                }
                false
            }
            '~' => {
                let mut prev = self.previous_element_sibling(id);
                while let Some(pid) = prev {
                    if self.matches_chain(pid, parts, idx - 1) {
                        return true;
                    }
                    prev = self.previous_element_sibling(pid);
                }
                false
            }
            _ => {
                // Descendant combinator (' ')
                let mut cur = self.nodes.get(id.0).and_then(|n| n.parent);
                while let Some(anc) = cur {
                    if self.is_element(anc) && self.matches_chain(anc, parts, idx - 1) {
                        return true;
                    }
                    cur = self.nodes.get(anc.0).and_then(|n| n.parent);
                }
                false
            }
        }
    }

    fn matches_compound(&self, id: NodeId, compound: &str) -> bool {
        let Some(tag_actual) = self.tag_name(id) else {
            return false;
        };
        let chars: Vec<char> = compound.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            match chars[i] {
                '*' => {
                    i += 1;
                }
                '#' => {
                    i += 1;
                    let start = i;
                    while i < chars.len() && !matches!(chars[i], '.' | '#' | '[' | ':') {
                        i += 1;
                    }
                    let want: String = chars[start..i].iter().collect();
                    if self.get_attribute(id, "id").as_deref() != Some(want.as_str()) {
                        return false;
                    }
                }
                '.' => {
                    i += 1;
                    let start = i;
                    while i < chars.len() && !matches!(chars[i], '.' | '#' | '[' | ':') {
                        i += 1;
                    }
                    let want: String = chars[start..i].iter().collect();
                    let held = self.get_attribute(id, "class").unwrap_or_default();
                    if !held.split_whitespace().any(|c| c == want) {
                        return false;
                    }
                }
                '[' => {
                    i += 1;
                    let start = i;
                    while i < chars.len() && chars[i] != ']' {
                        i += 1;
                    }
                    let inner: String = chars[start..i].iter().collect();
                    if i < chars.len() {
                        i += 1;
                    }
                    if !self.matches_attr_selector(id, inner.trim()) {
                        return false;
                    }
                }
                ':' => {
                    i += 1;
                    if chars.get(i) == Some(&':') {
                        i += 1;
                    }
                    let start = i;
                    while i < chars.len() && !matches!(chars[i], '.' | '#' | '[' | ':' | '(') {
                        i += 1;
                    }
                    let pseudo: String = chars[start..i].iter().collect();
                    let mut arg = None;
                    if chars.get(i) == Some(&'(') {
                        i += 1;
                        let astart = i;
                        let mut depth = 1usize;
                        while i < chars.len() && depth > 0 {
                            if chars[i] == '(' {
                                depth += 1;
                            } else if chars[i] == ')' {
                                depth -= 1;
                                if depth == 0 {
                                    break;
                                }
                            }
                            i += 1;
                        }
                        arg = Some(chars[astart..i].iter().collect::<String>());
                        if i < chars.len() {
                            i += 1;
                        }
                    }
                    if !self.matches_pseudo(id, &pseudo.to_ascii_lowercase(), arg.as_deref()) {
                        return false;
                    }
                }
                _ => {
                    let start = i;
                    while i < chars.len() && !matches!(chars[i], '.' | '#' | '[' | ':') {
                        i += 1;
                    }
                    let want: String = chars[start..i].iter().collect();
                    if tag_actual != want.to_ascii_lowercase() {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn matches_attr_selector(&self, id: NodeId, spec: &str) -> bool {
        for (op, split_token) in [
            ("^=", "^="),
            ("$=", "$="),
            ("*=", "*="),
            ("~=", "~="),
            ("|=", "|="),
            ("=", "="),
        ] {
            if let Some((attr, raw_val)) = spec.split_once(split_token) {
                let attr = attr.trim();
                let val = raw_val.trim().trim_matches('"').trim_matches('\'');
                let Some(actual) = self.get_attribute(id, attr) else {
                    return false;
                };
                return match op {
                    "=" => actual == val,
                    "^=" => !val.is_empty() && actual.starts_with(val),
                    "$=" => !val.is_empty() && actual.ends_with(val),
                    "*=" => !val.is_empty() && actual.contains(val),
                    "~=" => actual.split_whitespace().any(|w| w == val),
                    "|=" => actual == val || actual.starts_with(&format!("{val}-")),
                    _ => false,
                };
            }
        }
        self.has_attribute(id, spec)
    }

    fn matches_pseudo(&self, id: NodeId, pseudo: &str, arg: Option<&str>) -> bool {
        match pseudo {
            "root" => self.tag_name(id) == Some("html"),
            "empty" => self.nodes[id.0].children.is_empty(),
            "first-child" => self.previous_element_sibling(id).is_none(),
            "last-child" => self.next_element_sibling(id).is_none(),
            "not" => {
                if let Some(inner) = arg {
                    !self.matches_selector(id, inner)
                } else {
                    false
                }
            }
            "nth-child" => {
                let Some(parent) = self.nodes[id.0].parent else {
                    return false;
                };
                let elems = self.element_children(parent);
                let Some(pos) = elems.iter().position(|&c| c == id) else {
                    return false;
                };
                let one_based = (pos + 1) as i64;
                let expr = arg.unwrap_or("").trim().to_ascii_lowercase();
                if expr == "odd" {
                    return one_based % 2 == 1;
                }
                if expr == "even" {
                    return one_based % 2 == 0;
                }
                if let Ok(n) = expr.parse::<i64>() {
                    return one_based == n;
                }
                if let Some((a_str, b_str)) = expr.split_once('n') {
                    let a_clean = a_str.replace(' ', "");
                    let a = match a_clean.as_str() {
                        "" | "+" => 1i64,
                        "-" => -1i64,
                        other => other.parse::<i64>().unwrap_or(0),
                    };
                    let b_clean = b_str.replace(' ', "");
                    let b = if b_clean.is_empty() {
                        0
                    } else {
                        b_clean.parse::<i64>().unwrap_or(0)
                    };
                    if a == 0 {
                        return one_based == b;
                    }
                    let diff = one_based - b;
                    return diff % a == 0 && diff / a >= 0;
                }
                false
            }
            _ => false,
        }
    }

    // --- Inline style attribute helpers ---

    pub fn style_map(&self, id: NodeId) -> Vec<(String, String)> {
        let raw = self.get_attribute(id, "style").unwrap_or_default();
        parse_inline_decls(&raw)
    }

    pub fn set_style_property(&mut self, id: NodeId, prop: &str, value: &str) {
        let kebab = camel_to_kebab(prop);
        let mut entries = self.style_map(id);
        let trimmed = value.trim();
        if trimmed.is_empty() {
            entries.retain(|(k, _)| *k != kebab);
        } else if let Some((_, v)) = entries.iter_mut().find(|(k, _)| *k == kebab) {
            *v = trimmed.to_string();
        } else {
            entries.push((kebab, trimmed.to_string()));
        }
        let serialized = entries
            .into_iter()
            .map(|(k, v)| format!("{k}: {v}"))
            .collect::<Vec<_>>()
            .join("; ");
        if serialized.is_empty() {
            self.remove_attribute(id, "style");
        } else {
            self.set_attribute(id, "style", serialized);
        }
    }

    pub fn get_style_property(&self, id: NodeId, prop: &str) -> String {
        let kebab = camel_to_kebab(prop);
        self.style_map(id)
            .into_iter()
            .rev()
            .find(|(k, _)| *k == kebab)
            .map(|(_, v)| v)
            .unwrap_or_default()
    }

    pub fn ensure_canvas_2d(&mut self, id: NodeId) -> bool {
        if self.tag_name(id) != Some("canvas") {
            return false;
        }
        if self.nodes[id.0].canvas.is_none() {
            let w = self
                .get_attribute(id, "width")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<u32>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(300);
            let h = self
                .get_attribute(id, "height")
                .and_then(|v| v.trim().trim_end_matches("px").parse::<u32>().ok())
                .filter(|&v| v > 0)
                .unwrap_or(150);
            self.nodes[id.0].canvas = Some(Canvas2dContext::new(w, h));
        }
        true
    }

    /// Rebuild `Document` from the mutated DOM arena and collect any rendered
    /// Canvas2D pictures keyed by element path from `document.root`.
    pub fn to_document(
        &self,
        original_unknown: &[String],
    ) -> (Document, Vec<(Vec<usize>, Picture)>) {
        let mut stylesheets = Vec::new();
        let mut stylesheet_hrefs = Vec::new();
        let mut scripts = 0usize;
        let mut dom_title = String::new();
        let mut canvas_draws = Vec::new();

        let mut path = Vec::new();
        let root = self.export_element(
            self.root,
            &mut path,
            &mut stylesheets,
            &mut stylesheet_hrefs,
            &mut scripts,
            &mut dom_title,
            &mut canvas_draws,
        );

        let title = self
            .document_title_override
            .clone()
            .unwrap_or_else(|| dom_title.trim().to_string());

        let doc = Document {
            root,
            title,
            stylesheets,
            stylesheet_hrefs,
            scripts,
            unknown_elements: original_unknown.to_vec(),
        };
        (doc, canvas_draws)
    }

    #[allow(clippy::too_many_arguments)]
    fn export_element(
        &self,
        id: NodeId,
        path: &mut Vec<usize>,
        stylesheets: &mut Vec<String>,
        stylesheet_hrefs: &mut Vec<String>,
        scripts: &mut usize,
        dom_title: &mut String,
        canvas_draws: &mut Vec<(Vec<usize>, Picture)>,
    ) -> Element {
        let node = &self.nodes[id.0];
        let name = match &node.kind {
            DomKind::Document => "#document".to_string(),
            DomKind::Element(tag) => tag.clone(),
            _ => "div".to_string(),
        };
        if name == "script" {
            *scripts += 1;
        }
        if name == "style" {
            let css = self.text_content(id);
            if !css.trim().is_empty() {
                stylesheets.push(css);
            }
        }
        if name == "title" {
            let t = self.text_content(id);
            if !t.trim().is_empty() {
                *dom_title = t;
            }
        }
        if name == "link" {
            let rel = self
                .get_attribute(id, "rel")
                .unwrap_or_default()
                .to_ascii_lowercase();
            if rel.contains("stylesheet") {
                if let Some(href) = self.get_attribute(id, "href") {
                    if !href.trim().is_empty() {
                        stylesheet_hrefs.push(href);
                    }
                }
            }
        }
        if let Some(ctx) = node.canvas.as_ref() {
            if let Some(pic) = ctx.to_picture() {
                canvas_draws.push((path.clone(), pic));
            }
        }
        let mut children = Vec::with_capacity(node.children.len());
        for (child_idx, &cid) in node.children.iter().enumerate() {
            match &self.nodes[cid.0].kind {
                DomKind::Text(t) => children.push(Node::Text(t.clone())),
                DomKind::Element(_) => {
                    path.push(child_idx);
                    let child_el = self.export_element(
                        cid,
                        path,
                        stylesheets,
                        stylesheet_hrefs,
                        scripts,
                        dom_title,
                        canvas_draws,
                    );
                    path.pop();
                    children.push(Node::Element(child_el));
                }
                _ => {}
            }
        }
        Element {
            name,
            attributes: node.attributes.clone(),
            children,
        }
    }

    pub fn collect_inline_and_external_scripts(
        &self,
    ) -> Vec<(NodeId, Option<String>, String, bool)> {
        let mut out = Vec::new();
        for nid in self.descendants_elements(self.root, false) {
            if self.tag_name(nid) != Some("script") {
                continue;
            }
            let script_type = self
                .get_attribute(nid, "type")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            let runnable = script_type.is_empty()
                || matches!(
                    script_type.as_str(),
                    "text/javascript"
                        | "application/javascript"
                        | "text/ecmascript"
                        | "application/ecmascript"
                        | "module"
                );
            if !runnable {
                continue;
            }
            let src = self
                .get_attribute(nid, "src")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let body = self.text_content(nid);
            let defer = self.has_attribute(nid, "defer");
            out.push((nid, src, body, defer));
        }
        out
    }

    pub fn computed_style_map(
        &self,
        id: NodeId,
        rules_map: &BTreeMap<String, String>,
    ) -> BTreeMap<String, String> {
        let mut out = rules_map.clone();
        for (k, v) in self.style_map(id) {
            out.insert(k, v);
        }
        out
    }
}

pub(crate) fn camel_to_kebab(input: &str) -> String {
    if input.starts_with("--") {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len() + 4);
    for ch in input.chars() {
        if ch.is_ascii_uppercase() {
            out.push('-');
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    out
}

pub(crate) fn kebab_to_camel(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut upper_next = false;
    for ch in input.chars() {
        if ch == '-' {
            upper_next = true;
        } else if upper_next {
            out.push(ch.to_ascii_uppercase());
            upper_next = false;
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_inline_decls(raw: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in raw.split(';') {
        let part = part.trim();
        if part.is_empty() {
            continue;
        }
        if let Some((prop, val)) = part.split_once(':') {
            let prop = prop.trim();
            let key = if prop.starts_with("--") {
                prop.to_string()
            } else {
                prop.to_ascii_lowercase()
            };
            let val = val.trim().to_string();
            if !key.is_empty() && !val.is_empty() {
                if let Some((_, existing)) = out.iter_mut().find(|(k, _)| *k == key) {
                    *existing = val;
                } else {
                    out.push((key, val));
                }
            }
        }
    }
    out
}

fn split_selector_list(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut paren = 0usize;
    let mut bracket = 0usize;
    for ch in input.chars() {
        match ch {
            '(' => {
                paren += 1;
                cur.push(ch);
            }
            ')' => {
                paren = paren.saturating_sub(1);
                cur.push(ch);
            }
            '[' => {
                bracket += 1;
                cur.push(ch);
            }
            ']' => {
                bracket = bracket.saturating_sub(1);
                cur.push(ch);
            }
            ',' if paren == 0 && bracket == 0 => {
                let s = cur.trim();
                if !s.is_empty() {
                    out.push(s.to_string());
                }
                cur.clear();
            }
            _ => cur.push(ch),
        }
    }
    let s = cur.trim();
    if !s.is_empty() {
        out.push(s.to_string());
    }
    out
}

fn parse_dom_selector_chain(selector: &str) -> Vec<(char, String)> {
    let mut parts = Vec::new();
    let mut cur = String::new();
    let mut pending_comb = ' ';
    let mut paren = 0usize;
    let mut bracket = 0usize;
    for ch in selector.trim().chars() {
        match ch {
            '(' => {
                paren += 1;
                cur.push(ch);
            }
            ')' => {
                paren = paren.saturating_sub(1);
                cur.push(ch);
            }
            '[' => {
                bracket += 1;
                cur.push(ch);
            }
            ']' => {
                bracket = bracket.saturating_sub(1);
                cur.push(ch);
            }
            '>' | '+' | '~' if paren == 0 && bracket == 0 => {
                if !cur.trim().is_empty() {
                    parts.push((pending_comb, cur.trim().to_string()));
                    cur.clear();
                }
                pending_comb = ch;
            }
            c if c.is_whitespace() && paren == 0 && bracket == 0 => {
                if !cur.trim().is_empty() {
                    parts.push((pending_comb, cur.trim().to_string()));
                    cur.clear();
                    pending_comb = ' ';
                }
            }
            _ => cur.push(ch),
        }
    }
    if !cur.trim().is_empty() {
        parts.push((pending_comb, cur.trim().to_string()));
    }
    parts
}
