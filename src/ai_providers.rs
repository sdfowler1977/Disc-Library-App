//! Provider-agnostic selection of optional AI peers.
//!
//! The product treats AI as an optional set of peers, never as a product
//! feature with a built-in model. A peer is described by the wire shape it
//! speaks and the capabilities it offers. Its name, endpoint, credential and
//! model identifier all come from the user's configuration file, so a new
//! peer is a configuration change and never a code change. No provider,
//! model, vendor or company name is compiled into this module.
//!
//! Supported wire shapes: a static key HTTP service, an OAuth HTTP service, a
//! chat-completion HTTP service, a Model Context Protocol peer, an Agent
//! Client Protocol peer, an Agent-to-Agent peer and a node-graph workflow
//! service. Every shape speaks a versioned protocol, and the registry
//! negotiates the version both sides understand so one protocol revision
//! never becomes a lock-in point.
//!
//! The registry is optional. With no configuration file, or with the AI
//! switch turned off, every selection reports the AI door as closed and names
//! the reason. Nothing in this module sits on the path of a deterministic
//! workflow, so the product keeps running at full capability without AI.

use crate::disc::R;
use serde_json::{json, Value};
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    net::{TcpStream, ToSocketAddrs},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

static TEMP_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum accepted answer size from a peer.
const MAX_REPLY: usize = 16 * 1024 * 1024;
/// Peer answer deadline.
const PEER_TIMEOUT: Duration = Duration::from_secs(180);
/// Peer connection deadline.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// Capabilities a peer can offer. A capability is a product-side need; the
/// peer decides whether it can serve it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum Capability {
    Text,
    Vision,
    Plan,
    Critique,
    ToolUse,
    Image,
    Agent,
}

impl Capability {
    /// Every capability, in a fixed order, so reports are stable.
    pub const ALL: [Capability; 7] = [
        Capability::Text,
        Capability::Vision,
        Capability::Plan,
        Capability::Critique,
        Capability::ToolUse,
        Capability::Image,
        Capability::Agent,
    ];

    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "text" | "chat" => Self::Text,
            "vision" | "image-input" => Self::Vision,
            "plan" | "planning" => Self::Plan,
            "critique" | "critic" | "refine" => Self::Critique,
            "tool" | "tools" | "tool-use" => Self::ToolUse,
            "image" | "synthesis" => Self::Image,
            "agent" => Self::Agent,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Vision => "vision",
            Self::Plan => "plan",
            Self::Critique => "critique",
            Self::ToolUse => "tool",
            Self::Image => "image",
            Self::Agent => "agent",
        }
    }
}

/// The wire shape a peer speaks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProviderKind {
    /// HTTP service authenticated with a static key.
    ApiKey,
    /// HTTP service authenticated with a refreshed bearer token.
    OAuth,
    /// HTTP chat-completion service.
    Chat,
    /// Model Context Protocol peer.
    Mcp,
    /// Agent Client Protocol peer.
    Acp,
    /// Agent-to-Agent peer.
    A2a,
    /// Node-graph workflow service that renders images.
    Workflow,
}

impl ProviderKind {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s.trim().to_ascii_lowercase().as_str() {
            "api-key" | "api_key" | "apikey" | "key" => Self::ApiKey,
            "oauth" | "oauth2" => Self::OAuth,
            "chat" | "chat-completion" | "chat-completions" => Self::Chat,
            "mcp" => Self::Mcp,
            "acp" => Self::Acp,
            "a2a" => Self::A2a,
            "workflow" | "graph" => Self::Workflow,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ApiKey => "api-key",
            Self::OAuth => "oauth",
            Self::Chat => "chat",
            Self::Mcp => "mcp",
            Self::Acp => "acp",
            Self::A2a => "a2a",
            Self::Workflow => "workflow",
        }
    }

    /// Protocol versions this build understands for the shape.
    pub fn client_versions(self) -> &'static [&'static str] {
        match self {
            Self::ApiKey | Self::OAuth | Self::Chat => &["1"],
            Self::Mcp => &["2025-11-25", "2025-06-18", "2025-03-26"],
            Self::Acp => &["1"],
            Self::A2a => &["0.3", "0.2"],
            Self::Workflow => &["1"],
        }
    }

    /// Default request path for the shape over HTTP.
    pub fn default_path(self) -> &'static str {
        match self {
            Self::ApiKey | Self::OAuth => "/v1/generate",
            Self::Chat => "/v1/chat/completions",
            Self::Mcp => "/mcp",
            Self::Acp => "/acp",
            Self::A2a => "/a2a",
            Self::Workflow => "/prompt",
        }
    }

    /// Selection order between equally ranked peers of different shapes.
    fn rank(self) -> u8 {
        match self {
            Self::Chat => 0,
            Self::ApiKey => 1,
            Self::OAuth => 2,
            Self::Mcp => 3,
            Self::Acp => 4,
            Self::A2a => 5,
            Self::Workflow => 6,
        }
    }

    fn default_capabilities(self) -> Vec<Capability> {
        match self {
            Self::ApiKey | Self::OAuth | Self::Chat => vec![Capability::Text],
            Self::Mcp => vec![Capability::ToolUse],
            Self::Acp | Self::A2a => vec![Capability::Agent],
            Self::Workflow => vec![Capability::Image],
        }
    }
}

/// A credential. The value is never printed and is overwritten when dropped.
#[derive(Clone, PartialEq, Eq)]
pub struct Secret {
    bytes: Vec<u8>,
    // A resolved file-backed secret must never become inline configuration.
    source: Option<String>,
}

impl Secret {
    pub fn new(value: impl AsRef<[u8]>) -> Self {
        Self { bytes: value.as_ref().to_vec(), source: None }
    }

    pub fn expose(&self) -> &str {
        std::str::from_utf8(&self.bytes).unwrap_or("")
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[redacted]")
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        self.bytes.fill(0);
    }
}

/// A bearer token with its refresh material.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OAuthToken {
    pub access: Secret,
    pub refresh: Option<Secret>,
    pub token_type: String,
    /// Expiry in seconds since the Unix epoch.
    pub expires_at: Option<u64>,
}

impl OAuthToken {
    pub fn parse(v: &Value) -> R<Self> {
        let access = v["access_token"]
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or("The token file has no access token")?;
        let refresh = v["refresh_token"].as_str().filter(|s| !s.is_empty());
        let token_type = v["token_type"].as_str().unwrap_or("Bearer").to_owned();
        let expires_at = v["expires_at"]
            .as_u64()
            .or_else(|| v["expires_in"].as_u64().map(|secs| now().saturating_add(secs)));
        Ok(Self {
            access: Secret::new(access),
            refresh: refresh.map(Secret::new),
            token_type,
            expires_at,
        })
    }

    /// Serialize the token for atomic persistence back to `providers.json` or
    /// its configured `token_file`. Never called for reports or logs.
    pub fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("access_token".to_owned(), json!(self.access.expose()));
        if let Some(refresh) = &self.refresh {
            map.insert("refresh_token".to_owned(), json!(refresh.expose()));
        }
        map.insert("token_type".to_owned(), json!(self.token_type));
        if let Some(expires_at) = self.expires_at {
            map.insert("expires_at".to_owned(), json!(expires_at));
        }
        Value::Object(map)
    }

    /// A token is refreshed a minute before it expires.
    pub fn expired(&self, now: u64) -> bool {
        match self.expires_at {
            Some(at) => now + 60 >= at,
            None => false,
        }
    }
}

/// How a peer is reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Endpoint {
    Http {
        url: String,
        path: String,
    },
    Stdio {
        program: String,
        args: Vec<String>,
    },
}

/// The credential a peer needs.
#[derive(Clone, Debug)]
pub enum Auth {
    None,
    ApiKey(Secret),
    OAuth(OAuthToken),
    Unavailable { field: &'static str, file: String },
}

impl Auth {
    pub fn bearer(&self) -> Option<String> {
        match self {
            Self::None | Self::Unavailable { .. } => None,
            Self::ApiKey(key) => Some(key.expose().to_owned()),
            Self::OAuth(token) => Some(format!("{} {}", token.token_type, token.access.expose())),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ApiKey(_) => "api-key",
            Self::OAuth(_) => "oauth",
            Self::Unavailable { .. } => "credential-unavailable",
        }
    }
}

/// Settings for refreshing an expired bearer token.
#[derive(Clone, Debug, Default)]
pub struct OAuthSettings {
    pub token_url: Option<String>,
    pub client_id: Option<String>,
    pub client_secret: Option<Secret>,
    pub scope: Option<String>,
}

/// One configured peer.
#[derive(Clone, Debug)]
pub struct Provider {
    pub id: String,
    pub kind: ProviderKind,
    pub endpoint: Endpoint,
    pub auth: Auth,
    pub model: Option<String>,
    pub capabilities: Vec<Capability>,
    /// Lower numbers are preferred.
    pub priority: u32,
    pub enabled: bool,
    /// Protocol versions the peer understands. Empty accepts the newest the
    /// product speaks.
    pub protocols: Vec<String>,
    pub oauth: OAuthSettings,
}

impl Provider {
    pub fn supports(&self, need: Capability) -> bool {
        self.capabilities.contains(&need)
    }

    /// A peer on the local endpoint is local by definition.
    pub fn local(&self) -> bool {
        match &self.endpoint {
            Endpoint::Stdio { .. } => true,
            Endpoint::Http { url, .. } => {
                let host = url
                    .split("://")
                    .nth(1)
                    .unwrap_or(url)
                    .split(['/', ':'])
                    .next()
                    .unwrap_or("")
                    .trim_matches(['[', ']']);
                matches!(host, "localhost" | "127.0.0.1" | "::1")
            }
        }
    }

    /// Whether this build can open the transport the peer needs. A plain
    /// endpoint always can. An encrypted endpoint needs the operating system
    /// transport, and saying so is better than failing at call time.
    pub fn transport_ready(&self) -> bool {
        if matches!(self.auth, Auth::Unavailable { .. }) {
            return false;
        }
        match &self.endpoint {
            Endpoint::Stdio { .. } => true,
            Endpoint::Http { url, .. } => {
                let url = url.trim_start().to_ascii_lowercase();
                !url.starts_with("https://") || disc_os_ffi::tls_http::available()
            }
        }
    }

    /// The newest protocol version both sides understand.
    pub fn negotiate(&self) -> Option<String> {
        let client = self.kind.client_versions();
        if self.protocols.is_empty() {
            return client.first().map(|v| (*v).to_owned());
        }
        let mut best: Option<&str> = None;
        for peer in self.protocols.iter().map(|v| v.as_str()) {
            if !client.contains(&peer) {
                continue;
            }
            let better = match best {
                None => true,
                Some(current) => version_key(peer) > version_key(current),
            };
            if better {
                best = Some(peer);
            }
        }
        best.map(String::from)
    }

    fn request_path(&self) -> String {
        match &self.endpoint {
            Endpoint::Http { path, .. } => path.clone(),
            Endpoint::Stdio { .. } => String::new(),
        }
    }

    fn headers(&self, extra: &[(&str, &str)]) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = extra
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect();
        if let Some(version) = self.negotiate() {
            match self.kind {
                ProviderKind::Mcp => out.push(("MCP-Protocol-Version".into(), version)),
                ProviderKind::A2a => out.push(("A2A-Version".into(), version)),
                _ => {}
            }
        }
        if let Some(value) = self.auth.bearer() {
            let header = match &self.auth {
                Auth::ApiKey(_) => format!("Bearer {value}"),
                Auth::OAuth(_) => value,
                Auth::None | Auth::Unavailable { .. } => unreachable!(),
            };
            out.push(("Authorization".to_owned(), header));
        }
        out
    }

    /// Build the wire request for a task.
    pub fn request(&self, task: &Task) -> R<Request> {
        if matches!(self.auth, Auth::Unavailable { .. }) {
            return Err("The peer credential file is unavailable".into());
        }
        match self.kind {
            ProviderKind::Chat => {
                let body = chat_body(self.model.as_deref(), task);
                Ok(Request {
                    verb: "POST".to_owned(),
                    path: self.request_path(),
                    headers: self.headers(&[("Content-Type", "application/json")]),
                    body: body.to_string().into_bytes(),
                    envelope: None,
                })
            }
            ProviderKind::ApiKey | ProviderKind::OAuth => {
                let body = prompt_body(self.model.as_deref(), task);
                Ok(Request {
                    verb: "POST".to_owned(),
                    path: self.request_path(),
                    headers: self.headers(&[("Content-Type", "application/json")]),
                    body: body.to_string().into_bytes(),
                    envelope: None,
                })
            }
            ProviderKind::Mcp => {
                let tool = task.tool.clone().ok_or("This peer needs a tool name")?;
                let envelope = rpc(
                    1,
                    "tools/call",
                    json!({"name": tool, "arguments": task.arguments}),
                );
                Ok(self.envelope_request(envelope))
            }
            ProviderKind::Acp => {
                let session = task.session.clone().ok_or("This peer needs a session")?;
                let envelope = rpc(
                    1,
                    "session/prompt",
                    json!({"sessionId": session, "prompt": prompt_blocks(task)}),
                );
                Ok(self.envelope_request(envelope))
            }
            ProviderKind::A2a => {
                let mut parts = vec![json!({"kind": "text", "text": task.text()})];
                if let Some(image) = &task.image {
                    let (mime, bytes) = split_data_uri(image);
                    parts.push(json!({
                        "kind": "file",
                        "file": {
                            "mimeType": mime,
                            "bytes": bytes,
                        }
                    }));
                }
                let envelope = rpc(
                    1,
                    "message/send",
                    json!({"message": {
                        "kind": "message",
                        "role": "user",
                        "messageId": task.message_id(),
                        "parts": parts,
                    }}),
                );
                Ok(self.envelope_request(envelope))
            }
            ProviderKind::Workflow => {
                let graph = task
                    .arguments
                    .as_object()
                    .ok_or("This peer needs a graph")?;
                Ok(Request {
                    verb: "POST".to_owned(),
                    path: self.request_path(),
                    headers: self.headers(&[("Content-Type", "application/json")]),
                    body: json!({"prompt": graph}).to_string().into_bytes(),
                    envelope: None,
                })
            }
        }
    }

    fn envelope_request(&self, envelope: Value) -> Request {
        match &self.endpoint {
            Endpoint::Http { path, .. } => Request {
                verb: "POST".to_owned(),
                path: path.clone(),
                headers: self.headers(&[("Content-Type", "application/json")]),
                body: envelope.to_string().into_bytes(),
                envelope: Some(envelope),
            },
            Endpoint::Stdio { .. } => Request {
                verb: "POST".to_owned(),
                path: String::new(),
                headers: Vec::new(),
                body: Vec::new(),
                envelope: Some(envelope),
            },
        }
    }

    /// Ask the peer and read its answer.
    pub fn call(&self, task: &Task, transport: &dyn Transport) -> R<Reply> {
        let request = self.request(task)?;
        let body = transport.send(self, &request)?;
        parse_reply(self.kind, &body)
    }

    /// Ask the peer and read its answer, aborting cleanly if `cancel` fires.
    pub fn call_cancellable(
        &self,
        task: &Task,
        transport: &dyn Transport,
        cancel: &AtomicBool,
    ) -> R<Reply> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let request = self.request(task)?;
        let body = transport.send_cancellable(self, &request, cancel)?;
        parse_reply(self.kind, &body)
    }
}

fn split_data_uri(image: &str) -> (&str, &str) {
    if let Some(rest) = image.strip_prefix("data:") {
        if let Some((meta, payload)) = rest.split_once(',') {
            let mime = meta.split(';').next().unwrap_or("image/png").trim();
            if !mime.is_empty() && !payload.is_empty() {
                return (mime, payload);
            }
        }
    }
    ("image/png", image)
}

/// Compare protocol revisions. Both dotted numbers and dated revisions are
/// ordered numerically, so a dated revision sorts above an older one.
fn version_key(version: &str) -> Vec<u64> {
    version
        .split(['.', '-'])
        .map(|part| part.parse::<u64>().unwrap_or(0))
        .collect()
}

/// A peer that answers with text and optional artifacts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reply {
    pub text: String,
    pub artifacts: Vec<String>,
}

/// What the product asks a peer to do.
#[derive(Clone, Debug, Default)]
pub struct Task {
    pub goal: String,
    pub context: String,
    /// Tool name for a tool peer.
    pub tool: Option<String>,
    /// Tool arguments or a workflow graph.
    pub arguments: Value,
    /// Session handle for a session peer.
    pub session: Option<String>,
    /// Optional image input for a peer that accepts pictures.
    pub image: Option<String>,
}

impl Task {
    pub fn new(goal: &str) -> Self {
        Self {
            goal: goal.to_owned(),
            ..Self::default()
        }
    }

    pub fn with_context(mut self, context: &str) -> Self {
        self.context = context.to_owned();
        self
    }

    pub fn with_tool(mut self, name: &str, arguments: Value) -> Self {
        self.tool = Some(name.to_owned());
        self.arguments = arguments;
        self
    }

    pub fn with_session(mut self, session: &str) -> Self {
        self.session = Some(session.to_owned());
        self
    }

    /// The goal and context as one block of text.
    pub fn text(&self) -> String {
        if self.context.is_empty() {
            self.goal.clone()
        } else {
            format!("{}\n\n{}", self.goal, self.context)
        }
    }

    /// A stable message handle for the task.
    pub fn message_id(&self) -> String {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in self.text().as_bytes() {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x1000_0000_01b3);
        }
        format!("msg-{hash:016x}")
    }
}

/// A prepared request. HTTP peers use `body`; local peers use `envelope`.
#[derive(Clone, Debug)]
pub struct Request {
    pub verb: String,
    pub path: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub envelope: Option<Value>,
}

fn rpc(id: u64, method: &str, params: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})
}

fn chat_body(model: Option<&str>, task: &Task) -> Value {
    let mut messages = Vec::new();
    if !task.context.is_empty() {
        messages.push(json!({"role": "system", "content": task.context}));
    }
    let mut content = task.goal.clone();
    if let Some(image) = &task.image {
        content.push_str("\n\n");
        content.push_str(image);
    }
    messages.push(json!({"role": "user", "content": content}));
    let mut body = json!({"messages": messages, "stream": false});
    if let Some(model) = model {
        body["model"] = json!(model);
    }
    body
}

fn prompt_body(model: Option<&str>, task: &Task) -> Value {
    let mut body = json!({"prompt": task.text()});
    if let Some(model) = model {
        body["model"] = json!(model);
    }
    if let Some(image) = &task.image {
        body["image"] = json!(image);
    }
    body
}

fn prompt_blocks(task: &Task) -> Value {
    let mut blocks = vec![json!({"type": "text", "text": task.goal})];
    if !task.context.is_empty() {
        blocks.push(json!({"type": "text", "text": task.context}));
    }
    if let Some(image) = &task.image {
        blocks.push(json!({"type": "image", "data": image}));
    }
    Value::Array(blocks)
}

/// Read a peer answer into text and artifacts.
pub fn parse_reply(kind: ProviderKind, body: &[u8]) -> R<Reply> {
    let value: Value = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    parse_value(kind, &value)
}

fn parse_value(kind: ProviderKind, value: &Value) -> R<Reply> {
    if let Some(error) = value.get("error") {
        if !error.is_null() {
            let message = error["message"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| error.to_string());
            return Err(message);
        }
    }
    let mut reply = Reply::default();
    match kind {
        ProviderKind::Chat => {
            reply.text = string_at(value, &["choices", "0", "message", "content"])
                .or_else(|| string_at(value, &["choices", "0", "text"]))
                .unwrap_or_default();
        }
        ProviderKind::ApiKey | ProviderKind::OAuth => {
            reply.text = string_at(value, &["text"])
                .or_else(|| string_at(value, &["output"]))
                .or_else(|| string_at(value, &["content"]))
                .or_else(|| string_at(value, &["response"]))
                .or_else(|| string_at(value, &["result"]))
                .unwrap_or_default();
        }
        ProviderKind::Mcp => {
            if value["result"]["isError"] == true {
                return Err(string_at(value, &["result", "content", "0", "text"])
                    .unwrap_or_else(|| "The peer refused the tool call".into()));
            }
            reply.text = string_at(value, &["result", "content", "0", "text"])
                .or_else(|| string_at(value, &["result", "structuredContent", "text"]))
                .unwrap_or_default();
            reply.artifacts = string_list(value, &["result", "artifacts"]);
        }
        ProviderKind::Acp => {
            let blocks = value["result"]["content"].as_array();
            if let Some(blocks) = blocks {
                let mut parts = Vec::new();
                for block in blocks {
                    if let Some(text) = block["text"].as_str() {
                        parts.push(text.to_owned());
                    }
                }
                reply.text = parts.join("\n");
            }
            if reply.text.is_empty() {
                reply.text = string_at(value, &["result", "stopReason"]).unwrap_or_default();
            }
        }
        ProviderKind::A2a => {
            if matches!(value["result"]["status"]["state"].as_str(), Some("failed" | "canceled" | "rejected")) {
                return Err("The peer did not complete the task".into());
            }
            let mut parts = Vec::new();
            if let Some(artifacts) = value["result"]["artifacts"].as_array() {
                for artifact in artifacts {
                    if let Some(parts_list) = artifact["parts"].as_array() {
                        for part in parts_list {
                            if let Some(text) = part["text"].as_str() {
                                parts.push(text.to_owned());
                            }
                        }
                    }
                }
            }
            reply.text = parts.join("\n");
            if reply.text.is_empty() {
                reply.text = string_at(value, &["result", "status", "message"]).unwrap_or_default();
            }
            reply.artifacts = string_list(value, &["result", "artifacts"]);
        }
        ProviderKind::Workflow => {
            if let Some(outputs) = value["outputs"].as_object() {
                let mut names = Vec::new();
                for node in outputs.values() {
                    if let Some(images) = node["images"].as_array() {
                        for image in images {
                            let name = image["filename"].as_str().unwrap_or("");
                            if !name.is_empty() {
                                names.push(name.to_owned());
                            }
                        }
                    }
                }
                names.sort();
                reply.artifacts = names;
            }
            reply.text = string_at(value, &["text"]).unwrap_or_default();
        }
    }
    if reply.text.is_empty() && reply.artifacts.is_empty() {
        return Err("The peer answered without a result".into());
    }
    Ok(reply)
}

fn string_at(value: &Value, path: &[&str]) -> Option<String> {
    let mut node = value;
    for key in path {
        node = match node {
            Value::Array(items) => items.get(key.parse::<usize>().ok()?)?,
            other => other.get(*key)?,
        };
    }
    node.as_str()
        .filter(|s| !s.is_empty())
        .map(String::from)
}

fn string_list(value: &Value, path: &[&str]) -> Vec<String> {
    let mut node = value;
    for key in path {
        match node.get(*key) {
            Some(next) => node = next,
            None => return Vec::new(),
        }
    }
    node.as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default()
}

/// A way to reach a peer.
pub trait Transport {
    fn send(&self, provider: &Provider, request: &Request) -> R<Vec<u8>>;
    fn send_cancellable(
        &self,
        provider: &Provider,
        request: &Request,
        cancel: &AtomicBool,
    ) -> R<Vec<u8>> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        self.send(provider, request)
    }
}

/// Split an endpoint into its parts.
fn split_url(url: &str) -> R<(String, String, u16, String)> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or("The endpoint needs a scheme and a host")?;
    let scheme = scheme.trim().to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(format!("The endpoint scheme {scheme} is not supported"));
    }
    let (authority, path) = match rest.find('/') {
        Some(index) => (&rest[..index], rest[index..].to_owned()),
        None => (rest, String::new()),
    };
    let (host, port) = match authority.rsplit_once(':') {
        Some((host, port)) if !host.is_empty() && port.chars().all(|c| c.is_ascii_digit()) => {
            let port = port.parse::<u16>().map_err(|_| "The endpoint port is not valid")?;
            (host.to_owned(), port)
        }
        _ => (
            authority.to_owned(),
            if scheme == "https" { 443 } else { 80 },
        ),
    };
    let host = host.trim_matches(['[', ']']).to_owned();
    if host.is_empty() {
        return Err("The endpoint needs a host".into());
    }
    Ok((scheme, host, port, path))
}

/// HTTP transport. A plain endpoint is served by the product's own client and
/// an encrypted endpoint by the operating system transport, so both are
/// reached the same way and report the same way.
pub struct HttpTransport;

impl Transport for HttpTransport {
    fn send(&self, provider: &Provider, request: &Request) -> R<Vec<u8>> {
        let never = AtomicBool::new(false);
        self.send_cancellable(provider, request, &never)
    }

    fn send_cancellable(
        &self,
        provider: &Provider,
        request: &Request,
        cancel: &AtomicBool,
    ) -> R<Vec<u8>> {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        let (scheme, host, port, base) = match &provider.endpoint {
            Endpoint::Http { url, .. } => split_url(url)?,
            Endpoint::Stdio { .. } => {
                return Err("This peer is reached through a local program".into())
            }
        };
        let mut path = base;
        if !path.ends_with('/') && !request.path.is_empty() {
            path.push('/');
        }
        path.push_str(request.path.trim_start_matches('/'));
        if scheme == "https" {
            return encrypted_call_cancellable(&host, port, &path, request, cancel);
        }
        http_call_cancellable(&host, port, &path, request, cancel)
    }
}

/// One request over the operating system encrypted transport. The peer
/// certificate is verified by the operating system, the connection and answer
/// are bounded exactly as the plain transport bounds them, and `cancel` aborts
/// in-flight encrypted calls promptly.
fn encrypted_call_cancellable(
    host: &str,
    port: u16,
    path: &str,
    request: &Request,
    cancel: &AtomicBool,
) -> R<Vec<u8>> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let headers: Vec<(&str, &str)> = request
        .headers
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    let reply = disc_os_ffi::tls_http::send_cancellable(
        &disc_os_ffi::tls_http::Request {
            verb: &request.verb,
            host,
            port,
            path,
            headers: &headers,
            body: &request.body,
            connect_timeout: CONNECT_TIMEOUT,
            timeout: PEER_TIMEOUT,
            max_reply: MAX_REPLY,
        },
        cancel,
    )?;
    if !(200..300).contains(&reply.code) {
        return Err(format!("The peer answered with HTTP {}", reply.code));
    }
    Ok(reply.body)
}

fn http_call_cancellable(
    host: &str,
    port: u16,
    path: &str,
    request: &Request,
    cancel: &AtomicBool,
) -> R<Vec<u8>> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let addresses = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Cannot reach the endpoint: {e}"))?;
    let address = addresses
        .into_iter()
        .next()
        .ok_or("The endpoint has no address")?;
    let mut socket = TcpStream::connect_timeout(&address, CONNECT_TIMEOUT)
        .map_err(|e| format!("Cannot reach the endpoint: {e}"))?;
    socket
        .set_read_timeout(Some(Duration::from_millis(50)))
        .map_err(|e| e.to_string())?;
    socket
        .set_write_timeout(Some(Duration::from_secs(30)))
        .map_err(|e| e.to_string())?;
    if host.contains(['\r', '\n']) || path.contains(['\r', '\n'])
        || request.headers.iter().any(|(_, value)| value.contains(['\r', '\n']))
    {
        return Err("Invalid line break in peer request".into());
    }
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\nAccept: application/json\r\nContent-Length: {}\r\n",
        request.verb,
        path,
        request.body.len()
    );
    for (name, value) in &request.headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    head.push_str("\r\n");
    socket.write_all(head.as_bytes()).map_err(|e| e.to_string())?;
    socket
        .write_all(&request.body)
        .map_err(|e| e.to_string())?;
    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    let deadline = Instant::now() + PEER_TIMEOUT;
    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if Instant::now() >= deadline {
            return Err("Timed out waiting for the peer answer".into());
        }
        let remaining = MAX_REPLY.saturating_sub(raw.len());
        if remaining == 0 {
            break;
        }
        let want = chunk.len().min(remaining);
        match socket.read(&mut chunk[..want]) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted) => {
                continue;
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    let mut headers = [httparse::EMPTY_HEADER; 64];
    let mut response = httparse::Response::new(&mut headers);
    let httparse::Status::Complete(offset) = response.parse(&raw).map_err(|e| e.to_string())?
    else {
        return Err("The peer sent an incomplete answer".into());
    };
    let code = response.code.unwrap_or(0);
    if !(200..300).contains(&code) {
        return Err(format!("The peer answered with HTTP {code}"));
    }
    Ok(raw[offset..].to_vec())
}

/// Local peer transport. The product starts no program: the local peer is
/// answered in process by the product's own engine — the same engine that
/// answers a network MCP client. The envelope a peer sends is the same
/// JSON-RPC request the product's own MCP endpoint answers, so a local peer
/// needs no program, no pipes and no child process.
pub struct StdioTransport;

impl Default for StdioTransport {
    fn default() -> Self {
        Self
    }
}

impl StdioTransport {
    pub fn new() -> Self {
        Self
    }
}

impl Transport for StdioTransport {
    fn send(&self, provider: &Provider, request: &Request) -> R<Vec<u8>> {
        let program = match &provider.endpoint {
            Endpoint::Stdio { program, .. } => program.as_str(),
            Endpoint::Http { .. } => {
                return Err("This peer is reached over the network".into())
            }
        };
        let envelope = request
            .envelope
            .clone()
            .ok_or("This peer needs a request envelope")?;
        thread_local! {
            static ACTIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        // A plain agent prompt can route back to this same in-process peer.
        // Refuse only the recursive invocation and leave fallback peers usable.
        if ACTIVE.replace(true) {
            return Err("A local peer cannot call itself recursively".into());
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                ACTIVE.set(false);
            }
        }
        let _reset = Reset;
        let answer = match provider.kind {
            ProviderKind::Acp => crate::net::in_process_agent(&envelope, true),
            ProviderKind::A2a => crate::net::in_process_agent(&envelope, false),
            _ => crate::net::in_process(&envelope),
        };
        answer.map(|answer| answer.to_string().into_bytes())
            .ok_or_else(|| {
                format!(
                    "The product's engine is not running to answer the local peer {program}"
                )
            })
    }
}

/// Why no peer could be chosen.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    /// The AI switch is off.
    Disabled,
    /// No peer is configured.
    NoProviders,
    /// Configured peers do not offer the capability.
    NoCapability,
    /// Matching peers speak a protocol revision this build does not.
    NoCommonProtocol,
    /// No matching peer has a readable credential.
    CredentialUnavailable,
    /// Matching peers need a transport this build cannot open.
    TransportUnavailable,
}

impl Reason {
    pub fn name(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::NoProviders => "not-configured",
            Self::NoCapability => "no-capability",
            Self::NoCommonProtocol => "no-common-protocol",
            Self::TransportUnavailable => "transport-unavailable",
            Self::CredentialUnavailable => "credential-unavailable",
        }
    }
}

/// The chosen peer and the ordered fallbacks behind it.
#[derive(Clone, Debug)]
pub struct Plan {
    pub primary: Provider,
    pub fallback: Vec<Provider>,
    pub protocol: String,
}

/// The outcome of a selection.
#[derive(Clone, Debug)]
pub enum Selection {
    Ready(Plan),
    Unavailable { reason: Reason, note: String },
}

impl Selection {
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    pub fn provider_id(&self) -> Option<&str> {
        match self {
            Self::Ready(plan) => Some(plan.primary.id.as_str()),
            Self::Unavailable { .. } => None,
        }
    }
}

/// A summary of the registry.
#[derive(Clone, Debug)]
pub struct Status {
    pub ai_enabled: bool,
    pub configured: usize,
    pub usable: usize,
    pub note: String,
}

/// The set of configured peers.
#[derive(Clone, Debug, Default)]
pub struct Registry {
    /// The AI switch. Off means every selection reports a closed door.
    pub enabled: bool,
    pub providers: Vec<Provider>,
}

impl Registry {
    /// A registry with the AI door closed and no peers.
    pub fn empty() -> Self {
        Self {
            enabled: false,
            providers: Vec::new(),
        }
    }

    /// Read the registry file. A missing file leaves the AI door closed.
    pub fn read(path: &Path) -> R<Self> {
        if !path.exists() {
            return Ok(Self::empty());
        }
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let base = path.parent().unwrap_or_else(|| Path::new("."));
        Self::parse(&text, base)
    }

    /// Parse the registry document.
    pub fn parse(text: &str, base: &Path) -> R<Self> {
        Self::from_document(&parse_json(text)?, base)
    }

    fn from_document(value: &Value, base: &Path) -> R<Self> {
        let enabled = value.get("enabled").map_or(Ok(true), |v| {
            v.as_bool().ok_or("The AI switch must be a boolean")
        })?;
        let list = value["providers"]
            .as_array()
            .ok_or("The provider file has no provider list")?;
        let mut providers = Vec::new();
        for item in list {
            providers.push(parse_provider(item, base)?);
        }
        Ok(Self { enabled, providers })
    }

    /// Peers that offer a capability, in the order they would be used. A peer
    /// is only a candidate when this build can speak to it: the shape must be
    /// one this build drives, the protocol revisions must overlap, and the
    /// transport must be one this build can open.
    pub fn candidates(&self, need: Capability) -> Vec<&Provider> {
        let mut found: Vec<&Provider> = self
            .providers
            .iter()
            .filter(|p| {
                p.enabled && p.supports(need) && p.negotiate().is_some() && p.transport_ready()
            })
            .collect();
        found.sort_by_key(|p| {
            (
                p.priority,
                if p.local() { 0u8 } else { 1u8 },
                p.kind.rank(),
                p.id.clone(),
            )
        });
        found
    }

    /// Choose a peer for a capability. The choice is deterministic: the same
    /// registry and the same need always give the same peer.
    pub fn select(&self, need: Capability) -> Selection {
        if !self.enabled {
            return Selection::Unavailable {
                reason: Reason::Disabled,
                note: "AI is switched off".to_owned(),
            };
        }
        if self.providers.is_empty() {
            return Selection::Unavailable {
                reason: Reason::NoProviders,
                note: "No AI provider is configured".to_owned(),
            };
        }
        let offering: Vec<&Provider> = self
            .providers
            .iter()
            .filter(|p| p.enabled && p.supports(need))
            .collect();
        if offering.is_empty() {
            return Selection::Unavailable {
                reason: Reason::NoCapability,
                note: format!("No configured provider offers {}", need.name()),
            };
        }
        let speaking: Vec<&Provider> = offering
            .iter()
            .copied()
            .filter(|p| p.negotiate().is_some())
            .collect();
        if speaking.is_empty() {
            return Selection::Unavailable {
                reason: Reason::NoCommonProtocol,
                note: format!(
                    "No provider offering {} speaks a protocol revision this build understands",
                    need.name()
                ),
            };
        }
        if speaking
            .iter()
            .all(|p| matches!(p.auth, Auth::Unavailable { .. }))
        {
            return Selection::Unavailable {
                reason: Reason::CredentialUnavailable,
                note: "The matching peer credential files are unavailable".to_owned(),
            };
        }
        let ready = self.candidates(need);
        if ready.is_empty() {
            return Selection::Unavailable {
                reason: Reason::TransportUnavailable,
                note: format!(
                    "Every provider offering {} needs a transport this build cannot open",
                    need.name()
                ),
            };
        }
        let primary = ready[0].clone();
        let protocol = primary.negotiate().unwrap_or_default();
        let fallback = ready[1..].iter().map(|p| (*p).clone()).collect();
        Selection::Ready(Plan {
            primary,
            fallback,
            protocol,
        })
    }

    /// Summarize the registry for a report.
    pub fn status(&self) -> Status {
        let usable = self
            .providers
            .iter()
            .filter(|p| p.enabled && p.negotiate().is_some() && p.transport_ready())
            .count();
        let note = if !self.enabled {
            "AI is switched off".to_owned()
        } else if self.providers.is_empty() {
            "No AI provider is configured".to_owned()
        } else if usable == 0 {
            "No configured provider can be reached in a protocol this build speaks".to_owned()
        } else {
            format!("{usable} provider(s) ready")
        };
        Status {
            ai_enabled: self.enabled,
            configured: self.providers.len(),
            usable,
            note,
        }
    }

    /// The registry as a report document. Credentials never appear.
    pub fn report(&self) -> Value {
        let status = self.status();
        let mut selections = serde_json::Map::new();
        for capability in Capability::ALL {
            let selection = self.select(capability);
            let entry = match &selection {
                Selection::Ready(plan) => json!({
                    "ready": true,
                    "provider": selection.provider_id(),
                    "protocol": plan.protocol,
                    "fallback": plan.fallback.iter().map(|p| p.id.clone()).collect::<Vec<_>>(),
                }),
                Selection::Unavailable { reason, note } => json!({
                    "ready": false,
                    "reason": reason.name(),
                    "note": note,
                }),
            };
            selections.insert(capability.name().to_owned(), entry);
        }
        let servable: Vec<&str> = Capability::ALL
            .iter()
            .filter(|capability| self.select(**capability).is_ready())
            .map(|capability| capability.name())
            .collect();
        json!({
            "ai_enabled": status.ai_enabled,
            "configured": status.configured,
            "usable": status.usable,
            "servable": servable,
            "note": status.note,
            "providers": self.providers.iter().map(describe).collect::<Vec<_>>(),
            "selection": Value::Object(selections),
        })
    }
}

impl Registry {
    /// The registry as the configuration document holds it.
    pub fn to_document(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "providers": self.providers
                .iter()
                .map(provider_document)
                .collect::<Vec<_>>(),
        })
    }

    /// Write the registry to its configuration file. The file is replaced
    /// through a temporary name, so a run that cannot finish never leaves a
    /// half written record behind.
    pub fn write(&self, path: &Path) -> R<()> {
        let _lock = lock_registry(path)?;
        save_document(path, &self.to_document())
    }
}

/// One peer as the configuration document holds it. A credential is written
/// back in the shape the document reads, so a record round-trips through a
/// save without changing what the peer needs.
fn provider_document(provider: &Provider) -> Value {
    let capabilities: Vec<&str> = provider.capabilities.iter().map(|c| c.name()).collect();
    let mut document = serde_json::Map::new();
    document.insert("id".to_owned(), json!(provider.id));
    document.insert("kind".to_owned(), json!(provider.kind.name()));
    document.insert("capabilities".to_owned(), json!(capabilities));
    document.insert("priority".to_owned(), json!(provider.priority));
    document.insert("enabled".to_owned(), json!(provider.enabled));
    match &provider.endpoint {
        Endpoint::Http { url, path } => {
            document.insert("url".to_owned(), json!(url));
            document.insert("path".to_owned(), json!(path));
        }
        Endpoint::Stdio { program, args } => {
            document.insert("program".to_owned(), json!(program));
            document.insert("args".to_owned(), json!(args));
        }
    }
    if let Some(model) = &provider.model {
        document.insert("model".to_owned(), json!(model));
    }
    if !provider.protocols.is_empty() {
        document.insert("protocols".to_owned(), json!(provider.protocols));
    }
    match &provider.auth {
        Auth::None => {}
        Auth::Unavailable { field, file } => {
            document.insert((*field).to_owned(), json!(file));
        }
        Auth::ApiKey(secret) => {
            if let Some(file) = &secret.source {
                document.insert("key_file".to_owned(), json!(file));
            } else {
                document.insert("key".to_owned(), json!(secret.expose()));
            }
        }
        Auth::OAuth(token) => {
            if let Some(file) = &token.access.source {
                document.insert("token_file".to_owned(), json!(file));
            } else {
                document.insert("token".to_owned(), token.to_json());
            }
        }
    }
    if let Some(url) = &provider.oauth.token_url {
        document.insert("token_url".to_owned(), json!(url));
    }
    if let Some(client_id) = &provider.oauth.client_id {
        document.insert("client_id".to_owned(), json!(client_id));
    }
    if let Some(secret) = &provider.oauth.client_secret {
        document.insert("client_secret".to_owned(), json!(secret.expose()));
    }
    if let Some(scope) = &provider.oauth.scope {
        document.insert("scope".to_owned(), json!(scope));
    }
    Value::Object(document)
}

fn parse_json(text: &str) -> R<Value> {
    crate::net::check_no_duplicate_keys(text.as_bytes())?;
    serde_json::from_str(text).map_err(|e| e.to_string())
}

fn save_document(path: &Path, doc: &Value) -> R<()> {
    let bytes = serde_json::to_vec_pretty(doc).map_err(|e| e.to_string())?;
    write_atomic_secret(path, &bytes)
}

// The lock spans read, modification and replacement across CLI and server
// processes. A stale lock file alone never prevents a new operation.
fn lock_registry(path: &Path) -> R<fs::File> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let mut name = path
        .file_name()
        .ok_or("Expected a peer configuration file")?
        .to_owned();
    name.push(".lock");
    let lock = fs::File::options()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(parent.join(name))
        .map_err(|e| e.to_string())?;
    let end = Instant::now() + Duration::from_secs(5);
    loop {
        match lock.try_lock() {
            Ok(()) => return Ok(lock),
            Err(fs::TryLockError::WouldBlock) if Instant::now() < end => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("Cannot lock peer configuration: {e}")),
        }
    }
}

fn describe(provider: &Provider) -> Value {
    json!({
        "id": provider.id,
        "kind": provider.kind.name(),
        "auth": provider.auth.kind(),
        "capabilities": provider.capabilities.iter().map(|c| c.name()).collect::<Vec<_>>(),
        "local": provider.local(),
        "enabled": provider.enabled,
        "ready": provider.transport_ready(),
        "priority": provider.priority,
        "protocol": provider.negotiate(),
        "endpoint": match &provider.endpoint {
            Endpoint::Http { url, path } => json!({
                "kind": "http", "url": public_endpoint(url), "path": public_endpoint(path)
            }),
            Endpoint::Stdio { program, .. } => json!({"kind": "program", "program": program}),
        },
    })
}

fn public_endpoint(value: &str) -> &str {
    let public = value.split(['?', '#']).next().unwrap_or_default();
    if public.contains('@') {
        "[private endpoint]"
    } else {
        public
    }
}

fn parse_provider(value: &Value, base: &Path) -> R<Provider> {
    let id = value["id"]
        .as_str()
        .filter(|s| !s.is_empty())
        .ok_or("A provider needs an id")?
        .to_owned();
    if id.len() > 96
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.')
    {
        return Err("A provider id must be a short plain name".into());
    }
    let kind = ProviderKind::parse(value["kind"].as_str().unwrap_or(""))
        .ok_or("A provider needs a known kind")?;
    let endpoint = match value["program"].as_str() {
        Some(program) if !program.is_empty() => Endpoint::Stdio {
            program: program.to_owned(),
            args: value["args"]
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default(),
        },
        _ => {
            let url = value["url"]
                .as_str()
                .filter(|s| !s.is_empty())
                .ok_or("A provider needs a url or a program")?
                .to_owned();
            split_url(&url)?;
            let path = value["path"]
                .as_str()
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or_else(|| kind.default_path().to_owned());
            Endpoint::Http { url, path }
        }
    };
    let auth = parse_auth(value, base)?;
    let capabilities = match value["capabilities"].as_array() {
        Some(items) => {
            let mut caps = Vec::new();
            for item in items {
                let name = item.as_str().unwrap_or("");
                let capability = Capability::parse(name)
                    .ok_or_else(|| format!("Unknown capability {name}"))?;
                if !caps.contains(&capability) {
                    caps.push(capability);
                }
            }
            caps
        }
        None => kind.default_capabilities(),
    };
    let protocols = value["protocols"]
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| item.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    Ok(Provider {
        id,
        kind,
        endpoint,
        auth,
        model: value["model"].as_str().map(String::from),
        capabilities,
        priority: value["priority"].as_u64().unwrap_or(100) as u32,
        enabled: value["enabled"].as_bool().unwrap_or(true),
        protocols,
        oauth: OAuthSettings {
            token_url: value["token_url"].as_str().map(String::from),
            client_id: value["client_id"].as_str().map(String::from),
            client_secret: value["client_secret"].as_str().map(Secret::new),
            scope: value["scope"].as_str().map(String::from),
        },
    })
}

fn parse_auth(value: &Value, base: &Path) -> R<Auth> {
    if let Some(key) = value["key"].as_str() {
        let secret = Secret::new(key);
        if secret.is_empty() {
            return Err("The credential is empty".into());
        }
        return Ok(Auth::ApiKey(secret));
    }
    if let Some(file) = value["key_file"].as_str().filter(|s| !s.is_empty()) {
        let Ok(value) = read_secret(&base.join(file)) else {
            return Ok(Auth::Unavailable {
                field: "key_file",
                file: file.into(),
            });
        };
        let mut secret = Secret::new(value);
        secret.source = Some(file.to_owned());
        return Ok(Auth::ApiKey(secret));
    }
    if let Some(token) = value["token"].as_object() {
        return Ok(Auth::OAuth(OAuthToken::parse(&Value::Object(
            token.clone(),
        ))?));
    }
    if let Some(file) = value["token_file"].as_str().filter(|s| !s.is_empty()) {
        let Ok(mut token) = read_secret(&base.join(file))
            .and_then(|text| parse_json(&text))
            .and_then(|value| OAuthToken::parse(&value))
        else {
            return Ok(Auth::Unavailable {
                field: "token_file",
                file: file.into(),
            });
        };
        token.access.source = Some(file.to_owned());
        return Ok(Auth::OAuth(token));
    }
    Ok(Auth::None)
}

fn read_secret(path: &Path) -> R<String> {
    let text = fs::read_to_string(path).map_err(|e| format!("Cannot read the credential: {e}"))?;
    let trimmed = text.trim().to_owned();
    if trimmed.is_empty() {
        return Err("The credential file is empty".into());
    }
    Ok(trimmed)
}

/// Seconds since the Unix epoch.
pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Refresh an expired bearer token through the configured token endpoint.
pub fn refresh_token(
    provider: &Provider,
    token: &OAuthToken,
    transport: &dyn Transport,
) -> R<OAuthToken> {
    let never = AtomicBool::new(false);
    refresh_token_cancellable(provider, token, transport, &never)
}

/// Refresh an expired bearer token through the configured token endpoint while
/// honoring `cancel`.
pub fn refresh_token_cancellable(
    provider: &Provider,
    token: &OAuthToken,
    transport: &dyn Transport,
    cancel: &AtomicBool,
) -> R<OAuthToken> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let url = provider
        .oauth
        .token_url
        .clone()
        .ok_or("No token endpoint is configured")?;
    let refresh = token
        .refresh
        .as_ref()
        .ok_or("The token cannot be refreshed")?;
    let mut form = vec![
        ("grant_type".to_owned(), "refresh_token".to_owned()),
        ("refresh_token".to_owned(), refresh.expose().to_owned()),
    ];
    if let Some(client) = &provider.oauth.client_id {
        form.push(("client_id".to_owned(), client.clone()));
    }
    if let Some(secret) = &provider.oauth.client_secret {
        form.push(("client_secret".to_owned(), secret.expose().to_owned()));
    }
    if let Some(scope) = &provider.oauth.scope {
        form.push(("scope".to_owned(), scope.clone()));
    }
    let body = form
        .iter()
        .map(|(k, v)| format!("{}={}", encode_form(k), encode_form(v)))
        .collect::<Vec<_>>()
        .join("&");
    let request = Request {
        verb: "POST".to_owned(),
        path: String::new(),
        headers: vec![
            ("Content-Type".to_owned(), "application/x-www-form-urlencoded".to_owned()),
        ],
        body: body.into_bytes(),
        envelope: None,
    };
    let mut peer = provider.clone();
    peer.endpoint = Endpoint::Http {
        url,
        path: String::new(),
    };
    let answer = transport.send_cancellable(&peer, &request, cancel)?;
    let value: Value = serde_json::from_slice(&answer).map_err(|e| e.to_string())?;
    let mut fresh = OAuthToken::parse(&value)?;
    fresh.access.source.clone_from(&token.access.source);
    Ok(fresh)
}

/// Write `bytes` atomically to `path` via a unique sibling temporary file with
/// restrictive permissions on Unix so refreshed OAuth credentials are never
/// truncated or left world-readable.
fn write_atomic_secret(path: &Path, bytes: &[u8]) -> R<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    let seq = TEMP_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("providers.json");
    let tmp = parent.join(format!(".{stem}.tmp.{}.{}", std::process::id(), seq));
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options
        .open(&tmp)
        .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
    let write_res = file.write_all(bytes).and_then(|()| file.sync_all());
    drop(file);
    // Never remove a valid configuration if replacement is refused.
    if let Err(error) = write_res.and_then(|()| fs::rename(&tmp, path)) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Cannot save {}: {error}", path.display()));
    }
    Ok(())
}

/// Atomically persist a refreshed OAuth token back to `config_path` (updating
/// either the provider's external `token_file` or its inline `token` object in
/// `providers.json`) so rotating single-use refresh tokens survive across
/// subsequent requests and process restarts.
pub fn persist_oauth_token(
    config_path: &Path,
    provider_id: &str,
    fresh: &OAuthToken,
) -> R<()> {
    let _guard = lock_registry(config_path)?;
    // A peer seeded from settings can rotate an existing token file before
    // the first registration. An ask must not create a registry or inline it.
    if let Some(file) = &fresh.access.source {
        let base = config_path.parent().unwrap_or_else(|| Path::new("."));
        return save_document(&base.join(file), &fresh.to_json());
    }
    let text = fs::read_to_string(config_path)
        .map_err(|e| format!("Cannot read {}: {e}", config_path.display()))?;
    let mut doc: Value = serde_json::from_str(&text)
        .map_err(|e| format!("Cannot parse {}: {e}", config_path.display()))?;
    let providers = doc["providers"]
        .as_array_mut()
        .ok_or("The provider file has no provider list")?;
    let entry = providers
        .iter_mut()
        .find(|item| item["id"].as_str() == Some(provider_id))
        .ok_or_else(|| format!("Provider {provider_id} is not present in {}", config_path.display()))?;
    let base = config_path.parent().unwrap_or_else(|| Path::new("."));
    if let Some(file) = entry["token_file"]
        .as_str()
        .filter(|s| !s.is_empty())
        .map(String::from)
    {
        let token_path = base.join(file);
        let serialized = serde_json::to_vec_pretty(&fresh.to_json())
            .map_err(|e| e.to_string())?;
        return write_atomic_secret(&token_path, &serialized);
    }
    entry["token"] = fresh.to_json();
    let serialized = serde_json::to_vec_pretty(&doc).map_err(|e| e.to_string())?;
    write_atomic_secret(config_path, &serialized)
}

fn encode_form(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// The command line entry for the provider report.
pub fn cli(a: &[String], config: &Path) -> Option<String> {
    if a.get(1).map(|s| s.as_str()) != Some("--providers") {
        return None;
    }
    let registry = match Registry::read(config) {
        Ok(registry) => registry,
        Err(error) => return Some(json!({"error": error}).to_string()),
    };
    cli_with_registry(a, config, &registry)
}

pub(crate) fn cli_with_registry(
    a: &[String],
    config: &Path,
    registry: &Registry,
) -> Option<String> {
    let mut question: Option<String> = None;
    let mut context: Option<String> = None;
    let mut tool: Option<String> = None;
    let mut session: Option<String> = None;
    let mut capability = Capability::Text;
    let mut refresh = false;
    let mut index = 2;
    while index < a.len() {
        match a[index].as_str() {
            "--ask" => {
                index += 1;
                question = a.get(index).cloned();
            }
            "--context" => {
                index += 1;
                context = a.get(index).cloned();
            }
            "--tool" => {
                index += 1;
                tool = a.get(index).cloned();
            }
            "--session" => {
                index += 1;
                session = a.get(index).cloned();
            }
            "--capability" => {
                index += 1;
                if let Some(name) = a.get(index) {
                    let Some(need) = Capability::parse(name) else {
                        return Some(
                            json!({"ok":false,"error":format!("Unknown AI capability {name}")})
                                .to_string(),
                        );
                    };
                    capability = need;
                }
            }
            "--refresh" => refresh = true,
            _ => {}
        }
        index += 1;
    }
    if let Some(question) = question {
        let mut task = Task::new(&question);
        task.context = context.unwrap_or_default();
        task.tool = tool;
        task.session = session;
        return Some(ask_result(registry, config, capability, task).to_string());
    }
    if refresh {
        return Some(refresh_peer(registry, config));
    }
    Some(registry.report().to_string())
}

fn ask_result(registry: &Registry, config: &Path, capability: Capability, task: Task) -> Value {
    let plan = match registry.select(capability) {
        Selection::Ready(plan) => plan,
        Selection::Unavailable { reason, note } => {
            return json!({"ok": false, "ready": false, "reason": reason.name(), "note": note})
        }
    };
    let primary = plan.primary.id.clone();
    let protocol = plan.protocol.clone();
    match dispatch(plan, Some(config), &task, &AtomicBool::new(false)) {
        Ok((peer, reply)) => json!({
            "ok": true, "ready": true, "provider": peer.id, "protocol": peer.negotiate(),
            "text": reply.text, "artifacts": reply.artifacts,
        }),
        Err(error) => json!({
            "ok": false, "ready": false, "provider": primary, "protocol": protocol, "error": error,
        }),
    }
}

/// Refresh the bearer token of the first peer that needs one and persist the
/// refreshed token atomically back to `config`.
fn refresh_peer(registry: &Registry, config: &Path) -> String {
    let mut found = None;
    for provider in &registry.providers {
        if provider.enabled {
            if let Auth::OAuth(token) = &provider.auth {
                found = Some((provider.clone(), token.clone()));
                break;
            }
        }
    }
    let Some((provider, token)) = found else {
        return json!({"ok": false, "note": "No provider holds a refreshable token"}).to_string();
    };
    if !token.expired(now()) {
        return json!({
            "ok": true,
            "provider": provider.id,
            "refreshed": false,
            "expires_at": token.expires_at,
        })
        .to_string();
    }
    let transport: Box<dyn Transport> = match &provider.endpoint {
        Endpoint::Http { .. } => Box::new(HttpTransport),
        Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
    };
    match refresh_token(&provider, &token, transport.as_ref()) {
        Ok(mut fresh) => {
            if fresh.refresh.is_none() {
                fresh.refresh = token.refresh.clone();
            }
            if let Err(error) = persist_oauth_token(config, &provider.id, &fresh) {
                return json!({
                    "ok": false,
                    "provider": provider.id,
                    "error": error,
                })
                .to_string();
            }
            json!({
                "ok": true,
                "provider": provider.id,
                "refreshed": true,
                "expires_at": fresh.expires_at,
            })
            .to_string()
        }
        Err(error) => json!({
            "ok": false,
            "provider": provider.id,
            "error": error,
        })
        .to_string(),
    }
}

/// Where the registry file lives inside the application folder.
pub fn config_path(app: &Path) -> PathBuf {
    app.join("providers.json")
}

/// The actions the operations entry exposes.
pub const ACTIONS: [&str; 9] = [
    "status",
    "list",
    "select",
    "negotiate",
    "register",
    "enable",
    "disable",
    "remove",
    "ask",
];

/// The fields the saved settings contribute to every call. A setting is a
/// default for the configuration rather than an argument of one action, so
/// every action tolerates them and the ones that read them say so.
const SETTING_FIELDS: [&str; 3] = ["enabled", "path", "peers"];

/// The fields one action accepts on top of the settings fields. A field the
/// action does not name is a mistake the caller made, and it is refused
/// rather than quietly ignored.
pub(crate) fn action_fields(action: &str) -> &'static [&'static str] {
    match action {
        "status" | "list" => &["action"],
        "select" => &["action", "capability"],
        "negotiate" => &["action", "id"],
        "register" => &["action", "provider"],
        "enable" | "disable" => &["action", "id"],
        "remove" => &["action", "id"],
        "ask" => &[
            "action",
            "capability",
            "question",
            "tool",
            "session",
            "context",
            "arguments",
            "image",
        ],
        _ => &[],
    }
}

/// Where the peer configuration lives. A request or a saved setting names the
/// file; an empty name leaves the product's own application folder.
pub(crate) fn config_location(fields: &Value, home: &Path) -> PathBuf {
    match fields.get("path").and_then(Value::as_str).map(str::trim) {
        Some(path) if !path.is_empty() => PathBuf::from(path),
        _ => config_path(home),
    }
}

/// The peer list a setting or a request carries. A setting holds the list as
/// text, a request may carry it as an array.
fn peer_list(value: Option<&Value>) -> R<Vec<Value>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let text = match value {
        Value::Array(items) => return Ok(items.clone()),
        Value::String(text) => text.trim().to_owned(),
        _ => return Err("The peer list must be text or an array".into()),
    };
    if text.is_empty() {
        return Ok(Vec::new());
    }
    parse_json(&text)?
        .as_array()
        .cloned()
        .ok_or_else(|| "The peer list must be an array".to_owned())
}

fn checked_peer(item: &Value, settings: bool) -> R<()> {
    let peer = item.as_object().ok_or("A peer must be an object")?;
    if ["key", "key_file", "token", "token_file"]
        .iter()
        .filter(|key| peer.contains_key(**key))
        .count()
        > 1
    {
        return Err("Choose one credential source for the peer".into());
    }
    for (key, value) in peer {
        if settings && matches!(key.as_str(), "key" | "token" | "client_secret") {
            return Err("Use key_file or token_file in settings and keep inline credentials in the peer configuration".into());
        }
        let valid = match key.as_str() {
            "capabilities" | "protocols" | "args" => value
                .as_array()
                .is_some_and(|items| items.iter().all(Value::is_string)),
            "enabled" => value.is_boolean(),
            "priority" => value.as_u64().is_some_and(|n| u32::try_from(n).is_ok()),
            "token" => value.is_object(),
            "id" | "kind" | "program" | "url" | "path" | "model" | "key" | "key_file"
            | "token_file" | "token_url" | "client_id" | "client_secret" | "scope" => value
                .as_str()
                .is_some_and(|s| !s.contains(['\r', '\n', '\0'])),
            _ => return Err(format!("Unknown provider field {key:?}")),
        };
        if !valid {
            return Err(format!("Invalid provider field {key:?}"));
        }
    }
    // Validate shape without resolving credential files relative to the
    // settings editor's working directory. Only dispatch knows the base.
    let mut shape = item.clone();
    for key in ["key_file", "token_file"] {
        if let Some(file) = shape.as_object_mut().unwrap().remove(key) {
            if file.as_str().is_none_or(|s| s.trim().is_empty()) {
                return Err(format!("{key} must name a credential file"));
            }
        }
    }
    parse_provider(&shape, Path::new("."))?;
    Ok(())
}

pub(crate) fn validate_default_field(key: &str, value: &Value) -> R<()> {
    match key {
        "path" if value.as_str().is_some_and(|s| !s.contains('\0')) => Ok(()),
        "enabled" if value.is_boolean() => Ok(()),
        "peers" => {
            for item in peer_list(Some(value))? {
                checked_peer(&item, true)?;
            }
            Ok(())
        }
        _ => Err(format!("Invalid AI peer default {key:?}")),
    }
}

fn load_document(path: &Path, fields: &Value) -> R<(Value, bool)> {
    let (mut doc, stored) = match fs::read_to_string(path) {
        Ok(text) => (parse_json(&text)?, true),
        Err(e) if e.kind() == ErrorKind::NotFound => {
            let mut doc = Registry::empty().to_document();
            for peer in peer_list(fields.get("peers"))? {
                checked_peer(&peer, false)?;
                upsert(&mut doc, peer)?;
            }
            (doc, false)
        }
        Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
    };
    if !doc["providers"].is_array() {
        return Err("The provider file has no provider list".into());
    }
    if let Some(enabled) = fields.get("enabled") {
        doc["enabled"] = enabled.clone();
    }
    Ok((doc, stored))
}

fn upsert(doc: &mut Value, peer: Value) -> R<()> {
    let peers = doc["providers"]
        .as_array_mut()
        .ok_or("Missing provider list")?;
    if let Some(old) = peers.iter_mut().find(|p| p["id"] == peer["id"]) {
        *old = peer;
    } else {
        peers.push(peer);
    }
    Ok(())
}

pub(crate) fn configured(fields: &Value, home: &Path) -> R<(PathBuf, Registry)> {
    let path = config_location(fields, home);
    let (doc, _) = load_document(&path, fields)?;
    let registry = Registry::from_document(&doc, path.parent().unwrap_or(Path::new(".")))?;
    Ok((path, registry))
}

fn capability_field(fields: &Value) -> R<Capability> {
    match fields.get("capability").and_then(Value::as_str) {
        Some(name) => {
            Capability::parse(name).ok_or_else(|| format!("Unknown AI capability {name}"))
        }
        None => Ok(Capability::Text),
    }
}

fn selection_document(registry: &Registry, path: &Path, need: Capability) -> Value {
    let selection = match registry.select(need) {
        Selection::Ready(plan) => json!({
            "ready": true,
            "provider": plan.primary.id,
            "protocol": plan.protocol,
            "fallback": plan.fallback.iter().map(|p| p.id.clone()).collect::<Vec<_>>(),
        }),
        Selection::Unavailable { reason, note } => json!({
            "ready": false,
            "reason": reason.name(),
            "note": note,
        }),
    };
    json!({
        "path": path.display().to_string(),
        "capability": need.name(),
        "selection": selection,
    })
}

/// The operations entry for the optional AI peer registry. It reads and
/// writes the peer configuration, chooses a peer for a capability, reports
/// the protocol revision a peer and this build agree on, and asks a peer a
/// question. Nothing here needs AI, and nothing here sits on the path of a
/// deterministic workflow.
pub fn operation(fields: &Value, home: &Path) -> R<Value> {
    let input = fields
        .as_object()
        .ok_or("Expected an AI peer request object")?;
    let action = match fields.get("action") {
        None => "status",
        Some(Value::String(s)) if ACTIONS.contains(&s.as_str()) => s.as_str(),
        Some(Value::String(s)) => return Err(format!("Unknown AI peer action {s}")),
        _ => return Err("The AI peer action must be text".into()),
    };
    for (key, value) in input {
        if !SETTING_FIELDS.contains(&key.as_str()) && !action_fields(action).contains(&key.as_str())
        {
            return Err(format!("Unknown AI peer field {key:?} for {action}"));
        }
        match key.as_str() {
            "peers" => {
                peer_list(Some(value))?;
            }
            "path" | "enabled" => validate_default_field(key, value)?,
            "provider" | "arguments" if value.is_object() => {}
            "context" if value.is_string() => {}
            _ if value.as_str().is_some_and(|s| !s.trim().is_empty()) => {}
            _ => return Err(format!("Invalid AI peer field {key:?} for {action}")),
        }
    }
    let path = config_location(fields, home);
    let base = path.parent().unwrap_or_else(|| Path::new("."));
    let id = fields.get("id").and_then(Value::as_str).map(str::trim);
    let editing = matches!(action, "register" | "enable" | "disable" | "remove");
    let _lock = editing.then(|| lock_registry(&path)).transpose()?;
    let (mut doc, stored) = load_document(&path, fields)?;
    // Edit only the requested fields. Rebuilding the file from resolved
    // credentials would inline key_file/token_file and lose extension fields.
    match action {
        "register" => {
            let peer = match fields
                .get("provider")
                .ok_or("Registering an AI peer needs a provider")?
            {
                Value::String(text) => parse_json(text)?,
                value => value.clone(),
            };
            checked_peer(&peer, false)?;
            upsert(&mut doc, peer)?;
        }
        "enable" | "disable" => {
            let on = action == "enable";
            if let Some(id) = id {
                let mut found = false;
                for peer in doc["providers"].as_array_mut().unwrap() {
                    if peer["id"] == id {
                        peer["enabled"] = json!(on);
                        found = true;
                    }
                }
                if !found {
                    return Err(format!("No AI peer is named {id}"));
                }
            } else {
                doc["enabled"] = json!(on);
            }
        }
        "remove" => {
            let id = id.ok_or("Removing an AI peer needs an id")?;
            let peers = doc["providers"].as_array_mut().unwrap();
            let before = peers.len();
            peers.retain(|peer| peer["id"] != id);
            if peers.len() == before {
                return Err(format!("No AI peer is named {id}"));
            }
        }
        _ => {}
    }
    let registry = Registry::from_document(&doc, base)?;
    if editing {
        save_document(&path, &doc)?;
    }
    match action {
        "status" => {
            let mut report = registry.report();
            report["path"] = json!(path.display().to_string());
            report["stored"] = json!(stored);
            report["written"] = json!(false);
            Ok(report)
        }
        "list" | "register" | "enable" | "disable" | "remove" => Ok(json!({
            "path": path, "stored": stored, "written": editing,
            "ai_enabled": registry.enabled,
            "providers": registry.providers.iter().map(describe).collect::<Vec<_>>(),
        })),
        "negotiate" => {
            let peers: Vec<&Provider> = match id {
                Some(id) => registry.providers.iter().filter(|p| p.id == id).collect(),
                None => registry.providers.iter().collect(),
            };
            if peers.is_empty() {
                return Err(match id {
                    Some(id) => format!("No AI peer is named {id}"),
                    None => "No AI peer is configured".to_owned(),
                });
            }
            Ok(json!({
                "path": path.display().to_string(),
                "providers": peers.iter().map(|peer| json!({
                    "id": peer.id,
                    "kind": peer.kind.name(),
                    "understood": peer.kind.client_versions(),
                    "declared": peer.protocols,
                    "negotiated": peer.negotiate(),
                })).collect::<Vec<_>>(),
            }))
        }
        "select" => {
            let need = capability_field(fields)?;
            Ok(selection_document(&registry, &path, need))
        }
        "ask" => {
            let question = fields["question"]
                .as_str()
                .ok_or("Asking an AI peer needs a question")?;
            let mut task = Task::new(question.trim());
            task.context = fields["context"].as_str().unwrap_or_default().to_owned();
            task.tool = fields["tool"].as_str().map(String::from);
            task.session = fields["session"].as_str().map(String::from);
            task.image = fields["image"].as_str().map(String::from);
            if let Some(args) = fields.get("arguments") {
                task.arguments = match args {
                    Value::String(text) => parse_json(text)?,
                    value => value.clone(),
                };
                if !task.arguments.is_object() {
                    return Err("Tool arguments or workflow graph must be an object".into());
                }
            }
            let need = if task.image.is_some() && fields.get("capability").is_none() {
                Capability::Vision
            } else {
                capability_field(fields)?
            };
            let mut result = ask_result(&registry, &path, need, task);
            result["path"] = json!(path);
            result["capability"] = json!(need.name());
            Ok(result)
        }
        _ => unreachable!(),
    }
}

/// Answer a plain-text or multimodal goal through the configured registry,
/// selecting `Capability::Vision` when an image is attached, refreshing
/// expired OAuth tokens before dispatch (and persisting refreshed tokens
/// atomically back to `config_path` or its provider's `token_file` when
/// supplied), binding MCP tool or ACP session shapes automatically, and
/// honouring cancellation cleanly.
pub fn answer_cancellable(
    registry: &Registry,
    config_path: Option<&Path>,
    goal: &str,
    context: &str,
    image: Option<&str>,
    cancel: &AtomicBool,
) -> R<String> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Cancelled".into());
    }
    let need = if image.is_some() {
        Capability::Vision
    } else {
        Capability::Text
    };
    let plan = match registry.select(need) {
        Selection::Ready(plan) => plan,
        Selection::Unavailable { reason, note } => {
            return Err(format!("{} ({})", note, reason.name()))
        }
    };
    let mut task = Task::new(goal).with_context(context);
    task.image = image.map(String::from);
    dispatch(plan, config_path, &task, cancel).map(|(_, reply)| reply.text)
}

fn dispatch(
    plan: Plan,
    config_path: Option<&Path>,
    request: &Task,
    cancel: &AtomicBool,
) -> R<(Provider, Reply)> {
    let mut last = String::from("No configured AI answered");
    for mut provider in std::iter::once(plan.primary).chain(plan.fallback) {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if provider.kind == ProviderKind::Workflow && !request.arguments.is_object() {
            last = format!(
                "Provider {} requires a node graph and cannot answer plain prompts",
                provider.id
            );
            continue;
        }
        let transport: Box<dyn Transport> = match provider.endpoint {
            Endpoint::Http { .. } => Box::new(HttpTransport),
            Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
        };
        if let Auth::OAuth(ref token) = provider.auth {
            if token.expired(now()) {
                match refresh_token_cancellable(&provider, token, transport.as_ref(), cancel) {
                    Ok(mut fresh) => {
                        if fresh.refresh.is_none() {
                            fresh.refresh = token.refresh.clone();
                        }
                        if let Some(path) = config_path {
                            if let Err(err) = persist_oauth_token(path, &provider.id, &fresh) {
                                eprintln!(
                                    "Warning: could not persist refreshed OAuth token for {}: {err}",
                                    provider.id
                                );
                            }
                        }
                        provider.auth = Auth::OAuth(fresh);
                    }
                    Err(e) => {
                        if cancel.load(Ordering::Relaxed) {
                            return Err("Cancelled".into());
                        }
                        last = format!("OAuth token refresh failed for {}: {e}", provider.id);
                        continue;
                    }
                }
            }
        }
        let mut task = request.clone();
        match provider.kind {
            ProviderKind::Mcp => {
                if task.tool.is_none() {
                    task.tool = Some(provider.model.clone().unwrap_or_else(|| "answer".into()));
                }
                if task.arguments.is_null() {
                    let mut args = json!({"goal": task.goal});
                    if !task.context.is_empty() {
                        args["context"] = json!(task.context);
                    }
                    if let Some(img) = &task.image {
                        args["image"] = json!(img);
                    }
                    task.arguments = args;
                }
            }
            ProviderKind::Acp if task.session.is_none() => {
                let init_req = provider.envelope_request(rpc(
                    1,
                    "initialize",
                    json!({
                        "protocolVersion": crate::net::ACP_VERSION,
                        "clientInfo": {"name": "disc-library", "version": crate::net::VERSION},
                    }),
                ));
                let initialized = transport
                    .send_cancellable(&provider, &init_req, cancel)
                    .and_then(|raw| {
                        serde_json::from_slice::<Value>(&raw).map_err(|e| e.to_string())
                    })
                    .and_then(|reply| {
                        if reply["result"]["protocolVersion"] == crate::net::ACP_VERSION {
                            Ok(())
                        } else {
                            Err("The ACP peer did not accept the protocol version".to_owned())
                        }
                    });
                if let Err(e) = initialized {
                    if cancel.load(Ordering::Relaxed) {
                        return Err("Cancelled".into());
                    }
                    last = e;
                    continue;
                }
                let new_req = provider.envelope_request(rpc(2, "session/new", json!({})));
                let opened = match transport.send_cancellable(&provider, &new_req, cancel) {
                    Ok(raw) => serde_json::from_slice::<Value>(&raw).map_err(|e| e.to_string()),
                    Err(e) => Err(e),
                };
                match opened.and_then(|v| {
                    v["result"]["sessionId"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(String::from)
                        .ok_or_else(|| "ACP peer returned no sessionId".to_owned())
                }) {
                    Ok(sid) => {
                        task = task.with_session(&sid);
                    }
                    Err(e) => {
                        if cancel.load(Ordering::Relaxed) {
                            return Err("Cancelled".into());
                        }
                        last = e;
                        continue;
                    }
                }
            }
            _ => {}
        }
        match provider.call_cancellable(&task, transport.as_ref(), cancel) {
            Ok(reply) => return Ok((provider, reply)),
            Err(message) => {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Cancelled".into());
                }
                last = message;
            }
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::net::{Shutdown, TcpListener};

    fn provider(id: &str, kind: ProviderKind, url: &str, caps: &[Capability]) -> Provider {
        Provider {
            id: id.to_owned(),
            kind,
            endpoint: Endpoint::Http {
                url: url.to_owned(),
                path: kind.default_path().to_owned(),
            },
            auth: Auth::None,
            model: None,
            capabilities: caps.to_vec(),
            priority: 100,
            enabled: true,
            protocols: Vec::new(),
            oauth: OAuthSettings::default(),
        }
    }

    fn registry(providers: Vec<Provider>) -> Registry {
        Registry {
            enabled: true,
            providers,
        }
    }

    #[test]
    fn an_empty_registry_closes_the_ai_door() {
        let registry = Registry::empty();
        for capability in Capability::ALL {
            match registry.select(capability) {
                Selection::Unavailable { reason, note } => {
                    assert_eq!(reason, Reason::Disabled);
                    assert!(!note.is_empty());
                }
                Selection::Ready(_) => panic!("AI must stay closed with no peers"),
            }
        }
        let status = registry.status();
        assert!(!status.ai_enabled);
        assert_eq!(status.configured, 0);
        assert_eq!(status.usable, 0);
    }

    #[test]
    fn a_missing_configuration_file_leaves_ai_off() {
        let registry = Registry::read(Path::new("/nonexistent/providers.json")).unwrap();
        assert!(!registry.enabled);
        assert!(registry.providers.is_empty());
        assert!(!registry.select(Capability::Text).is_ready());
    }

    #[test]
    fn a_switched_off_registry_selects_nothing() {
        let mut registry = registry(vec![provider(
            "local",
            ProviderKind::Chat,
            "http://127.0.0.1:9000",
            &[Capability::Text],
        )]);
        registry.enabled = false;
        match registry.select(Capability::Text) {
            Selection::Unavailable { reason, .. } => assert_eq!(reason, Reason::Disabled),
            Selection::Ready(_) => panic!("a switched off registry must not select"),
        }
    }

    #[test]
    fn selection_prefers_the_lowest_priority_then_the_local_peer() {
        let mut far = provider(
            "far",
            ProviderKind::Chat,
            "http://peer.example:9000",
            &[Capability::Text],
        );
        far.priority = 10;
        let mut near = provider(
            "near",
            ProviderKind::Chat,
            "http://127.0.0.1:9000",
            &[Capability::Text],
        );
        near.priority = 10;
        let registry = registry(vec![far, near]);
        match registry.select(Capability::Text) {
            Selection::Ready(plan) => {
                assert_eq!(plan.primary.id, "near");
                assert_eq!(plan.fallback.len(), 1);
                assert_eq!(plan.fallback[0].id, "far");
            }
            Selection::Unavailable { reason, .. } => panic!("expected a peer, got {reason:?}"),
        }
    }

    #[test]
    fn selection_is_stable_for_the_same_registry() {
        let registry = registry(vec![
            provider("a", ProviderKind::Chat, "http://127.0.0.1:9000", &[Capability::Text]),
            provider("b", ProviderKind::Mcp, "http://127.0.0.1:9001", &[Capability::ToolUse]),
        ]);
        let first = registry.select(Capability::Text).provider_id().map(String::from);
        for _ in 0..8 {
            assert_eq!(
                registry.select(Capability::Text).provider_id().map(String::from),
                first
            );
        }
        assert_eq!(first.as_deref(), Some("a"));
    }

    #[test]
    fn a_capability_without_a_provider_reports_the_gap() {
        let registry = registry(vec![provider(
            "local",
            ProviderKind::Chat,
            "http://127.0.0.1:9000",
            &[Capability::Text],
        )]);
        match registry.select(Capability::Image) {
            Selection::Unavailable { reason, note } => {
                assert_eq!(reason, Reason::NoCapability);
                assert!(note.contains("image"));
            }
            Selection::Ready(_) => panic!("no peer offers image work"),
        }
    }

    #[test]
    fn a_disabled_provider_is_never_selected() {
        let mut peer = provider(
            "off",
            ProviderKind::Chat,
            "http://127.0.0.1:9000",
            &[Capability::Text],
        );
        peer.enabled = false;
        let registry = registry(vec![peer]);
        match registry.select(Capability::Text) {
            Selection::Unavailable { reason, .. } => assert_eq!(reason, Reason::NoCapability),
            Selection::Ready(_) => panic!("a disabled peer must not be selected"),
        }
    }

    /// A local peer that answers every connection in the clear, and the port
    /// it listens on. Each request is read whole before the answer is written,
    /// so an answer is never lost to a reset on a half-read request.
    fn answers_in_the_clear(count: usize) -> (u16, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            for _ in 0..count {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                // A short wait: an encrypted caller that never completes its
                // conversation must not hold the peer for the whole answer
                // deadline.
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let mut asked_for = Vec::new();
                let mut chunk = [0u8; 4096];
                loop {
                    match stream.read(&mut chunk) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => asked_for.extend_from_slice(&chunk[..n]),
                    }
                    if let Some(head_end) = asked_for.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&asked_for[..head_end]).into_owned();
                        let mut want = 0usize;
                        for line in head.lines() {
                            if let Some((key, value)) = line.split_once(':') {
                                if key.trim().eq_ignore_ascii_case("content-length") {
                                    want = value.trim().parse().unwrap_or(0);
                                }
                            }
                        }
                        if asked_for.len() >= head_end + 4 + want {
                            break;
                        }
                    }
                }
                let answer =
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nhello";
                let _ = stream.write_all(answer);
                let _ = stream.flush();
                let _ = stream.shutdown(Shutdown::Both);
            }
        });
        (port, handle)
    }

    /// One peer that answers in the clear is asked the same question twice,
    /// once as a plain endpoint and once as an encrypted one. The plain
    /// endpoint must be answered and the encrypted one must not, which pins
    /// the choice of transport to the endpoint scheme rather than to whether
    /// the peer is alive.
    #[test]
    fn an_encrypted_endpoint_is_chosen_and_served_encrypted() {
        let (port, clear) = answers_in_the_clear(2);
        let request = Request {
            verb: "POST".to_owned(),
            path: "/v1/chat".to_owned(),
            headers: vec![("Content-Type".to_owned(), "application/json".to_owned())],
            body: b"{}".to_vec(),
            envelope: None,
        };
        // The control leg: the same request to the same peer over a plain
        // endpoint must come back answered.
        let plain_peer = provider(
            "clear",
            ProviderKind::Chat,
            &format!("http://127.0.0.1:{port}"),
            &[Capability::Text],
        );
        assert_eq!(
            HttpTransport
                .send(&plain_peer, &request)
                .expect("a plain endpoint must be answered"),
            b"hello".to_vec()
        );
        let registry = registry(vec![provider(
            "secure",
            ProviderKind::Chat,
            &format!("https://127.0.0.1:{port}"),
            &[Capability::Text],
        )]);
        let peer = match registry.select(Capability::Text) {
            Selection::Ready(plan) => plan.primary.clone(),
            Selection::Unavailable { reason, note } => {
                panic!("an encrypted peer must be chosen, got {reason:?}: {note}")
            }
        };
        assert_eq!(registry.status().usable, 1);
        // The encrypted leg: a peer that answers in the clear cannot complete
        // an encrypted conversation, so the encrypted endpoint must report a
        // failure instead of being answered by the plain transport.
        let error = HttpTransport
            .send(&peer, &request)
            .expect_err("an encrypted endpoint must not be answered in the clear");
        assert!(!error.is_empty(), "the encrypted transport must report why");
        clear.join().unwrap();
    }

    /// The endpoint split is already covered for a plain endpoint. This adds
    /// the forms an encrypted endpoint arrives in: with a path, with an
    /// uppercase scheme and an explicit port, and with a bracketed address.
    #[test]
    fn an_encrypted_endpoint_is_split_into_its_parts() {
        let (scheme, host, port, path) = split_url("https://peer.example/v1/chat").unwrap();
        assert_eq!(scheme, "https");
        assert_eq!(host, "peer.example");
        assert_eq!(port, 443);
        assert_eq!(path, "/v1/chat");
        let (scheme, host, port, path) = split_url("HTTPS://Peer.Example:9000").unwrap();
        assert_eq!(scheme, "https");
        assert_eq!(host, "Peer.Example");
        assert_eq!(port, 9000);
        assert_eq!(path, "");
        let (scheme, host, port, path) = split_url("https://[::1]:9000/v1").unwrap();
        assert_eq!(scheme, "https");
        assert_eq!(host, "::1");
        assert_eq!(port, 9000);
        assert_eq!(path, "/v1");
    }

    #[test]
    fn an_encrypted_peer_stays_closed_when_ai_is_off() {
        let registry = registry(vec![provider(
            "secure",
            ProviderKind::Chat,
            "https://peer.example:9000",
            &[Capability::Text],
        )]);
        assert!(registry.select(Capability::Text).is_ready());
        let mut off = registry;
        off.enabled = false;
        match off.select(Capability::Text) {
            Selection::Unavailable { reason, .. } => assert_eq!(reason, Reason::Disabled),
            Selection::Ready(_) => panic!("a switched off registry must not select"),
        }
        let empty = Registry::empty();
        match empty.select(Capability::Text) {
            Selection::Unavailable { reason, .. } => assert_eq!(reason, Reason::Disabled),
            Selection::Ready(_) => panic!("an empty registry must not select"),
        }
    }

    #[test]
    fn protocol_versions_are_negotiated_to_the_newest_common_one() {
        let mut peer = provider(
            "peer",
            ProviderKind::Mcp,
            "http://127.0.0.1:9000",
            &[Capability::ToolUse],
        );
        peer.protocols = vec!["2025-03-26".to_owned(), "2025-11-25".to_owned()];
        assert_eq!(peer.negotiate().as_deref(), Some("2025-11-25"));
        peer.protocols = vec!["2025-06-18".to_owned()];
        assert_eq!(peer.negotiate().as_deref(), Some("2025-06-18"));
        peer.protocols = vec!["1999-01-01".to_owned()];
        assert_eq!(peer.negotiate(), None);
        peer.protocols = Vec::new();
        assert_eq!(peer.negotiate().as_deref(), Some("2025-11-25"));
    }

    #[test]
    fn a_peer_without_a_common_protocol_is_not_selected() {
        let mut peer = provider(
            "old",
            ProviderKind::Mcp,
            "http://127.0.0.1:9000",
            &[Capability::ToolUse],
        );
        peer.protocols = vec!["1999-01-01".to_owned()];
        let registry = registry(vec![peer]);
        match registry.select(Capability::ToolUse) {
            Selection::Unavailable { reason, note } => {
                assert_eq!(reason, Reason::NoCommonProtocol);
                assert!(note.contains("protocol"));
            }
            Selection::Ready(_) => panic!("a peer with no common protocol must not be chosen"),
        }
        assert!(registry.candidates(Capability::ToolUse).is_empty());
    }

    #[test]
    fn the_registry_parses_every_peer_shape() {
        let text = r#"{
            "enabled": true,
            "providers": [
                {"id": "keyed", "kind": "api-key", "url": "http://127.0.0.1:9000",
                 "key": "abc", "capabilities": ["text", "plan"], "priority": 5},
                {"id": "token", "kind": "oauth", "url": "http://127.0.0.1:9001",
                 "token": {"access_token": "a", "refresh_token": "r", "expires_at": 10}},
                {"id": "chat", "kind": "chat", "url": "http://127.0.0.1:9002",
                 "model": "local-model", "capabilities": ["text"]},
                {"id": "tools", "kind": "mcp", "program": "/usr/bin/peer",
                 "capabilities": ["tool"], "protocols": ["2025-06-18"]},
                {"id": "session", "kind": "acp", "program": "/usr/bin/session",
                 "capabilities": ["agent"]},
                {"id": "agents", "kind": "a2a", "url": "http://127.0.0.1:9003",
                 "capabilities": ["agent"], "protocols": ["0.2"]},
                {"id": "graph", "kind": "workflow", "url": "http://127.0.0.1:9004",
                 "capabilities": ["image"]}
            ]
        }"#;
        let registry = Registry::parse(text, Path::new(".")).unwrap();
        assert_eq!(registry.providers.len(), 7);
        assert!(registry.enabled);
        let ids: Vec<&str> = registry.providers.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["keyed", "token", "chat", "tools", "session", "agents", "graph"]
        );
        assert_eq!(registry.providers[1].auth.kind(), "oauth");
        assert_eq!(registry.providers[2].model.as_deref(), Some("local-model"));
        assert_eq!(registry.providers[3].negotiate().as_deref(), Some("2025-06-18"));
        assert_eq!(registry.providers[5].negotiate().as_deref(), Some("0.2"));
        assert!(registry.select(Capability::Text).is_ready());
        assert!(registry.select(Capability::ToolUse).is_ready());
        assert!(registry.select(Capability::Agent).is_ready());
        assert!(registry.select(Capability::Image).is_ready());
    }

    #[test]
    fn the_registry_rejects_a_broken_document() {
        assert!(Registry::parse("not json", Path::new(".")).is_err());
        assert!(Registry::parse("{}", Path::new(".")).is_err());
        assert!(Registry::parse(r#"{"providers":[{"kind":"chat"}]}"#, Path::new(".")).is_err());
        assert!(Registry::parse(
            r#"{"providers":[{"id":"x","kind":"unknown","url":"http://127.0.0.1:1"}]}"#,
            Path::new(".")
        )
        .is_err());
        assert!(Registry::parse(
            r#"{"providers":[{"id":"x","kind":"chat","url":"peer.example"}]}"#,
            Path::new(".")
        )
        .is_err());
    }

    #[test]
    fn a_credential_file_is_read_relative_to_the_configuration_file() {
        let dir = std::env::temp_dir().join(format!("providers-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("key"), "secret-value").unwrap();
        let text = r#"{"providers":[{"id":"x","kind":"api-key","url":"http://127.0.0.1:1","key_file":"key"}]}"#;
        let registry = Registry::parse(text, &dir).unwrap();
        assert_eq!(registry.providers[0].auth.bearer().as_deref(), Some("secret-value"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn unavailable_credentials_are_scoped_and_file_references_survive_a_save() {
        let base =
            std::env::temp_dir().join(format!("peer-credentials-{}-{}", std::process::id(), now()));
        fs::create_dir_all(&base).unwrap();
        fs::write(base.join("bearer"), r#"{"access_token":"private-token"}"#).unwrap();
        let doc = json!({"enabled":true, "providers":[
            {"kind":"api-key","id":"missing","url":"http://localhost","key_file":"key","priority":1,
             "capabilities":["plan","text"]},
            {"kind":"oauth","id":"other","url":"http://localhost","token_file":"bearer"}
        ]});
        let registry = Registry::parse(&doc.to_string(), &base).unwrap();
        let report = registry.report();
        assert_eq!(
            report["selection"]["plan"]["reason"],
            "credential-unavailable"
        );
        assert_eq!(report["selection"]["text"]["provider"], "other");
        assert_eq!(report["usable"], 1);
        let path = config_path(&base);
        registry.write(&path).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("private-token"));
        fs::write(base.join("key"), "private-key").unwrap();
        let restored = Registry::read(&path).unwrap();
        assert_eq!(
            restored.report()["selection"]["text"]["provider"],
            "missing"
        );
        assert_eq!(restored.to_document()["providers"][0]["key_file"], "key");
        assert!(!restored.to_document().to_string().contains("private-"));
        fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn tool_and_task_failures_are_not_answers() {
        let mcp = json!({"result":{"isError":true,"content":[{"text":"refused"}]}});
        assert_eq!(parse_value(ProviderKind::Mcp, &mcp).unwrap_err(), "refused");
        let a2a = json!({"result":{"status":{"state":"failed","message":"refused"}}});
        assert!(parse_value(ProviderKind::A2a, &a2a).is_err());
    }

    #[test]
    fn a_credential_never_appears_in_a_report() {
        let text = r#"{"providers":[{"id":"x","kind":"api-key","url":"http://127.0.0.1:1","key":"top-secret"}]}"#;
        let registry = Registry::parse(text, Path::new(".")).unwrap();
        let report = registry.report().to_string();
        assert!(!report.contains("top-secret"));
        assert!(report.contains("\"auth\":\"api-key\""));
    }

    #[test]
    fn a_credential_is_never_printed() {
        let secret = Secret::new("value");
        assert_eq!(format!("{secret:?}"), "[redacted]");
        assert_eq!(secret.expose(), "value");
    }

    #[test]
    fn an_expired_token_is_refreshed_before_it_is_used() {
        let token = OAuthToken {
            access: Secret::new("old"),
            refresh: Some(Secret::new("renew")),
            token_type: "Bearer".to_owned(),
            expires_at: Some(1_000),
        };
        assert!(token.expired(1_000));
        assert!(token.expired(999));
        assert!(!token.expired(900));
    }

    #[test]
    fn the_token_form_body_is_escaped() {
        assert_eq!(encode_form("a b"), "a+b");
        assert_eq!(encode_form("a/b"), "a%2Fb");
        assert_eq!(encode_form("a-b_c.d~e"), "a-b_c.d~e");
    }

    #[test]
    fn a_chat_request_carries_the_model_and_the_context() {
        let mut peer = provider(
            "chat",
            ProviderKind::Chat,
            "http://127.0.0.1:9000",
            &[Capability::Text],
        );
        peer.model = Some("local-model".to_owned());
        peer.auth = Auth::ApiKey(Secret::new("key"));
        let task = Task::new("Describe the picture").with_context("The picture is dark");
        let request = peer.request(&task).unwrap();
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["model"], "local-model");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "The picture is dark");
        assert_eq!(body["messages"][1]["content"], "Describe the picture");
        assert!(request
            .headers
            .iter()
            .any(|(k, v)| k == "Authorization" && v == "Bearer key"));
        assert_eq!(request.path, "/v1/chat/completions");
    }

    #[test]
    fn a_tool_peer_request_names_the_tool_and_its_arguments() {
        let peer = provider(
            "tools",
            ProviderKind::Mcp,
            "http://127.0.0.1:9000",
            &[Capability::ToolUse],
        );
        let task = Task::new("grade").with_tool("grade_frame", json!({"level": 3}));
        let request = peer.request(&task).unwrap();
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["jsonrpc"], "2.0");
        assert_eq!(body["method"], "tools/call");
        assert_eq!(body["params"]["name"], "grade_frame");
        assert_eq!(body["params"]["arguments"]["level"], 3);
    }

    #[test]
    fn a_tool_peer_without_a_tool_name_is_refused() {
        let peer = provider(
            "tools",
            ProviderKind::Mcp,
            "http://127.0.0.1:9000",
            &[Capability::ToolUse],
        );
        assert!(peer.request(&Task::new("grade")).is_err());
    }

    #[test]
    fn a_session_peer_needs_a_session_and_an_agent_peer_does_not() {
        let session = provider(
            "session",
            ProviderKind::Acp,
            "http://127.0.0.1:9000",
            &[Capability::Agent],
        );
        assert!(session.request(&Task::new("go")).is_err());
        let task = Task::new("go").with_session("s-1");
        let request = session.request(&task).unwrap();
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["method"], "session/prompt");
        assert_eq!(body["params"]["sessionId"], "s-1");
        let agent = provider(
            "agent",
            ProviderKind::A2a,
            "http://127.0.0.1:9000",
            &[Capability::Agent],
        );
        let request = agent.request(&task).unwrap();
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["method"], "message/send");
        assert_eq!(body["params"]["message"]["role"], "user");
    }

    #[test]
    fn a_workflow_peer_needs_a_graph() {
        let peer = provider(
            "graph",
            ProviderKind::Workflow,
            "http://127.0.0.1:9000",
            &[Capability::Image],
        );
        assert!(peer.request(&Task::new("render")).is_err());
        let mut task = Task::new("render");
        task.arguments = json!({"3": {"class_type": "Sampler"}});
        let request = peer.request(&task).unwrap();
        let body: Value = serde_json::from_slice(&request.body).unwrap();
        assert_eq!(body["prompt"]["3"]["class_type"], "Sampler");
    }

    #[test]
    fn every_answer_shape_is_read_into_text_and_artifacts() {
        let chat = json!({"choices":[{"message":{"content":"a picture"}}]});
        assert_eq!(
            parse_reply(ProviderKind::Chat, chat.to_string().as_bytes())
                .unwrap()
                .text,
            "a picture"
        );
        let keyed = json!({"text":"plain"});
        assert_eq!(
            parse_reply(ProviderKind::ApiKey, keyed.to_string().as_bytes())
                .unwrap()
                .text,
            "plain"
        );
        let tools = json!({"result":{"content":[{"text":"graded"}]}});
        assert_eq!(
            parse_reply(ProviderKind::Mcp, tools.to_string().as_bytes())
                .unwrap()
                .text,
            "graded"
        );
        let session = json!({"result":{"content":[{"type":"text","text":"done"}]}});
        assert_eq!(
            parse_reply(ProviderKind::Acp, session.to_string().as_bytes())
                .unwrap()
                .text,
            "done"
        );
        let agent = json!({"result":{"artifacts":[{"parts":[{"kind":"text","text":"ok"}]}]}});
        assert_eq!(
            parse_reply(ProviderKind::A2a, agent.to_string().as_bytes())
                .unwrap()
                .text,
            "ok"
        );
        let graph = json!({"outputs":{"9":{"images":[{"filename":"out.png"}]}}});
        let reply = parse_reply(ProviderKind::Workflow, graph.to_string().as_bytes()).unwrap();
        assert_eq!(reply.artifacts, vec!["out.png".to_owned()]);
    }

    #[test]
    fn an_error_answer_is_reported_with_its_message() {
        let error = json!({"error":{"code":-32601,"message":"Unknown method"}});
        let result = parse_reply(ProviderKind::Mcp, error.to_string().as_bytes());
        assert_eq!(result.unwrap_err(), "Unknown method");
    }

    #[test]
    fn an_empty_answer_is_not_a_success() {
        let empty = json!({"result":{}});
        assert!(parse_reply(ProviderKind::Mcp, empty.to_string().as_bytes()).is_err());
    }

    #[test]
    fn the_report_names_every_capability_and_hides_credentials() {
        let text = r#"{"providers":[{"id":"x","kind":"chat","url":"http://127.0.0.1:1","key":"secret","capabilities":["text"]}]}"#;
        let registry = Registry::parse(text, Path::new(".")).unwrap();
        let report = registry.report();
        assert_eq!(report["ai_enabled"], true);
        assert_eq!(report["configured"], 1);
        assert_eq!(report["selection"]["text"]["provider"], "x");
        assert_eq!(report["selection"]["image"]["reason"], "no-capability");
        assert!(!report.to_string().contains("secret"));
    }

    #[test]
    fn an_endpoint_is_split_into_its_parts() {
        let (scheme, host, port, path) = split_url("http://127.0.0.1:9000/base").unwrap();
        assert_eq!(scheme, "http");
        assert_eq!(host, "127.0.0.1");
        assert_eq!(port, 9000);
        assert_eq!(path, "/base");
        let (scheme, host, port, path) = split_url("https://peer.example").unwrap();
        assert_eq!(scheme, "https");
        assert_eq!(host, "peer.example");
        assert_eq!(port, 443);
        assert_eq!(path, "");
        assert!(split_url("peer.example").is_err());
        assert!(split_url("ftp://peer.example").is_err());
    }

    #[test]
    fn the_command_line_reports_the_registry() {
        let dir = std::env::temp_dir().join(format!("providers-cli-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = config_path(&dir);
        let args = vec!["disc-library".to_owned(), "--providers".to_owned()];
        let text = cli(&args, &path).unwrap();
        let report: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(report["ai_enabled"], false);
        assert_eq!(report["configured"], 0);
        assert!(cli(&["disc-library".to_owned()], &path).is_none());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn oauth_refresh_persists_rotating_tokens_to_providers_json_and_token_file() {
        let dir = std::env::temp_dir().join(format!(
            "providers-oauth-persist-{}-{}",
            std::process::id(),
            now()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg_path = config_path(&dir);

        // Local mock server enforcing single-use rotating refresh tokens:
        // - refresh-1 -> access-2 + refresh-2 (rejects refresh-1 if reused)
        // - refresh-2 -> access-3 + refresh-3
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let stop_srv = stop.clone();
        let refresh_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let refresh_count_srv = refresh_count.clone();
        let server_handle = thread::spawn(move || {
            listener.set_nonblocking(true).unwrap();
            let mut next_refresh = "refresh-1".to_owned();
            let mut active_access = "expired-1".to_owned();
            let mut gen = 1u64;
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                        let mut buf = vec![0u8; 8192];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                        let first_line = req.lines().next().unwrap_or("");
                        let body = req.split_once("\r\n\r\n").map(|(_, b)| b).unwrap_or("");
                        let (status, resp_body) = if first_line.starts_with("POST /token ") {
                            let expected = format!("refresh_token={next_refresh}");
                            if body.contains(&expected) {
                                gen += 1;
                                refresh_count_srv.fetch_add(1, Ordering::Relaxed);
                                active_access = format!("access-{gen}");
                                next_refresh = format!("refresh-{gen}");
                                (
                                    "200 OK",
                                    json!({
                                        "access_token": active_access,
                                        "refresh_token": next_refresh,
                                        "token_type": "Bearer",
                                        "expires_at": now() + 3600
                                    })
                                    .to_string(),
                                )
                            } else {
                                ("400 Bad Request", r#"{"error":"invalid_grant"}"#.to_owned())
                            }
                        } else if first_line.starts_with("POST /prompt ") {
                            let expected_auth = format!("Authorization: Bearer {active_access}");
                            if req.contains(&expected_auth) {
                                ("200 OK", json!({"text": format!("ok-{active_access}")}).to_string())
                            } else {
                                ("401 Unauthorized", r#"{"error":"stale_token"}"#.to_owned())
                            }
                        } else {
                            ("404 Not Found", "{}".to_owned())
                        };
                        let reply = format!(
                            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                            resp_body.len()
                        );
                        let _ = stream.write_all(reply.as_bytes());
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        // Part 1: inline `token` inside providers.json
        let initial_doc = json!({
            "enabled": true,
            "providers": [{
                "id": "rot-oauth",
                "kind": "oauth",
                "url": format!("http://127.0.0.1:{port}"),
                "path": "/prompt",
                "token_url": format!("http://127.0.0.1:{port}/token"),
                "capabilities": ["text"],
                "token": {
                    "access_token": "expired-1",
                    "refresh_token": "refresh-1",
                    "token_type": "Bearer",
                    "expires_at": 10
                }
            }]
        });
        std::fs::write(&cfg_path, serde_json::to_vec_pretty(&initial_doc).unwrap()).unwrap();

        let never = AtomicBool::new(false);
        let reg1 = Registry::read(&cfg_path).unwrap();
        let ans1 = answer_cancellable(&reg1, Some(&cfg_path), "hello", "", None, &never).unwrap();
        assert_eq!(ans1, "ok-access-2");
        assert_eq!(refresh_count.load(Ordering::Relaxed), 1);

        // Verify refreshed rotating tokens were persisted atomically back to providers.json.
        let disk1: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(disk1["providers"][0]["token"]["access_token"], "access-2");
        assert_eq!(disk1["providers"][0]["token"]["refresh_token"], "refresh-2");

        // Second request re-reads providers.json from disk and reuses access-2 without burning refresh-1.
        let reg2 = Registry::read(&cfg_path).unwrap();
        let ans2 = answer_cancellable(&reg2, Some(&cfg_path), "hello2", "", None, &never).unwrap();
        assert_eq!(ans2, "ok-access-2");
        assert_eq!(refresh_count.load(Ordering::Relaxed), 1);

        // Force expiration again -> must rotate using persisted refresh-2 -> access-3 / refresh-3.
        let mut expired_again = disk1;
        expired_again["providers"][0]["token"]["expires_at"] = json!(10);
        std::fs::write(&cfg_path, serde_json::to_vec_pretty(&expired_again).unwrap()).unwrap();
        let reg3 = Registry::read(&cfg_path).unwrap();
        let ans3 = answer_cancellable(&reg3, Some(&cfg_path), "hello3", "", None, &never).unwrap();
        assert_eq!(ans3, "ok-access-3");
        assert_eq!(refresh_count.load(Ordering::Relaxed), 2);
        let disk3: Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(disk3["providers"][0]["token"]["access_token"], "access-3");
        assert_eq!(disk3["providers"][0]["token"]["refresh_token"], "refresh-3");

        // Part 2: external `token_file` updates the referenced file without inlining the secret.
        let tok_file = dir.join("oauth.token.json");
        std::fs::write(
            &tok_file,
            r#"{"access_token":"old","refresh_token":"r-old","expires_at":10}"#,
        )
        .unwrap();
        let file_doc = json!({
            "enabled": true,
            "providers": [{
                "id": "ext-oauth",
                "kind": "oauth",
                "url": format!("http://127.0.0.1:{port}"),
                "token_file": "oauth.token.json",
                "capabilities": ["text"]
            }]
        });
        std::fs::write(&cfg_path, serde_json::to_vec_pretty(&file_doc).unwrap()).unwrap();
        let updated = OAuthToken::parse(&json!({
            "access_token": "new-file-access",
            "refresh_token": "new-file-refresh",
            "expires_in": 1800
        }))
        .unwrap();
        persist_oauth_token(&cfg_path, "ext-oauth", &updated).unwrap();
        let saved_tok: Value =
            serde_json::from_str(&std::fs::read_to_string(&tok_file).unwrap()).unwrap();
        assert_eq!(saved_tok["access_token"], "new-file-access");
        assert_eq!(saved_tok["refresh_token"], "new-file-refresh");
        assert!(saved_tok["expires_at"].as_u64().unwrap() > now());
        let saved_cfg: Value =
            serde_json::from_str(&std::fs::read_to_string(&cfg_path).unwrap()).unwrap();
        assert_eq!(saved_cfg["providers"][0]["token_file"], "oauth.token.json");
        assert!(saved_cfg["providers"][0].get("token").is_none());

        // A settings-only peer has no backing registry to reread. Two asks
        // must rotate the external file once and then reuse the new access.
        let seed_path = dir.join("unsaved.json");
        let mut expired = disk3["providers"][0]["token"].clone();
        expired["expires_at"] = json!(10);
        save_document(&tok_file, &expired).unwrap();
        let seeded = json!({
            "action":"ask", "question":"hello", "path":seed_path, "enabled":true,
            "peers":[{
                "id":"seeded", "kind":"oauth", "url":format!("http://127.0.0.1:{port}"),
                "path":"/prompt", "token_url":format!("http://127.0.0.1:{port}/token"),
                "token_file":"oauth.token.json", "capabilities":["text"]
            }]
        });
        for _ in 0..2 {
            let reply = operation(&seeded, &dir).unwrap();
            assert_eq!(reply["text"], "ok-access-4", "{reply}");
        }
        assert_eq!(refresh_count.load(Ordering::Relaxed), 3);
        assert!(!seed_path.exists());
        let rotated = parse_json(&fs::read_to_string(&tok_file).unwrap()).unwrap();
        assert_eq!(rotated["refresh_token"], "refresh-4");

        stop.store(true, Ordering::Relaxed);
        let _ = server_handle.join();
        std::fs::remove_dir_all(&dir).ok();
    }
}
