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
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

static PROVIDERS_WRITE_LOCK: Mutex<()> = Mutex::new(());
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
pub struct Secret(Vec<u8>);

impl Secret {
    pub fn new(value: impl AsRef<[u8]>) -> Self {
        Self(value.as_ref().to_vec())
    }

    pub fn expose(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("")
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[redacted]")
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        for byte in self.0.iter_mut() {
            *byte = 0;
        }
        self.0.shrink_to_fit();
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
}

impl Auth {
    pub fn bearer(&self) -> Option<String> {
        match self {
            Self::None => None,
            Self::ApiKey(key) => Some(key.expose().to_owned()),
            Self::OAuth(token) => Some(format!("{} {}", token.token_type, token.access.expose())),
        }
    }

    pub fn kind(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::ApiKey(_) => "api-key",
            Self::OAuth(_) => "oauth",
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
        if let Some(value) = self.auth.bearer() {
            let header = match &self.auth {
                Auth::ApiKey(_) => format!("Bearer {value}"),
                Auth::OAuth(_) => value,
                Auth::None => unreachable!(),
            };
            out.push(("Authorization".to_owned(), header));
        }
        out
    }

    /// Build the wire request for a task.
    pub fn request(&self, task: &Task) -> R<Request> {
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
        crate::net::in_process(&envelope)
            .map(|answer| answer.to_string().into_bytes())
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
        let value: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let enabled = value["enabled"].as_bool().unwrap_or(true);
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
                p.enabled
                    && p.supports(need)
                    && p.negotiate().is_some()
                    && p.transport_ready()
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

fn describe(provider: &Provider) -> Value {
    json!({
        "id": provider.id,
        "kind": provider.kind.name(),
        "auth": provider.auth.kind(),
        "capabilities": provider.capabilities.iter().map(|c| c.name()).collect::<Vec<_>>(),
        "local": provider.local(),
        "ready": provider.transport_ready(),
        "priority": provider.priority,
        "protocol": provider.negotiate(),
        "endpoint": match &provider.endpoint {
            Endpoint::Http { url, path } => json!({"kind": "http", "url": url, "path": path}),
            Endpoint::Stdio { program, .. } => json!({"kind": "program", "program": program}),
        },
    })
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
        let secret = Secret::new(read_secret(&base.join(file))?);
        if secret.is_empty() {
            return Err("The credential file is empty".into());
        }
        return Ok(Auth::ApiKey(secret));
    }
    if let Some(token) = value["token"].as_object() {
        return Ok(Auth::OAuth(OAuthToken::parse(&Value::Object(token.clone()))?));
    }
    if let Some(file) = value["token_file"].as_str().filter(|s| !s.is_empty()) {
        let path = base.join(file);
        let text = fs::read_to_string(&path).map_err(|e| format!("Cannot read the token: {e}"))?;
        let token: Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        return Ok(Auth::OAuth(OAuthToken::parse(&token)?));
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
    OAuthToken::parse(&value)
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
    let write_res = (|| -> R<()> {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = file.set_permissions(fs::Permissions::from_mode(0o600));
        }
        file.write_all(bytes)
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        let _ = file.sync_all();
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        #[cfg(windows)]
        {
            let _ = err;
            let _ = fs::remove_file(path);
            if let Err(err2) = fs::rename(&tmp, path) {
                let _ = fs::remove_file(&tmp);
                return Err(format!("Cannot replace {}: {err2}", path.display()));
            }
        }
        #[cfg(not(windows))]
        {
            let _ = fs::remove_file(&tmp);
            return Err(format!("Cannot replace {}: {err}", path.display()));
        }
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
    let _guard = PROVIDERS_WRITE_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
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
                    capability = Capability::parse(name).unwrap_or(Capability::Text);
                }
            }
            "--refresh" => refresh = true,
            _ => {}
        }
        index += 1;
    }
    if let Some(question) = question {
        return Some(ask_peer(
            &registry,
            config,
            capability,
            &question,
            context,
            tool,
            session,
        ));
    }
    if refresh {
        return Some(refresh_peer(&registry, config));
    }
    Some(registry.report().to_string())
}

/// Ask the chosen peer and report its answer.
fn ask_peer(
    registry: &Registry,
    config: &Path,
    capability: Capability,
    question: &str,
    context: Option<String>,
    tool: Option<String>,
    session: Option<String>,
) -> String {
    let mut plan = match registry.select(capability) {
        Selection::Ready(plan) => plan,
        Selection::Unavailable { reason, note } => {
            return json!({"ok": false, "reason": reason.name(), "note": note}).to_string()
        }
    };
    let mut task = Task::new(question);
    if let Some(context) = context {
        task = task.with_context(&context);
    }
    if let Some(name) = tool {
        task = task.with_tool(&name, Value::Object(Default::default()));
    }
    if let Some(session) = session {
        task = task.with_session(&session);
    }
    let transport: Box<dyn Transport> = match &plan.primary.endpoint {
        Endpoint::Http { .. } => Box::new(HttpTransport),
        Endpoint::Stdio { .. } => Box::new(StdioTransport::new()),
    };
    if let Auth::OAuth(ref token) = plan.primary.auth {
        if token.expired(now()) {
            match refresh_token(&plan.primary, token, transport.as_ref()) {
                Ok(mut fresh) => {
                    if fresh.refresh.is_none() {
                        fresh.refresh = token.refresh.clone();
                    }
                    let _ = persist_oauth_token(config, &plan.primary.id, &fresh);
                    plan.primary.auth = Auth::OAuth(fresh);
                }
                Err(error) => {
                    return json!({
                        "ok": false,
                        "provider": plan.primary.id,
                        "error": format!("OAuth token refresh failed: {error}"),
                    })
                    .to_string();
                }
            }
        }
    }
    match plan.primary.call(&task, transport.as_ref()) {
        Ok(reply) => json!({
            "ok": true,
            "provider": plan.primary.id,
            "protocol": plan.protocol,
            "text": reply.text,
            "artifacts": reply.artifacts,
        })
        .to_string(),
        Err(error) => json!({
            "ok": false,
            "provider": plan.primary.id,
            "error": error,
        })
        .to_string(),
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
    let mut last = String::from("No configured AI answered");
    for mut provider in std::iter::once(plan.primary).chain(plan.fallback) {
        if cancel.load(Ordering::Relaxed) {
            return Err("Cancelled".into());
        }
        if provider.kind == ProviderKind::Workflow {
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
        let mut task = Task::new(goal);
        if !context.is_empty() {
            task = task.with_context(context);
        }
        if let Some(img) = image {
            task.image = Some(img.to_owned());
        }
        match provider.kind {
            ProviderKind::Mcp => {
                let tool_name = provider.model.as_deref().unwrap_or("answer");
                let mut args = json!({"goal": goal});
                if !context.is_empty() {
                    args["context"] = json!(context);
                }
                if let Some(img) = image {
                    args["image"] = json!(img);
                }
                task = task.with_tool(tool_name, args);
            }
            ProviderKind::Acp => {
                let init_req = provider.envelope_request(rpc(
                    1,
                    "initialize",
                    json!({
                        "protocolVersion": "1",
                        "clientInfo": {"name": "disc-library", "version": crate::net::VERSION},
                    }),
                ));
                if let Err(e) = transport.send_cancellable(&provider, &init_req, cancel) {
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
            Ok(reply) => return Ok(reply.text),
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

