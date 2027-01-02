//! Serve controls: the MCP, ACP and A2A endpoints together with the local
//! network, overlay and mDNS discovery and binding they run over.
//!
//! The serve surface is declared once, in
//! `design/widgets/widget.disc-library.serve.dzv3`, and that declaration is
//! what fixes its geometry, its controls and its labels: the numbers and the
//! control inventory below are read from it, never restated here.
//!
//! One listener carries every endpoint on the serve address, so the surface
//! runs while any endpoint is switched on. The MCP endpoint is the tool and
//! library surface, ACP is the session control surface an agent host drives and
//! A2A is the task exchange with another instance of this program, which is
//! paired through a peer file.
//!
//! Consumer: the Connections page keeps one [`ServeControls`], paints what
//! [`ServeControls::draw`] returns, and applies the result with
//! [`ServeControls::apply`].

use crate::bridge;
use crate::design_widgets;
use crate::net;
use crate::native::Canvas;
use crate::overrides;
use crate::paint::{AMBER, CYAN, GREEN, LINE, MUTED, SOFT, WHITE};
use crate::preview_viewport::Rect;
use crate::queue::{self, Config};
use serde_json::Value as V;
use std::net::Ipv4Addr;
use std::sync::OnceLock;

/// Port the serve surface listens on when no port is set.
pub const SERVE_PORT: u16 = 18767;

/// The geometry the serve declaration declares.
///
/// Every number here is read from the declaration; none of them is restated in
/// this file, so changing the declaration changes the panel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Geometry {
    /// Radius of the corners of a control.
    pub corner_radius: i32,
    /// Height of the heading row.
    pub heading_height: i32,
    /// Padding kept between a row's text and its switch.
    pub inner_padding: i32,
    /// Space between a row's top and its label.
    pub label_offset: i32,
    /// Width of the port field.
    pub port_field_width: i32,
    /// Gap between control rows, and between the port field and its buttons.
    pub row_gap: i32,
    /// Height of a control row.
    pub row_height: i32,
    /// Width of a port stepper button.
    pub stepper_width: i32,
    /// Height of a port stepper button and of the port field.
    pub stepper_height: i32,
    /// Space between a row's top and its summary.
    pub summary_offset: i32,
    /// Width of an endpoint switch.
    pub switch_width: i32,
    /// Height of an endpoint switch.
    pub switch_height: i32,
    /// Gap between two binding choices.
    pub choice_gap: i32,
    /// Height of a binding choice.
    pub choice_height: i32,
    /// Height of one status line.
    pub status_line: i32,
    /// Smallest pointer target the declaration gives every control.
    pub pointer_target: i32,
}

impl Geometry {
    fn read(declaration: &design_widgets::Declaration) -> Result<Self, String> {
        let panel = "decoration.disc-library.serve.panel";
        let binding = "content.disc-library.serve.binding";
        let token = |path: &str| declaration.token(path).map(|value| value as i32);
        Ok(Self {
            corner_radius: token(&format!("{panel}/corner_radius_dip"))?,
            heading_height: token(&format!("{panel}/heading_height_dip"))?,
            inner_padding: token(&format!("{panel}/inner_padding_dip"))?,
            label_offset: token(&format!("{panel}/label_offset_dip"))?,
            port_field_width: token(&format!("{panel}/port_field_width_dip"))?,
            row_gap: token(&format!("{panel}/row_gap_dip"))?,
            row_height: token(&format!("{panel}/row_height_dip"))?,
            stepper_width: token(&format!("{panel}/stepper_width_dip"))?,
            stepper_height: token(&format!("{panel}/stepper_height_dip"))?,
            summary_offset: token(&format!("{panel}/summary_offset_dip"))?,
            switch_width: token(&format!("{panel}/switch_width_dip"))?,
            switch_height: token(&format!("{panel}/switch_height_dip"))?,
            choice_gap: token(&format!("{binding}/choice_gap_dip"))?,
            choice_height: token(&format!("{binding}/choice_height_dip"))?,
            status_line: token("status.disc-library.serve.summary/minimum_height_dip")?,
            pointer_target: token("widget.disc-library.serve/pointer_target_min_dip")?,
        })
    }
}

/// The geometry the serve panel draws with.
pub fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        Geometry::read(design_widgets::serve()).unwrap_or_else(|error| {
            panic!("the serve declaration is incomplete: {error}")
        })
    })
}

/// The height the serve panel paints at, so a page can reserve its space.
///
/// Every number is read from the declaration; none of them is restated here,
/// so the height follows the declaration exactly as [`ServeControls::draw`]
/// paints it.
pub fn panel_height() -> i32 {
    let geometry = geometry();
    let declaration = design_widgets::serve();
    let mut height = geometry.heading_height;
    for _ in declaration.slot_children("content") {
        height += geometry.row_height + geometry.row_gap;
    }
    for node in declaration.slot_children("actions") {
        // The stepper row paints the port buttons; only the scan button
        // adds a row of its own.
        if node.text("command").unwrap_or_default() == "scan" {
            height += node.minimum_height.unwrap_or(0) as i32 + geometry.row_gap;
        }
    }
    height += Endpoint::ALL.len() as i32 * geometry.status_line;
    height
}

/// The port range the serve declaration gives the port control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortRange {
    /// Lowest port the surface accepts.
    pub minimum: u16,
    /// Highest port the surface accepts.
    pub maximum: u16,
}

/// The port range the serve declaration declares.
pub fn port_range() -> &'static PortRange {
    static RANGE: OnceLock<PortRange> = OnceLock::new();
    RANGE.get_or_init(|| {
        let node = design_widgets::serve()
            .node("content.disc-library.serve.port")
            .expect("the serve declaration declares a port control");
        let bound = |key: &str| {
            node.number(key)
                .and_then(|value| u16::try_from(value).ok())
                .unwrap_or_else(|| panic!("the port control declares no usable {key}"))
        };
        let range = PortRange {
            minimum: bound("minimum"),
            maximum: bound("maximum"),
        };
        assert!(
            range.minimum <= range.maximum,
            "the port control declares an inverted range"
        );
        range
    })
}

/// One endpoint switch, as the declaration declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndpointSpec {
    /// The endpoint the switch turns.
    pub endpoint: Endpoint,
    /// The label the declaration gives the switch.
    pub label: &'static str,
    /// The description the declaration gives the switch.
    pub summary: &'static str,
}

/// The endpoint switches, in the order the declaration declares them.
pub fn endpoints() -> &'static [EndpointSpec] {
    static ENDPOINTS: OnceLock<Vec<EndpointSpec>> = OnceLock::new();
    ENDPOINTS.get_or_init(|| {
        let declaration = design_widgets::serve();
        let specs: Vec<EndpointSpec> = declaration
            .slot_children("content")
            .iter()
            .filter(|node| node.widget_class == "switch")
            .filter_map(|node| {
                let key = node.text("endpoint")?;
                Some(EndpointSpec {
                    endpoint: endpoint_of(key).unwrap_or_else(|error| panic!("{error}")),
                    label: node.text("label").unwrap_or(""),
                    summary: node.text("summary").unwrap_or(""),
                })
            })
            .collect();
        let declared: Vec<Endpoint> = specs.iter().map(|spec| spec.endpoint).collect();
        if declared != Endpoint::ALL.to_vec() {
            panic!(
                "the serve declaration lists the endpoints {declared:?}, not {:?}",
                Endpoint::ALL
            );
        }
        specs
    })
}

/// The endpoint a declaration key names.
fn endpoint_of(key: &str) -> Result<Endpoint, String> {
    match key {
        "mcp" => Ok(Endpoint::Mcp),
        "acp" => Ok(Endpoint::Acp),
        "a2a" => Ok(Endpoint::A2a),
        other => Err(format!("the serve declaration names the endpoint {other}")),
    }
}

/// The names the binding choice list offers, in [`Binding`] variant order.
pub fn binding_forms() -> &'static [&'static str] {
    static FORMS: OnceLock<Vec<&'static str>> = OnceLock::new();
    FORMS.get_or_init(|| {
        let node = design_widgets::serve()
            .node("content.disc-library.serve.binding")
            .expect("the serve declaration declares a binding control");
        let forms: Vec<&'static str> = node
            .properties
            .get("forms")
            .and_then(|forms| forms.as_array())
            .map(|forms| {
                forms
                    .iter()
                    .map(|form| {
                        form.as_str().unwrap_or_else(|| {
                            panic!("the binding control declares a form that is not text")
                        })
                    })
                    .collect()
            })
            .unwrap_or_else(|| panic!("the binding control declares no forms"));
        assert!(
            forms.len() >= 3,
            "the binding control offers fewer forms than the bindings"
        );
        forms
    })
}

/// An endpoint this program serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Endpoint {
    /// Tool and library access for agents.
    Mcp,
    /// Session control for a connected agent host.
    Acp,
    /// Task exchange with another instance of this program.
    A2a,
}

impl Endpoint {
    /// Every endpoint, in the order the controls list them.
    pub const ALL: [Endpoint; 3] = [Endpoint::Mcp, Endpoint::Acp, Endpoint::A2a];

    /// Name shown on the control, as the declaration gives it.
    pub fn label(&self) -> &'static str {
        spec(*self).label
    }
    /// What the endpoint carries, as the declaration gives it.
    pub fn summary(&self) -> &'static str {
        spec(*self).summary
    }
    /// HTTP route path served for this endpoint.
    pub fn path(&self) -> &'static str {
        match self {
            Endpoint::Mcp => "/mcp",
            Endpoint::Acp => "/acp",
            Endpoint::A2a => "/a2a",
        }
    }
    /// Full endpoint URL derived from a live listener address.
    ///
    /// The listener reports one address; every endpoint hangs off it under
    /// its own path, so an address that already carries a path is rebased
    /// before the endpoint path is appended.
    pub fn url(&self, address: &str) -> String {
        let trimmed = address.trim().trim_end_matches('/');
        let base = trimmed
            .strip_suffix("/mcp")
            .or_else(|| trimmed.strip_suffix("/acp"))
            .or_else(|| trimmed.strip_suffix("/a2a"))
            .unwrap_or(trimmed);
        format!("{base}{}", self.path())
    }
}

/// The declaration entry for one endpoint.
fn spec(endpoint: Endpoint) -> &'static EndpointSpec {
    endpoints()
        .iter()
        .find(|spec| spec.endpoint == endpoint)
        .expect("the serve declaration declares every endpoint")
}

/// Where the served endpoints are reachable from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binding {
    /// This machine only.
    Loopback,
    /// The tailnet address of this machine.
    Overlay(Ipv4Addr),
    /// An address on the local network of this machine.
    Lan(Ipv4Addr),
}

impl Binding {
    /// The address the listener binds besides loopback.
    ///
    /// The listener takes a loopback or a tailnet address, so a local network
    /// address names the machine for discovery instead of being bound.
    pub fn listen_address(&self) -> Option<Ipv4Addr> {
        match self {
            Self::Loopback | Self::Lan(_) => None,
            Self::Overlay(ip) => Some(*ip),
        }
    }
    /// Whether the listener can bind this choice (`Loopback` or `Overlay`).
    /// `Lan` identifies the machine's local network address for discovery only
    /// and is never bound by the listener.
    pub fn bindable(&self) -> bool {
        matches!(self, Self::Loopback | Self::Overlay(_))
    }
    /// The address this machine is reached at.
    pub fn address(&self) -> Ipv4Addr {
        match self {
            Self::Loopback => Ipv4Addr::LOCALHOST,
            Self::Overlay(ip) | Self::Lan(ip) => *ip,
        }
    }
    /// Name shown on the control, as the declaration gives it.
    pub fn label(&self) -> &'static str {
        let forms = binding_forms();
        match self {
            Self::Loopback => forms[0],
            Self::Overlay(_) => forms[1],
            Self::Lan(_) => forms[2],
        }
    }
    /// The tailnet address of this machine, when it has one.
    pub fn overlay() -> Option<Ipv4Addr> {
        net::overlay()
    }
    /// The primary local network address of this machine.
    ///
    /// A datagram socket is pointed at a documentation address so the operating
    /// system picks the route it would use, and the local address of that route
    /// is read back. Nothing is sent.
    pub fn local() -> Option<Ipv4Addr> {
        let socket = std::net::UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
        socket
            .connect((Ipv4Addr::new(192, 0, 2, 1), 9))
            .ok()?;
        match socket.local_addr().ok()? {
            std::net::SocketAddr::V4(address) => Some(*address.ip()),
            std::net::SocketAddr::V6(_) => None,
        }
    }
    /// The binding this machine serves with.
    pub fn detect() -> Self {
        Self::overlay().map(Self::Overlay).unwrap_or(Self::Loopback)
    }
}

/// A peer found by discovery or read from a pairing file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Peer {
    pub address: Ipv4Addr,
    pub port: u16,
    pub path: String,
    pub role: String,
    pub trusted: bool,
}

impl Peer {
    /// Address the peer answers on, preserving its advertised endpoint path
    /// (such as `/mcp`, `/acp`, or `/a2a`).
    pub fn url(&self) -> String {
        let path = if self.path.is_empty() {
            "/mcp"
        } else {
            self.path.as_str()
        };
        if path.starts_with('/') {
            format!("http://{}:{}{}", self.address, self.port, path)
        } else {
            format!("http://{}:{}/{}", self.address, self.port, path)
        }
    }
    /// Read a peer from a discovery record.
    ///
    /// A record without a usable address is skipped rather than guessed at.
    pub fn from_value(value: &V) -> Option<Peer> {
        let url = value.get("url")?.as_str()?;
        let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
        let (authority, raw_path) = match rest.find('/') {
            Some(pos) => (&rest[..pos], &rest[pos..]),
            None => (rest, ""),
        };
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) => (host, port.parse().ok()?),
            None => (authority, SERVE_PORT),
        };
        let path = if raw_path.is_empty() || raw_path == "/" {
            "/mcp".to_owned()
        } else {
            raw_path.to_owned()
        };
        Some(Peer {
            address: host.parse().ok()?,
            port,
            path,
            role: value
                .get("role")
                .and_then(|role| role.as_str())
                .unwrap_or("peer")
                .to_owned(),
            trusted: value
                .get("trusted")
                .and_then(|trusted| trusted.as_bool())
                .unwrap_or(false),
        })
    }
}

/// Discovery of serving peers on the local network.
#[derive(Clone, Debug, Default)]
pub struct Discovery {
    /// Whether this machine announces itself.
    pub advertise: bool,
    /// Peers found by the last scan.
    pub peers: Vec<Peer>,
}

impl Discovery {
    /// Scan the local network for serving peers.
    pub fn scan(&mut self) -> Result<Vec<Peer>, String> {
        let found = net::discover()?
            .get("peers")
            .and_then(|peers| peers.as_array())
            .cloned()
            .unwrap_or_default();
        let peers: Vec<Peer> = found.iter().filter_map(Peer::from_value).collect();
        self.peers = peers.clone();
        Ok(peers)
    }
}

/// The arguments the listener takes for a set of controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListenPlan {
    /// Address bound besides loopback, when the machine offers one.
    pub address: Option<Ipv4Addr>,
    /// Port the surface listens on.
    pub port: u16,
    /// Whether the address is announced over mDNS.
    pub announce: bool,
}

/// The whole serve surface: which endpoints run, where they bind and how they
/// are found.
#[derive(Clone, Debug)]
pub struct ServeControls {
    /// Whether each endpoint is switched on, in [`Endpoint::ALL`] order.
    pub enabled: [bool; Endpoint::ALL.len()],
    /// Where the endpoints are reachable from.
    pub binding: Binding,
    /// Port the surface listens on.
    pub port: u16,
    /// Discovery of serving peers.
    pub discovery: Discovery,
}

impl ServeControls {
    /// Read the controls from a saved configuration.
    ///
    /// The configuration carries every endpoint switch, the binding and the
    /// announcement.
    pub fn load(cfg: &Config) -> Self {
        let overlay = if cfg.share { Binding::overlay() } else { None };
        Self {
            enabled: [cfg.mcp, cfg.extra.serve_acp, cfg.extra.serve_a2a],
            binding: overlay.map(Binding::Overlay).unwrap_or(Binding::Loopback),
            port: overrides::resolve_serve_port(&cfg.extra)
                .value
                .unwrap_or(SERVE_PORT),
            discovery: Discovery {
                advertise: cfg.advertise,
                peers: Vec::new(),
            },
        }
    }

    /// Write the controls back into a configuration.
    ///
    /// Writes every endpoint switch, the binding, the announcement and the
    /// port.
    pub fn store(&self, cfg: &mut Config) {
        cfg.mcp = self.enabled[Endpoint::Mcp as usize];
        cfg.extra.serve_acp = self.enabled[Endpoint::Acp as usize];
        cfg.extra.serve_a2a = self.enabled[Endpoint::A2a as usize];
        cfg.share = matches!(self.binding, Binding::Overlay(_));
        cfg.advertise = self.discovery.advertise;
        cfg.extra.serve_port = (self.port != SERVE_PORT).then_some(self.port);
    }

    /// Switch an endpoint. Returns whether it is now on.
    pub fn toggle(&mut self, endpoint: Endpoint) -> bool {
        let slot = &mut self.enabled[endpoint as usize];
        *slot = !*slot;
        *slot
    }

    /// Change where the endpoints are reachable from.
    pub fn set_binding(&mut self, binding: Binding) {
        self.binding = binding;
    }

    /// Change the port the surface listens on.
    pub fn set_port(&mut self, port: u16) -> Result<(), String> {
        let range = port_range();
        if port < range.minimum || port > range.maximum {
            return Err(format!(
                "Use a port between {} and {}",
                range.minimum, range.maximum
            ));
        }
        self.port = port;
        Ok(())
    }

    /// Step the port by a number of ports.
    pub fn step_port(&mut self, steps: i32) -> Result<(), String> {
        let range = port_range();
        let port = self.port as i64 + steps as i64;
        if port < range.minimum as i64 || port > range.maximum as i64 {
            return Err(format!(
                "Use a port between {} and {}",
                range.minimum, range.maximum
            ));
        }
        self.port = port as u16;
        Ok(())
    }

    /// Switch discovery on or off. Announcing needs an address to announce.
    pub fn set_discovery(&mut self, on: bool) -> Result<(), String> {
        if on && self.binding.listen_address().is_none() {
            return Err("Turn on private network access to announce over mDNS".into());
        }
        self.discovery.advertise = on;
        Ok(())
    }

    /// Check the controls before they are applied.
    pub fn validate(&self) -> Result<(), String> {
        let range = port_range();
        if self.port < range.minimum || self.port > range.maximum {
            return Err(format!(
                "Use a port between {} and {}",
                range.minimum, range.maximum
            ));
        }
        if self.discovery.advertise && self.binding.listen_address().is_none() {
            return Err("Turn on private network access to announce over mDNS".into());
        }
        Ok(())
    }

    /// The arguments the listener takes for these controls.
    pub fn listen_plan(&self) -> ListenPlan {
        ListenPlan {
            address: self.binding.listen_address(),
            port: self.port,
            announce: self.discovery.advertise && self.binding.listen_address().is_some(),
        }
    }

    /// Find the live URL reported by the running listener for `endpoint`, if any.
    fn live_url_for<'a>(endpoint: Endpoint, live_addresses: &'a [String]) -> Option<&'a str> {
        let suffix = endpoint.path();
        live_addresses
            .iter()
            .map(String::as_str)
            .find(|url| url.trim_end_matches('/').ends_with(suffix))
    }

    /// A truthful status line and color for one endpoint.
    ///
    /// `live_addresses` holds the exact endpoint URLs reported by the running
    /// listener (`bridge::State::addresses()`), empty when stopped. Never
    /// paints an unapplied toggle as a live URL and never reports a still-live
    /// endpoint as off before Apply.
    pub fn status_detail(&self, endpoint: Endpoint, live_addresses: &[String]) -> (String, u32) {
        let line = self.status(endpoint, live_addresses);
        let pending_on = self.enabled[endpoint as usize];
        let color = match (Self::live_url_for(endpoint, live_addresses).is_some(), pending_on) {
            (true, true) => GREEN,
            (true, false) | (false, true) => AMBER,
            (false, false) => MUTED,
        };
        (line, color)
    }

    /// A neutral status line for one endpoint.
    ///
    /// `live_addresses` holds the exact endpoint URLs reported by the running
    /// listener, empty while it is stopped, so the line never claims an
    /// address the surface does not have.
    pub fn status(&self, endpoint: Endpoint, live_addresses: &[String]) -> String {
        let pending_on = self.enabled[endpoint as usize];
        match (Self::live_url_for(endpoint, live_addresses), pending_on) {
            (Some(url), true) => format!("{}  {}", endpoint.label(), url),
            (Some(url), false) => format!("{}  {} (pending off)", endpoint.label(), url),
            (None, true) => format!("{}  Pending apply", endpoint.label()),
            (None, false) => format!("{}  Off", endpoint.label()),
        }
    }

    /// Start or stop the listener to match the controls.
    ///
    /// The endpoint switches, port, binding, and announcement flags go into
    /// the state's configuration; the listener runs while any endpoint is on.
    pub fn apply(&self, state: &mut bridge::State) -> String {
        let plan = self.listen_plan();
        state.apply_serve_plan(self.enabled, plan.port, plan.address.is_some(), plan.announce)
    }

    /// Whether a peer is paired for task exchange.
    pub fn paired(&self) -> bool {
        queue::home().join("worker.peer").is_file()
    }

    /// Scan the local network for serving peers.
    pub fn scan(&mut self) -> Result<Vec<Peer>, String> {
        self.discovery.scan()
    }

    /// The choices the binding control offers, with the addresses this machine
    /// has.
    pub fn binding_options(&self) -> Vec<Binding> {
        let mut options = vec![Binding::Loopback];
        if let Some(ip) = Binding::overlay() {
            options.push(Binding::Overlay(ip));
        }
        if let Some(ip) = Binding::local() {
            options.push(Binding::Lan(ip));
        }
        options
    }

    /// Paint the serve controls and return the rectangle of every control so
    /// the page can bind pointer events to them.
    ///
    /// The panel is painted from the declaration: every label and every number
    /// comes from `design/widgets/widget.disc-library.serve.dzv3`, so a control
    /// the declaration adds appears here without a change to this file.
    pub fn draw(
        &mut self,
        canvas: &mut Canvas,
        area: Rect,
        live_addresses: &[String],
    ) -> Vec<(Control, Rect)> {
        let declaration = design_widgets::serve();
        let geometry = geometry();
        let mut regions = Vec::new();
        let mut y = area.y;
        canvas.txt(
            area.x,
            y,
            area.w,
            declaration.root().text("title").unwrap_or_default(),
            18,
            true,
            WHITE,
        );
        y += geometry.heading_height;
        for node in declaration.slot_children("content") {
            match node.widget_class.as_str() {
                "switch" => {
                    y = self.draw_switch_row(canvas, node, area, y, &mut regions);
                }
                "choice_list" => {
                    y = self.draw_choice_row(canvas, node, area, y, &mut regions);
                }
                "stepper" => {
                    y = self.draw_stepper_row(canvas, node, area, y, &mut regions);
                }
                other => panic!(
                    "the serve declaration gives the node {} the widget class {}",
                    node.id, other
                ),
            }
        }
        for node in declaration.slot_children("actions") {
            match node.text("command").unwrap_or_default() {
                // The stepper row paints its own buttons from these nodes.
                "port_lower" | "port_raise" => {}
                "scan" => {
                    let button = Rect::new(
                        area.x,
                        y,
                        node.minimum_width.expect("the scan button declares a width") as i32,
                        node.minimum_height
                            .expect("the scan button declares a height") as i32,
                    );
                    canvas.panel(
                        button.x,
                        button.y,
                        button.w,
                        button.h,
                        geometry.corner_radius,
                        LINE,
                        LINE,
                    );
                    match (node.text("icon"), node.text("label")) {
                        (Some(icon), Some(label)) => {
                            canvas.icon(
                                button.x + button.h / 2,
                                button.y + button.h / 2,
                                icon,
                                WHITE,
                            );
                            canvas.center(
                                button.x + button.h,
                                button.y,
                                button.w - button.h,
                                button.h,
                                label,
                                12,
                                false,
                                WHITE,
                            );
                        }
                        (_, Some(label)) => {
                            canvas.center(
                                button.x,
                                button.y,
                                button.w,
                                button.h,
                                label,
                                12,
                                false,
                                WHITE,
                            );
                        }
                        _ => {}
                    }
                    regions.push((Control::Scan, button));
                    y += button.h + geometry.row_gap;
                }
                other => panic!(
                    "the serve declaration gives the action {} the command {}",
                    node.id, other
                ),
            }
        }
        for endpoint in Endpoint::ALL {
            let (line, color) = self.status_detail(endpoint, live_addresses);
            canvas.txt(area.x, y, area.w, &line, 12, false, color);
            y += geometry.status_line;
        }
        regions
    }

    /// Paint one switch row and return the y the next row starts at.
    fn draw_switch_row(
        &mut self,
        canvas: &mut Canvas,
        node: &design_widgets::Node,
        area: Rect,
        y: i32,
        regions: &mut Vec<(Control, Rect)>,
    ) -> i32 {
        let geometry = geometry();
        let row = Rect::new(area.x, y, area.w, geometry.row_height);
        let switch = Rect::new(
            row.right() - geometry.switch_width,
            row.y + (row.h - geometry.switch_height) / 2,
            geometry.switch_width,
            geometry.switch_height,
        );
        let text = row.w - geometry.switch_width - geometry.inner_padding;
        match node.text("endpoint") {
            Some(key) => {
                let endpoint = endpoint_of(key).unwrap_or_else(|error| panic!("{error}"));
                let on = self.enabled[endpoint as usize];
                canvas.txt(
                    row.x,
                    row.y + geometry.label_offset,
                    text,
                    endpoint.label(),
                    15,
                    true,
                    WHITE,
                );
                canvas.txt(
                    row.x,
                    row.y + geometry.summary_offset,
                    text,
                    endpoint.summary(),
                    11,
                    false,
                    MUTED,
                );
                draw_switch(canvas, switch, on);
                regions.push((Control::Endpoint(endpoint), switch));
            }
            None => {
                let state = if self.discovery.advertise {
                    node.text("on_state").unwrap_or_default()
                } else {
                    node.text("off_state").unwrap_or_default()
                };
                canvas.txt(
                    row.x,
                    row.y + geometry.label_offset,
                    text,
                    node.text("label").unwrap_or_default(),
                    15,
                    true,
                    WHITE,
                );
                canvas.txt(
                    row.x,
                    row.y + geometry.summary_offset,
                    text,
                    state,
                    11,
                    false,
                    MUTED,
                );
                draw_switch(canvas, switch, self.discovery.advertise);
                regions.push((Control::Discovery, switch));
            }
        }
        y + row.h + geometry.row_gap
    }

    /// Paint the binding choice row and return the y the next row starts at.
    fn draw_choice_row(
        &mut self,
        canvas: &mut Canvas,
        node: &design_widgets::Node,
        area: Rect,
        y: i32,
        regions: &mut Vec<(Control, Rect)>,
    ) -> i32 {
        let geometry = geometry();
        let row = Rect::new(area.x, y, area.w, geometry.row_height);
        canvas.txt(
            row.x,
            row.y + geometry.label_offset,
            row.w,
            node.text("label").unwrap_or_default(),
            15,
            true,
            WHITE,
        );
        let options = self.binding_options();
        let cell = (row.w / options.len().max(1) as i32).max(1);
        for (index, option) in options.iter().enumerate() {
            let choice = Rect::new(
                row.x + index as i32 * cell,
                row.y + row.h - geometry.choice_height,
                cell - geometry.choice_gap,
                geometry.choice_height,
            );
            let bindable = option.bindable();
            let chosen = bindable && *option == self.binding;
            let (face, ink) = if chosen {
                (CYAN, WHITE)
            } else if !bindable {
                (LINE, MUTED)
            } else {
                (LINE, SOFT)
            };
            let caption = if bindable {
                option.label()
            } else {
                "Local (discovery)"
            };
            canvas.panel(
                choice.x,
                choice.y,
                choice.w,
                choice.h,
                geometry.corner_radius,
                face,
                face,
            );
            canvas.center(
                choice.x,
                choice.y,
                choice.w,
                choice.h,
                caption,
                10,
                chosen,
                ink,
            );
            regions.push((Control::Binding(index), choice));
        }
        y + row.h + geometry.row_gap
    }

    /// Paint the port row and return the y the next row starts at.
    fn draw_stepper_row(
        &mut self,
        canvas: &mut Canvas,
        node: &design_widgets::Node,
        area: Rect,
        y: i32,
        regions: &mut Vec<(Control, Rect)>,
    ) -> i32 {
        let geometry = geometry();
        let declaration = design_widgets::serve();
        let glyph = |command: &str| {
            declaration
                .slot_children("actions")
                .iter()
                .find(|action| action.text("command") == Some(command))
                .and_then(|action| action.text("glyph"))
                .unwrap_or_default()
        };
        let row = Rect::new(area.x, y, area.w, geometry.row_height);
        let field_y = row.y + (row.h - geometry.stepper_height) / 2;
        let up = Rect::new(
            row.right() - geometry.stepper_width,
            field_y,
            geometry.stepper_width,
            geometry.stepper_height,
        );
        let down = Rect::new(
            up.x - geometry.row_gap - geometry.stepper_width,
            field_y,
            geometry.stepper_width,
            geometry.stepper_height,
        );
        let field = Rect::new(
            down.x - geometry.row_gap - geometry.port_field_width,
            field_y,
            geometry.port_field_width,
            geometry.stepper_height,
        );
        canvas.txt(
            row.x,
            row.y + geometry.label_offset,
            field.x - row.x - geometry.row_gap,
            node.text("label").unwrap_or_default(),
            15,
            true,
            WHITE,
        );
        canvas.panel(
            field.x,
            field.y,
            field.w,
            field.h,
            geometry.corner_radius,
            LINE,
            LINE,
        );
        canvas.center(
            field.x,
            field.y,
            field.w,
            field.h,
            &self.port.to_string(),
            14,
            true,
            WHITE,
        );
        canvas.panel(
            down.x,
            down.y,
            down.w,
            down.h,
            geometry.corner_radius,
            LINE,
            LINE,
        );
        canvas.center(
            down.x,
            down.y,
            down.w,
            down.h,
            glyph("port_lower"),
            16,
            true,
            WHITE,
        );
        canvas.panel(up.x, up.y, up.w, up.h, geometry.corner_radius, LINE, LINE);
        canvas.center(
            up.x,
            up.y,
            up.w,
            up.h,
            glyph("port_raise"),
            16,
            true,
            WHITE,
        );
        regions.push((Control::PortDown, down));
        regions.push((Control::PortUp, up));
        y + row.h + geometry.row_gap
    }
}

/// A control the serve panel owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// An endpoint switch.
    Endpoint(Endpoint),
    /// A binding choice, by position in [`ServeControls::binding_options`].
    Binding(usize),
    /// The discovery switch.
    Discovery,
    /// Lower the port.
    PortDown,
    /// Raise the port.
    PortUp,
    /// The scan button.
    Scan,
}

fn draw_switch(canvas: &mut Canvas, rect: Rect, on: bool) {
    let edge = if on { GREEN } else { LINE };
    canvas.panel(rect.x, rect.y, rect.w, rect.h, rect.h / 2, edge, edge);
    let knob = if on { rect.right() - rect.h } else { rect.x };
    let fill = if on { WHITE } else { SOFT };
    canvas.panel(knob + 2, rect.y + 2, rect.h - 4, rect.h - 4, (rect.h - 4) / 2, fill, fill);
}

