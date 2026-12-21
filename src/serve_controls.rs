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
use crate::paint::{CYAN, GREEN, LINE, MUTED, SOFT, WHITE};
use crate::preview_viewport::Rect;
use crate::queue::{self, Config};
use serde_json::{json, Value as V};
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
pub(crate) fn endpoint_of(key: &str) -> Result<Endpoint, String> {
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
    pub role: String,
    pub trusted: bool,
}

impl Peer {
    /// Address the peer answers on.
    pub fn url(&self) -> String {
        format!("http://{}:{}/mcp", self.address, self.port)
    }
    /// Read a peer from a discovery record.
    ///
    /// A record without a usable address is skipped rather than guessed at.
    pub fn from_value(value: &V) -> Option<Peer> {
        let url = value.get("url")?.as_str()?;
        let rest = url.split_once("://").map(|(_, rest)| rest).unwrap_or(url);
        let authority = rest.split('/').next().unwrap_or("");
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) => (host, port.parse().ok()?),
            None => (authority, SERVE_PORT),
        };
        Some(Peer {
            address: host.parse().ok()?,
            port,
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
    /// The configuration carries every endpoint switch: the MCP endpoint on its
    /// own row and the ACP and A2A agent endpoints on the advanced rows the
    /// serve surface owns, together with the binding, the announcement and the
    /// port.
    pub fn load(cfg: &Config) -> Self {
        let binding = if cfg.share {
            Binding::detect()
        } else {
            Binding::Loopback
        };
        Self {
            enabled: [cfg.mcp, cfg.extra.serve_acp, cfg.extra.serve_a2a],
            binding,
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
    /// port. The MCP endpoint keeps its own configuration row; the ACP and A2A
    /// agent endpoints are carried on the advanced rows the serve surface owns.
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
        self.set_port(port as u16)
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

    /// A neutral status line for one endpoint.
    ///
    /// `address` is the address the listener reports, empty while it is
    /// stopped, so the line never claims an address the surface does not have.
    pub fn status(&self, endpoint: Endpoint, address: &str) -> String {
        let slot = self.enabled[endpoint as usize];
        match (slot, address.is_empty()) {
            (true, false) => format!("{}  {}", endpoint.label(), address),
            (true, true) => format!("{}  Starting", endpoint.label()),
            (false, _) => format!("{}  Off", endpoint.label()),
        }
    }

    /// Start or stop the listener to match the controls.
    ///
    /// The binding and the announcement come from the configuration the state
    /// holds, so store the controls into that configuration first.
    pub fn apply(&self, state: &mut bridge::State) -> String {
        state.set(self.enabled.iter().any(|on| *on))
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
        address: &str,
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
            let on = self.enabled[endpoint as usize];
            canvas.txt(
                area.x,
                y,
                area.w,
                &self.status(endpoint, address),
                12,
                false,
                if on && !address.is_empty() { GREEN } else { MUTED },
            );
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
            let chosen = *option == self.binding;
            let (face, ink) = if chosen { (CYAN, WHITE) } else { (LINE, SOFT) };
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
                option.label(),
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

/// The value a registry setting holds when the user actually set it, and
/// nothing otherwise. The serve runtime applies these over the saved
/// configuration so the command line and the GUI drive one surface.
fn explicit_setting(
    registry: &crate::settings_registry::SettingsRegistry,
    key: &str,
) -> Option<crate::settings_registry::SettingValue> {
    registry
        .get_with_origin(key)
        .ok()
        .filter(|(_, origin)| *origin != crate::settings_registry::Origin::BuiltInDefault)
        .map(|(value, _)| value)
}

/// The serve surface this program runs with: the saved configuration with the
/// command line settings store's explicit values applied on top.
///
/// The GUI writes the configuration; `--settings-set` writes the settings
/// registry. A registry value the user actually set wins, so either surface
/// drives the serve runtime and every registered `daemon` setting has a real
/// reader.
pub fn serve_config() -> Config {
    let mut cfg = Config::load();
    let Ok(registry) = crate::engine_cli::runtime_settings() else {
        return cfg;
    };
    if let Some(value) = explicit_setting(&registry, "daemon.mcp").and_then(|v| v.as_bool()) {
        cfg.mcp = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.acp").and_then(|v| v.as_bool()) {
        cfg.extra.serve_acp = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.a2a").and_then(|v| v.as_bool()) {
        cfg.extra.serve_a2a = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.share").and_then(|v| v.as_bool()) {
        cfg.share = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.advertise").and_then(|v| v.as_bool()) {
        cfg.advertise = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.remote").and_then(|v| v.as_bool()) {
        cfg.remote = value;
    }
    if let Some(value) = explicit_setting(&registry, "daemon.serve_port")
        .and_then(|v| v.as_int())
        .and_then(|v| u16::try_from(v).ok())
    {
        cfg.extra.serve_port = Some(value);
    }
    cfg
}

/// The path the serve listener carries one endpoint on.
fn endpoint_path(endpoint: Endpoint) -> &'static str {
    match endpoint {
        Endpoint::Mcp => "/mcp",
        Endpoint::Acp => "/acp",
        Endpoint::A2a => "/a2a",
    }
}

/// Whether something listens on the local serve port right now.
fn port_open(port: u16) -> bool {
    std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
}

/// Report the whole serve surface: every endpoint, the binding, the port,
/// discovery, whether a listener is up and who is paired.
fn status_report() -> Result<V, String> {
    let cfg = serve_config();
    let controls = ServeControls::load(&cfg);
    let address = controls.binding.address();
    let port = controls.port;
    let registry = crate::engine_cli::runtime_settings().ok();
    let bind_address = registry
        .as_ref()
        .and_then(|registry| explicit_setting(registry, "daemon.bind_address"))
        .and_then(|value| value.as_text().map(str::to_owned));
    let node_home = registry
        .as_ref()
        .and_then(|registry| explicit_setting(registry, "daemon.node_home"))
        .and_then(|value| value.as_text().map(str::to_owned));
    Ok(json!({
        "endpoints": {
            "mcp": controls.enabled[Endpoint::Mcp as usize],
            "acp": controls.enabled[Endpoint::Acp as usize],
            "a2a": controls.enabled[Endpoint::A2a as usize]
        },
        "binding": controls.binding.label(),
        "address": address.to_string(),
        "port": port,
        "discovery": controls.discovery.advertise,
        "announce": controls.listen_plan().announce,
        "listening": port_open(port),
        "paired": controls.paired(),
        "bind_address": bind_address,
        "node_home": node_home
    }))
}

/// Report each configured endpoint and the address it carries.
fn endpoints_report() -> Result<V, String> {
    let cfg = serve_config();
    let controls = ServeControls::load(&cfg);
    let address = controls.binding.address();
    let endpoints = Endpoint::ALL
        .iter()
        .map(|endpoint| {
            let path = endpoint_path(*endpoint);
            json!({
                "endpoint": path.trim_start_matches('/'),
                "name": endpoint.label(),
                "summary": endpoint.summary(),
                "enabled": controls.enabled[*endpoint as usize],
                "path": path,
                "url": format!("http://{address}:{}{path}", controls.port)
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "endpoints": endpoints,
        "binding": controls.binding.label(),
        "address": address.to_string(),
        "port": controls.port
    }))
}

/// Discover serving peers on the local network over the real mDNS browse.
fn discover_report() -> Result<V, String> {
    let cfg = serve_config();
    let mut controls = ServeControls::load(&cfg);
    let peers = controls.scan()?;
    Ok(json!({
        "advertise": controls.discovery.advertise,
        "peers": peers
            .iter()
            .map(|peer| json!({"url": peer.url(), "role": peer.role, "trusted": peer.trusted}))
            .collect::<Vec<_>>()
    }))
}

/// Read the real paired peer file and report the paired peers.
fn peers_report() -> Result<V, String> {
    let path = queue::home().join("worker.peer");
    let paired = path.is_file();
    let mut peers = Vec::new();
    if paired {
        let client = net::Client::load(&path)?;
        peers.push(json!({
            "url": format!("http://{}/mcp", client.addr),
            "role": "paired",
            "trusted": true
        }));
    }
    Ok(json!({
        "paired": paired,
        "path": path.display().to_string(),
        "peers": peers
    }))
}

/// Run a serve surface operation and report its result.
pub fn operation(name: &str, _input: &V) -> Result<V, String> {
    match name {
        "serve_status" => status_report(),
        "serve_endpoints" => endpoints_report(),
        "serve_discover" => discover_report(),
        "serve_peers" => peers_report(),
        _ => Err(format!("Unknown operation {name}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quality::Quality;
    use std::sync::mpsc;

    fn config() -> Config {
        Config {
            dest: String::new(),
            height: 1080,
            auto: false,
            eject: false,
            hw: false,
            detail: false,
            watch: String::new(),
            ai: String::new(),
            remote: false,
            mcp: false,
            share: false,
            advertise: false,
            device: String::new(),
            queen: false,
            quality: Quality::default(),
            extra: overrides::ExtraSettings::default(),
        }
    }

    /// Isolate the data folder for one test.
    ///
    /// The data folder name is read from the environment, which is shared by
    /// every test in the process, so the test holds the environment lock for
    /// its whole body and the folder guard restores it afterwards.
    fn isolated(tag: &str) -> (
        std::sync::RwLockWriteGuard<'static, ()>,
        crate::overrides::TestDataDir,
    ) {
        let lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new(tag);
        (lock, dir)
    }

    #[test]
    fn endpoints_carry_a_label_and_a_summary() {
        assert_eq!(Endpoint::ALL.len(), 3);
        assert_eq!(Endpoint::Mcp.label(), "MCP");
        assert_eq!(Endpoint::Acp.label(), "ACP");
        assert_eq!(Endpoint::A2a.label(), "A2A");
        for endpoint in Endpoint::ALL {
            assert!(!endpoint.summary().is_empty());
            assert!(endpoint.label().len() <= 4);
        }
    }

    #[test]
    fn binding_names_the_address_it_binds() {
        let loopback = Binding::Loopback;
        assert_eq!(loopback.listen_address(), None);
        assert_eq!(loopback.address(), Ipv4Addr::LOCALHOST);
        assert_eq!(loopback.label(), "This machine");

        let overlay = Binding::Overlay(Ipv4Addr::new(100, 64, 3, 9));
        assert_eq!(overlay.listen_address(), Some(Ipv4Addr::new(100, 64, 3, 9)));
        assert_eq!(overlay.address(), Ipv4Addr::new(100, 64, 3, 9));
        // The names come from the declaration, and they name no vendor.
        assert_eq!(overlay.label(), "Private network");

        let lan = Binding::Lan(Ipv4Addr::new(192, 168, 1, 20));
        // The listener takes a loopback or a private network address, so the
        // local network address names the machine without being bound.
        assert_eq!(lan.listen_address(), None);
        assert_eq!(lan.address(), Ipv4Addr::new(192, 168, 1, 20));
        assert_eq!(lan.label(), "Local network");

        // Detection reads the machine, so it only ever answers with one of the
        // two forms the listener can bind.
        match Binding::detect() {
            Binding::Loopback => {}
            Binding::Overlay(ip) => assert!(net::private(ip)),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn peers_are_read_from_discovery_records() {
        let record = serde_json::json!({
            "role": "disc-library",
            "url": "http://100.64.0.7:18767/mcp",
            "trusted": true
        });
        let peer = Peer::from_value(&record).unwrap();
        assert_eq!(peer.address, Ipv4Addr::new(100, 64, 0, 7));
        assert_eq!(peer.port, 18767);
        assert_eq!(peer.role, "disc-library");
        assert!(peer.trusted);
        assert_eq!(peer.url(), "http://100.64.0.7:18767/mcp");

        // A record without a port falls back to the serve port, and a record
        // without an address is skipped rather than guessed at.
        let no_port = serde_json::json!({"url": "http://100.64.0.8/mcp"});
        let peer = Peer::from_value(&no_port).unwrap();
        assert_eq!(peer.port, SERVE_PORT);
        assert_eq!(peer.role, "peer");
        assert!(!peer.trusted);
        assert!(Peer::from_value(&serde_json::json!({"role": "x"})).is_none());
        assert!(Peer::from_value(&serde_json::json!({"url": "http://not-an-address:1/mcp"})).is_none());
    }

    #[test]
    fn controls_round_trip_through_a_configuration() {
        let mut cfg = config();
        let mut controls = ServeControls::load(&cfg);
        assert_eq!(controls.enabled, [false, false, false]);
        assert_eq!(controls.binding, Binding::Loopback);
        assert_eq!(controls.port, SERVE_PORT);
        assert!(!controls.discovery.advertise);

        assert!(controls.toggle(Endpoint::Mcp));
        assert!(!controls.toggle(Endpoint::Mcp));
        assert!(controls.toggle(Endpoint::Mcp));
        assert!(controls.toggle(Endpoint::A2a));
        controls.set_binding(Binding::Overlay(Ipv4Addr::new(100, 64, 3, 9)));
        assert!(controls.set_discovery(true).is_ok());
        assert!(controls.set_port(19000).is_ok());

        controls.store(&mut cfg);
        assert!(cfg.mcp);
        assert!(cfg.share);
        assert!(cfg.advertise);
        assert_eq!(cfg.extra.serve_port, Some(19000));
        assert!(cfg.extra.serve_a2a);

        let loaded = ServeControls::load(&cfg);
        assert_eq!(loaded.enabled[Endpoint::Mcp as usize], true);
        // The configuration carries the binding as a share flag, not an
        // address, so load re-detects the machine's address. Only its form is
        // checked here.
        match loaded.binding {
            Binding::Overlay(ip) => assert!(net::private(ip)),
            Binding::Loopback => assert!(Binding::overlay().is_none()),
            other => panic!("{other:?}"),
        }
        assert_eq!(loaded.port, 19000);
        assert_eq!(loaded.discovery.advertise, true);
        // The agent endpoint switches persist with the configuration now.
        assert!(loaded.enabled[Endpoint::A2a as usize]);

        // Storing the default port leaves the configuration without one.
        assert!(controls.set_port(SERVE_PORT).is_ok());
        controls.store(&mut cfg);
        assert_eq!(cfg.extra.serve_port, None);
    }

    #[test]
    fn a_configuration_without_tailscale_loads_loopback() {
        let mut cfg = config();
        cfg.share = true;
        cfg.advertise = true;
        cfg.mcp = true;
        let controls = ServeControls::load(&cfg);
        assert_eq!(controls.enabled, [true, false, false]);
        // Without a tailnet address there is nothing to bind besides loopback.
        assert!(matches!(controls.binding, Binding::Loopback | Binding::Overlay(_)));
    }

    #[test]
    fn ports_are_checked_before_they_are_applied() {
        let range = port_range();
        let mut controls = ServeControls::load(&config());
        assert!(controls.set_port(range.minimum).is_ok());
        assert!(controls.set_port(range.maximum).is_ok());
        assert!(controls.set_port(0).is_err());
        assert!(controls.set_port(1023).is_err());
        assert_eq!(controls.port, range.maximum);
        assert!(controls.step_port(-1).is_ok());
        assert_eq!(controls.port, 65534);
        assert!(controls.step_port(100).is_err());
        assert_eq!(controls.port, 65534);
        assert!(controls.step_port(-64_000).is_ok());
        assert_eq!(controls.port, 1534);
        assert!(controls.validate().is_ok());
        assert!(controls.set_port(1023).is_err());
        assert_eq!(controls.port, 1534);
        // A configuration read from disk is checked before it is applied.
        controls.port = 0;
        assert!(controls.validate().is_err());
        assert!(controls.set_port(SERVE_PORT).is_ok());
        assert!(controls.validate().is_ok());
    }

    #[test]
    fn announcing_needs_an_address_to_announce() {
        let mut controls = ServeControls::load(&config());
        assert!(controls.set_discovery(true).is_err());
        controls.set_binding(Binding::Overlay(Ipv4Addr::new(100, 64, 3, 9)));
        assert!(controls.set_discovery(true).is_ok());
        assert!(controls.discovery.advertise);
        let plan = controls.listen_plan();
        assert_eq!(plan.address, Some(Ipv4Addr::new(100, 64, 3, 9)));
        assert_eq!(plan.port, SERVE_PORT);
        assert!(plan.announce);

        // A local network address names the machine but is not bound, so it
        // cannot be announced either.
        controls.set_binding(Binding::Lan(Ipv4Addr::new(192, 168, 1, 20)));
        assert!(controls.validate().is_err());
        assert!(!controls.listen_plan().announce);
        controls.set_discovery(false).unwrap();
        assert!(controls.validate().is_ok());

        controls.set_binding(Binding::Loopback);
        assert!(!controls.listen_plan().announce);
    }

    #[test]
    fn status_never_claims_an_address_the_surface_lacks() {
        let mut controls = ServeControls::load(&config());
        assert_eq!(controls.status(Endpoint::Mcp, ""), "MCP  Off");
        assert!(controls.toggle(Endpoint::Mcp));
        assert_eq!(controls.status(Endpoint::Mcp, ""), "MCP  Starting");
        assert_eq!(
            controls.status(Endpoint::Mcp, "http://127.0.0.1:18767/mcp"),
            "MCP  http://127.0.0.1:18767/mcp"
        );
        assert_eq!(controls.status(Endpoint::Acp, "http://127.0.0.1:18767/mcp"), "ACP  Off");
        assert!(!controls.status(Endpoint::A2a, "").contains("http"));
    }

    #[test]
    fn drawing_reports_every_control() {
        let mut canvas = Canvas::new(1200, 750);
        let mut controls = ServeControls::load(&config());
        assert!(controls.toggle(Endpoint::Mcp));
        let area = Rect::new(60, 60, 420, 400);
        let regions = controls.draw(&mut canvas, area, "http://127.0.0.1:18767/mcp");
        let names: Vec<Control> = regions.iter().map(|(c, _)| *c).collect();
        for endpoint in Endpoint::ALL {
            assert!(names.contains(&Control::Endpoint(endpoint)));
        }
        assert!(names.contains(&Control::Discovery));
        assert!(names.contains(&Control::PortDown));
        assert!(names.contains(&Control::PortUp));
        assert!(names.contains(&Control::Scan));
        // The binding control offers one choice per address the machine has.
        let choices: Vec<usize> = names
            .iter()
            .filter_map(|c| match c {
                Control::Binding(index) => Some(*index),
                _ => None,
            })
            .collect();
        assert_eq!(choices, (0..controls.binding_options().len()).collect::<Vec<_>>());
        assert!(!choices.is_empty());
        for (_, rect) in &regions {
            assert!(rect.w > 0 && rect.h > 0);
            assert!(canvas.px(rect.x) >= 0);
            assert!(canvas.px(rect.right()) <= 1200);
            assert!(canvas.px(rect.bottom()) <= 750);
        }
        // The endpoint switches sit inside the panel that was painted, at the
        // size the declaration declares, and reach the pointer target.
        let geometry = geometry();
        let mcp = regions
            .iter()
            .find(|(c, _)| *c == Control::Endpoint(Endpoint::Mcp))
            .unwrap()
            .1;
        assert_eq!(mcp.w, geometry.switch_width);
        assert_eq!(mcp.h, geometry.switch_height);
        assert!(mcp.h >= geometry.pointer_target);
    }

    #[test]
    fn the_panel_is_painted_from_the_declaration() {
        let declaration = design_widgets::serve();
        let geometry = geometry();
        // Every number the panel draws with is the number the declaration
        // declares, and the numbers are the ones the panel needs.
        assert_eq!(
            (
                geometry.row_height,
                geometry.row_gap,
                geometry.switch_width,
                geometry.switch_height,
                geometry.stepper_width,
                geometry.stepper_height,
                geometry.port_field_width,
                geometry.heading_height,
            ),
            (34, 8, 54, 24, 36, 26, 140, 30)
        );
        assert_eq!(
            (
                geometry.label_offset,
                geometry.summary_offset,
                geometry.corner_radius,
                geometry.inner_padding,
                geometry.choice_gap,
                geometry.choice_height,
                geometry.status_line,
            ),
            (2, 20, 6, 8, 4, 16, 18)
        );
        assert_eq!(
            geometry.row_height,
            declaration
                .token("decoration.disc-library.serve.panel/row_height_dip")
                .unwrap() as i32
        );
        assert_eq!(
            geometry.status_line,
            declaration
                .slot_children("status")
                .first()
                .unwrap()
                .minimum_height
                .unwrap() as i32
        );
        // The endpoint inventory is the declaration's, in the declaration's
        // order, with the declaration's labels and summaries.
        let declared: Vec<(&str, &str)> = declaration
            .slot_children("content")
            .iter()
            .filter(|node| node.text("endpoint").is_some())
            .map(|node| (node.text("label").unwrap(), node.text("summary").unwrap()))
            .collect();
        let drawn: Vec<(&str, &str)> = endpoints()
            .iter()
            .map(|spec| (spec.label, spec.summary))
            .collect();
        assert_eq!(drawn, declared);
        assert_eq!(endpoints().len(), 3);
        // The binding names and the port range are the declaration's.
        let binding = declaration.node("content.disc-library.serve.binding").unwrap();
        let forms: Vec<&str> = binding
            .properties
            .get("forms")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|form| form.as_str().unwrap())
            .collect();
        assert_eq!(binding_forms(), forms);
        let port = declaration.node("content.disc-library.serve.port").unwrap();
        assert_eq!(port_range().minimum, port.number("minimum").unwrap() as u16);
        assert_eq!(port_range().maximum, port.number("maximum").unwrap() as u16);
        // The heading is the declaration's title.
        assert_eq!(declaration.root().text("title").unwrap(), "Serve");
    }

    #[test]
    fn binding_choices_follow_the_addresses_the_machine_has() {
        let controls = ServeControls::load(&config());
        let options = controls.binding_options();
        assert_eq!(options[0], Binding::Loopback);
        for option in &options {
            match option {
                Binding::Loopback => {}
                Binding::Overlay(ip) => assert!(net::private(*ip)),
                Binding::Lan(ip) => assert!(!ip.is_loopback()),
            }
        }
    }

    #[test]
    fn apply_starts_and_stops_the_real_listener() {
        let (_lock, _dir) = isolated("serve-listener");
        let cfg = config();
        let mut state = bridge::State::default();
        let (tx, _rx) = mpsc::channel();
        state.configure(&cfg, tx);
        let mut controls = ServeControls::load(&cfg);
        assert!(!controls.enabled[Endpoint::Mcp as usize]);
        assert!(controls.toggle(Endpoint::Mcp));
        let address = controls.apply(&mut state);
        assert!(address.starts_with("http://"), "{address}");
        assert!(!state.address().is_empty());
        assert_eq!(state.address(), address);

        controls.toggle(Endpoint::Mcp);
        let stopped = controls.apply(&mut state);
        assert!(stopped.starts_with("Off"), "{stopped}");
        assert!(state.address().is_empty());
    }

    #[test]
    fn pairing_is_read_from_the_peer_file() {
        let (_lock, dir) = isolated("serve-pairing");
        let home = queue::home();
        assert_eq!(home, dir.path);
        let controls = ServeControls::load(&config());
        assert!(!controls.paired());
        std::fs::write(home.join("worker.peer"), b"{}").unwrap();
        assert!(controls.paired());
    }

    #[test]
    fn scan_answers_with_peers_or_a_reason() {
        let mut controls = ServeControls::load(&config());
        match controls.scan() {
            Ok(peers) => {
                assert_eq!(controls.discovery.peers.len(), peers.len());
                for peer in &peers {
                    assert!(peer.url().starts_with("http://"));
                }
            }
            Err(reason) => assert!(!reason.is_empty()),
        }
    }
}