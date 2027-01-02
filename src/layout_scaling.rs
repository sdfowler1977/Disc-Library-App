//! DPI-aware layout scaling, typography hierarchy and keyboard focus navigation.
//!
//! The shipped UI is a fixed native layout: no scrolling on main pages, every
//! surface drawn from one measured display profile. This module turns a physical
//! pixel size and the OS display scale reported for the monitor into the layout
//! scale against the 1200x750 design basis, and derives from that single scale
//! the typography ladder, the spacing and control metrics, the focus indicator
//! and the keyboard focus order. A 1080p workstation, a 1440p desk, a 4K color
//! suite and an 8K wall each get proportional, readable, navigable geometry.
//!
//! Pure computation: no platform calls, no rendering, no unsafe.

/// Design-basis client width in logical units. The shipped UI draws its
/// 1200x750 default window on this basis; every metric scales from it.
pub const DESIGN_WIDTH: f32 = 1200.0;
/// Design-basis client height in logical units.
pub const DESIGN_HEIGHT: f32 = 750.0;
/// The DPI a 100% display scale reports.
pub const DPI_BASELINE: f32 = 96.0;
/// Smallest display scale accepted from a platform report.
pub const MIN_DISPLAY_SCALE: f32 = 0.5;
/// Largest display scale accepted from a platform report.
pub const MAX_DISPLAY_SCALE: f32 = 4.0;
/// Smallest reported DPI corresponding to the 50% display scale floor.
pub const MIN_DISPLAY_DPI: f32 = DPI_BASELINE * MIN_DISPLAY_SCALE;
/// Largest reported DPI corresponding to the 400% display scale ceiling.
pub const MAX_DISPLAY_DPI: f32 = DPI_BASELINE * MAX_DISPLAY_SCALE;
/// Smallest layout scale applied to any surface.
pub const MIN_LAYOUT_SCALE: f32 = 0.5;
/// Largest layout scale applied to any surface.
pub const MAX_LAYOUT_SCALE: f32 = 8.0;
/// Minimum logical or display window width accepted across settings, CLI, and RPC.
pub const MIN_WINDOW_WIDTH: u32 = 640;
/// Minimum logical or display window height accepted across settings, CLI, and RPC.
pub const MIN_WINDOW_HEIGHT: u32 = 480;
/// Maximum logical or display coordinate dimension accepted across settings, CLI, and RPC.
pub const MAX_WINDOW_DIM: u32 = 16_384;
/// Minimum logical screen-fit margin in pixels.
pub const MIN_LAYOUT_MARGIN: u32 = 1;
/// Maximum logical screen-fit margin in pixels.
pub const MAX_LAYOUT_MARGIN: u32 = 512;
/// Minimum usable physical width of a fitted window in `fit_window_to_screen`.
pub const MIN_FITTED_WIDTH: u32 = 320;
/// Minimum usable physical height of a fitted window in `fit_window_to_screen`.
pub const MIN_FITTED_HEIGHT: u32 = 240;

/// Nominal pixel class of a surface. Classification uses the pixel count so a
/// rotated panel or an ultrawide panel lands in the class its area implies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolutionClass {
    /// 1920x1080 class.
    Hd,
    /// 2560x1440 class.
    Qhd,
    /// 3840x2160 class.
    Uhd,
    /// 7680x4320 class.
    EightK,
}

impl ResolutionClass {
    /// Classify a surface by pixel count. Area boundaries sit between the
    /// nominal classes: under 3 million pixels is the 1080p class, under 6
    /// million the 1440p class, under 25 million the 4K class, above that the
    /// 8K class.
    pub fn classify(width: u32, height: u32) -> Self {
        let area = width as u64 * height as u64;
        if area >= 25_000_000 {
            ResolutionClass::EightK
        } else if area >= 6_000_000 {
            ResolutionClass::Uhd
        } else if area >= 3_000_000 {
            ResolutionClass::Qhd
        } else {
            ResolutionClass::Hd
        }
    }

    /// The nominal pixel size of the class.
    pub fn nominal_size(self) -> (u32, u32) {
        match self {
            ResolutionClass::Hd => (1920, 1080),
            ResolutionClass::Qhd => (2560, 1440),
            ResolutionClass::Uhd => (3840, 2160),
            ResolutionClass::EightK => (7680, 4320),
        }
    }

    /// Plain label for diagnostics: the nominal pixel size of the class.
    pub fn label(self) -> &'static str {
        match self {
            ResolutionClass::Hd => "1920x1080",
            ResolutionClass::Qhd => "2560x1440",
            ResolutionClass::Uhd => "3840x2160",
            ResolutionClass::EightK => "7680x4320",
        }
    }
}

/// The OS display scale of a monitor: 1.0 at 100%, 1.5 at 150%.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DisplayScale(pub f32);

impl Default for DisplayScale {
    fn default() -> Self {
        Self(1.0)
    }
}

impl DisplayScale {
    /// Build from a reported DPI. A missing or unusable report (zero, negative
    /// or not a number) means 100%; every other value is clamped to the
    /// supported display-scale range.
    pub fn from_dpi(dpi: f32) -> Self {
        if !dpi.is_finite() || dpi <= 0.0 {
            return Self(1.0);
        }
        Self((dpi / DPI_BASELINE).clamp(MIN_DISPLAY_SCALE, MAX_DISPLAY_SCALE))
    }

    /// Build from a display scale percentage (100 for 100%).
    pub fn from_percent(percent: f32) -> Self {
        if !percent.is_finite() || percent <= 0.0 {
            return Self(1.0);
        }
        Self((percent / 100.0).clamp(MIN_DISPLAY_SCALE, MAX_DISPLAY_SCALE))
    }

    /// The scale factor.
    pub fn factor(&self) -> f32 {
        self.0
    }
}

/// One measured display profile: the physical size a surface occupies, the
/// pixel class that size implies, the display scale behind it and the layout
/// scale every metric derives from.
#[derive(Clone, Copy, Debug)]
pub struct LayoutScaling {
    /// Physical client width in pixels.
    pub physical_width: u32,
    /// Physical client height in pixels.
    pub physical_height: u32,
    /// The display scale the platform reported, when known.
    pub display: DisplayScale,
    /// The pixel class of the physical size.
    pub resolution: ResolutionClass,
    /// The layout scale: physical size over the design basis, bounded.
    pub scale: f32,
}

impl LayoutScaling {
    /// Build the profile of a surface that already exists at a physical client
    /// size. This is the canvas-side entry point: it reproduces the scale the
    /// shipped canvas derives from its client size, bounded to the supported
    /// layout range.
    pub fn from_client(physical_width: u32, physical_height: u32) -> Self {
        let w = physical_width as f32;
        let h = physical_height as f32;
        let scale = (w / DESIGN_WIDTH)
            .min(h / DESIGN_HEIGHT)
            .clamp(MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE);
        Self {
            physical_width,
            physical_height,
            display: DisplayScale::default(),
            resolution: ResolutionClass::classify(physical_width, physical_height),
            scale,
        }
    }

    /// Build the profile of a window opened at a logical size on a monitor
    /// with a given display scale. The window occupies logical size times the
    /// display scale in physical pixels, so the same logical window has the
    /// same layout scale on every monitor class.
    pub fn for_window(logical_width: u32, logical_height: u32, display: DisplayScale) -> Self {
        let f = display.factor().clamp(MIN_DISPLAY_SCALE, MAX_DISPLAY_SCALE);
        let (w, h) = Self::window_size(logical_width, logical_height, DisplayScale(f));
        let mut profile = Self::from_client(w, h);
        profile.display = DisplayScale(f);
        profile
    }

    /// Build the profile of a window opened at a logical size on a monitor
    /// whose DPI was reported directly.
    pub fn for_dpi(dpi: f32, logical_width: u32, logical_height: u32) -> Self {
        Self::for_window(logical_width, logical_height, DisplayScale::from_dpi(dpi))
    }

    /// The physical window size a logical window occupies on a monitor with
    /// the given display scale. Each axis is rounded to whole pixels.
    pub fn window_size(logical_width: u32, logical_height: u32, display: DisplayScale) -> (u32, u32) {
        let f = display.factor().clamp(MIN_DISPLAY_SCALE, MAX_DISPLAY_SCALE);
        (
            (logical_width as f32 * f).round().max(1.0) as u32,
            (logical_height as f32 * f).round().max(1.0) as u32,
        )
    }

    /// One logical unit in physical pixels, rounded.
    pub fn px(&self, logical: f32) -> i32 {
        (logical * self.scale).round() as i32
    }

    /// Spacing, control and focus metrics for this profile.
    pub fn metrics(&self) -> LayoutMetrics {
        LayoutMetrics::at(self.scale)
    }

    /// Typography sizes in physical pixels for this profile.
    pub fn type_scale(&self) -> TypeScale {
        TypeScale::at(self.scale)
    }

    /// One-line description for the diagnostics panel.
    pub fn summary(&self) -> String {
        format!(
            "{}x{} {} at {:.0}% -> layout scale {:.2}",
            self.physical_width,
            self.physical_height,
            self.resolution.label(),
            self.display.factor() * 100.0,
            self.scale
        )
    }
}

/// Shrink a window size so it fits a screen with a margin on every side,
/// preserving the aspect ratio. Uses saturating margin doubling and 64-bit
/// floating-point arithmetic so extreme values never wrap in release builds.
pub fn fit_window(width: u32, height: u32, screen_w: u32, screen_h: u32, margin: u32) -> (u32, u32) {
    let two_margin = margin.saturating_mul(2);
    let avail_w = screen_w.saturating_sub(two_margin) as f64;
    let avail_h = screen_h.saturating_sub(two_margin) as f64;
    if avail_w <= 0.0 || avail_h <= 0.0 {
        return (0, 0);
    }
    let w = width.max(1) as f64;
    let h = height.max(1) as f64;
    let factor = (avail_w / w).min(avail_h / h).clamp(0.0, 1.0);
    ((w * factor).round() as u32, (h * factor).round() as u32)
}

/// Fit a live GUI target window into a monitor of size `screen_w x screen_h`,
/// capping the physical margin to at most one eighth of the screen and enforcing
/// a minimum usable window extent so skewed aspect ratios can never collapse the
/// live application window into an unusable strip.
pub fn fit_gui_window(
    target_w: u32,
    target_h: u32,
    screen_w: u32,
    screen_h: u32,
    margin: u32,
) -> (u32, u32) {
    let sw = screen_w.max(1);
    let sh = screen_h.max(1);
    let safe_margin = margin.min(sw / 8).min(sh / 8);
    let two_margin = safe_margin.saturating_mul(2);
    let avail_w = sw.saturating_sub(two_margin).max(1);
    let avail_h = sh.saturating_sub(two_margin).max(1);
    let (fw, fh) = fit_window(target_w.max(1), target_h.max(1), sw, sh, safe_margin);
    let min_floor_w = (DESIGN_WIDTH * MIN_LAYOUT_SCALE).round() as u32;
    let min_floor_h = (DESIGN_HEIGHT * MIN_LAYOUT_SCALE).round() as u32;
    let min_w = target_w
        .min(DESIGN_WIDTH as u32)
        .max(min_floor_w)
        .min(avail_w);
    let min_h = target_h
        .min(DESIGN_HEIGHT as u32)
        .max(min_floor_h)
        .min(avail_h);
    (fw.clamp(min_w.max(1), avail_w), fh.clamp(min_h.max(1), avail_h))
}

/// Resolved live GUI window and canvas scaling target derived from OS DPI
/// (`Xft.dpi` / Win32 monitor DPI) and saved `layout.*` preferences.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GuiLayoutTarget {
    /// Logical window width in design pixels (default 1200).
    pub logical_width: u32,
    /// Logical window height in design pixels (default 750).
    pub logical_height: u32,
    /// Effective display DPI used for automatic scaling.
    pub dpi: f32,
    /// Display scale factor derived from `dpi`.
    pub display_scale: DisplayScale,
    /// Effective layout scale factor applied to rendering, fonts, spacing, and hit targets.
    pub scale: f32,
    /// Whether `scale` came from an explicit `layout.scale_preference` pin.
    pub pinned: bool,
    /// Target physical surface width in device pixels.
    pub physical_width: u32,
    /// Target physical surface height in device pixels.
    pub physical_height: u32,
    /// Logical screen-fit margin.
    pub logical_margin: u32,
    /// Physical screen-fit margin at `scale`.
    pub physical_margin: u32,
}

impl GuiLayoutTarget {
    /// Resolve the GUI window and canvas geometry from logical dimensions,
    /// display DPI, optional pinned scale preference, and logical margin.
    pub fn resolve(
        logical_width: u32,
        logical_height: u32,
        dpi: f32,
        pinned_scale: Option<f32>,
        logical_margin: u32,
    ) -> Self {
        let lw = logical_width.clamp(MIN_WINDOW_WIDTH, MAX_WINDOW_DIM);
        let lh = logical_height.clamp(MIN_WINDOW_HEIGHT, MAX_WINDOW_DIM);
        let lm = logical_margin.clamp(MIN_LAYOUT_MARGIN, MAX_LAYOUT_MARGIN);
        let auto_profile = LayoutScaling::for_dpi(dpi, lw, lh);
        let display_scale = auto_profile.display;
        let (scale, pinned, physical_width, physical_height) = match pinned_scale {
            Some(pin) if pin.is_finite() && pin > 0.0 => {
                let s = pin.clamp(MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE);
                let pw = ((lw as f64) * (s as f64))
                    .round()
                    .clamp(1.0, u32::MAX as f64) as u32;
                let ph = ((lh as f64) * (s as f64))
                    .round()
                    .clamp(1.0, u32::MAX as f64) as u32;
                (s, true, pw, ph)
            }
            _ => (
                auto_profile.scale,
                false,
                auto_profile.physical_width,
                auto_profile.physical_height,
            ),
        };
        let physical_margin = ((lm as f64) * (scale as f64))
            .round()
            .clamp(0.0, u32::MAX as f64) as u32;
        Self {
            logical_width: lw,
            logical_height: lh,
            dpi,
            display_scale,
            scale,
            pinned,
            physical_width,
            physical_height,
            logical_margin: lm,
            physical_margin,
        }
    }

    /// Fit the target physical window into a monitor of size `screen_w x screen_h`,
    /// preserving usability and never collapsing below the minimum client bounds.
    pub fn fitted_window_size(&self, screen_w: u32, screen_h: u32) -> (u32, u32) {
        fit_gui_window(
            self.physical_width,
            self.physical_height,
            screen_w,
            screen_h,
            self.physical_margin,
        )
    }

    /// Effective canvas scale for an actual OS client area `(client_w, client_h)`.
    /// Uses `self.scale` directly whenever the client area accommodates the full
    /// design-basis logical viewport (`1200x750`, or `logical_width x logical_height`
    /// when smaller); otherwise scales down proportionally so header chrome, status
    /// badges, and page panels never truncate or clip.
    pub fn effective_scale_for_client(&self, client_w: u32, client_h: u32) -> f32 {
        let cw = client_w.max(1) as f32;
        let ch = client_h.max(1) as f32;
        let min_lw = DESIGN_WIDTH.min(self.logical_width as f32);
        let min_lh = DESIGN_HEIGHT.min(self.logical_height as f32);
        let max_clean_scale = (cw / min_lw).min(ch / min_lh);
        if self.pinned {
            self.scale
                .min(max_clean_scale.max(MIN_LAYOUT_SCALE))
                .clamp(MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE)
        } else if client_w == self.physical_width && client_h == self.physical_height {
            self.scale
        } else {
            (cw / DESIGN_WIDTH)
                .min(ch / DESIGN_HEIGHT)
                .clamp(MIN_LAYOUT_SCALE, MAX_LAYOUT_SCALE)
        }
    }

    /// Layout metrics at the effective scale.
    pub fn metrics(&self) -> LayoutMetrics {
        LayoutMetrics::at(self.scale)
    }

    /// Typography ladder at the effective scale.
    pub fn type_scale(&self) -> TypeScale {
        TypeScale::at(self.scale)
    }
}

/// Spacing, control and focus-indicator metrics in physical pixels. Every
/// value is its design-basis size times the layout scale, never below its
/// readability floor. The floors keep the minimum window and the smallest
/// displays usable; the scale keeps 1440p through 8K proportional.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutMetrics {
    /// Page outer margin.
    pub margin: i32,
    /// Gap between panels.
    pub gutter: i32,
    /// Inner padding of a control.
    pub padding: i32,
    /// Standard list row height.
    pub row_height: i32,
    /// Standard control height.
    pub control_height: i32,
    /// Large control height: primary actions, large toggles, sliders.
    pub control_height_large: i32,
    /// Minimum control width so labels never truncate.
    pub control_min_width: i32,
    /// Icon size.
    pub icon: i32,
    /// Focus indicator thickness.
    pub focus_ring: i32,
    /// Minimum hit-target side for small controls.
    pub min_target: i32,
}

impl LayoutMetrics {
    /// Build metrics for a layout scale.
    pub fn at(scale: f32) -> Self {
        let v = |base: f32, floor: i32| ((base * scale).round().max(0.0) as i32).max(floor);
        Self {
            margin: v(24.0, 12),
            gutter: v(16.0, 8),
            padding: v(8.0, 4),
            row_height: v(40.0, 24),
            control_height: v(28.0, 18),
            control_height_large: v(40.0, 24),
            control_min_width: v(88.0, 56),
            icon: v(20.0, 12),
            focus_ring: v(2.0, 2),
            min_target: v(24.0, 16),
        }
    }
}

/// Typography sizes in physical pixels. The ladder matches the sizes the
/// shipped UI draws: page titles, section headings, body text, captions and
/// badges stay strictly ordered at every scale, with per-tier floors so the
/// smallest tier never drops below readable size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeScale {
    /// Page title.
    pub page_title: i32,
    /// Section heading.
    pub section: i32,
    /// Body text.
    pub body: i32,
    /// Caption and secondary notes.
    pub caption: i32,
    /// Badge and status chips.
    pub badge: i32,
}

impl TypeScale {
    /// Build the ladder for a layout scale.
    pub fn at(scale: f32) -> Self {
        let v = |base: f32, floor: i32| ((base * scale).round().max(0.0) as i32).max(floor);
        Self {
            page_title: v(24.0, 18),
            section: v(18.0, 14),
            body: v(14.0, 11),
            caption: v(13.0, 10),
            badge: v(12.0, 9),
        }
    }

    /// The ladder tiers from largest to smallest.
    pub fn tiers(&self) -> [i32; 5] {
        [
            self.page_title,
            self.section,
            self.body,
            self.caption,
            self.badge,
        ]
    }
}

/// A rectangle in physical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    /// Left edge.
    pub x: i32,
    /// Top edge.
    pub y: i32,
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
}

impl Region {
    /// The region grown by `amount` pixels on every side, using saturating
    /// arithmetic so extreme coordinates never wrap in release builds.
    pub fn inflated(&self, amount: i32) -> Self {
        let two = amount.saturating_mul(2);
        Self {
            x: self.x.saturating_sub(amount),
            y: self.y.saturating_sub(amount),
            width: self.width.saturating_add(two),
            height: self.height.saturating_add(two),
        }
    }

    /// Whether a point falls inside the region. The right and bottom edges
    /// are exclusive; non-positive extents contain no points.
    pub fn contains(&self, x: i32, y: i32) -> bool {
        self.width > 0
            && self.height > 0
            && i64::from(x) >= i64::from(self.x)
            && i64::from(x) < i64::from(self.x) + i64::from(self.width)
            && i64::from(y) >= i64::from(self.y)
            && i64::from(y) < i64::from(self.y) + i64::from(self.height)
    }
}

/// The focus indicator around a control: the control region grown by the
/// profile's focus-ring thickness, which scales with DPI so the ring stays
/// visible on high-density displays.
pub fn focus_ring(region: Region, metrics: &LayoutMetrics) -> Region {
    region.inflated(metrics.focus_ring)
}

/// A navigation key the focus model understands. The platform layer maps its
/// own key codes onto these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavKey {
    Tab,
    ShiftTab,
    Left,
    Right,
    Up,
    Down,
    Home,
    End,
    Enter,
    Space,
    Escape,
}

/// One focusable control in the navigation order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FocusItem {
    /// Whether the control currently accepts focus.
    pub enabled: bool,
}

impl FocusItem {
    /// An enabled control.
    pub fn enabled() -> Self {
        Self { enabled: true }
    }

    /// A disabled control: present in the order, skipped by traversal.
    pub fn disabled() -> Self {
        Self { enabled: false }
    }
}

/// What a navigation key press did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NavOutcome {
    /// Focus moved to the item at this index.
    Focused(usize),
    /// The focused item was activated.
    Activated(usize),
    /// The layer above the navigator was dismissed.
    Dismissed,
    /// The key press had nothing to act on.
    Ignored,
}

/// Keyboard focus navigation over a fixed control order: Tab and the arrow
/// keys move focus and wrap, Home and End jump to the ends, Enter and Space
/// activate, Escape dismisses. Disabled controls are skipped, focus never
/// lands on one, and a control that becomes disabled while focused releases
/// focus to the next enabled control. Keyboard users therefore always land
/// on a live control, and the order is total: every press has a defined
/// outcome.
#[derive(Clone, Debug)]
pub struct FocusNavigator {
    items: Vec<FocusItem>,
    focused: Option<usize>,
}

impl FocusNavigator {
    /// Build a navigator over a control order. Focus starts on the first
    /// enabled control so a keyboard user lands on a live control.
    pub fn new(items: Vec<FocusItem>) -> Self {
        let focused = items.iter().position(|i| i.enabled);
        Self { items, focused }
    }

    /// Number of controls in the order.
    pub fn count(&self) -> usize {
        self.items.len()
    }

    /// The focused control, if any.
    pub fn focused(&self) -> Option<usize> {
        self.focused
    }

    /// Whether the order holds at least one enabled control.
    pub fn has_focusable(&self) -> bool {
        self.items.iter().any(|i| i.enabled)
    }

    /// Apply a navigation key press.
    pub fn press(&mut self, key: NavKey) -> NavOutcome {
        match key {
            NavKey::Tab | NavKey::Right | NavKey::Down => self.move_focus(1),
            NavKey::ShiftTab | NavKey::Left | NavKey::Up => self.move_focus(-1),
            NavKey::Home => self.move_to(true),
            NavKey::End => self.move_to(false),
            NavKey::Enter | NavKey::Space => match self.focused {
                Some(i) => NavOutcome::Activated(i),
                None => NavOutcome::Ignored,
            },
            NavKey::Escape => NavOutcome::Dismissed,
        }
    }

    /// Focus a specific control. Returns the new focus index, or `None` when
    /// the index is out of range or the control is disabled; focus does not
    /// move in those cases.
    pub fn focus_index(&mut self, index: usize) -> Option<usize> {
        match self.items.get(index) {
            Some(item) if item.enabled => {
                self.focused = Some(index);
                Some(index)
            }
            _ => None,
        }
    }

    /// Change whether a control accepts focus. Disabling the focused control
    /// moves focus to the next enabled control, wrapping, or releases focus
    /// when none is left.
    pub fn set_enabled(&mut self, index: usize, enabled: bool) {
        if let Some(item) = self.items.get_mut(index) {
            item.enabled = enabled;
        }
        if !enabled && self.focused == Some(index) {
            self.focused = None;
            if self.items.iter().any(|i| i.enabled) {
                self.move_focus(1);
            }
        }
    }

    /// Move focus `direction` steps through enabled controls, wrapping.
    fn move_focus(&mut self, direction: i32) -> NavOutcome {
        let n = self.items.len();
        if n == 0 {
            return NavOutcome::Ignored;
        }
        let start = match self.focused {
            Some(i) => {
                if direction > 0 {
                    (i + 1) % n
                } else {
                    (i + n - 1) % n
                }
            }
            None => {
                if direction > 0 {
                    0
                } else {
                    n - 1
                }
            }
        };
        for step in 0..n {
            let index = (start + step) % n;
            if self.items[index].enabled {
                self.focused = Some(index);
                return NavOutcome::Focused(index);
            }
        }
        NavOutcome::Ignored
    }

    /// Move focus to the first (`from_start`) or last enabled control.
    fn move_to(&mut self, from_start: bool) -> NavOutcome {
        let mut found = None;
        for (i, item) in self.items.iter().enumerate() {
            if item.enabled {
                if from_start {
                    found = Some(i);
                    break;
                }
                found = Some(i);
            }
        }
        match found {
            Some(i) => {
                self.focused = Some(i);
                NavOutcome::Focused(i)
            }
            None => NavOutcome::Ignored,
        }
    }
}

/// Whether content of one size fits available space on both axes.
pub fn fits(content_w: f32, content_h: f32, available_w: f32, available_h: f32) -> bool {
    content_w <= available_w && content_h <= available_h
}

/// How far content exceeds available space on each axis, in pixels. Each axis
/// is zero when the content fits on it.
pub fn overflow(content_w: f32, content_h: f32, available_w: f32, available_h: f32) -> (f32, f32) {
    (
        (content_w - available_w).max(0.0),
        (content_h - available_h).max(0.0),
    )
}

/// The scale factor at which content first fits the available space, capped
/// at 1.0. Content that already fits returns 1.0; space with no usable extent
/// returns 0.0.
pub fn shrink_to_fit(content_w: f32, content_h: f32, available_w: f32, available_h: f32) -> f32 {
    if fits(content_w, content_h, available_w, available_h) {
        return 1.0;
    }
    let fw = if content_w > 0.0 { available_w / content_w } else { 1.0 };
    let fh = if content_h > 0.0 { available_h / content_h } else { 1.0 };
    fw.min(fh).max(0.0).min(1.0)
}

