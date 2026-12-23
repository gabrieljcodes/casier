//! Top chrome bar (`44px`): 3×3 brand mark, Omni-Search + mode selector, isolated `GpuPillView`,
//! and primary archival-brass `Capturar` button.
//!
//! `TopbarView` observes **only** [`NavEntity`] — never [`TelemetryEntity`].

use std::path::PathBuf;

use casier_protocol::SearchMode;
use gpui::{Context, Entity, EventEmitter, ExternalPaths, Subscription, Window, div, prelude::*, px};

use crate::components::{GpuPillView, TextInput};
use crate::i18n;
use crate::state::NavEntity;
use crate::theme::{
    BRAND_ACCENT_COL, BRAND_ACCENT_ROW, BRAND_GRID_COLS, BRAND_GRID_ROWS, FONT_MONO, FONT_SANS,
    Theme, font_size, layout,
};

const SEARCH_MODES: &[SearchMode] = &[
    SearchMode::All,
    SearchMode::Visual,
    SearchMode::Text,
    SearchMode::Links,
];

/// Events emitted by [`TopbarView`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum TopbarEvent {
    /// External file(s) dropped directly onto the Omni-Search bar (`similar-file`).
    SearchFileDropped(Vec<PathBuf>),
}

/// Topbar view hosting Omni-Search, mode tabs, isolated GPU pill, and Capture CTA.
pub struct TopbarView {
    nav: Entity<NavEntity>,
    search_input: Entity<TextInput>,
    gpu_pill: Entity<GpuPillView>,
    theme: Theme,
    _nav_sub: Subscription,
}

impl EventEmitter<TopbarEvent> for TopbarView {}

impl TopbarView {
    /// Creates a new [`TopbarView`] bound to `nav`, `search_input`, and `gpu_pill`.
    pub fn new(
        nav: Entity<NavEntity>,
        search_input: Entity<TextInput>,
        gpu_pill: Entity<GpuPillView>,
        cx: &mut Context<Self>,
    ) -> Self {
        let nav_sub = cx.observe(&nav, |_this, _nav, cx| {
            cx.notify();
        });
        Self {
            nav,
            search_input,
            gpu_pill,
            theme: Theme::archival_dark(),
            _nav_sub: nav_sub,
        }
    }

    fn render_brand_mark(&self) -> impl IntoElement {
        let mut grid = div()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .p(px(3.0))
            .bg(self.theme.canvas)
            .border_1()
            .border_color(self.theme.border_hairline)
            .rounded(Theme::radius_control());

        for row in 1..=BRAND_GRID_ROWS {
            let mut row_el = div().flex().flex_row().gap(px(2.0));
            for col in 1..=BRAND_GRID_COLS {
                let is_accent = row == BRAND_ACCENT_ROW && col == BRAND_ACCENT_COL;
                let fill = if is_accent {
                    self.theme.brass
                } else {
                    self.theme.card
                };
                let border = if is_accent {
                    self.theme.brass
                } else {
                    self.theme.border_hairline
                };
                row_el = row_el.child(
                    div()
                        .w(px(5.0))
                        .h(px(5.0))
                        .bg(fill)
                        .border_1()
                        .border_color(border),
                );
            }
            grid = grid.child(row_el);
        }
        grid
    }
}

impl Render for TopbarView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let nav_snapshot = self.nav.read(cx);
        let active_mode = nav_snapshot.search_mode;
        let s = i18n::strings(nav_snapshot.locale);
        let settings_open = nav_snapshot.settings_open;

        let mut mode_bar = div()
            .flex()
            .flex_row()
            .items_center()
            .gap(px(2.0))
            .p(px(2.0))
            .bg(t.canvas)
            .border_1()
            .border_color(t.border_hairline)
            .rounded(Theme::radius_control());

        for &mode in SEARCH_MODES {
            let label = match mode {
                SearchMode::All => s.mode_all,
                SearchMode::Visual => s.mode_visual,
                SearchMode::Text => s.mode_text,
                SearchMode::Links => s.mode_links,
            };
            let selected = mode == active_mode;
            let id_str = format!("search-mode-{}", mode.as_str());
            mode_bar = mode_bar.child(
                div()
                    .id(gpui::SharedString::from(id_str))
                    .px(px(7.0))
                    .py(px(3.0))
                    .rounded(Theme::radius_control())
                    .font_family(FONT_SANS)
                    .text_size(px(font_size::XS))
                    .font_weight(if selected {
                        gpui::FontWeight::SEMIBOLD
                    } else {
                        gpui::FontWeight::NORMAL
                    })
                    .bg(if selected { t.brass_subtle } else { t.canvas })
                    .border_1()
                    .border_color(if selected { t.brass } else { t.canvas })
                    .text_color(if selected {
                        t.brass
                    } else {
                        t.text_secondary
                    })
                    .hover(|s| s.bg(t.hover).text_color(t.text_primary))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.nav.update(cx, |nav, cx| {
                            nav.search_mode = mode;
                            cx.notify();
                        });
                    }))
                    .child(label),
            );
        }

        div()
            .w_full()
            .flex_shrink_0()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            .h(px(layout::TOPBAR_HEIGHT))
            .px(px(12.0))
            .bg(t.chrome)
            .border_b_1()
            .border_color(t.border_hairline)
            // Left: brand wordmark aligned with rail width
            .child(
                div()
                    .w(px(layout::RAIL_WIDTH - 12.0))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.0))
                    .child(self.render_brand_mark())
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_size(px(font_size::MD))
                                    .line_height(px(15.0))
                                    .text_color(t.text_primary)
                                    .child("casier"),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .line_height(px(12.0))
                                    .text_color(t.text_muted)
                                    .child(s.brand_subtitle),
                            ),
                    ),
            )
            // Center: Omni-Search (with Inbound ExternalPaths drop target for similar-file) + Mode Selector
            .child(
                div()
                    .id("omni-search-drop-zone")
                    .flex_1()
                    .max_w(px(640.0))
                    .p(px(2.0))
                    .rounded(Theme::radius_control())
                    .border_1()
                    .border_color(t.chrome)
                    .drag_over::<ExternalPaths>(move |style, _, _, _| {
                        style.border_color(t.brass).bg(t.brass_subtle)
                    })
                    .on_drop(cx.listener(|_, paths: &ExternalPaths, _, cx| {
                        cx.stop_propagation();
                        cx.emit(TopbarEvent::SearchFileDropped(paths.paths().to_vec()));
                    }))
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .child(self.search_input.clone())
                    .child(mode_bar)
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(3.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child("Ctrl+K"),
                    ),
            )
            // Right: isolated GPU pill + discreet Config button + primary Capturar CTA
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(self.gpu_pill.clone())
                    .child(
                        div()
                            .id("topbar-settings-btn")
                            .h(px(28.0))
                            .px(px(9.0))
                            .flex()
                            .items_center()
                            .bg(if settings_open {
                                t.brass_subtle
                            } else {
                                t.card
                            })
                            .border_1()
                            .border_color(if settings_open {
                                t.brass
                            } else {
                                t.border_hairline
                            })
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(if settings_open {
                                t.brass
                            } else {
                                t.text_secondary
                            })
                            .hover(|s| s.bg(t.hover).text_color(t.text_primary))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.nav.update(cx, |nav, cx| {
                                    nav.settings_open = !nav.settings_open;
                                    cx.notify();
                                });
                            }))
                            .child(s.topbar_settings),
                    )
                    .child(
                        div()
                            .id("topbar-capture-btn")
                            .h(px(28.0))
                            .px(px(11.0))
                            .flex()
                            .items_center()
                            .bg(t.brass)
                            .text_color(t.text_inverse)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_SANS)
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::SM))
                            .hover(|s| s.bg(t.brass_hover))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.nav.update(cx, |nav, cx| {
                                    nav.capture_drawer_open = !nav.capture_drawer_open;
                                    cx.notify();
                                });
                            }))
                            .child(s.topbar_capture),
                    ),
            )
    }
}
