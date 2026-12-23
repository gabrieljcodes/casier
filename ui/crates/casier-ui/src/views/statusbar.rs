//! Compact `24px` bottom status strip displaying UDS connectivity, active counts, and shortcuts.
//!
//! Observes [`TelemetryEntity`] and [`NavEntity`] so live daemon reconnect state updates
//! smoothly without touching the central grid.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gpui::{Context, Entity, Subscription, Window, div, prelude::*, px};

use crate::bridge::DaemonBridge;
use crate::i18n;
use crate::state::{ConnectionState, NavEntity, TelemetryEntity};
use crate::theme::{FONT_MONO, Theme, font_size, layout, tabular_nums};

/// Bottom `24px` status strip.
pub struct StatusBarView {
    telemetry: Entity<TelemetryEntity>,
    nav: Entity<NavEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    theme: Theme,
    _tel_sub: Subscription,
    _nav_sub: Subscription,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl StatusBarView {
    /// Creates a new [`StatusBarView`] observing `telemetry` and `nav`.
    pub fn new(
        telemetry: Entity<TelemetryEntity>,
        nav: Entity<NavEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let tel_sub = cx.observe(&telemetry, |_this, _tel, cx| cx.notify());
        let nav_sub = cx.observe(&nav, |_this, _nav, cx| cx.notify());
        Self {
            telemetry,
            nav,
            bridge,
            theme: Theme::archival_dark(),
            _tel_sub: tel_sub,
            _nav_sub: nav_sub,
            render_counter: None,
        }
    }

    /// Attaches an external render counter for headless render-isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }
}

impl Render for StatusBarView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let tel = self.telemetry.read(cx).clone();
        let nav = self.nav.read(cx).clone();
        let t = self.theme;
        let s = i18n::strings(tel.locale);

        let (dot_color, conn_text, show_reconnect) = match &tel.connection {
            ConnectionState::Connecting => (t.status_busy, s.status_connecting.to_owned(), false),
            ConnectionState::Connected { version } => (
                t.status_ok,
                format!("casierd v{version} · uds · {} {}", tel.total_items, s.status_items_unit),
                false,
            ),
            ConnectionState::Reconnecting { attempt, .. } => (
                t.status_busy,
                format!("{} (#{attempt})", s.status_reconnecting_prefix),
                true,
            ),
            ConnectionState::Offline { .. } => (
                t.status_error,
                s.status_offline.to_owned(),
                true,
            ),
        };

        let live_activity = if let Some(ref gpu) = tel.gpu {
            if let Some(ref job) = gpu.active_job {
                let spinner = i18n::SPINNER_FRAMES[tel.spinner_tick % i18n::SPINNER_FRAMES.len()];
                let elapsed = tel
                    .active_job_elapsed_secs()
                    .map_or_else(String::new, |secs| format!(" ({})", i18n::format_duration_compact(secs)));
                let pace = gpu
                    .avg_secs_per_item
                    .map_or_else(String::new, |a| format!(" · ~{a:.0}s/img"));
                let eta = tel
                    .queue_eta_secs()
                    .map_or_else(String::new, |secs| {
                        format!(" · {} ~{}", s.status_eta_prefix, i18n::format_duration_compact(secs))
                    });
                Some((
                    t.brass,
                    format!("{spinner} {} {}{elapsed}{pace}{eta}", s.status_analyzing, truncate_filename(&job.filename, 32)),
                ))
            } else {
                gpu.last_completed_filename.as_ref().map(|last| {
                    let cat = gpu
                        .last_completed_category
                        .as_deref()
                        .map_or_else(String::new, |c| format!(" → {c}"));
                    (
                        t.status_ok,
                        format!("✓ {} {}{cat}", s.status_last_classified, truncate_filename(last, 28)),
                    )
                })
            }
        } else {
            None
        };

        div()
            .w_full()
            .flex_shrink_0()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(layout::STATUSBAR_HEIGHT))
            .px(px(12.0))
            .bg(t.chrome)
            .border_t_1()
            .border_color(t.border_hairline)
            .font_family(FONT_MONO)
            .text_size(px(font_size::XS))
            .font_features(tabular_nums())
            // Left: UDS connection indicator + optional reconnect button
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(div().w(px(6.0)).h(px(6.0)).bg(dot_color))
                    .child(div().text_color(t.text_secondary).child(conn_text))
                    .when(show_reconnect, |el| {
                        el.child(
                            div()
                                .id("statusbar-reconnect-btn")
                                .px(px(6.0))
                                .py(px(1.0))
                                .bg(t.card)
                                .border_1()
                                .border_color(t.border_strong)
                                .rounded(Theme::radius_control())
                                .text_color(t.brass)
                                .hover(|s| s.bg(t.hover))
                                .on_click(cx.listener(|this, _, _, _cx| {
                                    if let Some(ref bridge) = this.bridge {
                                        bridge.trigger_reconnect();
                                    }
                                }))
                                .child(s.status_reconnect),
                        )
                    }),
            )
            // Center: live VLM activity readout (when active or just completed)
            .when_some(live_activity, |el, (accent, text)| {
                el.child(
                    div()
                        .min_w_0()
                        .overflow_hidden()
                        .whitespace_nowrap()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(8.0))
                        .text_color(accent)
                        .child(text),
                )
            })
            // Right: active view / search result count + keyboard legend
            .child(
                div()
                    .flex_shrink_0()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.0))
                    .text_color(t.text_muted)
                    .child(if nav.is_search_or_similar_active() {
                        format!("{}: {}", s.status_results_prefix, nav.search_result_count.unwrap_or(0))
                    } else {
                        format!("{}: {}", s.status_view_prefix, nav.active_count())
                    })
                    .child(s.status_shortcuts),
            )
    }
}

fn truncate_filename(name: &str, max_chars: usize) -> String {
    if name.chars().count() <= max_chars {
        return name.to_owned();
    }
    let keep = max_chars.saturating_sub(1);
    let prefix: String = name.chars().take(keep).collect();
    format!("{prefix}…")
}
