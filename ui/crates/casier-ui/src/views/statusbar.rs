//! Compact `24px` bottom status strip displaying UDS connectivity, active counts, and shortcuts.
//!
//! Observes [`TelemetryEntity`] and [`NavEntity`] so live daemon reconnect state updates
//! smoothly without touching the central grid.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gpui::{Context, Entity, Subscription, Window, div, prelude::*, px};

use crate::bridge::DaemonBridge;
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
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let tel = self.telemetry.read(cx).clone();
        let nav = self.nav.read(cx).clone();
        let t = self.theme;

        let (dot_color, conn_text, show_reconnect) = match &tel.connection {
            ConnectionState::Connecting => (t.status_busy, "casierd · conectando...".to_owned(), false),
            ConnectionState::Connected { version } => (
                t.status_ok,
                format!("casierd v{version} · uds · {} itens", tel.total_items),
                false,
            ),
            ConnectionState::Reconnecting { attempt, .. } => (
                t.status_busy,
                format!("casierd · reconectando (#{attempt})"),
                true,
            ),
            ConnectionState::Offline { .. } => (
                t.status_error,
                "casierd · offline (inicie `casierd`)".to_owned(),
                true,
            ),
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
                                .child("Reconectar"),
                        )
                    }),
            )
            // Right: active view / search result count + keyboard legend
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(12.0))
                    .text_color(t.text_muted)
                    .child(if nav.is_search_or_similar_active() {
                        format!("resultados: {}", nav.search_result_count.unwrap_or(0))
                    } else {
                        format!("visão: {}", nav.active_count())
                    })
                    .child("Space Quick Look · Ctrl+K Busca · Ctrl+N Capturar · Ctrl+, Config · I Inspetor · Esc Fechar"),
            )
    }
}
