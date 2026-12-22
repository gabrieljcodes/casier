//! Central workspace panel placeholder (replaced by virtualized `GridView` in Marco 8).
//!
//! Crucially, this view observes **only** [`NavEntity`] — NEVER [`crate::state::TelemetryEntity`] —
//! so high-frequency NVML telemetry SSE events cannot trigger re-layout or re-render here.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::ListView;
use gpui::{Context, Entity, Subscription, Window, div, prelude::*, px};

use crate::state::{NavDestination, NavEntity, ReviewSubfilter};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};

/// Central viewport surface (M7 placeholder with render-isolation counter, upgraded to virtualized grid in M8).
pub struct GridPlaceholderView {
    nav: Entity<NavEntity>,
    theme: Theme,
    _nav_sub: Subscription,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl GridPlaceholderView {
    /// Creates a new [`GridPlaceholderView`] observing only `nav`.
    pub fn new(nav: Entity<NavEntity>, cx: &mut Context<Self>) -> Self {
        let nav_sub = cx.observe(&nav, |_this, _nav, cx| {
            cx.notify();
        });
        Self {
            nav,
            theme: Theme::archival_dark(),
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

impl Render for GridPlaceholderView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let nav = self.nav.read(cx).clone();
        let t = self.theme;
        let is_review = nav.destination == NavDestination::Flow(ListView::Review);
        let is_inbox = nav.destination == NavDestination::Flow(ListView::Inbox);

        let mut header = div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .pb(px(10.0))
            .border_b_1()
            .border_color(t.border_hairline)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.0))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.text_secondary)
                            .child(nav.active_heading()),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .font_features(tabular_nums())
                            .child(format!("{} itens", nav.active_count())),
                    ),
            );

        if is_review {
            let mut chips = div().flex().flex_row().gap(px(4.0));
            for sub in [
                ReviewSubfilter::All,
                ReviewSubfilter::Cooling,
                ReviewSubfilter::NeedsReview,
            ] {
                let active = nav.review_subfilter == sub;
                chips = chips.child(
                    div()
                        .id(gpui::SharedString::from(format!("review-sub-{sub:?}")))
                        .px(px(8.0))
                        .py(px(3.0))
                        .rounded(Theme::radius_control())
                        .bg(if active { t.brass_subtle } else { t.card })
                        .border_1()
                        .border_color(if active { t.brass } else { t.border_hairline })
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::XS))
                        .text_color(if active { t.brass } else { t.text_secondary })
                        .hover(|s| s.bg(t.hover))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.nav.update(cx, |n, cx| {
                                n.review_subfilter = sub;
                                cx.notify();
                            });
                        }))
                        .child(sub.label()),
                );
            }
            header = header.child(chips);
        }

        div()
            .flex_1()
            .h_full()
            .flex()
            .flex_col()
            .p(px(16.0))
            .gap(px(14.0))
            .bg(t.canvas)
            .child(header)
            .child(
                div()
                    .flex_1()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .w(px(460.0))
                            .p(px(18.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_panel())
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_size(px(font_size::MD))
                                    .text_color(t.text_primary)
                                    .child(nav.active_heading()),
                            )
                            .child(
                                div()
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_secondary)
                                    .child(
                                        "Grade virtualizada, Omni-Search híbrida e cache LRU de thumbnails (.webp) entram no Marco 8.",
                                    ),
                            ),
                    ),
            )
            // Docked quick-composer appears ONLY inside Chat-Inbox view (per approved ergonomic layout).
            .when(is_inbox, |el| {
                el.child(
                    div()
                        .px(px(12.0))
                        .py(px(8.0))
                        .bg(t.card)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_panel())
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.text_muted)
                        .child("Chat-Inbox composer inline (URL, nota rápida ou compromisso .ics — Marco 9)"),
                )
            })
    }
}
