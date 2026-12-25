//! Left navigation rail (`220px`) showing workflow queues and configured library folders.
//!
//! Observes **only** [`NavEntity`] — zero coupling to [`crate::state::TelemetryEntity`].

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::{ListView, PersonSummary};
use gpui::{
    Context, Entity, EventEmitter, ObjectFit, SharedString, Subscription, Window, div, img,
    prelude::*, px,
};

use crate::bridge::DaemonBridge;
use crate::i18n;
use crate::state::{NavDestination, NavEntity};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbLookup};

/// Events emitted by [`SidebarView`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum SidebarEvent {
    /// Open [`crate::components::PeopleModal`] (on `Unnamed` tab when `review_unnamed == true`).
    OpenPeopleModal { review_unnamed: bool },
}

/// Left navigation rail displaying `FLUXO`, `BIBLIOTECA (THUNAR)`, `PEOPLE` (opt-in), and `TAGS`.
pub struct SidebarView {
    nav: Entity<NavEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    theme: Theme,
    _subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl EventEmitter<SidebarEvent> for SidebarView {}

impl SidebarView {
    /// Creates a new [`SidebarView`] observing `nav` and `thumbs` (ZERO coupling to telemetry).
    pub fn new(
        nav: Entity<NavEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let nav_sub = cx.observe(&nav, |_this, _nav, cx| {
            cx.notify();
        });
        let thumbs_sub = cx.observe(&thumbs, |_this, _t, cx| {
            cx.notify();
        });
        Self {
            nav,
            thumbs,
            bridge,
            theme: Theme::archival_dark(),
            _subs: vec![nav_sub, thumbs_sub],
            render_counter: None,
        }
    }

    /// Attaches an external render counter for headless render-isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }

    fn render_nav_row(
        &self,
        id: &'static str,
        label: &str,
        count: Option<u64>,
        active: bool,
        dest: NavDestination,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        self.render_nav_row_dynamic(SharedString::from(id), label, count, active, dest, cx)
    }

    fn render_nav_row_dynamic(
        &self,
        id: SharedString,
        label: &str,
        count: Option<u64>,
        active: bool,
        dest: NavDestination,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        div()
            .id(id)
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(30.0))
            .px(px(8.0))
            .rounded(Theme::radius_control())
            .bg(if active { t.card } else { t.rail })
            .border_1()
            .border_color(if active { t.border_hairline } else { t.rail })
            .text_color(if active {
                t.text_primary
            } else {
                t.text_secondary
            })
            .font_family(FONT_SANS)
            .text_size(px(font_size::BASE))
            .font_weight(if active {
                gpui::FontWeight::MEDIUM
            } else {
                gpui::FontWeight::NORMAL
            })
            .hover(|s| s.bg(t.hover).text_color(t.text_primary))
            .on_click(cx.listener(move |this, _, _, cx| {
                let target = dest.clone();
                this.nav.update(cx, |nav, cx| {
                    nav.select(target);
                    cx.notify();
                });
            }))
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(div().w(px(3.0)).h(px(12.0)).bg(if active {
                        t.brass
                    } else {
                        t.rail
                    }))
                    .child(label.to_owned()),
            )
            .when_some(count, |el, value| {
                el.child(
                    div()
                        .px(px(5.0))
                        .py(px(1.0))
                        .bg(if active { t.elevated } else { t.canvas })
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(if active { t.brass } else { t.text_muted })
                        .font_features(tabular_nums())
                        .child(value.to_string()),
                )
            })
    }
}

impl Render for SidebarView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let nav = self.nav.read(cx).clone();
        let t = self.theme;
        let s = i18n::strings(nav.locale);
        let review_total = nav.counts.cooling.saturating_add(nav.counts.needs_review);
        let pinned_reserved = nav.pinned_reserved_tags();

        let mut categories_list = div().flex().flex_col().gap(px(2.0));
        if nav.categories.is_empty() {
            categories_list = categories_list.child(
                div()
                    .px(px(10.0))
                    .py(px(6.0))
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(s.sidebar_waiting_meta),
            );
        } else {
            for cat in &nav.categories {
                let active = nav.destination == NavDestination::Category(cat.slug.clone());
                let id = SharedString::from(format!("nav-cat-{}", cat.slug));
                categories_list = categories_list.child(self.render_nav_row_dynamic(
                    id,
                    &cat.folder,
                    Some(cat.count),
                    active,
                    NavDestination::Category(cat.slug.clone()),
                    cx,
                ));
            }
        }

        let mut tags_list = div().flex().flex_col().gap(px(2.0));
        if nav.top_tags.is_empty() && pinned_reserved.is_empty() {
            tags_list = tags_list.child(
                div()
                    .px(px(10.0))
                    .py(px(4.0))
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(s.sidebar_no_tags),
            );
        } else {
            for tag in nav.top_tags.iter().take(18) {
                let slug = tag.slug.clone();
                let active = nav.active_tag.as_deref() == Some(slug.as_str());
                let id = SharedString::from(format!("nav-tag-{slug}"));
                let label = format!("#{slug}");
                let click_slug = slug.clone();
                tags_list = tags_list.child(
                    div()
                        .id(id)
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .h(px(26.0))
                        .px(px(8.0))
                        .rounded(Theme::radius_control())
                        .bg(if active { t.brass_subtle } else { t.rail })
                        .border_1()
                        .border_color(if active { t.brass } else { t.rail })
                        .text_color(if active { t.brass } else { t.text_secondary })
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .hover(move |st| st.bg(t.hover).text_color(t.text_primary))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.nav.update(cx, |n, cx| {
                                n.toggle_tag_filter(&click_slug);
                                cx.notify();
                            });
                        }))
                        .child(
                            div()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .child(label),
                        )
                        .child(
                            div()
                                .px(px(5.0))
                                .py(px(1.0))
                                .bg(if active { t.elevated } else { t.canvas })
                                .border_1()
                                .border_color(t.border_hairline)
                                .rounded(Theme::radius_control())
                                .font_family(FONT_MONO)
                                .text_size(px(10.0))
                                .text_color(if active { t.brass } else { t.text_muted })
                                .font_features(tabular_nums())
                                .child(tag.count.to_string()),
                        ),
                );
            }
            if !pinned_reserved.is_empty() {
                tags_list = tags_list.child(
                    div()
                        .mt(px(4.0))
                        .pt(px(4.0))
                        .px(px(8.0))
                        .border_t_1()
                        .border_color(t.border_hairline)
                        .font_family(FONT_MONO)
                        .text_size(px(9.5))
                        .text_color(t.text_muted)
                        .child(s.sidebar_pinned_tags_hint.to_ascii_uppercase()),
                );
                for tag in &pinned_reserved {
                    let slug = tag.slug.clone();
                    let active = nav.active_tag.as_deref() == Some(slug.as_str());
                    let id = SharedString::from(format!("nav-rtag-{slug}"));
                    let label = format!("#{slug}");
                    let click_slug = slug.clone();
                    tags_list = tags_list.child(
                        div()
                            .id(id)
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .h(px(26.0))
                            .px(px(8.0))
                            .rounded(Theme::radius_control())
                            .bg(if active { t.brass_subtle } else { t.rail })
                            .border_1()
                            .border_color(if active { t.brass } else { t.rail })
                            .text_color(if active { t.brass } else { t.text_secondary })
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .hover(move |st| st.bg(t.hover).text_color(t.text_primary))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.nav.update(cx, |n, cx| {
                                    n.toggle_tag_filter(&click_slug);
                                    cx.notify();
                                });
                            }))
                            .child(
                                div()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .child(label),
                            )
                            .child(
                                div()
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .bg(if active { t.elevated } else { t.canvas })
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(if active { t.brass } else { t.text_muted })
                                    .font_features(tabular_nums())
                                    .child(tag.count.to_string()),
                            ),
                    );
                }
            }
        }

        let show_people_section = nav.faces_enabled || !nav.people.is_empty();
        let people_section = if show_people_section {
            let mut people_list = div().flex().flex_col().gap(px(2.0));
            if nav.people.is_empty() {
                people_list = people_list.child(
                    div()
                        .px(px(10.0))
                        .py(px(4.0))
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.text_muted)
                        .child(s.sidebar_people_none),
                );
            } else {
                for person in nav.people.iter().take(12) {
                    let active = nav.active_person.as_ref().map(|p| p.id) == Some(person.id);
                    let person_clone: PersonSummary = person.clone();
                    let label = person
                        .name
                        .clone()
                        .unwrap_or_else(|| s.people_unnamed_label.to_owned());
                    let avatar = person.cover_face_id.and_then(|fid| {
                        let bridge_ref = self.bridge.as_ref();
                        let lookup = self.thumbs.update(cx, |cache, cx| {
                            cache.lookup_or_request_face_crop(fid, bridge_ref, cx)
                        });
                        match lookup {
                            ThumbLookup::Ready(im) => Some(im),
                            ThumbLookup::Loading | ThumbLookup::Missing => None,
                        }
                    });
                    people_list = people_list.child(
                        div()
                            .id(SharedString::from(format!("nav-person-{}", person.id)))
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .h(px(28.0))
                            .px(px(8.0))
                            .rounded(Theme::radius_control())
                            .bg(if active { t.brass_subtle } else { t.rail })
                            .border_1()
                            .border_color(if active { t.brass } else { t.rail })
                            .text_color(if active { t.brass } else { t.text_secondary })
                            .font_family(FONT_SANS)
                            .text_size(px(font_size::XS))
                            .hover(move |st| st.bg(t.hover).text_color(t.text_primary))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let p = person_clone.clone();
                                this.nav.update(cx, |n, cx| {
                                    n.toggle_person_filter(p);
                                    cx.notify();
                                });
                            }))
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.0))
                                    .min_w_0()
                                    .child(
                                        div()
                                            .w(px(20.0))
                                            .h(px(20.0))
                                            .flex_shrink_0()
                                            .bg(t.canvas)
                                            .border_1()
                                            .border_color(if active {
                                                t.brass
                                            } else {
                                                t.border_hairline
                                            })
                                            .rounded(Theme::radius_control())
                                            .overflow_hidden()
                                            .flex()
                                            .items_center()
                                            .justify_center()
                                            .map(|el| {
                                                if let Some(im) = avatar {
                                                    el.child(
                                                        img(im)
                                                            .w(px(20.0))
                                                            .h(px(20.0))
                                                            .object_fit(ObjectFit::Cover),
                                                    )
                                                } else {
                                                    let initial = label
                                                        .chars()
                                                        .next()
                                                        .unwrap_or('?')
                                                        .to_ascii_uppercase()
                                                        .to_string();
                                                    el.child(
                                                        div()
                                                            .font_family(FONT_MONO)
                                                            .text_size(px(9.0))
                                                            .text_color(t.text_muted)
                                                            .child(initial),
                                                    )
                                                }
                                            }),
                                    )
                                    .child(
                                        div()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .child(label),
                                    ),
                            )
                            .child(
                                div()
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .bg(if active { t.elevated } else { t.canvas })
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .text_color(if active { t.brass } else { t.text_muted })
                                    .font_features(tabular_nums())
                                    .child(person.face_count.to_string()),
                            ),
                    );
                }
            }
            if nav.unnamed_people_count > 0 {
                let review_label = format!(
                    "{} {} {}",
                    s.sidebar_people_review_prefix,
                    nav.unnamed_people_count,
                    s.sidebar_people_review_suffix
                );
                people_list = people_list.child(
                    div()
                        .id("nav-people-review-unnamed")
                        .mt(px(4.0))
                        .h(px(26.0))
                        .px(px(8.0))
                        .bg(t.brass_subtle)
                        .border_1()
                        .border_color(t.brass)
                        .rounded(Theme::radius_control())
                        .flex()
                        .items_center()
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(t.brass)
                        .font_features(tabular_nums())
                        .hover(move |st| st.bg(t.hover))
                        .on_click(cx.listener(|_, _, _, cx| {
                            cx.emit(SidebarEvent::OpenPeopleModal {
                                review_unnamed: true,
                            });
                        }))
                        .child(review_label),
                );
            }
            Some(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .child(
                        div()
                            .px(px(8.0))
                            .pb(px(4.0))
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(10.0))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(t.text_muted)
                                    .child(s.sidebar_section_people),
                            )
                            .child(
                                div()
                                    .id("nav-people-manage-btn")
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .bg(t.card)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(9.5))
                                    .text_color(t.text_secondary)
                                    .hover(move |st| {
                                        st.bg(t.hover)
                                            .border_color(t.brass)
                                            .text_color(t.brass)
                                    })
                                    .on_click(cx.listener(|_, _, _, cx| {
                                        cx.emit(SidebarEvent::OpenPeopleModal {
                                            review_unnamed: false,
                                        });
                                    }))
                                    .child(s.sidebar_people_manage),
                            ),
                    )
                    .child(people_list),
            )
        } else {
            None
        };

        div()
            .w(px(layout::RAIL_WIDTH))
            .h_full()
            .flex()
            .flex_col()
            .bg(t.rail)
            .border_r_1()
            .border_color(t.border_hairline)
            .overflow_hidden()
            .child(
                div()
                    .id("casier-sidebar-scroll")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .flex()
                    .flex_col()
                    .gap(px(16.0))
                    .p(px(10.0))
                    // FLOW section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(section_label(s.sidebar_section_flow, &t))
                            .child(self.render_nav_row(
                                "nav-flow-recent",
                                s.sidebar_recent,
                                Some(nav.counts.recent),
                                nav.destination == NavDestination::Flow(ListView::Recent),
                                NavDestination::Flow(ListView::Recent),
                                cx,
                            ))
                            .child(self.render_nav_row(
                                "nav-flow-review",
                                s.sidebar_review,
                                Some(review_total),
                                nav.destination == NavDestination::Flow(ListView::Review),
                                NavDestination::Flow(ListView::Review),
                                cx,
                            ))
                            .child(self.render_nav_row(
                                "nav-flow-inbox",
                                s.sidebar_inbox,
                                Some(nav.counts.inbox),
                                nav.destination == NavDestination::Flow(ListView::Inbox),
                                NavDestination::Flow(ListView::Inbox),
                                cx,
                            ))
                            .child(self.render_nav_row(
                                "nav-flow-duplicates",
                                s.sidebar_duplicates,
                                Some(nav.counts.duplicates),
                                nav.destination == NavDestination::Flow(ListView::Duplicates),
                                NavDestination::Flow(ListView::Duplicates),
                                cx,
                            )),
                    )
                    // LIBRARY section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(section_label(s.sidebar_section_library, &t))
                            .child(categories_list),
                    )
                    // PEOPLE section (opt-in: visible only when ai_faces.enabled or named people exist)
                    .when_some(people_section, gpui::ParentElement::child)
                    // TAGS section
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .child(section_label(s.sidebar_section_tags, &t))
                            .child(tags_list),
                    ),
            )
    }
}

fn section_label(title: &'static str, t: &Theme) -> impl IntoElement {
    div()
        .px(px(8.0))
        .pb(px(4.0))
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(gpui::FontWeight::SEMIBOLD)
        .text_color(t.text_muted)
        .child(title)
}
