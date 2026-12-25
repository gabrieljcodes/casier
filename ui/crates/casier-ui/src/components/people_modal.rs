//! Swiss Brutalism `PeopleModal` for reviewing unnamed face clusters, naming people,
//! merging duplicate clusters, ignoring false positives, and filtering the catalog by person.
//!
//! Strictly Thin Client: fetches clusters and `96×96` `.webp` crops exclusively through
//! [`DaemonBridge`] and drops face crop GPU textures via `ThumbCacheEntity::clear_face_crops`
//! (`cx.drop_image`) whenever closed.

use std::sync::Arc;

use casier_protocol::{
    ListPeopleQuery, MergePeopleRequest, PatchPersonRequest, PersonSummary, UiLocale,
};
use gpui::{
    Context, Entity, EventEmitter, Focusable, ObjectFit, SharedString, Subscription, Window, div,
    img, prelude::*, px,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{TextInput, TextInputEvent};
use crate::i18n;
use crate::state::NavEntity;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbLookup};

/// Active filter tab inside [`PeopleModal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PeopleTab {
    /// Unnamed clusters with `>= 2` faces awaiting human naming.
    #[default]
    Unnamed,
    /// Named people actively propagating `TagSource::Face` tags.
    Named,
    /// Ignored/hidden clusters.
    Ignored,
}

/// Events emitted by [`PeopleModal`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum PeopleModalEvent {
    /// Request to close the modal (backdrop click, close button, or `Escape`).
    Close,
    /// User pressed `Escape` inside the inline name `TextInput`.
    EscapePressed,
    /// A person cluster was named, renamed, ignored, restored, or merged.
    PeopleMutated,
    /// User clicked `Filter` on a person to filter the main catalog grid.
    FilterByPerson(PersonSummary),
    /// Transient toast notification.
    Toast { ok: bool, text: String },
}

/// Broad Swiss Brutalism modal displaying `96×96` face avatar clusters for People & Faces.
pub struct PeopleModal {
    bridge: Option<Arc<DaemonBridge>>,
    nav: Entity<NavEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    theme: Theme,
    active_tab: PeopleTab,
    people: Vec<PersonSummary>,
    named_count: usize,
    unnamed_count: usize,
    ignored_count: usize,
    loading: bool,
    busy: bool,
    feedback: Option<Result<String, String>>,
    /// Cluster currently being named/renamed using `name_input`.
    editing_person_id: Option<Uuid>,
    /// Cluster currently selected as the `source_id` of an in-progress merge.
    merging_source_id: Option<Uuid>,
    name_input: Entity<TextInput>,
    _subs: Vec<Subscription>,
}

impl EventEmitter<PeopleModalEvent> for PeopleModal {}

impl PeopleModal {
    /// Creates a new [`PeopleModal`] wired to `bridge`, `nav`, and `thumbs`.
    pub fn new(
        bridge: Option<Arc<DaemonBridge>>,
        nav: Entity<NavEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        cx: &mut Context<Self>,
    ) -> Self {
        let name_input = cx.new(|cx| TextInput::new("Person name...", cx));
        let nav_sub = cx.observe(&nav, |_, _, cx| cx.notify());
        let thumbs_sub = cx.observe(&thumbs, |_, _, cx| cx.notify());
        let input_sub = cx.subscribe(&name_input, |this, _, event: &TextInputEvent, cx| match event {
            TextInputEvent::Submitted(_) => this.submit_inline_name(cx),
            TextInputEvent::Escaped => {
                if this.editing_person_id.take().is_some() {
                    cx.notify();
                } else {
                    cx.emit(PeopleModalEvent::EscapePressed);
                }
            }
            TextInputEvent::Changed(_) => {}
        });

        Self {
            bridge,
            nav,
            thumbs,
            theme: Theme::archival_dark(),
            active_tab: PeopleTab::Unnamed,
            people: Vec::new(),
            named_count: 0,
            unnamed_count: 0,
            ignored_count: 0,
            loading: false,
            busy: false,
            feedback: None,
            editing_person_id: None,
            merging_source_id: None,
            name_input,
            _subs: vec![nav_sub, thumbs_sub, input_sub],
        }
    }

    /// Returns the inline name `TextInput` entity (used for focus and tests).
    #[must_use]
    pub fn name_input(&self) -> &Entity<TextInput> {
        &self.name_input
    }

    /// Selects the active tab (`Unnamed`, `Named`, or `Ignored`).
    pub fn set_tab(&mut self, tab: PeopleTab, cx: &mut Context<Self>) {
        self.active_tab = tab;
        self.editing_person_id = None;
        self.merging_source_id = None;
        cx.notify();
    }

    /// Directly populates clusters for deterministic headless tests.
    pub fn set_people_for_test(
        &mut self,
        people: Vec<PersonSummary>,
        named_count: usize,
        unnamed_count: usize,
        ignored_count: usize,
        cx: &mut Context<Self>,
    ) {
        self.people = people;
        self.named_count = named_count;
        self.unnamed_count = unnamed_count;
        self.ignored_count = ignored_count;
        self.loading = false;
        cx.notify();
    }

    /// Loads all named, unnamed (`min_faces = 1` so single-face items can also be named),
    /// and ignored clusters from `GET /v1/people`.
    pub fn refresh_from_daemon(&mut self, cx: &mut Context<Self>) {
        let Some(ref bridge) = self.bridge else {
            return;
        };
        self.loading = true;
        self.feedback = None;
        cx.notify();

        let rx = bridge.fetch_people(ListPeopleQuery {
            include_unnamed: Some(true),
            include_ignored: Some(true),
            min_faces: Some(1),
            limit: Some(300),
        });
        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                modal.loading = false;
                match result {
                    Ok(resp) => {
                        modal.people = resp.people;
                        modal.named_count = resp.named_count;
                        modal.unnamed_count = resp.unnamed_count;
                        modal.ignored_count = resp.ignored_count;
                        if modal.active_tab == PeopleTab::Unnamed
                            && modal.unnamed_count == 0
                            && modal.named_count > 0
                        {
                            modal.active_tab = PeopleTab::Named;
                        }
                    }
                    Err(err) => {
                        modal.feedback = Some(Err(err));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Resets transient editing state and releases cached `"face:"` crop GPU textures via
    /// `ThumbCacheEntity::clear_face_crops` (`cx.drop_image`).
    pub fn close_and_drop_crops(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        self.editing_person_id = None;
        self.merging_source_id = None;
        self.feedback = None;
        self.thumbs.update(cx, |cache, cx| {
            cache.clear_face_crops(window, cx);
        });
        cx.notify();
    }

    fn begin_inline_name(
        &mut self,
        person: &PersonSummary,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.editing_person_id = Some(person.id);
        self.merging_source_id = None;
        let current_name = person.name.clone().unwrap_or_default();
        self.name_input.update(cx, |inp, cx| {
            inp.set_text_value(&current_name, cx);
        });
        let focus = self.name_input.read(cx).focus_handle(cx);
        window.focus(&focus, cx);
        cx.notify();
    }

    fn submit_inline_name(&mut self, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(person_id) = self.editing_person_id else {
            return;
        };
        let raw_name = self.name_input.read(cx).text().trim().to_owned();
        if raw_name.is_empty() {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline".to_owned()));
            cx.notify();
            return;
        };

        self.busy = true;
        self.feedback = None;
        cx.notify();

        let rx = bridge.patch_person(
            person_id,
            PatchPersonRequest {
                name: Some(raw_name),
                ignored: Some(false),
            },
        );
        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match result {
                    Ok(updated) => {
                        modal.editing_person_id = None;
                        let label = updated.name.clone().unwrap_or_default();
                        modal.feedback = Some(Ok(format!(
                            "Saved {label}{}",
                            updated
                                .tag_slug
                                .as_deref()
                                .map_or_else(String::new, |slug| format!(" (#{slug})"))
                        )));
                        cx.emit(PeopleModalEvent::PeopleMutated);
                        modal.refresh_from_daemon(cx);
                    }
                    Err(err) => {
                        modal.feedback = Some(Err(err));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn set_person_ignored(&mut self, person_id: Uuid, ignored: bool, cx: &mut Context<Self>) {
        if self.busy {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.editing_person_id = None;
        self.merging_source_id = None;
        cx.notify();

        let rx = bridge.patch_person(
            person_id,
            PatchPersonRequest {
                name: None,
                ignored: Some(ignored),
            },
        );
        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match result {
                    Ok(_) => {
                        cx.emit(PeopleModalEvent::PeopleMutated);
                        modal.refresh_from_daemon(cx);
                    }
                    Err(err) => {
                        modal.feedback = Some(Err(err));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn merge_into(&mut self, source_id: Uuid, target_id: Uuid, cx: &mut Context<Self>) {
        if self.busy || source_id == target_id {
            return;
        }
        let Some(ref bridge) = self.bridge else {
            self.feedback = Some(Err("casierd offline".to_owned()));
            cx.notify();
            return;
        };
        self.busy = true;
        self.merging_source_id = None;
        cx.notify();

        let rx = bridge.merge_people(MergePeopleRequest {
            source_id,
            target_id,
        });
        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                modal.busy = false;
                match result {
                    Ok(resp) => {
                        let msg = format!(
                            "Merged {} face(s) ({} total).",
                            resp.moved_faces, resp.person.face_count
                        );
                        modal.feedback = Some(Ok(msg.clone()));
                        cx.emit(PeopleModalEvent::Toast { ok: true, text: msg });
                        cx.emit(PeopleModalEvent::PeopleMutated);
                        modal.refresh_from_daemon(cx);
                    }
                    Err(err) => {
                        modal.feedback = Some(Err(err));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn filtered_people(&self) -> Vec<PersonSummary> {
        self.people
            .iter()
            .filter(|p| match self.active_tab {
                PeopleTab::Unnamed => !p.ignored && p.name.is_none(),
                PeopleTab::Named => !p.ignored && p.name.is_some(),
                PeopleTab::Ignored => p.ignored,
            })
            .cloned()
            .collect()
    }
}

impl Render for PeopleModal {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let locale: UiLocale = self.nav.read(cx).locale;
        let s = i18n::strings(locale);
        let visible = self.filtered_people();
        let merging_source = self.merging_source_id;
        let editing_id = self.editing_person_id;

        let mut grid = div().flex().flex_row().flex_wrap().gap(px(10.0));
        if visible.is_empty() && !self.loading {
            grid = grid.child(
                div()
                    .w_full()
                    .py(px(28.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(s.people_empty),
            );
        } else {
            for person in visible {
                let person_id = person.id;
                let is_merging_src = merging_source == Some(person_id);
                let is_merge_target = merging_source.is_some_and(|src| src != person_id);
                let is_editing = editing_id == Some(person_id);

                let avatar_img = person.cover_face_id.and_then(|fid| {
                    let bridge_ref = self.bridge.as_ref();
                    let lookup = self.thumbs.update(cx, |cache, cx| {
                        cache.lookup_or_request_face_crop(fid, bridge_ref, cx)
                    });
                    match lookup {
                        ThumbLookup::Ready(im) => Some(im),
                        ThumbLookup::Loading | ThumbLookup::Missing => None,
                    }
                });

                let display_name = person
                    .name
                    .clone()
                    .unwrap_or_else(|| s.people_unnamed_label.to_owned());
                let count_label = format!("{} {}", person.face_count, s.people_faces_unit);
                let person_for_edit = person.clone();
                let person_for_filter = person.clone();

                let mut actions = div().flex().flex_row().flex_wrap().gap(px(4.0));
                if is_merge_target {
                    let src = merging_source.unwrap_or(person_id);
                    actions = actions.child(modal_btn(
                        SharedString::from(format!("ppl-merge-pick-{person_id}")),
                        s.people_btn_merge_pick,
                        true,
                        self.busy,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.merge_into(src, person_id, cx);
                        }),
                    ));
                } else {
                    actions = actions.child(modal_btn(
                        SharedString::from(format!("ppl-name-{person_id}")),
                        if person.name.is_some() {
                            s.set_edit_btn
                        } else {
                            s.people_btn_save_name
                        },
                        person.name.is_none(),
                        self.busy,
                        &t,
                        cx.listener(move |this, _, window, cx| {
                            this.begin_inline_name(&person_for_edit, window, cx);
                        }),
                    ));
                    if person.name.is_some() && !person.ignored {
                        actions = actions.child(modal_btn(
                            SharedString::from(format!("ppl-filter-{person_id}")),
                            s.people_btn_filter,
                            false,
                            self.busy,
                            &t,
                            cx.listener(move |_, _, _, cx| {
                                cx.emit(PeopleModalEvent::FilterByPerson(person_for_filter.clone()));
                            }),
                        ));
                    }
                    actions = actions.child(modal_btn(
                        SharedString::from(format!("ppl-merge-{person_id}")),
                        if is_merging_src {
                            s.people_btn_merge_cancel
                        } else {
                            s.people_btn_merge
                        },
                        is_merging_src,
                        self.busy,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.merging_source_id = if this.merging_source_id == Some(person_id) {
                                None
                            } else {
                                Some(person_id)
                            };
                            cx.notify();
                        }),
                    ));
                    actions = actions.child(modal_btn(
                        SharedString::from(format!("ppl-ignore-{person_id}")),
                        if person.ignored {
                            s.people_btn_restore
                        } else {
                            s.people_btn_ignore
                        },
                        false,
                        self.busy,
                        &t,
                        cx.listener(move |this, _, _, cx| {
                            this.set_person_ignored(person_id, !person.ignored, cx);
                        }),
                    ));
                }

                let mut card = div()
                    .id(SharedString::from(format!("ppl-card-{person_id}")))
                    .w(px(210.0))
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(if is_merging_src || is_editing {
                        t.brass
                    } else {
                        t.border_hairline
                    })
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .w(px(64.0))
                                    .h(px(64.0))
                                    .flex_shrink_0()
                                    .bg(t.canvas)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .overflow_hidden()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .map(|box_el| {
                                        if let Some(im) = avatar_img {
                                            box_el.child(
                                                img(im)
                                                    .w(px(64.0))
                                                    .h(px(64.0))
                                                    .object_fit(ObjectFit::Cover),
                                            )
                                        } else {
                                            box_el.child(
                                                div()
                                                    .font_family(FONT_MONO)
                                                    .text_size(px(font_size::SM))
                                                    .text_color(t.text_muted)
                                                    .child("?"),
                                            )
                                        }
                                    }),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.0))
                                    .child(
                                        div()
                                            .font_family(FONT_SANS)
                                            .text_size(px(font_size::SM))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(if person.name.is_some() {
                                                t.text_primary
                                            } else {
                                                t.text_secondary
                                            })
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .child(display_name),
                                    )
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(font_size::XS))
                                            .text_color(t.brass)
                                            .font_features(tabular_nums())
                                            .child(count_label),
                                    )
                                    .when_some(person.tag_slug.clone(), |el, slug| {
                                        el.child(
                                            div()
                                                .font_family(FONT_MONO)
                                                .text_size(px(10.0))
                                                .text_color(t.text_muted)
                                                .overflow_hidden()
                                                .whitespace_nowrap()
                                                .child(format!("#{slug}")),
                                        )
                                    }),
                            ),
                    )
                    .child(actions);

                if is_editing {
                    card = card.child(
                        div()
                            .flex()
                            .flex_row()
                            .items_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .h(px(26.0))
                                    .px(px(6.0))
                                    .bg(t.canvas)
                                    .border_1()
                                    .border_color(t.brass)
                                    .rounded(Theme::radius_control())
                                    .flex()
                                    .items_center()
                                    .child(self.name_input.clone()),
                            )
                            .child(modal_btn(
                                SharedString::from(format!("ppl-save-{person_id}")),
                                s.people_btn_save_name,
                                true,
                                self.busy,
                                &t,
                                cx.listener(|this, _, _, cx| this.submit_inline_name(cx)),
                            )),
                    );
                }

                grid = grid.child(card);
            }
        }

        let unnamed_btn = tab_chip(
            "ppl-tab-unnamed",
            format!("{} ({})", s.people_tab_unnamed, self.unnamed_count),
            self.active_tab == PeopleTab::Unnamed,
            &t,
            cx.listener(|this, _, _, cx| this.set_tab(PeopleTab::Unnamed, cx)),
        );
        let named_btn = tab_chip(
            "ppl-tab-named",
            format!("{} ({})", s.people_tab_named, self.named_count),
            self.active_tab == PeopleTab::Named,
            &t,
            cx.listener(|this, _, _, cx| this.set_tab(PeopleTab::Named, cx)),
        );
        let ignored_btn = tab_chip(
            "ppl-tab-ignored",
            format!("{} ({})", s.people_tab_ignored, self.ignored_count),
            self.active_tab == PeopleTab::Ignored,
            &t,
            cx.listener(|this, _, _, cx| this.set_tab(PeopleTab::Ignored, cx)),
        );

        div()
            .id("casier-people-backdrop")
            .absolute()
            .inset_0()
            .occlude()
            .p(px(28.0))
            .bg(gpui::rgba(0x0909_0BE0))
            .flex()
            .items_center()
            .justify_center()
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .on_click(cx.listener(|_, _, _, cx| {
                cx.emit(PeopleModalEvent::Close);
            }))
            .child(
                div()
                    .id("casier-people-dialog")
                    .w_full()
                    .h_full()
                    .max_w(px(940.0))
                    .max_h(px(680.0))
                    .bg(t.canvas)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .on_click(|_, _, cx| cx.stop_propagation())
                    // Header
                    .child(
                        div()
                            .h(px(42.0))
                            .flex_shrink_0()
                            .px(px(14.0))
                            .bg(t.chrome)
                            .border_b_1()
                            .border_color(t.border_hairline)
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(10.0))
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.brass)
                                            .child(s.people_modal_title),
                                    )
                                    .child(unnamed_btn)
                                    .child(named_btn)
                                    .child(ignored_btn),
                            )
                            .child(modal_btn(
                                SharedString::from("ppl-close-btn"),
                                s.set_close,
                                false,
                                false,
                                &t,
                                cx.listener(|_, _, _, cx| {
                                    cx.emit(PeopleModalEvent::Close);
                                }),
                            )),
                    )
                    // Scrollable cluster grid
                    .child(
                        div()
                            .id("casier-people-scroll")
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .overflow_y_scroll()
                            .p(px(16.0))
                            .flex()
                            .flex_col()
                            .gap(px(12.0))
                            .when_some(self.feedback.as_ref(), |el, fb| {
                                let (col, msg) = match fb {
                                    Ok(m) => (t.status_ok, m.clone()),
                                    Err(e) => (t.status_error, e.clone()),
                                };
                                el.child(
                                    div()
                                        .px(px(10.0))
                                        .py(px(6.0))
                                        .bg(t.card)
                                        .border_1()
                                        .border_color(col)
                                        .rounded(Theme::radius_control())
                                        .font_family(FONT_MONO)
                                        .text_size(px(font_size::XS))
                                        .text_color(col)
                                        .child(msg),
                                )
                            })
                            .child(grid),
                    ),
            )
    }
}

fn tab_chip(
    id: &'static str,
    label: String,
    active: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let t = *t;
    div()
        .id(id)
        .px(px(8.0))
        .py(px(4.0))
        .bg(if active { t.brass_subtle } else { t.card })
        .border_1()
        .border_color(if active { t.brass } else { t.border_hairline })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(font_size::XS))
        .text_color(if active { t.brass } else { t.text_secondary })
        .font_features(tabular_nums())
        .hover(move |s| s.bg(t.hover).text_color(t.text_primary))
        .on_click(on_click)
        .child(label)
}

fn modal_btn(
    id: SharedString,
    label: &'static str,
    primary: bool,
    disabled: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let t = *t;
    div()
        .id(id)
        .px(px(7.0))
        .py(px(3.0))
        .bg(if primary { t.brass } else { t.rail })
        .border_1()
        .border_color(if primary { t.brass } else { t.border_hairline })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .font_weight(if primary {
            gpui::FontWeight::SEMIBOLD
        } else {
            gpui::FontWeight::NORMAL
        })
        .text_color(if primary {
            t.canvas
        } else if disabled {
            t.text_muted
        } else {
            t.text_primary
        })
        .hover(move |s| {
            if primary {
                s.bg(t.brass_hover)
            } else {
                s.bg(t.hover).border_color(t.border_focus)
            }
        })
        .on_click(move |ev, win, app| {
            if !disabled {
                on_click(ev, win, app);
            }
        })
        .child(label)
}
