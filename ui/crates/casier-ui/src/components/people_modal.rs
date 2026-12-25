//! Swiss Brutalism `PeopleModal` for reviewing unnamed face clusters, naming people,
//! merging duplicate clusters, ignoring false positives, and filtering the catalog by person.
//!
//! Virtualized with `gpui::uniform_list` (4 cards per row, uniform row height) so even
//! hundreds of clusters only fetch and decode the ~20–24 face crops currently visible in
//! the viewport — zero LRU thrashing and explicit `cx.drop_image` on close.

use std::collections::HashSet;
use std::sync::Arc;

use casier_protocol::{
    ListPeopleQuery, MergePeopleRequest, PatchPersonRequest, PersonSummary, UiLocale,
};
use gpui::{
    AnyElement, Context, Entity, EventEmitter, Focusable, ObjectFit, SharedString, Subscription,
    UniformListScrollHandle, Window, div, img, prelude::*, px, uniform_list,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{TextInput, TextInputEvent};
use crate::i18n;
use crate::state::NavEntity;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbCacheKey, ThumbLookup};

const PEOPLE_COLS: usize = 4;
const PEOPLE_ROW_HEIGHT: f32 = 128.0;

/// Active filter tab inside [`PeopleModal`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PeopleTab {
    /// Unnamed clusters awaiting human naming.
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

/// Broad Swiss Brutalism modal displaying virtualized `96×96` face avatar clusters for People & Faces.
pub struct PeopleModal {
    bridge: Option<Arc<DaemonBridge>>,
    nav: Entity<NavEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    theme: Theme,
    scroll_handle: UniformListScrollHandle,
    active_tab: PeopleTab,
    show_singletons: bool,
    people: Vec<PersonSummary>,
    named_count: usize,
    unnamed_count: usize,
    ignored_count: usize,
    loading: bool,
    busy: bool,
    feedback: Option<Result<String, String>>,
    /// Cluster currently being named/renamed using the top inline `name_input` bar.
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
        let input_sub =
            cx.subscribe(&name_input, |this, _, event: &TextInputEvent, cx| match event {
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
            scroll_handle: UniformListScrollHandle::new(),
            active_tab: PeopleTab::Unnamed,
            show_singletons: false,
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

    /// Loads named, unnamed (`min_faces = 2` by default, or `1` when `show_singletons`),
    /// and ignored clusters from `GET /v1/people`.
    pub fn refresh_from_daemon(&mut self, cx: &mut Context<Self>) {
        let Some(ref bridge) = self.bridge else {
            return;
        };
        self.loading = true;
        self.feedback = None;
        cx.notify();

        let min_faces = if self.show_singletons { 1 } else { 2 };
        let rx = bridge.fetch_people(ListPeopleQuery {
            include_unnamed: Some(true),
            include_ignored: Some(true),
            min_faces: Some(min_faces),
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

    #[allow(clippy::too_many_lines)]
    fn render_person_card(
        &self,
        person: &PersonSummary,
        locale: UiLocale,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let t = self.theme;
        let s = i18n::strings(locale);
        let person_id = person.id;
        let merging_source = self.merging_source_id;
        let is_merging_src = merging_source == Some(person_id);
        let is_merge_target = merging_source.is_some_and(|src| src != person_id);
        let is_editing = self.editing_person_id == Some(person_id);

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
            let next_ignored = !person.ignored;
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
                    this.set_person_ignored(person_id, next_ignored, cx);
                }),
            ));
        }

        div()
            .id(SharedString::from(format!("ppl-card-{person_id}")))
            .flex_1()
            .min_w_0()
            .h(px(116.0))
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
            .justify_between()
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
            .child(actions)
            .into_any_element()
    }
}

impl Render for PeopleModal {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let locale: UiLocale = self.nav.read(cx).locale;
        let s = i18n::strings(locale);
        let visible = self.filtered_people();
        let row_count = visible.len().div_ceil(PEOPLE_COLS);

        let editing_person = self
            .editing_person_id
            .and_then(|eid| self.people.iter().find(|p| p.id == eid).cloned());

        let body: AnyElement = if visible.is_empty() && !self.loading {
            div()
                .flex_1()
                .w_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(s.people_empty)
                .into_any_element()
        } else {
            let visible_arc = Arc::new(visible);
            let list = uniform_list(
                "casier-people-list",
                row_count,
                cx.processor(move |this, range: std::ops::Range<usize>, _window, cx| {
                    // Protect only the currently visible rows' cover faces in the dedicated face LRU.
                    let mut viewport_keys = HashSet::new();
                    for row_idx in range.clone() {
                        let start = row_idx * PEOPLE_COLS;
                        let end = (start + PEOPLE_COLS).min(visible_arc.len());
                        for p in &visible_arc[start..end] {
                            if let Some(fid) = p.cover_face_id {
                                viewport_keys
                                    .insert(ThumbCacheKey::new(fid, "face:crop".to_owned()));
                            }
                        }
                    }
                    this.thumbs.update(cx, |cache, _| {
                        cache.set_face_viewport_keys(viewport_keys);
                    });

                    let mut rows = Vec::with_capacity(range.len());
                    for row_idx in range {
                        let start = row_idx * PEOPLE_COLS;
                        let end = (start + PEOPLE_COLS).min(visible_arc.len());
                        let slice = &visible_arc[start..end];
                        let mut row_el = div()
                            .w_full()
                            .h(px(PEOPLE_ROW_HEIGHT))
                            .pb(px(12.0))
                            .flex()
                            .flex_row()
                            .gap(px(10.0));
                        for p in slice {
                            row_el = row_el.child(this.render_person_card(p, locale, cx));
                        }
                        for _ in slice.len()..PEOPLE_COLS {
                            row_el = row_el.child(div().flex_1().min_w_0());
                        }
                        rows.push(row_el);
                    }
                    rows
                }),
            )
            .track_scroll(&self.scroll_handle)
            .h_full()
            .w_full();

            div()
                .w_full()
                .flex_1()
                .min_h_0()
                .flex()
                .child(list)
                .into_any_element()
        };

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
        let singleton_btn = tab_chip(
            "ppl-toggle-singletons",
            if self.show_singletons {
                "1+ faces".to_owned()
            } else {
                "2+ faces".to_owned()
            },
            self.show_singletons,
            &t,
            cx.listener(|this, _, _, cx| {
                this.show_singletons = !this.show_singletons;
                this.refresh_from_daemon(cx);
            }),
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
                    .max_w(px(960.0))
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
                                    .child(ignored_btn)
                                    .child(singleton_btn),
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
                    // Inline rename bar docked cleanly above the virtualized list
                    .when_some(editing_person, |el, person| {
                        let count_label = format!("{} {}", person.face_count, s.people_faces_unit);
                        el.child(
                            div()
                                .flex_shrink_0()
                                .px(px(16.0))
                                .py(px(8.0))
                                .bg(t.elevated)
                                .border_b_1()
                                .border_color(t.brass)
                                .flex()
                                .flex_row()
                                .items_center()
                                .gap(px(10.0))
                                .child(
                                    div()
                                        .font_family(FONT_MONO)
                                        .text_size(px(font_size::XS))
                                        .text_color(t.brass)
                                        .font_features(tabular_nums())
                                        .child(format!("NAME CLUSTER ({count_label}):")),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .h(px(28.0))
                                        .px(px(8.0))
                                        .bg(t.canvas)
                                        .border_1()
                                        .border_color(t.brass)
                                        .rounded(Theme::radius_control())
                                        .flex()
                                        .items_center()
                                        .child(self.name_input.clone()),
                                )
                                .child(modal_btn(
                                    SharedString::from("ppl-inline-save"),
                                    s.people_btn_save_name,
                                    true,
                                    self.busy,
                                    &t,
                                    cx.listener(|this, _, _, cx| this.submit_inline_name(cx)),
                                ))
                                .child(modal_btn(
                                    SharedString::from("ppl-inline-cancel"),
                                    s.set_cancel_edit,
                                    false,
                                    false,
                                    &t,
                                    cx.listener(|this, _, _, cx| {
                                        this.editing_person_id = None;
                                        cx.notify();
                                    }),
                                )),
                        )
                    })
                    // Feedback banner + virtualized list container
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .p(px(16.0))
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .when_some(self.feedback.as_ref(), |el, fb| {
                                let (col, msg) = match fb {
                                    Ok(m) => (t.status_ok, m.clone()),
                                    Err(e) => (t.status_error, e.clone()),
                                };
                                el.child(
                                    div()
                                        .flex_shrink_0()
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
                            .child(body),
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
