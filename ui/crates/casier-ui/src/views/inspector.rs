//! Collapsible `340px` right-hand [`InspectorView`] (`I` / `Esc`).
//!
//! **Render-isolation invariant:** observes ONLY [`InspectorEntity`], [`NavEntity`],
//! [`CatalogEntity`], and [`ThumbCacheEntity`] — NEVER [`crate::state::TelemetryEntity`].
//! Embedded via `.cached(StyleRefinement)` in `CasierShell` so 100 live NVML ticks cause
//! **0** re-renders even while the Inspector is open.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::{ItemDetail, ItemStatus, JobStatus, TagSource};
use gpui::{
    Context, Entity, EventEmitter, ObjectFit, SharedString, Subscription, Window, div, img,
    prelude::*, px,
};
use uuid::Uuid;

use crate::bridge::DaemonBridge;
use crate::components::{
    ai_description_placeholder, format_bytes, format_item_header_meta, is_audio_or_video,
    split_body_and_transcript,
};
use crate::desktop::{select_open_target, select_reveal_path};
use crate::i18n;
use crate::state::{CatalogEntity, InspectorAction, InspectorEntity, NavEntity};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::{ThumbCacheEntity, ThumbCacheKey, ThumbLookup};

/// User-initiated actions emitted by [`InspectorView`] to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum InspectorViewEvent {
    /// Revert the latest active ledger batch for `item_id` (`u`).
    UndoItem(Uuid),
    /// Open `MovePicker` (`routing_feedback`) for `item_id` (`m`).
    OpenMovePicker(Uuid),
    /// Toggle pinned state (`p`).
    TogglePin { item_id: Uuid, next_pinned: bool },
    /// Enter `Similares` mode anchored on `item_id` (`s`).
    FindSimilar { item_id: Uuid, title: String },
    /// Launch local file or URL in the default desktop app (`xdg-open`).
    OpenExternal(String),
    /// Enqueue on-demand Whisper transcription for `item_id`.
    TranscribeItem(Uuid),
    /// Reveal a local filesystem path in Thunar (`o` / `FileManager1.ShowItems`).
    RevealPath(PathBuf),
    /// Open Quick Look / Lightbox on `item_id`.
    OpenQuickLook(Uuid),
    /// Filter catalog by clicking a tag chip.
    TagClicked(String),
    /// Filter catalog by clicking a detected named person face crop.
    PersonClicked { person_id: Uuid, name: String },
    /// Open `PeopleModal` to name an unnamed detected face.
    OpenPeopleModal,
    /// Jump Inspector directly to another item (e.g. canonical duplicate or relation).
    InspectItem(Uuid),
    /// Close the Inspector pane.
    CloseInspector,
}

/// Right-hand Swiss Brutalism detail inspector reusing [`ThumbCacheEntity`] (zero extra VRAM).
pub struct InspectorView {
    inspector: Entity<InspectorEntity>,
    nav: Entity<NavEntity>,
    catalog: Entity<CatalogEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    theme: Theme,
    ocr_expanded: bool,
    transcript_expanded: bool,
    _subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl EventEmitter<InspectorViewEvent> for InspectorView {}

impl InspectorView {
    /// Creates a new [`InspectorView`] strictly isolated from [`crate::state::TelemetryEntity`].
    pub fn new(
        inspector: Entity<InspectorEntity>,
        nav: Entity<NavEntity>,
        catalog: Entity<CatalogEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let subs = vec![
            cx.observe(&inspector, |_this, _ent, cx| cx.notify()),
            cx.observe(&nav, |_this, _ent, cx| cx.notify()),
            cx.observe(&catalog, |_this, _ent, cx| cx.notify()),
            cx.observe(&thumbs, |_this, _ent, cx| cx.notify()),
        ];

        Self {
            inspector,
            nav,
            catalog,
            thumbs,
            bridge,
            theme: Theme::archival_dark(),
            ocr_expanded: false,
            transcript_expanded: false,
            _subs: subs,
            render_counter: None,
        }
    }

    /// Attaches an external render counter for headless 0-rerender isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }

    fn render_preview(&self, detail: &ItemDetail, cx: &mut Context<Self>) -> Option<gpui::AnyElement> {
        let file = detail.file.as_ref()?;
        let tk = file.thumb_key.as_deref().filter(|k| !k.trim().is_empty())?;
        let key = ThumbCacheKey::new(detail.item.id, tk.to_owned());
        let bridge_ref = self.bridge.clone();
        let lookup = self
            .thumbs
            .update(cx, |cache, cx| cache.lookup_or_request(key, bridge_ref.as_ref(), cx));

        let t = self.theme;
        let inner = match lookup {
            ThumbLookup::Ready(render_img) => img(render_img)
                .size_full()
                .object_fit(ObjectFit::Contain)
                .into_any_element(),
            ThumbLookup::Loading => div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).insp_loading_preview)
                .into_any_element(),
            ThumbLookup::Missing => return None,
        };

        let item_id = detail.item.id;
        Some(
            div()
                .id(SharedString::from(format!("insp-preview-{item_id}")))
                .w_full()
                .h(px(176.0))
                .bg(t.canvas)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_panel())
                .overflow_hidden()
                .hover(move |s| s.border_color(t.border_strong))
                .on_click(cx.listener(move |_, ev: &gpui::ClickEvent, _, cx| {
                    if ev.click_count() >= 2 {
                        cx.emit(InspectorViewEvent::OpenQuickLook(item_id));
                    }
                }))
                .child(inner)
                .into_any_element(),
        )
    }

    #[allow(clippy::too_many_lines)]
    fn render_action_bar(
        &self,
        detail: &ItemDetail,
        in_flight: Option<InspectorAction>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let t = self.theme;
        let busy = in_flight.is_some();
        let item_id = detail.item.id;
        let title = detail.item.title.clone();
        let pinned = detail.item.pinned;
        let has_undoable_ledger = detail.ledger_ops.iter().any(|op| op.undone_at.is_none());
        let open_target = select_open_target(detail);
        let reveal_path = select_reveal_path(detail);
        let can_transcribe = is_audio_or_video(detail) && detail.item.transcript_source.is_none();
        let locale = self.nav.read(cx).locale;
        let strings = i18n::strings(locale);

        let open_label = if in_flight == Some(InspectorAction::OpenExternal) {
            strings.insp_act_opening
        } else if detail.item.kind == casier_protocol::ItemKind::Bundle {
            strings.ql_open_folder
        } else {
            strings.insp_act_open
        };
        let pin_label = if in_flight == Some(InspectorAction::Pin) {
            i18n::strings(self.nav.read(cx).locale).insp_act_saving
        } else if pinned {
            i18n::strings(self.nav.read(cx).locale).insp_act_unpin
        } else {
            i18n::strings(self.nav.read(cx).locale).insp_act_pin
        };
        let undo_label = if in_flight == Some(InspectorAction::Undo) {
            i18n::strings(self.nav.read(cx).locale).insp_act_undoing
        } else {
            i18n::strings(self.nav.read(cx).locale).insp_act_undo
        };

        div()
            .flex()
            .flex_row()
            .flex_wrap()
            .gap(px(6.0))
            .when_some(open_target, |el, target| {
                el.child(action_chip(
                    "insp-act-open",
                    open_label,
                    true,
                    busy,
                    &t,
                    cx.listener(move |_, _, _, cx| {
                        if !busy {
                            cx.emit(InspectorViewEvent::OpenExternal(target.clone()));
                        }
                    }),
                ))
            })
            .child(action_chip(
                "insp-act-quicklook",
                i18n::strings(self.nav.read(cx).locale).insp_act_quicklook,
                false,
                busy,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(InspectorViewEvent::OpenQuickLook(item_id));
                }),
            ))
            .child(action_chip(
                "insp-act-move",
                i18n::strings(self.nav.read(cx).locale).insp_act_move,
                false,
                busy,
                &t,
                cx.listener(move |_, _, _, cx| {
                    if !busy {
                        cx.emit(InspectorViewEvent::OpenMovePicker(item_id));
                    }
                }),
            ))
            .child(action_chip(
                "insp-act-pin",
                pin_label,
                pinned,
                busy,
                &t,
                cx.listener(move |_, _, _, cx| {
                    if !busy {
                        cx.emit(InspectorViewEvent::TogglePin {
                            item_id,
                            next_pinned: !pinned,
                        });
                    }
                }),
            ))
            .child(action_chip(
                "insp-act-similar",
                i18n::strings(self.nav.read(cx).locale).insp_act_similar,
                false,
                busy,
                &t,
                cx.listener(move |_, _, _, cx| {
                    if !busy {
                        cx.emit(InspectorViewEvent::FindSimilar {
                            item_id,
                            title: title.clone(),
                        });
                    }
                }),
            ))
            .when(can_transcribe, |el| {
                let transcribe_label = if in_flight == Some(InspectorAction::Transcribe) {
                    strings.insp_act_transcribing
                } else {
                    strings.insp_act_transcribe
                };
                el.child(action_chip(
                    "insp-act-transcribe",
                    transcribe_label,
                    false,
                    busy,
                    &t,
                    cx.listener(move |_, _, _, cx| {
                        if !busy {
                            cx.emit(InspectorViewEvent::TranscribeItem(item_id));
                        }
                    }),
                ))
            })
            .when_some(reveal_path, |el, path| {
                let reveal_label = if in_flight == Some(InspectorAction::Reveal) {
                    i18n::strings(self.nav.read(cx).locale).insp_act_opening
                } else {
                    i18n::strings(self.nav.read(cx).locale).insp_act_reveal
                };
                el.child(action_chip(
                    "insp-act-reveal",
                    reveal_label,
                    false,
                    busy,
                    &t,
                    cx.listener(move |_, _, _, cx| {
                        if !busy {
                            cx.emit(InspectorViewEvent::RevealPath(path.clone()));
                        }
                    }),
                ))
            })
            .when(has_undoable_ledger, |el| {
                el.child(action_chip(
                    "insp-act-undo",
                    undo_label,
                    false,
                    busy,
                    &t,
                    cx.listener(move |_, _, _, cx| {
                        if !busy {
                            cx.emit(InspectorViewEvent::UndoItem(item_id));
                        }
                    }),
                ))
            })
    }

    fn render_duplicate_canonical_box(
        &self,
        detail: &ItemDetail,
        cx: &mut Context<Self>,
    ) -> Option<gpui::AnyElement> {
        if detail.item.status != ItemStatus::Duplicate {
            return None;
        }
        let blake3 = detail
            .file
            .as_ref()
            .and_then(|f| f.blake3.as_deref())
            .filter(|h| !h.trim().is_empty())?;
        let canonical = self.catalog.read(cx).canonical_for_blake3(blake3).cloned();
        let t = self.theme;

        let mut box_el = div()
            .p(px(10.0))
            .bg(t.card)
            .border_1()
            .border_color(t.status_error)
            .rounded(Theme::radius_panel())
            .flex()
            .flex_col()
            .gap(px(6.0))
            .child(
                div()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(t.status_error)
                    .child(i18n::strings(self.nav.read(cx).locale).insp_dup_banner),
            );

        if let Some(canon) = canonical {
            let canon_id = canon.item.id;
            let canon_path = canon
                .file
                .as_ref()
                .map(|f| PathBuf::from(&f.current_path));
            let canon_label = canon
                .file
                .as_ref()
                .map_or_else(|| canon.item.title.clone(), |f| f.original_filename.clone());

            box_el = box_el
                .child(
                    div()
                        .text_size(px(font_size::SM))
                        .text_color(t.text_primary)
                        .child(format!("{} {canon_label}", i18n::strings(self.nav.read(cx).locale).insp_dup_canonical)),
                )
                .when_some(canon.file.as_ref(), |el, f| {
                    el.child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(10.0))
                            .text_color(t.text_muted)
                            .child(f.current_path.clone()),
                    )
                })
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .gap(px(6.0))
                        .child(action_chip(
                            "insp-open-canon",
                            i18n::strings(self.nav.read(cx).locale).insp_dup_open_canon,
                            true,
                            false,
                            &t,
                            cx.listener(move |_, _, _, cx| {
                                cx.emit(InspectorViewEvent::InspectItem(canon_id));
                            }),
                        ))
                        .when_some(canon_path, |el, p| {
                            el.child(action_chip(
                                "insp-reveal-canon",
                                i18n::strings(self.nav.read(cx).locale).insp_dup_reveal_canon,
                                false,
                                false,
                                &t,
                                cx.listener(move |_, _, _, cx| {
                                    cx.emit(InspectorViewEvent::RevealPath(p.clone()));
                                }),
                            ))
                        }),
                );
        } else {
            box_el = box_el.child(
                div()
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(format!("Digest: {}", short_hash(blake3))),
            );
        }

        Some(box_el.into_any_element())
    }

    #[allow(clippy::too_many_lines)]
    fn render_detail(&self, detail: &ItemDetail, in_flight: Option<InspectorAction>, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let category_folder = detail.item.category_slug.as_deref().map(|slug| {
            self.nav
                .read(cx)
                .categories
                .iter()
                .find(|c| c.slug == slug)
                .map_or_else(|| slug.to_owned(), |c| c.folder.clone())
        });

        let mut content = div()
            .flex()
            .flex_col()
            .gap(px(12.0));

        if let Some(preview) = self.render_preview(detail, cx) {
            content = content.child(preview);
        }

        // Title + kind/category line
        let strings = i18n::strings(self.nav.read(cx).locale);
        let meta_line = format_item_header_meta(detail, category_folder.as_deref(), strings);

        content = content
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .font_family(FONT_SANS)
                            .text_size(px(font_size::MD))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.text_primary)
                            .child(detail.item.title.clone()),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_secondary)
                            .font_features(tabular_nums())
                            .child(meta_line),
                    ),
            )
            .child(self.render_action_bar(detail, in_flight, cx));

        if let Some(dup_box) = self.render_duplicate_canonical_box(detail, cx) {
            content = content.child(dup_box);
        }

        // 1) Descrição da IA + Confiança
        let mut ai_desc = section_card(strings.insp_sec_ai_desc, &t);
        let summary_empty = detail.item.summary.trim().is_empty();
        let vlm_pending = matches!(
            detail.vlm_job_status,
            Some(JobStatus::Queued | JobStatus::Running)
        );
        if summary_empty {
            let (msg, highlight) = ai_description_placeholder(detail, strings);
            ai_desc = ai_desc.child(
                div()
                    .text_size(px(font_size::XS))
                    .text_color(if highlight { t.brass } else { t.text_muted })
                    .child(msg),
            );
        } else {
            ai_desc = ai_desc.child(
                div()
                    .font_family(FONT_SANS)
                    .text_size(px(font_size::SM))
                    .text_color(t.text_primary)
                    .child(detail.item.summary.clone()),
            );
        }
        if let Some(conf) = detail.item.ai_confidence
            && !(summary_empty && vlm_pending)
        {
            let pct = (conf * 100.0).clamp(0.0, 100.0);
            ai_desc = ai_desc.child(
                div()
                    .pt(px(2.0))
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .font_features(tabular_nums())
                    .child(div().text_color(t.text_muted).child(i18n::strings(self.nav.read(cx).locale).insp_vlm_confidence))
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(1.0))
                            .bg(t.rail)
                            .border_1()
                            .border_color(if pct >= 78.0 { t.status_ok } else { t.brass })
                            .rounded(Theme::radius_control())
                            .text_color(if pct >= 78.0 { t.status_ok } else { t.brass })
                            .child(format!("{pct:.0}%")),
                    ),
            );
        }
        content = content.child(ai_desc);

        // 2) Tags clicáveis (com origem vlm / user / rule)
        let mut tags_box = section_card(i18n::strings(self.nav.read(cx).locale).insp_sec_tags, &t);
        if detail.tags.is_empty() {
            tags_box = tags_box.child(
                div()
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(i18n::strings(self.nav.read(cx).locale).insp_no_tags),
            );
        } else {
            let mut tag_wrap = div().flex().flex_row().flex_wrap().gap(px(4.0));
            for (idx, tag) in detail.tags.iter().enumerate() {
                let slug = tag.slug.clone();
                let source_color = match tag.source {
                    TagSource::User | TagSource::Face => t.brass,
                    TagSource::Vlm => t.status_ok,
                    TagSource::Rule | TagSource::Extractor => t.text_muted,
                };
                tag_wrap = tag_wrap.child(
                    div()
                        .id(SharedString::from(format!("insp-tag-{idx}-{}", tag.slug)))
                        .px(px(6.0))
                        .py(px(2.0))
                        .bg(t.rail)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(4.0))
                        .hover(move |s| s.bg(t.hover).border_color(t.brass))
                        .on_click(cx.listener(move |_, _, _, cx| {
                            cx.emit(InspectorViewEvent::TagClicked(slug.clone()));
                        }))
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(10.0))
                                .text_color(t.text_primary)
                                .child(format!("#{}", tag.slug)),
                        )
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(9.0))
                                .text_color(source_color)
                                .child(tag.source.as_str()),
                        ),
                );
            }
            tags_box = tags_box.child(tag_wrap);
        }
        content = content.child(tags_box);

        // 2b) Detected Faces block (compact clickable crops when non-empty)
        if !detail.faces.is_empty() {
            let strings = i18n::strings(self.nav.read(cx).locale);
            let mut faces_box = section_card(strings.insp_sec_faces, &t);
            let mut wrap = div().flex().flex_row().flex_wrap().gap(px(6.0));
            for (idx, face) in detail.faces.iter().enumerate() {
                let crop_img = {
                    let bridge_ref = self.bridge.as_ref();
                    let lookup = self.thumbs.update(cx, |cache, cx| {
                        cache.lookup_or_request_face_crop(face.id, bridge_ref, cx)
                    });
                    match lookup {
                        ThumbLookup::Ready(im) => Some(im),
                        ThumbLookup::Loading | ThumbLookup::Missing => None,
                    }
                };
                let label = face
                    .person_name
                    .clone()
                    .unwrap_or_else(|| strings.people_unnamed_label.to_owned());
                let person_id = face.person_id;
                let person_name = face.person_name.clone();
                wrap = wrap.child(
                    div()
                        .id(SharedString::from(format!("insp-face-{idx}-{}", face.id)))
                        .px(px(6.0))
                        .py(px(4.0))
                        .bg(t.rail)
                        .border_1()
                        .border_color(if person_name.is_some() {
                            t.border_hairline
                        } else {
                            t.brass
                        })
                        .rounded(Theme::radius_control())
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .hover(move |st| st.bg(t.hover).border_color(t.brass))
                        .on_click(cx.listener(move |_, _, _, cx| {
                            if let (Some(pid), Some(name)) = (person_id, &person_name) {
                                cx.emit(InspectorViewEvent::PersonClicked {
                                    person_id: pid,
                                    name: name.clone(),
                                });
                            } else {
                                cx.emit(InspectorViewEvent::OpenPeopleModal);
                            }
                        }))
                        .child(
                            div()
                                .w(px(28.0))
                                .h(px(28.0))
                                .flex_shrink_0()
                                .bg(t.canvas)
                                .border_1()
                                .border_color(t.border_hairline)
                                .rounded(Theme::radius_control())
                                .overflow_hidden()
                                .flex()
                                .items_center()
                                .justify_center()
                                .map(|el| {
                                    if let Some(im) = crop_img {
                                        el.child(
                                            img(im)
                                                .w(px(28.0))
                                                .h(px(28.0))
                                                .object_fit(ObjectFit::Cover),
                                        )
                                    } else {
                                        el.child(
                                            div()
                                                .font_family(FONT_MONO)
                                                .text_size(px(10.0))
                                                .text_color(t.text_muted)
                                                .child("?"),
                                        )
                                    }
                                }),
                        )
                        .child(
                            div()
                                .font_family(FONT_SANS)
                                .text_size(px(font_size::XS))
                                .text_color(if face.person_name.is_some() {
                                    t.text_primary
                                } else {
                                    t.brass
                                })
                                .child(label),
                        ),
                );
            }
            faces_box = faces_box.child(wrap);
            content = content.child(faces_box);
        }

        // 3) Transcript (collapsed by default so AI Description & Tags lead) & OCR / Text
        let (ocr_prefix, maybe_transcript) = split_body_and_transcript(&detail.item.body_text);
        if maybe_transcript.is_some() || detail.item.transcript_source.is_some() {
            let expanded = self.transcript_expanded;
            let tr_strings = i18n::strings(self.nav.read(cx).locale);
            let char_count = maybe_transcript.map_or(0, |s| s.chars().count());
            let source_badge = detail
                .item
                .transcript_source
                .map(|src| match detail.item.transcript_lang.as_deref() {
                    Some(lang) if !lang.trim().is_empty() => {
                        format!("{} · {}", src.as_str(), lang.trim())
                    }
                    _ => src.as_str().to_owned(),
                });
            let toggle_label = if expanded {
                tr_strings.insp_hide_transcript.to_owned()
            } else {
                format!("{} ({char_count} chars)", tr_strings.insp_show_transcript_prefix)
            };
            let mut tr_card = div()
                .p(px(10.0))
                .bg(t.card)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_panel())
                .flex()
                .flex_col()
                .gap(px(6.0))
                .child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(10.0))
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(t.text_muted)
                                .child(tr_strings.insp_sec_transcript),
                        )
                        .when_some(source_badge, |el, badge| {
                            el.child(
                                div()
                                    .px(px(5.0))
                                    .py(px(1.0))
                                    .bg(t.rail)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(9.0))
                                    .text_color(t.status_ok)
                                    .child(badge),
                            )
                        }),
                )
                .child(
                    div()
                        .id("insp-transcript-toggle")
                        .px(px(7.0))
                        .py(px(3.0))
                        .bg(t.rail)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .font_family(FONT_MONO)
                        .text_size(px(9.5))
                        .text_color(t.text_secondary)
                        .hover(|s| s.bg(t.hover))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.transcript_expanded = !this.transcript_expanded;
                            cx.notify();
                        }))
                        .child(toggle_label),
                );
            if expanded {
                let tr_text = maybe_transcript.map_or_else(
                    || tr_strings.insp_transcript_empty.to_owned(),
                    |s| s.chars().take(6000).collect::<String>(),
                );
                tr_card = tr_card.child(
                    div()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::XS))
                        .text_color(if maybe_transcript.is_some() {
                            t.text_secondary
                        } else {
                            t.text_muted
                        })
                        .child(tr_text),
                );
            }
            content = content.child(tr_card);
        }

        if !ocr_prefix.is_empty() {
            let expanded = self.ocr_expanded;
            let body_trimmed = ocr_prefix;
            let ocr_strings = i18n::strings(self.nav.read(cx).locale);
            let preview_text: String = if expanded {
                body_trimmed.chars().take(4000).collect()
            } else {
                let mut s: String = body_trimmed.chars().take(180).collect();
                if body_trimmed.chars().count() > 180 {
                    s.push('…');
                }
                s
            };
            content = content.child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .child(
                        div()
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
                                    .child(ocr_strings.insp_sec_ocr),
                            )
                            .child(
                                div()
                                    .id("insp-ocr-toggle")
                                    .px(px(6.0))
                                    .py(px(1.0))
                                    .bg(t.rail)
                                    .border_1()
                                    .border_color(t.border_hairline)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(9.5))
                                    .text_color(t.text_secondary)
                                    .hover(|s| s.bg(t.hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.ocr_expanded = !this.ocr_expanded;
                                        cx.notify();
                                    }))
                                    .child(if expanded {
                                        ocr_strings.insp_show_less
                                    } else {
                                        ocr_strings.insp_show_more
                                    }),
                            ),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_secondary)
                            .child(preview_text),
                    ),
            );
        }

        // 4) Provenance (JetBrains Mono)
        let p_strings = i18n::strings(self.nav.read(cx).locale);
        let mut prov = section_card(p_strings.insp_sec_provenance, &t);
        prov = prov.child(kv_row(p_strings.insp_kv_status, detail.item.status.as_str(), &t));
        if let Some(ref folder) = category_folder {
            prov = prov.child(kv_row(p_strings.insp_kv_category, folder, &t));
        }
        if let Some(ref url) = detail.item.origin_url {
            prov = prov.child(kv_row("origin_url", url, &t));
        }
        if let Some(ref referrer) = detail.item.referrer_url {
            prov = prov.child(kv_row("referrer", referrer, &t));
        }
        if let Some(ref file) = detail.file {
            prov = prov.child(kv_row(p_strings.insp_kv_file, &file.original_filename, &t));
            prov = prov.child(kv_row(p_strings.insp_kv_dest, &file.current_path, &t));
            if let Some(ref symlink) = file.recent_symlink_path {
                prov = prov.child(kv_row("symlink", symlink, &t));
            }
            if let Some(ref hash) = file.blake3 {
                prov = prov.child(kv_row("blake3", &short_hash(hash), &t));
            }
            if let Some(ref mime) = file.mime_type {
                prov = prov.child(kv_row("mime", mime, &t));
            }
        }
        if let Some(ref event) = detail.event {
            prov = prov.child(kv_row(p_strings.insp_kv_timezone, &event.timezone, &t));
            if let Some(ref loc) = event.location {
                prov = prov.child(kv_row(p_strings.insp_kv_location, loc, &t));
            }
            if let Some(ref ics) = event.ics_path {
                prov = prov.child(kv_row("ics", ics, &t));
            }
        }
        if let Some(ref mirror) = detail.item.mirror_md_path {
            prov = prov.child(kv_row("mirror_md", mirror, &t));
        }
        content = content.child(prov);

        // Sidecars section
        if !detail.sidecars.is_empty() {
            let mut sc = section_card(p_strings.insp_sec_sidecars, &t);
            for sidecar in &detail.sidecars {
                sc = sc.child(
                    div()
                        .flex()
                        .flex_row()
                        .justify_between()
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .child(
                            div()
                                .text_color(t.text_primary)
                                .child(sidecar.original_filename.clone()),
                        )
                        .child(
                            div()
                                .text_color(t.text_muted)
                                .font_features(tabular_nums())
                                .child(format_bytes(sidecar.size_bytes)),
                        ),
                );
            }
            content = content.child(sc);
        }

        // Relations section
        if !detail.relations.is_empty() {
            let mut rels = section_card(p_strings.insp_sec_relations, &t);
            for (idx, rel) in detail.relations.iter().take(6).enumerate() {
                let dst_id = rel.dst_item_id;
                rels = rels.child(
                    div()
                        .id(SharedString::from(format!("insp-rel-{idx}-{dst_id}")))
                        .px(px(6.0))
                        .py(px(4.0))
                        .bg(t.rail)
                        .border_1()
                        .border_color(t.border_hairline)
                        .rounded(Theme::radius_control())
                        .flex()
                        .flex_row()
                        .justify_between()
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .hover(|s| s.bg(t.hover))
                        .on_click(cx.listener(move |_, _, _, cx| {
                            cx.emit(InspectorViewEvent::InspectItem(dst_id));
                        }))
                        .child(
                            div()
                                .text_color(t.text_secondary)
                                .child(format!("{} · {}", rel.relation.as_str(), short_uuid(dst_id))),
                        )
                        .child(
                            div()
                                .text_color(t.brass)
                                .font_features(tabular_nums())
                                .child(format!("{:.2}", rel.score)),
                        ),
                );
            }
            content = content.child(rels);
        }

        // Ledger history section
        if !detail.ledger_ops.is_empty() {
            let mut ledger = section_card(p_strings.insp_sec_ledger, &t);
            for op in detail.ledger_ops.iter().take(6) {
                let undone = op.undone_at.is_some();
                let dst = op.dst_path.as_deref().unwrap_or("-");
                ledger = ledger.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .pb(px(4.0))
                        .border_b_1()
                        .border_color(t.border_hairline)
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .justify_between()
                                .font_family(FONT_MONO)
                                .text_size(px(10.0))
                                .child(
                                    div()
                                        .text_color(if undone {
                                            t.text_muted
                                        } else {
                                            t.text_primary
                                        })
                                        .child(op.op_kind.as_str()),
                                )
                                .when(undone, |el| {
                                    el.child(div().text_color(t.brass).child(p_strings.insp_ledger_reverted))
                                }),
                        )
                        .child(
                            div()
                                .font_family(FONT_MONO)
                                .text_size(px(10.0))
                                .text_color(t.text_muted)
                                .child(dst.to_owned()),
                        ),
                );
            }
            content = content.child(ledger);
        }

        content
    }
}

impl Render for InspectorView {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let t = self.theme;
        let (detail, loading, error, in_flight) = {
            let state = self.inspector.read(cx);
            (
                state.detail.clone(),
                state.loading,
                state.error.clone(),
                state.action_in_flight,
            )
        };

        let body = if let Some(ref detail) = detail {
            self.render_detail(detail, in_flight, cx).into_any_element()
        } else if loading {
            div()
                .p(px(12.0))
                .bg(t.card)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_panel())
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).insp_loading_detail)
                .into_any_element()
        } else if let Some(err) = error {
            div()
                .p(px(12.0))
                .bg(t.card)
                .border_1()
                .border_color(t.status_error)
                .rounded(Theme::radius_panel())
                .text_size(px(font_size::XS))
                .text_color(t.status_error)
                .child(err)
                .into_any_element()
        } else {
            div()
                .p(px(12.0))
                .bg(t.card)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_panel())
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).insp_empty_body)
                .into_any_element()
        };

        div()
            .id("casier-inspector-root")
            .size_full()
            .bg(t.rail)
            .border_l_1()
            .border_color(t.border_hairline)
            .flex()
            .flex_col()
            .overflow_hidden()
            // Top Inspector header bar
            .child(
                div()
                    .px(px(14.0))
                    .py(px(10.0))
                    .border_b_1()
                    .border_color(t.border_hairline)
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_color(t.text_secondary)
                            .child("INSPECTOR · I / ESC"),
                    )
                    .child(
                        div()
                            .id("inspector-close-btn")
                            .px(px(6.0))
                            .py(px(2.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_secondary)
                            .hover(|s| s.bg(t.hover))
                            .on_click(cx.listener(|_, _, _, cx| {
                                cx.emit(InspectorViewEvent::CloseInspector);
                            }))
                            .child(i18n::strings(self.nav.read(cx).locale).insp_collapse),
                    ),
            )
            // Scrollable body
            .child(
                div()
                    .id("inspector-scroll-body")
                    .flex_1()
                    .min_h_0()
                    .overflow_y_scroll()
                    .p(px(14.0))
                    .child(body),
            )
    }
}

fn section_card(title: &'static str, t: &Theme) -> gpui::Div {
    div()
        .p(px(10.0))
        .bg(t.card)
        .border_1()
        .border_color(t.border_hairline)
        .rounded(Theme::radius_panel())
        .flex()
        .flex_col()
        .gap(px(6.0))
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(10.0))
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(t.text_muted)
                .child(title),
        )
}

fn kv_row(key: &'static str, value: &str, t: &Theme) -> impl IntoElement {
    div()
        .flex()
        .flex_col()
        .gap(px(1.0))
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(9.0))
                .text_color(t.text_muted)
                .child(key),
        )
        .child(
            div()
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_secondary)
                .font_features(tabular_nums())
                .child(value.to_owned()),
        )
}

fn action_chip(
    id: &'static str,
    label: &'static str,
    accent: bool,
    disabled: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let t = *t;
    div()
        .id(id)
        .px(px(8.0))
        .py(px(4.0))
        .bg(if accent { t.brass_subtle } else { t.card })
        .border_1()
        .border_color(if accent { t.brass } else { t.border_strong })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .text_color(if disabled {
            t.text_muted
        } else if accent {
            t.brass
        } else {
            t.text_primary
        })
        .hover(move |s| if disabled { s } else { s.bg(t.hover) })
        .on_click(on_click)
        .child(label)
}

fn short_hash(hash: &str) -> String {
    if hash.len() <= 16 {
        return hash.to_owned();
    }
    format!("{}…{}", &hash[..10], &hash[hash.len() - 6..])
}

fn short_uuid(id: Uuid) -> String {
    let s = id.to_string();
    s.chars().take(8).collect()
}
