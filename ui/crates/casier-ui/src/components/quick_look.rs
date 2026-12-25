//! Quick Look / Lightbox modal (`Space` or double-click) with high-res uncropped previews,
//! explicit `cx.drop_image` VRAM management, video 3-keyframe switching, PDF/note/link reading
//! panes, and direct actions (`xdg-open`, Thunar, Move, Similar, Undo).

use std::path::PathBuf;
use std::sync::Arc;

use casier_protocol::{BundleChildEntry, ItemDetail, ItemKind, TagSource};
use gpui::{
    AnyElement, Context, Entity, EventEmitter, ObjectFit, RenderImage, SharedString, Window, div,
    img, prelude::*, px,
};
use uuid::Uuid;

use crate::bridge::{CancellableOp, DaemonBridge, ThumbFetchError};
use crate::components::{
    ai_description_placeholder, format_item_header_meta, is_audio_or_video,
    split_body_and_transcript,
};
use crate::desktop::{select_open_target, select_reveal_path};
use crate::i18n;
use crate::state::NavEntity;
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};
use crate::thumbs::{DropHook, ThumbCacheEntity, ThumbLookup};

/// Max longest edge requested from `GET /v1/items/{id}/preview` for Quick Look.
pub const QUICK_LOOK_MAX_EDGE: u32 = 1600;

/// Events emitted by [`QuickLookModal`] up to [`crate::views::CasierShell`].
#[derive(Debug, Clone)]
pub enum QuickLookEvent {
    /// Close Quick Look (`Esc`, `Space`, backdrop click, or close button).
    Close,
    /// Navigate to previous item in the current catalog list (`←`).
    NavigatePrev,
    /// Navigate to next item in the current catalog list (`→`).
    NavigateNext,
    /// Launch local file or URL in the default desktop app (`xdg-open` / `Enter`).
    OpenExternal(String),
    /// Enqueue on-demand Whisper transcription for this item.
    TranscribeItem(Uuid),
    /// Reveal local file in Thunar (`FileManager1.ShowItems`).
    RevealPath(PathBuf),
    /// Open `MovePicker` (`routing_feedback`) for this item.
    OpenMovePicker(Uuid),
    /// Enter `Similares` mode anchored on this item.
    FindSimilar { item_id: Uuid, title: String },
    /// Revert the latest active ledger batch for this item.
    UndoItem(Uuid),
    /// Filter the catalog by clicking a tag chip inside Quick Look.
    TagClicked(String),
    /// Filter the catalog by clicking a detected named person face crop inside Quick Look.
    PersonClicked { person_id: Uuid, name: String },
    /// Open `PeopleModal` to name an unnamed detected face inside Quick Look.
    OpenPeopleModal,
    /// Jump from Quick Look directly into `GridView` bundle folder drill-down.
    BrowseBundle {
        item_id: Uuid,
        bundle_title: String,
        category_label: String,
    },
}

/// Swiss Brutalism high-resolution Quick Look lightbox with strict VRAM lifecycle discipline.
pub struct QuickLookModal {
    nav: Entity<NavEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    theme: Theme,
    item_id: Option<Uuid>,
    detail: Option<ItemDetail>,
    preview_image: Option<Arc<RenderImage>>,
    loading_detail: bool,
    loading_preview: bool,
    preview_error: Option<String>,
    active_frame: u8,
    transcript_expanded: bool,
    /// Recursive image entries for media bundle filmstrip gallery (or sibling images inside a bundle).
    filmstrip_images: Vec<BundleChildEntry>,
    filmstrip_index: usize,
    filmstrip_op: Option<CancellableOp>,
    request_gen: u64,
    detail_op: Option<CancellableOp>,
    preview_op: Option<CancellableOp>,
    drop_hook: Option<DropHook>,
}

impl EventEmitter<QuickLookEvent> for QuickLookModal {}

impl QuickLookModal {
    /// Creates a new [`QuickLookModal`].
    #[must_use]
    pub fn new(
        nav: Entity<NavEntity>,
        thumbs: Entity<ThumbCacheEntity>,
        bridge: Option<Arc<DaemonBridge>>,
    ) -> Self {
        Self {
            nav,
            thumbs,
            bridge,
            theme: Theme::archival_dark(),
            item_id: None,
            detail: None,
            preview_image: None,
            loading_detail: false,
            loading_preview: false,
            preview_error: None,
            active_frame: 0,
            transcript_expanded: false,
            filmstrip_images: Vec::new(),
            filmstrip_index: 0,
            filmstrip_op: None,
            request_gen: 0,
            detail_op: None,
            preview_op: None,
            drop_hook: None,
        }
    }

    /// Attaches a test/diagnostic hook invoked on every explicit `cx.drop_image` call.
    pub fn set_drop_hook(&mut self, hook: DropHook) {
        self.drop_hook = Some(hook);
    }

    /// Returns whether Quick Look is currently open.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.item_id.is_some()
    }

    /// Returns the currently inspected item UUID, if open.
    #[must_use]
    pub const fn active_item_id(&self) -> Option<Uuid> {
        self.item_id
    }

    /// Returns whether a high-res preview texture is currently resident in GPU memory.
    #[must_use]
    pub const fn has_preview_texture(&self) -> bool {
        self.preview_image.is_some()
    }

    /// Returns whether the Transcript section is expanded (defaults to `false`).
    #[cfg(test)]
    #[must_use]
    pub const fn is_transcript_expanded(&self) -> bool {
        self.transcript_expanded
    }

    /// Returns the best `xdg-open` target for the currently loaded item (active filmstrip child, file path, or URL).
    #[must_use]
    pub fn current_open_target(&self) -> Option<String> {
        if let Some(child) = self.filmstrip_images.get(self.filmstrip_index) {
            return Some(child.abs_path.to_string_lossy().into_owned());
        }
        self.detail.as_ref().and_then(select_open_target)
    }

    /// Returns the number of filmstrip gallery images loaded for the active bundle.
    #[must_use]
    pub fn filmstrip_len(&self) -> usize {
        self.filmstrip_images.len()
    }

    /// Returns the active 0-based filmstrip index.
    #[must_use]
    pub const fn filmstrip_index(&self) -> usize {
        self.filmstrip_index
    }

    /// Injects synthetic filmstrip images + texture directly for headless VRAM eviction tests.
    #[cfg(test)]
    pub fn set_filmstrip_for_test(
        &mut self,
        item_id: Uuid,
        detail: ItemDetail,
        images: Vec<BundleChildEntry>,
        image: Arc<RenderImage>,
        cx: &mut Context<Self>,
    ) {
        self.item_id = Some(item_id);
        self.detail = Some(detail);
        self.filmstrip_images = images;
        self.filmstrip_index = 0;
        self.preview_image = Some(image);
        self.loading_detail = false;
        self.loading_preview = false;
        self.preview_error = None;
        cx.notify();
    }

    /// Injects a synthetic preview texture directly for headless VRAM eviction tests.
    #[cfg(test)]
    pub fn set_preview_for_test(
        &mut self,
        item_id: Uuid,
        detail: ItemDetail,
        image: Arc<RenderImage>,
        cx: &mut Context<Self>,
    ) {
        self.item_id = Some(item_id);
        self.detail = Some(detail);
        self.preview_image = Some(image);
        self.loading_detail = false;
        self.loading_preview = false;
        self.preview_error = None;
        cx.notify();
    }

    /// Opens Quick Look on `item_id`, dropping any previous high-res texture immediately and
    /// fetching both `GET /v1/items/{id}` and high-res `GET /v1/items/{id}/preview`.
    pub fn open_item(
        &mut self,
        item_id: Uuid,
        cached_detail: Option<ItemDetail>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.drop_current_preview(window, cx);
        self.request_gen = self.request_gen.saturating_add(1);
        let req_gen = self.request_gen;
        self.detail_op = None;
        self.preview_op = None;
        self.filmstrip_op = None;
        self.filmstrip_images.clear();
        self.filmstrip_index = 0;
        self.item_id = Some(item_id);
        let is_known_bundle = cached_detail
            .as_ref()
            .is_some_and(|d| d.item.id == item_id && d.item.kind == ItemKind::Bundle);
        self.detail = cached_detail.filter(|d| d.item.id == item_id);
        self.active_frame = 0;
        self.transcript_expanded = false;
        self.preview_error = None;

        let Some(bridge) = self.bridge.clone() else {
            self.loading_detail = false;
            self.loading_preview = false;
            cx.notify();
            return;
        };

        self.loading_detail = true;
        self.loading_preview = true;
        cx.notify();

        let bridge_for_detail = bridge.clone();
        let (d_op, d_rx) = bridge.fetch_item_detail(item_id);
        self.detail_op = d_op;
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = d_rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                if modal.request_gen != req_gen {
                    return;
                }
                modal.loading_detail = false;
                modal.detail_op = None;
                if let Ok(detail) = outcome {
                    let is_bundle = detail.item.kind == ItemKind::Bundle;
                    modal.detail = Some(detail);
                    if is_bundle && modal.filmstrip_op.is_none() && modal.filmstrip_images.is_empty() {
                        modal.spawn_filmstrip_fetch(item_id, req_gen, None, &bridge_for_detail, cx);
                    }
                }
                cx.notify();
            });
        })
        .detach();

        if is_known_bundle {
            self.spawn_filmstrip_fetch(item_id, req_gen, None, &bridge, cx);
        }
        self.spawn_preview_fetch(item_id, req_gen, None, &bridge, cx);
    }

    /// Opens Quick Look directly on a child file inside a browsed bundle, loading sibling images
    /// into the horizontal filmstrip gallery.
    pub fn open_bundle_child(
        &mut self,
        bundle_id: Uuid,
        cached_detail: Option<ItemDetail>,
        sibling_images: Vec<BundleChildEntry>,
        target_rel: String,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        self.drop_current_preview(window, cx);
        self.request_gen = self.request_gen.saturating_add(1);
        let req_gen = self.request_gen;
        self.detail_op = None;
        self.preview_op = None;
        self.filmstrip_op = None;
        self.item_id = Some(bundle_id);
        self.detail = cached_detail.filter(|d| d.item.id == bundle_id);
        self.active_frame = 0;
        self.transcript_expanded = false;
        self.preview_error = None;

        let initial_idx = sibling_images
            .iter()
            .position(|c| c.rel_path == target_rel)
            .unwrap_or(0);
        self.filmstrip_images = sibling_images;
        self.filmstrip_index = initial_idx;

        let Some(bridge) = self.bridge.clone() else {
            self.loading_detail = false;
            self.loading_preview = false;
            cx.notify();
            return;
        };

        self.loading_preview = true;
        if self.detail.is_none() {
            self.loading_detail = true;
            let (d_op, d_rx) = bridge.fetch_item_detail(bundle_id);
            self.detail_op = d_op;
            cx.spawn(async move |this, cx| {
                let Ok(outcome) = d_rx.recv().await else {
                    return;
                };
                let _ = this.update(cx, |modal, cx| {
                    if modal.request_gen != req_gen {
                        return;
                    }
                    modal.loading_detail = false;
                    modal.detail_op = None;
                    if let Ok(detail) = outcome {
                        modal.detail = Some(detail);
                    }
                    cx.notify();
                });
            })
            .detach();
        }

        self.spawn_child_preview_fetch(bundle_id, target_rel, req_gen, &bridge, cx);
        cx.notify();
    }

    /// Steps within the bundle filmstrip gallery (`-1` or `+1`), explicitly dropping the previous
    /// high-res texture via `cx.drop_image`. Returns `true` if handled internally.
    pub fn step_filmstrip(
        &mut self,
        delta: isize,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> bool {
        if self.filmstrip_images.len() <= 1 {
            return false;
        }
        let len = self.filmstrip_images.len();
        let next = if delta < 0 {
            if self.filmstrip_index == 0 {
                len - 1
            } else {
                self.filmstrip_index - 1
            }
        } else {
            (self.filmstrip_index + 1) % len
        };
        self.select_filmstrip_index(next, window, cx);
        true
    }

    /// Jumps to a specific filmstrip image index, dropping the previous high-res GPU texture first.
    pub fn select_filmstrip_index(
        &mut self,
        index: usize,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let Some(bundle_id) = self.item_id else {
            return;
        };
        let Some(child) = self.filmstrip_images.get(index).cloned() else {
            return;
        };
        if self.filmstrip_index == index && self.preview_image.is_some() {
            return;
        }
        self.drop_current_preview(window, cx);
        self.filmstrip_index = index;
        self.request_gen = self.request_gen.saturating_add(1);
        let req_gen = self.request_gen;
        self.preview_op = None;
        self.preview_error = None;
        if let Some(bridge) = self.bridge.clone() {
            self.loading_preview = true;
            self.spawn_child_preview_fetch(bundle_id, child.rel_path, req_gen, &bridge, cx);
        }
        cx.notify();
    }

    fn spawn_filmstrip_fetch(
        &mut self,
        bundle_id: Uuid,
        req_gen: u64,
        select_rel: Option<String>,
        bridge: &Arc<DaemonBridge>,
        cx: &mut Context<Self>,
    ) {
        let (f_op, f_rx) = bridge.fetch_bundle_children(bundle_id, None, true);
        self.filmstrip_op = Some(f_op);
        let bridge_clone = bridge.clone();
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = f_rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                if modal.request_gen != req_gen {
                    return;
                }
                modal.filmstrip_op = None;
                if let Ok(resp) = outcome
                    && !resp.children.is_empty()
                {
                    let idx = select_rel
                        .as_deref()
                        .and_then(|r| resp.children.iter().position(|c| c.rel_path == r))
                        .unwrap_or(0);
                    let first_rel = resp.children[idx].rel_path.clone();
                    modal.filmstrip_images = resp.children;
                    modal.filmstrip_index = idx;
                    modal.drop_current_preview(None, cx);
                    modal.loading_preview = true;
                    modal.preview_error = None;
                    modal.spawn_child_preview_fetch(
                        bundle_id,
                        first_rel,
                        req_gen,
                        &bridge_clone,
                        cx,
                    );
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn spawn_child_preview_fetch(
        &mut self,
        bundle_id: Uuid,
        rel_path: String,
        req_gen: u64,
        bridge: &Arc<DaemonBridge>,
        cx: &mut Context<Self>,
    ) {
        let (p_op, p_rx) =
            bridge.fetch_bundle_child_preview_decoded(bundle_id, rel_path, QUICK_LOOK_MAX_EDGE, false);
        self.preview_op = Some(p_op);
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = p_rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                if modal.request_gen != req_gen {
                    if let Ok(img) = outcome {
                        modal.drop_image_explicit(img, None, cx);
                    }
                    return;
                }
                modal.loading_preview = false;
                modal.preview_op = None;
                match outcome {
                    Ok(img) => {
                        modal.drop_current_preview(None, cx);
                        modal.preview_image = Some(img);
                        modal.preview_error = None;
                    }
                    Err(ThumbFetchError::NotFound) => {
                        modal.preview_error = None;
                    }
                    Err(ThumbFetchError::Transient(msg)) => {
                        modal.preview_error = Some(msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Switches the active video keyframe (`0 | 1 | 2`), dropping the previous frame via `drop_image`.
    pub fn switch_video_frame(
        &mut self,
        frame: u8,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let Some(item_id) = self.item_id else {
            return;
        };
        let frame = frame.min(2);
        if self.active_frame == frame && self.preview_image.is_some() {
            return;
        }
        let Some(bridge) = self.bridge.clone() else {
            return;
        };

        self.drop_current_preview(window, cx);
        self.active_frame = frame;
        self.request_gen = self.request_gen.saturating_add(1);
        let req_gen = self.request_gen;
        self.preview_op = None;
        self.loading_preview = true;
        self.preview_error = None;
        cx.notify();

        self.spawn_preview_fetch(item_id, req_gen, Some(frame), &bridge, cx);
    }

    /// Closes Quick Look, cancels in-flight requests, and releases GPU preview texture explicitly.
    pub fn close_and_drop(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        self.request_gen = self.request_gen.saturating_add(1);
        self.detail_op = None;
        self.preview_op = None;
        self.filmstrip_op = None;
        self.filmstrip_images.clear();
        self.filmstrip_index = 0;
        self.drop_current_preview(window, cx);
        self.item_id = None;
        self.detail = None;
        self.loading_detail = false;
        self.loading_preview = false;
        self.preview_error = None;
        self.active_frame = 0;
        cx.notify();
    }

    fn spawn_preview_fetch(
        &mut self,
        item_id: Uuid,
        req_gen: u64,
        frame: Option<u8>,
        bridge: &Arc<DaemonBridge>,
        cx: &mut Context<Self>,
    ) {
        let (p_op, p_rx) = bridge.fetch_preview_decoded(item_id, QUICK_LOOK_MAX_EDGE, frame);
        self.preview_op = Some(p_op);
        cx.spawn(async move |this, cx| {
            let Ok(outcome) = p_rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |modal, cx| {
                if modal.request_gen != req_gen {
                    // Request superseded or modal closed while decoding -> drop immediately!
                    if let Ok(img) = outcome {
                        modal.drop_image_explicit(img, None, cx);
                    }
                    return;
                }
                modal.loading_preview = false;
                modal.preview_op = None;
                match outcome {
                    Ok(img) => {
                        modal.drop_current_preview(None, cx);
                        modal.preview_image = Some(img);
                        modal.preview_error = None;
                    }
                    Err(ThumbFetchError::NotFound) => {
                        modal.preview_error = None;
                    }
                    Err(ThumbFetchError::Transient(err)) => {
                        modal.preview_error = Some(err);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn drop_current_preview(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) {
        if let Some(img) = self.preview_image.take() {
            self.drop_image_explicit(img, window, cx);
        }
    }

    fn drop_image_explicit(
        &self,
        img: Arc<RenderImage>,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if let Some(ref hook) = self.drop_hook {
            hook(&img);
        }
        cx.drop_image(img, window);
    }

    fn is_video(detail: Option<&ItemDetail>) -> bool {
        detail
            .and_then(|d| d.file.as_ref())
            .and_then(|f| f.mime_type.as_deref())
            .is_some_and(|m| m.starts_with("video/"))
    }

    fn is_pdf(detail: Option<&ItemDetail>) -> bool {
        detail
            .and_then(|d| d.file.as_ref())
            .is_some_and(|f| {
                f.mime_type.as_deref() == Some("application/pdf")
                    || f.ext
                        .as_deref()
                        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
            })
    }

    #[allow(clippy::too_many_lines)]
    fn render_stage(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let detail = self.detail.as_ref();
        let is_video = Self::is_video(detail);
        let is_pdf = Self::is_pdf(detail);
        let has_filmstrip = !self.filmstrip_images.is_empty();
        let is_non_file = detail.is_some_and(|d| d.item.kind != ItemKind::File);

        if (is_non_file && !has_filmstrip) || is_pdf {
            return self.render_document_stage(is_pdf, cx);
        }

        let visual: AnyElement = if let Some(ref image) = self.preview_image {
            img(image.clone())
                .size_full()
                .object_fit(ObjectFit::Contain)
                .into_any_element()
        } else if self.loading_preview {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).ql_loading_preview)
                .into_any_element()
        } else if let Some(ref err) = self.preview_error {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .p(px(24.0))
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.status_error)
                .child(format!("{} {err}", i18n::strings(self.nav.read(cx).locale).ql_preview_unavailable))
                .into_any_element()
        } else {
            div()
                .size_full()
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).ql_no_visual_preview)
                .into_any_element()
        };

        let open_target = self.current_open_target();
        let sidecars_label = detail.and_then(|d| {
            if d.sidecars.is_empty() {
                None
            } else {
                let primary = d
                    .file
                    .as_ref()
                    .and_then(|f| f.ext.as_deref())
                    .unwrap_or("VIDEO")
                    .to_ascii_uppercase();
                let exts: Vec<String> = d
                    .sidecars
                    .iter()
                    .filter_map(|s| s.ext.as_deref())
                    .map(str::to_ascii_uppercase)
                    .collect();
                Some(format!("{primary} + {}", exts.join(" + ")))
            }
        });

        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .bg(t.canvas)
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .p(px(14.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .child(visual),
            )
            .when(has_filmstrip, |el| {
                let bundle_id = self.item_id.unwrap_or_default();
                let active_idx = self.filmstrip_index;
                let total = self.filmstrip_images.len();
                let active_name = self
                    .filmstrip_images
                    .get(active_idx)
                    .map_or_default(|c| c.name.clone());
                let mut strip = div()
                    .id("ql-filmstrip-scroll")
                    .w_full()
                    .overflow_x_scroll()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .pb(px(2.0));
                for (idx, child) in self.filmstrip_images.iter().enumerate() {
                    let is_active = idx == active_idx;
                    let bridge_ref = self.bridge.clone();
                    let thumb_lookup = self.thumbs.update(cx, |cache, cx| {
                        cache.lookup_or_request_bundle_child(
                            bundle_id,
                            &child.rel_path,
                            160,
                            bridge_ref.as_ref(),
                            cx,
                        )
                    });
                    let cell_visual: AnyElement = match thumb_lookup {
                        ThumbLookup::Ready(rimg) => img(rimg)
                            .size_full()
                            .object_fit(ObjectFit::Cover)
                            .into_any_element(),
                        _ => div()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .font_family(FONT_MONO)
                            .text_size(px(9.0))
                            .text_color(t.text_muted)
                            .child(format!("{}", idx + 1))
                            .into_any_element(),
                    };
                    strip = strip.child(
                        div()
                            .id(SharedString::from(format!("ql-filmstrip-{idx}")))
                            .w(px(58.0))
                            .h(px(52.0))
                            .flex_shrink_0()
                            .bg(t.canvas)
                            .border_1()
                            .border_color(if is_active {
                                t.brass
                            } else {
                                t.border_hairline
                            })
                            .rounded(Theme::radius_control())
                            .overflow_hidden()
                            .hover(|s| s.border_color(t.brass_hover))
                            .on_click(cx.listener(move |this, _, window, cx| {
                                this.select_filmstrip_index(idx, Some(window), cx);
                            }))
                            .child(cell_visual),
                    );
                }
                el.child(
                    div()
                        .px(px(12.0))
                        .py(px(8.0))
                        .bg(t.chrome)
                        .border_t_1()
                        .border_color(t.border_hairline)
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .child(
                            div()
                                .flex()
                                .flex_row()
                                .items_center()
                                .justify_between()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .text_ellipsis()
                                        .whitespace_nowrap()
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(t.text_secondary)
                                        .child(active_name),
                                )
                                .child(
                                    div()
                                        .flex_shrink_0()
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(t.brass)
                                        .font_features(tabular_nums())
                                        .child(format!("{} / {total}", active_idx + 1)),
                                ),
                        )
                        .child(strip),
                )
            })
            .when(is_video, |el| {
                let active_frame = self.active_frame;
                el.child(
                    div()
                        .px(px(14.0))
                        .py(px(10.0))
                        .bg(t.chrome)
                        .border_t_1()
                        .border_color(t.border_hairline)
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .gap(px(10.0))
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
                                        .text_color(t.text_muted)
                                        .child(i18n::strings(self.nav.read(cx).locale).ql_keyframes),
                                )
                                .children((0_u8..3).map(|idx| {
                                    let active = active_frame == idx;
                                    div()
                                        .id(SharedString::from(format!("ql-video-frame-{idx}")))
                                        .px(px(8.0))
                                        .py(px(3.0))
                                        .bg(if active { t.brass_subtle } else { t.card })
                                        .border_1()
                                        .border_color(if active {
                                            t.brass
                                        } else {
                                            t.border_hairline
                                        })
                                        .rounded(Theme::radius_control())
                                        .font_family(FONT_MONO)
                                        .text_size(px(10.0))
                                        .text_color(if active {
                                            t.brass
                                        } else {
                                            t.text_secondary
                                        })
                                        .hover(|s| s.bg(t.hover))
                                        .on_click(cx.listener(move |this, _, window, cx| {
                                            this.switch_video_frame(idx, Some(window), cx);
                                        }))
                                        .child(format!("Frame {}", idx + 1))
                                }))
                                .when_some(sidecars_label, |el2, sc| {
                                    el2.child(
                                        div()
                                            .px(px(6.0))
                                            .py(px(2.0))
                                            .bg(t.card)
                                            .border_1()
                                            .border_color(t.border_strong)
                                            .rounded(Theme::radius_control())
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .text_color(t.text_primary)
                                            .child(sc),
                                    )
                                }),
                        )
                        .when_some(open_target, |el2, target| {
                            el2.child(
                                div()
                                    .id("ql-open-video-player")
                                    .px(px(12.0))
                                    .py(px(5.0))
                                    .bg(t.brass)
                                    .rounded(Theme::radius_control())
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::XS))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .text_color(t.text_inverse)
                                    .hover(|s| s.bg(t.brass_hover))
                                    .on_click(cx.listener(move |_, _, _, cx| {
                                        cx.emit(QuickLookEvent::OpenExternal(target.clone()));
                                    }))
                                    .child(i18n::strings(self.nav.read(cx).locale).ql_open_player),
                            )
                        }),
                )
            })
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_document_stage(&self, is_pdf: bool, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let Some(ref detail) = self.detail else {
            return div()
                .flex_1()
                .h_full()
                .bg(t.canvas)
                .flex()
                .items_center()
                .justify_center()
                .font_family(FONT_MONO)
                .text_size(px(font_size::SM))
                .text_color(t.text_muted)
                .child(i18n::strings(self.nav.read(cx).locale).ql_loading_doc)
                .into_any_element();
        };

        let strings = i18n::strings(self.nav.read(cx).locale);
        let kind_label = match detail.item.kind {
            ItemKind::Link => strings.ql_kind_link,
            ItemKind::Note => strings.ql_kind_note,
            ItemKind::Event => strings.ql_kind_event,
            ItemKind::Bundle => strings.ql_kind_bundle,
            ItemKind::File if is_pdf => strings.ql_kind_pdf,
            ItemKind::File => strings.ql_kind_file,
        };

        let mut reader = div()
            .id("ql-document-reader")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(px(20.0))
            .flex()
            .flex_col()
            .gap(px(14.0));

        if let Some(ref cover) = self.preview_image {
            reader = reader.child(
                div()
                    .w_full()
                    .h(px(320.0))
                    .bg(t.rail)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .overflow_hidden()
                    .child(img(cover.clone()).size_full().object_fit(ObjectFit::Contain)),
            );
        }

        reader = reader.child(
            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .font_family(FONT_MONO)
                        .text_size(px(10.0))
                        .text_color(t.brass)
                        .child(kind_label),
                )
                .child(
                    div()
                        .font_family(FONT_SANS)
                        .text_size(px(font_size::XL))
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(t.text_primary)
                        .child(detail.item.title.clone()),
                ),
        );

        if let Some(ref ev) = detail.event {
            let mut ev_box = div()
                .p(px(12.0))
                .bg(t.card)
                .border_1()
                .border_color(t.border_hairline)
                .rounded(Theme::radius_panel())
                .flex()
                .flex_col()
                .gap(px(4.0))
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_secondary)
                .font_features(tabular_nums())
                .child(format!("{} {}", strings.ql_timezone, ev.timezone))
                .child(format!("{} {}", strings.ql_start_utc, ev.dtstart_utc));
            if let Some(end) = ev.dtend_utc {
                ev_box = ev_box.child(format!("{} {end}", strings.ql_end_utc));
            }
            if let Some(ref loc) = ev.location {
                ev_box = ev_box.child(format!("{} {loc}", strings.ql_location));
            }
            reader = reader.child(ev_box);
        }

        if let Some(ref url) = detail.item.origin_url {
            reader = reader.child(
                div()
                    .p(px(10.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.brass)
                    .child(url.clone()),
            );
        }

        if !detail.item.body_text.trim().is_empty() {
            let body_preview: String = detail.item.body_text.chars().take(6000).collect();
            let sec_title = if detail.item.kind == ItemKind::Bundle {
                strings.ql_sec_manifest
            } else {
                strings.ql_sec_body
            };
            reader = reader.child(
                div()
                    .p(px(12.0))
                    .bg(t.rail)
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
                            .text_color(t.text_muted)
                            .child(sec_title),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_secondary)
                            .child(body_preview),
                    ),
            );
        }

        div()
            .flex_1()
            .min_w_0()
            .h_full()
            .bg(t.canvas)
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(reader)
            .into_any_element()
    }

    #[allow(clippy::too_many_lines)]
    fn render_sidebar(&self, cx: &mut Context<Self>) -> AnyElement {
        let t = self.theme;
        let strings = i18n::strings(self.nav.read(cx).locale);
        let Some(ref detail) = self.detail else {
            return div()
                .w(px(340.0))
                .flex_shrink_0()
                .h_full()
                .p(px(14.0))
                .bg(t.rail)
                .border_l_1()
                .border_color(t.border_hairline)
                .font_family(FONT_MONO)
                .text_size(px(font_size::XS))
                .text_color(t.text_muted)
                .child(if self.loading_detail {
                    strings.ql_loading_meta
                } else {
                    strings.ql_no_meta
                })
                .into_any_element();
        };

        let item_id = detail.item.id;
        let title = detail.item.title.clone();
        let category_label = detail
            .item
            .category_slug
            .as_deref()
            .map_or_else(
                || strings.ql_uncategorized.to_owned(),
                |slug| self.nav.read(cx).category_folder_label(slug),
            );
        let open_target = select_open_target(detail);
        let reveal_path = select_reveal_path(detail);
        let can_transcribe = is_audio_or_video(detail) && detail.item.transcript_source.is_none();
        let has_undo = detail.ledger_ops.iter().any(|op| op.undone_at.is_none());

        let mut pane = div()
            .id("ql-meta-scroll")
            .flex_1()
            .min_h_0()
            .overflow_y_scroll()
            .p(px(14.0))
            .flex()
            .flex_col()
            .gap(px(12.0));

        // Filename & category header
        let file_meta = format_item_header_meta(detail, Some(category_label.as_str()), strings);
        pane = pane.child(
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
                        .child(file_meta),
                ),
        );

        // Quick actions (for bundles, omit redundant Thunar button and expose Browse files)
        let is_bundle = detail.item.kind == ItemKind::Bundle;
        let mut actions = div().flex().flex_row().flex_wrap().gap(px(6.0));
        if let Some(target) = open_target {
            actions = actions.child(ql_button(
                "ql-act-open",
                if is_bundle {
                    strings.ql_open_folder
                } else {
                    strings.ql_btn_open_default
                },
                true,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::OpenExternal(target.clone()));
                }),
            ));
        }
        if is_bundle {
            let b_title = title.clone();
            let b_cat = category_label.clone();
            actions = actions.child(ql_button(
                "ql-act-browse-bundle",
                strings.ql_browse_files,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::BrowseBundle {
                        item_id,
                        bundle_title: b_title.clone(),
                        category_label: b_cat.clone(),
                    });
                }),
            ));
        } else if let Some(path) = reveal_path {
            actions = actions.child(ql_button(
                "ql-act-thunar",
                strings.ql_btn_thunar,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::RevealPath(path.clone()));
                }),
            ));
        }
        actions = actions
            .child(ql_button(
                "ql-act-move",
                strings.ql_btn_move,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::OpenMovePicker(item_id));
                }),
            ))
            .child(ql_button(
                "ql-act-similar",
                strings.ql_btn_similar,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::FindSimilar {
                        item_id,
                        title: title.clone(),
                    });
                }),
            ));
        if can_transcribe {
            actions = actions.child(ql_button(
                "ql-act-transcribe",
                strings.insp_act_transcribe,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::TranscribeItem(item_id));
                }),
            ));
        }
        if has_undo {
            actions = actions.child(ql_button(
                "ql-act-undo",
                strings.ql_btn_undo,
                false,
                &t,
                cx.listener(move |_, _, _, cx| {
                    cx.emit(QuickLookEvent::UndoItem(item_id));
                }),
            ));
        }
        pane = pane.child(actions);

        // Full AI Description
        let summary_empty = detail.item.summary.trim().is_empty();
        let (empty_desc, highlight_pending) = ai_description_placeholder(detail, strings);
        pane = pane.child(
            ql_card(strings.ql_sec_ai_desc, &t).child(
                div()
                    .font_family(FONT_SANS)
                    .text_size(px(font_size::SM))
                    .text_color(if summary_empty {
                        if highlight_pending {
                            t.brass
                        } else {
                            t.text_muted
                        }
                    } else {
                        t.text_primary
                    })
                    .child(if summary_empty {
                        empty_desc.to_owned()
                    } else {
                        detail.item.summary.clone()
                    }),
            ),
        );

        // Clickable Tags
        let mut tags_card = ql_card(strings.ql_sec_tags, &t);
        if detail.tags.is_empty() {
            tags_card = tags_card.child(
                div()
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .child(i18n::strings(self.nav.read(cx).locale).insp_no_tags),
            );
        } else {
            let mut wrap = div().flex().flex_row().flex_wrap().gap(px(4.0));
            for (idx, tag) in detail.tags.iter().enumerate() {
                let slug = tag.slug.clone();
                let src_color = match tag.source {
                    TagSource::User | TagSource::Face => t.brass,
                    TagSource::Vlm => t.status_ok,
                    TagSource::Rule | TagSource::Extractor => t.text_muted,
                };
                wrap = wrap.child(
                    div()
                        .id(SharedString::from(format!("ql-tag-{idx}-{}", tag.slug)))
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
                            cx.emit(QuickLookEvent::TagClicked(slug.clone()));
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
                                .text_color(src_color)
                                .child(tag.source.as_str()),
                        ),
                );
            }
            tags_card = tags_card.child(wrap);
        }
        pane = pane.child(tags_card);

        // Detected Faces block (compact clickable crops when non-empty)
        if !detail.faces.is_empty() {
            let mut faces_card = ql_card(strings.insp_sec_faces, &t);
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
                        .id(SharedString::from(format!("ql-face-{idx}-{}", face.id)))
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
                                cx.emit(QuickLookEvent::PersonClicked {
                                    person_id: pid,
                                    name: name.clone(),
                                });
                            } else {
                                cx.emit(QuickLookEvent::OpenPeopleModal);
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
            faces_card = faces_card.child(wrap);
            pane = pane.child(faces_card);
        }

        // Transcript (collapsed by default so AI Description & Tags lead the visual hierarchy)
        let (_, maybe_transcript) = split_body_and_transcript(&detail.item.body_text);
        if maybe_transcript.is_some() || detail.item.transcript_source.is_some() {
            let expanded = self.transcript_expanded;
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
                strings.insp_hide_transcript.to_owned()
            } else {
                format!("{} ({char_count} chars)", strings.insp_show_transcript_prefix)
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
                        .justify_between()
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
                                        .child(strings.insp_sec_transcript),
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
                        ),
                )
                .child(
                    div()
                        .id("ql-transcript-toggle")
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
                    || strings.insp_transcript_empty.to_owned(),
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
            pane = pane.child(tr_card);
        }

        // Origin & technical details
        let mut orig = ql_card(strings.insp_sec_provenance, &t);
        if let Some(conf) = detail.item.ai_confidence {
            orig = orig.child(ql_kv(strings.ql_kv_confidence, &format!("{:.0}%", conf * 100.0), &t));
        }
        if let Some(ref dom) = detail.item.origin_domain {
            orig = orig.child(ql_kv(strings.ql_kv_domain, dom, &t));
        }
        if let Some(ref url) = detail.item.origin_url {
            orig = orig.child(ql_kv("origin_url", url, &t));
        }
        if let Some(ref f) = detail.file {
            orig = orig.child(ql_kv(strings.ql_kv_original, &f.original_filename, &t));
            orig = orig.child(ql_kv(strings.ql_kv_path, &f.current_path, &t));
        }
        pane = pane.child(orig);

        div()
            .w(px(340.0))
            .flex_shrink_0()
            .h_full()
            .bg(t.rail)
            .border_l_1()
            .border_color(t.border_hairline)
            .flex()
            .flex_col()
            .overflow_hidden()
            .child(pane)
            .into_any_element()
    }
}

impl Render for QuickLookModal {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let title = self
            .detail
            .as_ref()
            .map_or_else(|| "Quick Look".to_owned(), |d| d.item.title.clone());

        div()
            .id("casier-quick-look-backdrop")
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
                cx.emit(QuickLookEvent::Close);
            }))
            .child(
                div()
                    .id("casier-quick-look-dialog")
                    .w_full()
                    .h_full()
                    .max_w(px(1240.0))
                    .max_h(px(820.0))
                    .bg(t.rail)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_panel())
                    .overflow_hidden()
                    .flex()
                    .flex_col()
                    .on_click(|_, _, cx| {
                        cx.stop_propagation();
                    })
                    // Header strip
                    .child(
                        div()
                            .h(px(40.0))
                            .flex_shrink_0()
                            .px(px(14.0))
                            .bg(t.chrome)
                            .border_b_1()
                            .border_color(t.border_hairline)
                            .flex()
                            .flex_row()
                            .items_center()
                            .justify_between()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(8.0))
                                    .child(
                                        div()
                                            .font_family(FONT_MONO)
                                            .text_size(px(10.0))
                                            .font_weight(gpui::FontWeight::SEMIBOLD)
                                            .text_color(t.brass)
                                            .child("QUICK LOOK"),
                                    )
                                    .child(
                                        div()
                                            .font_family(FONT_SANS)
                                            .text_size(px(font_size::SM))
                                            .text_color(t.text_primary)
                                            .child(title),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .flex_row()
                                    .items_center()
                                    .gap(px(6.0))
                                    .child(ql_button(
                                        "ql-nav-prev",
                                        i18n::strings(self.nav.read(cx).locale).ql_nav_prev,
                                        false,
                                        &t,
                                        cx.listener(|_, _, _, cx| {
                                            cx.emit(QuickLookEvent::NavigatePrev);
                                        }),
                                    ))
                                    .child(ql_button(
                                        "ql-nav-next",
                                        i18n::strings(self.nav.read(cx).locale).ql_nav_next,
                                        false,
                                        &t,
                                        cx.listener(|_, _, _, cx| {
                                            cx.emit(QuickLookEvent::NavigateNext);
                                        }),
                                    ))
                                    .child(ql_button(
                                        "ql-close-btn",
                                        i18n::strings(self.nav.read(cx).locale).ql_close_btn,
                                        false,
                                        &t,
                                        cx.listener(|_, _, _, cx| {
                                            cx.emit(QuickLookEvent::Close);
                                        }),
                                    )),
                            ),
                    )
                    // Main split: high-res preview stage + right metadata pane
                    .child(
                        div()
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .flex()
                            .flex_row()
                            .overflow_hidden()
                            .child(self.render_stage(cx))
                            .child(self.render_sidebar(cx)),
                    ),
            )
    }
}

fn ql_card(title: &'static str, t: &Theme) -> gpui::Div {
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

fn ql_kv(key: &'static str, value: &str, t: &Theme) -> impl IntoElement {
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
                .child(value.to_owned()),
        )
}

fn ql_button(
    id: &'static str,
    label: &'static str,
    accent: bool,
    t: &Theme,
    on_click: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> impl IntoElement {
    let theme = *t;
    div()
        .id(id)
        .px(px(8.0))
        .py(px(4.0))
        .bg(if accent { theme.brass_subtle } else { theme.card })
        .border_1()
        .border_color(if accent {
            theme.brass
        } else {
            theme.border_strong
        })
        .rounded(Theme::radius_control())
        .font_family(FONT_MONO)
        .text_size(px(10.0))
        .text_color(if accent {
            theme.brass
        } else {
            theme.text_primary
        })
        .hover(move |s| s.bg(theme.hover))
        .on_click(on_click)
        .child(label)
}
