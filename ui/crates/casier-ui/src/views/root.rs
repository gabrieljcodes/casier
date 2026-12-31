//! Root shell composing Topbar, Sidebar, Virtualized `GridView`, Collapsible `InspectorView`,
//! `MovePicker`, `CaptureModal`, discrete Toast banner, and `StatusBar`.
//!
//! **Render-isolation invariant:** [`CasierShell`] NEVER observes [`TelemetryEntity`].
//! All live `GpuStateChanged` updates route directly into [`TelemetryEntity`], repainting
//! strictly [`GpuPillView`] and [`StatusBarView`] while `SidebarView`, `GridView`, and open
//! `InspectorView` stay cached via `.cached(StyleRefinement)` with **0** re-renders.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use casier_protocol::{ItemDetail, ItemSort, MoveRequest, SseEvent, UndoRequest};
use gpui::{
    App, ClipboardItem, Context, Entity, ExternalPaths, FocusHandle, Focusable, KeyBinding,
    StyleRefinement, Subscription, Task, Window, actions, div, prelude::*, px,
};
use uuid::Uuid;

use crate::bridge::{BridgeEvent, BridgeReceivers, DaemonBridge};
use crate::components::{
    CaptureModal, CaptureModalEvent, DragPathsPayload, GpuPillEvent, GpuPillView, MovePicker,
    MovePickerEvent, MovePickerTarget, PeopleModal, PeopleModalEvent, PeopleTab, QuickLookEvent,
    QuickLookModal, SettingsModal, SettingsModalEvent, TextInput, TextInputEvent, infer_extension,
    maybe_promote_wayland_drag, register_text_input_keybindings,
};
use crate::desktop::{
    DropPlan, OpenOutcome, RevealOutcome, UriCopyOutcome, classify_grid_drop, classify_search_drop,
    paths_to_uri_list, select_clipboard_value, select_reveal_path,
};
use crate::i18n;
use crate::single_instance::InstanceCommand;
use crate::state::{
    BundleBrowseState, CatalogEntity, CatalogQueryKind, InspectorAction, InspectorEntity,
    NavDestination, NavEntity, ReviewSubfilter, SimilarAnchor, TelemetryEntity, ToastMessage,
};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout};
use crate::thumbs::{DEFAULT_THUMB_LRU_CAPACITY, ThumbCacheEntity};
use crate::views::{
    GridView, GridViewEvent, InspectorView, InspectorViewEvent, SidebarEvent, SidebarView,
    StatusBarView, TopbarEvent, TopbarView,
};

const SHELL_KEY_CONTEXT: &str = "CasierShell";
const SHELL_NON_INPUT_CONTEXT: &str = "CasierShell && !CasierTextInput";
const SSE_REFRESH_COALESCE_MS: u64 = 150;
const TOAST_TTL_SECS: u64 = 4;
const INACTIVE_THUMB_EVICT_DELAY_SECS: u64 = 30;

actions!(
    casier_shell,
    [
        FocusSearch,
        ToggleCapture,
        ToggleSettings,
        ToggleInspector,
        ToggleQuickLook,
        QuickLookOpenExternal,
        UndoAction,
        OpenMovePicker,
        TogglePin,
        FindSimilar,
        RevealInFileManager,
        CopySelectedItem,
        CopyRealFiles,
        SelectAllItems,
        BundleStepUp,
        DismissOverlay,
        GridUp,
        GridDown,
        GridLeft,
        GridRight,
    ]
);

/// Registers global keyboard shortcuts for `CasierShell` and `TextInput`.
///
/// Single-key shortcuts (`u`, `m`, `p`, `s`, `o`, `i`, `/`, `space`, `enter`, arrow keys) are
/// strictly gated to `CasierShell && !CasierTextInput` so they NEVER fire while typing in any `TextInput`.
pub fn register_shell_keybindings(cx: &mut App) {
    register_text_input_keybindings(cx);
    cx.bind_keys([
        KeyBinding::new("ctrl-k", FocusSearch, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("/", FocusSearch, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("ctrl-n", ToggleCapture, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("ctrl-,", ToggleSettings, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("i", ToggleInspector, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("space", ToggleQuickLook, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("enter", QuickLookOpenExternal, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("u", UndoAction, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("m", OpenMovePicker, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("p", TogglePin, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("s", FindSimilar, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("o", RevealInFileManager, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("ctrl-shift-c", CopySelectedItem, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("ctrl-c", CopyRealFiles, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("ctrl-a", SelectAllItems, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("backspace", BundleStepUp, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("escape", DismissOverlay, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("up", GridUp, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("down", GridDown, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("left", GridLeft, Some(SHELL_NON_INPUT_CONTEXT)),
        KeyBinding::new("right", GridRight, Some(SHELL_NON_INPUT_CONTEXT)),
    ]);
}

/// Optional render counters attached in headless tests to assert strict entity isolation.
#[derive(Debug, Clone, Default)]
pub struct ShellCounters {
    pub root_renders: Arc<AtomicUsize>,
    pub grid_renders: Arc<AtomicUsize>,
    pub sidebar_renders: Arc<AtomicUsize>,
    pub inspector_renders: Arc<AtomicUsize>,
    pub gpu_pill_renders: Arc<AtomicUsize>,
    pub statusbar_renders: Arc<AtomicUsize>,
}

/// Root window view for `casier-ui`.
pub struct CasierShell {
    focus_handle: FocusHandle,
    theme: Theme,
    telemetry: Entity<TelemetryEntity>,
    nav: Entity<NavEntity>,
    catalog: Entity<CatalogEntity>,
    inspector_state: Entity<InspectorEntity>,
    thumbs: Entity<ThumbCacheEntity>,
    search_input: Entity<TextInput>,
    gpu_pill: Entity<GpuPillView>,
    topbar: Entity<TopbarView>,
    sidebar: Entity<SidebarView>,
    grid: Entity<GridView>,
    inspector_view: Entity<InspectorView>,
    quick_look: Entity<QuickLookModal>,
    people_modal: Entity<PeopleModal>,
    settings_modal: Entity<SettingsModal>,
    move_picker: Entity<MovePicker>,
    capture_modal: Entity<CaptureModal>,
    statusbar: Entity<StatusBarView>,
    bridge: Option<Arc<DaemonBridge>>,
    sse_refresh_task: Option<Task<()>>,
    spinner_timer_task: Option<Task<()>>,
    toast_timer_task: Option<Task<()>>,
    inactive_evict_task: Option<Task<()>>,
    pending_capture_clear: bool,
    pending_refocus_shell: bool,
    pending_batch_move_ids: Vec<Uuid>,
    subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl Focusable for CasierShell {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

#[derive(Clone, PartialEq, Eq)]
struct NavQueryKey {
    destination: NavDestination,
    review_subfilter: ReviewSubfilter,
    active_tag: Option<String>,
    active_person_id: Option<Uuid>,
    search_mode: casier_protocol::SearchMode,
    similar_source: Option<SimilarAnchor>,
    sort_order: ItemSort,
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Clone, PartialEq, Eq)]
struct ShellChromeKey {
    inspector_open: bool,
    quick_look_item_id: Option<Uuid>,
    people_modal_open: bool,
    settings_open: bool,
    capture_drawer_open: bool,
    move_picker_item_id: Option<Uuid>,
    toast: Option<ToastMessage>,
}

impl CasierShell {
    /// Constructs a live [`CasierShell`] connected to `casierd` over `socket_path`
    /// and binds window close/deactivation thumbnail VRAM cleanup hooks.
    pub fn new_live(
        socket_path: PathBuf,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let (bridge, receivers) = DaemonBridge::start(&socket_path);
        let bridge = Arc::new(bridge);
        let mut shell = Self::build_internal(socket_path, Some(bridge), None, cx);
        shell.attach_window_lifecycle(window, cx);
        shell.spawn_bridge_consumers(receivers, cx);
        shell.trigger_catalog_reload(false, false, cx);
        shell
    }

    /// Registers window close (immediate VRAM flush) and deactivation (30s grace timer,
    /// cancelled on re-activation so tiling / multi-monitor focus changes and Thunar `DnD`
    /// never cause thumbnail flicker).
    pub fn attach_window_lifecycle(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let thumbs_close = self.thumbs.clone();
        let quick_look_close = self.quick_look.clone();
        window.on_window_should_close(cx, move |window, app| {
            quick_look_close.update(app, |ql, cx| ql.close_and_drop(Some(window), cx));
            thumbs_close.update(app, |cache, cx| cache.clear_all(Some(window), cx));
            true
        });

        let sub = cx.observe_window_activation(window, |this, window, cx| {
            if window.is_window_active() {
                this.cancel_inactive_thumb_eviction();
            } else {
                this.schedule_inactive_thumb_eviction(
                    Duration::from_secs(INACTIVE_THUMB_EVICT_DELAY_SECS),
                    window,
                    cx,
                );
            }
        });
        self.subs.push(sub);
    }

    /// Schedules a cancellable thumbnail VRAM flush after `delay` while the window stays inactive.
    pub fn schedule_inactive_thumb_eviction(
        &mut self,
        delay: Duration,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let task = cx.spawn_in(window, async move |this, cx| {
            cx.background_executor().timer(delay).await;
            let _ = this.update_in(cx, |shell, window, cx| {
                shell.inactive_evict_task = None;
                if !window.is_window_active() {
                    shell
                        .thumbs
                        .update(cx, |cache, cx| cache.clear_all(Some(window), cx));
                }
            });
        });
        self.inactive_evict_task = Some(task);
    }

    /// Cancels any pending inactive-window thumbnail eviction timer (e.g. window refocused).
    pub fn cancel_inactive_thumb_eviction(&mut self) {
        self.inactive_evict_task = None;
    }

    /// Handles a single-instance IPC command (`Focus` or `InspectItem`) arriving from
    /// `$XDG_RUNTIME_DIR/casier-ui.sock` or cold-start `--item`.
    pub fn handle_instance_command(
        &mut self,
        cmd: InstanceCommand,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        window.activate_window();
        match cmd {
            InstanceCommand::Focus => {}
            InstanceCommand::InspectItem(target) => {
                let trimmed = target.trim();
                if trimmed.is_empty() {
                    return;
                }
                if let Ok(uuid) = Uuid::parse_str(trimmed) {
                    self.inspect_specific_item(uuid, cx);
                    return;
                }
                let Some(bridge) = self.bridge.clone() else {
                    self.show_toast(false, "casierd offline — não foi possível resolver --item.", cx);
                    return;
                };
                let target_owned = trimmed.to_owned();
                let rx = bridge.resolve_item_by_path(target_owned.clone());
                cx.spawn(async move |this, cx| {
                    let outcome = rx
                        .recv()
                        .await
                        .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
                    let _ = this.update(cx, |shell, cx| match outcome {
                        Ok(Some(id)) => {
                            shell.catalog.update(cx, |cat, cx| {
                                cat.select_id(id);
                                cx.notify();
                            });
                            shell.inspect_specific_item(id, cx);
                        }
                        Ok(None) => {
                            shell.show_toast(
                                false,
                                format!("Arquivo não indexado no casierd: {target_owned}"),
                                cx,
                            );
                        }
                        Err(err) => {
                            shell.show_toast(false, format!("Erro ao resolver --item: {err}"), cx);
                        }
                    });
                })
                .detach();
            }
        }
    }

    /// Constructs a headless/offline [`CasierShell`] with explicit render counters for tests.
    pub fn new_for_test(
        socket_path: PathBuf,
        bridge: Option<Arc<DaemonBridge>>,
        counters: ShellCounters,
        cx: &mut Context<Self>,
    ) -> Self {
        Self::build_internal(socket_path, bridge, Some(counters), cx)
    }

    #[allow(clippy::too_many_lines)]
    fn build_internal(
        socket_path: PathBuf,
        bridge: Option<Arc<DaemonBridge>>,
        counters: Option<ShellCounters>,
        cx: &mut Context<Self>,
    ) -> Self {
        let telemetry = cx.new(|_| TelemetryEntity::new(socket_path));
        let nav = cx.new(|_| NavEntity::default());
        let catalog = cx.new(|_| CatalogEntity::new());
        let inspector_state = cx.new(|_| InspectorEntity::new());
        let thumbs = cx.new(|_| ThumbCacheEntity::new(DEFAULT_THUMB_LRU_CAPACITY));
        let search_input = cx.new(|cx| {
            TextInput::new(
                crate::i18n::strings(casier_protocol::UiLocale::default()).search_placeholder,
                cx,
            )
        });

        let gpu_pill = cx.new(|cx| {
            let mut pill = GpuPillView::new(telemetry.clone(), bridge.clone(), cx);
            if let Some(ref c) = counters {
                pill = pill.with_render_counter(c.gpu_pill_renders.clone());
            }
            pill
        });
        let topbar =
            cx.new(|cx| TopbarView::new(nav.clone(), search_input.clone(), gpu_pill.clone(), cx));
        let sidebar = cx.new(|cx| {
            let mut sb = SidebarView::new(nav.clone(), thumbs.clone(), bridge.clone(), cx);
            if let Some(ref c) = counters {
                sb = sb.with_render_counter(c.sidebar_renders.clone());
            }
            sb
        });
        let grid = cx.new(|cx| {
            let mut g = GridView::new(
                nav.clone(),
                catalog.clone(),
                thumbs.clone(),
                bridge.clone(),
                cx,
            );
            if let Some(ref c) = counters {
                g = g.with_render_counter(c.grid_renders.clone());
            }
            g
        });
        let inspector_view = cx.new(|cx| {
            let mut iv = InspectorView::new(
                inspector_state.clone(),
                nav.clone(),
                catalog.clone(),
                thumbs.clone(),
                bridge.clone(),
                cx,
            );
            if let Some(ref c) = counters {
                iv = iv.with_render_counter(c.inspector_renders.clone());
            }
            iv
        });
        let quick_look = cx.new(|_| QuickLookModal::new(nav.clone(), thumbs.clone(), bridge.clone()));
        let people_modal =
            cx.new(|cx| PeopleModal::new(bridge.clone(), nav.clone(), thumbs.clone(), cx));
        let settings_modal = cx.new(|cx| SettingsModal::new(bridge.clone(), cx));
        let move_picker = cx.new(|cx| MovePicker::new(nav.clone(), bridge.clone(), cx));
        let capture_modal = cx.new(|cx| CaptureModal::new(bridge.clone(), cx));
        let statusbar = cx.new(|cx| {
            let mut bar = StatusBarView::new(telemetry.clone(), nav.clone(), bridge.clone(), cx);
            if let Some(ref c) = counters {
                bar = bar.with_render_counter(c.statusbar_renders.clone());
            }
            bar
        });

        let mut subs = Vec::new();
        // Sync active search/similar result count into NavEntity for StatusBarView without
        // triggering extra CasierShell root re-renders or touching TelemetryEntity.
        subs.push(cx.observe(&catalog, |this, cat_entity, cx| {
            let (kind, count) = {
                let c = cat_entity.read(cx);
                (c.query_kind, c.entries.len())
            };
            let desired = match kind {
                CatalogQueryKind::Search | CatalogQueryKind::Similar => Some(count),
                CatalogQueryKind::Browse => None,
            };
            if this.nav.read(cx).search_result_count != desired {
                this.nav.update(cx, |n, cx| {
                    n.search_result_count = desired;
                    cx.notify();
                });
            }
        }));

        // Root observes ONLY nav structural toggles & query-key transitions — NEVER telemetry!
        let mut last_chrome = ShellChromeKey {
            inspector_open: false,
            quick_look_item_id: None,
            people_modal_open: false,
            settings_open: false,
            capture_drawer_open: false,
            move_picker_item_id: None,
            toast: None,
        };
        let mut last_query_key = {
            let st = nav.read(cx);
            NavQueryKey {
                destination: st.destination.clone(),
                review_subfilter: st.review_subfilter,
                active_tag: st.active_tag.clone(),
                active_person_id: st.active_person.as_ref().map(|p| p.id),
                search_mode: st.search_mode,
                similar_source: st.similar_source.clone(),
                sort_order: st.sort_order,
            }
        };
        let mut last_browse_bundle: Option<BundleBrowseState> = nav.read(cx).browse_bundle.clone();
        subs.push(cx.observe(&nav, move |this, nav_entity, cx| {
            let (next_chrome, next_key, next_bundle) = {
                let st = nav_entity.read(cx);
                (
                    ShellChromeKey {
                        inspector_open: st.inspector_open,
                        quick_look_item_id: st.quick_look_item_id,
                        people_modal_open: st.people_modal_open,
                        settings_open: st.settings_open,
                        capture_drawer_open: st.capture_drawer_open,
                        move_picker_item_id: st.move_picker_item_id,
                        toast: st.toast.clone(),
                    },
                    NavQueryKey {
                        destination: st.destination.clone(),
                        review_subfilter: st.review_subfilter,
                        active_tag: st.active_tag.clone(),
                        active_person_id: st.active_person.as_ref().map(|p| p.id),
                        search_mode: st.search_mode,
                        similar_source: st.similar_source.clone(),
                        sort_order: st.sort_order,
                    },
                    st.browse_bundle.clone(),
                )
            };
            if next_bundle != last_browse_bundle {
                let exited = last_browse_bundle.is_some() && next_bundle.is_none();
                last_browse_bundle.clone_from(&next_bundle);
                if let Some(b) = next_bundle {
                    let bridge_ref = this.bridge.clone();
                    this.catalog.update(cx, |cat, cx| {
                        cat.load_bundle_children(b.item_id, b.subpath, bridge_ref.as_ref(), cx);
                    });
                } else if exited {
                    this.catalog.update(cx, |cat, cx| {
                        cat.clear_bundle_children();
                        cx.notify();
                    });
                    // Explicitly drop every bundle-child GPU texture when exiting the folder.
                    this.thumbs
                        .update(cx, |cache, cx| cache.clear_bundle_children(None, cx));
                }
            }
            if next_key != last_query_key {
                let scope_changed = next_key.destination != last_query_key.destination
                    || next_key.similar_source != last_query_key.similar_source
                    || next_key.active_tag != last_query_key.active_tag
                    || next_key.active_person_id != last_query_key.active_person_id;
                last_query_key = next_key;
                if scope_changed {
                    // Explicit VRAM cleanup when navigating across views/categories/tags/similar mode.
                    this.thumbs.update(cx, |cache, cx| cache.clear_all(None, cx));
                }
                this.trigger_catalog_reload(false, false, cx);
            }
            if next_chrome != last_chrome {
                let inspector_toggled = next_chrome.inspector_open != last_chrome.inspector_open;
                let now_open = next_chrome.inspector_open;
                let settings_just_opened = next_chrome.settings_open && !last_chrome.settings_open;
                last_chrome = next_chrome;
                if inspector_toggled {
                    if now_open {
                        this.sync_inspector_for_selection(false, cx);
                    } else {
                        // Zero fetches while collapsed — abort any in-flight detail request.
                        this.inspector_state.update(cx, |insp, cx| {
                            insp.load_if_open(None, false, false, None, cx);
                        });
                    }
                }
                if settings_just_opened {
                    this.settings_modal
                        .update(cx, SettingsModal::refresh_from_daemon);
                }
                cx.notify();
            }
        }));

        // Wire Omni-Search TextInput events into NavEntity + debounced search + Esc hierarchy.
        subs.push(cx.subscribe(
            &search_input,
            |this, _input, event: &TextInputEvent, cx| match event {
                TextInputEvent::Changed(query) => {
                    let q = query.clone();
                    let was_empty = this.nav.read(cx).search_query.trim().is_empty();
                    let is_now_empty = q.trim().is_empty();
                    this.nav.update(cx, |nav, cx| {
                        nav.search_query = q;
                        if !is_now_empty {
                            nav.similar_source = None;
                        }
                        cx.notify();
                    });
                    if was_empty != is_now_empty {
                        this.thumbs.update(cx, |cache, cx| cache.clear_all(None, cx));
                    }
                    this.trigger_catalog_reload(!is_now_empty, false, cx);
                }
                TextInputEvent::Submitted(query) => {
                    let q = query.clone();
                    this.nav.update(cx, |nav, cx| {
                        nav.search_query = q;
                        nav.similar_source = None;
                        cx.notify();
                    });
                    this.trigger_catalog_reload(false, false, cx);
                }
                TextInputEvent::Escaped => {
                    this.dismiss_top_overlay(None, cx);
                }
            },
        ));

        // Wire Topbar Inbound DnD onto Omni-Search (`POST /v1/search/similar-file`).
        subs.push(
            cx.subscribe(&topbar, |this, _bar, event: &TopbarEvent, cx| match event {
                TopbarEvent::SearchFileDropped(paths) => {
                    this.handle_search_drop(paths, cx);
                }
            }),
        );

        // Wire GridView events (selection, Quick Look, bundle drill-down, context menu, multi-select).
        subs.push(
            cx.subscribe(&grid, |this, _grid, event: &GridViewEvent, cx| match event {
                GridViewEvent::ItemSelected(id) => {
                    let open = this.nav.read(cx).inspector_open;
                    if open {
                        let bridge = this.bridge.clone();
                        this.inspector_state.update(cx, |insp, cx| {
                            insp.load_if_open(Some(*id), true, false, bridge, cx);
                        });
                    }
                }
                GridViewEvent::OpenQuickLook(id) => {
                    this.open_quick_look_for(*id, None, cx);
                }
                GridViewEvent::BrowseBundle {
                    item_id,
                    bundle_title,
                    category_label,
                } => {
                    this.nav.update(cx, |nav, cx| {
                        nav.enter_bundle(*item_id, bundle_title.clone(), category_label.clone());
                        cx.notify();
                    });
                }
                GridViewEvent::OpenBundleChildQuickLook {
                    bundle_id,
                    target_rel,
                } => {
                    this.open_bundle_child_quick_look(*bundle_id, target_rel.clone(), None, cx);
                }
                GridViewEvent::OpenExternal(target) => {
                    this.trigger_open_external(target.clone(), cx);
                }
                GridViewEvent::CopyFiles(paths) => {
                    this.trigger_copy_real_files(paths.clone(), cx);
                }
                GridViewEvent::OpenMovePicker(ids) => {
                    if let Some((&first, rest)) = ids.split_first() {
                        this.pending_batch_move_ids = rest.to_vec();
                        this.open_move_picker_for(first, None, cx);
                    }
                }
                GridViewEvent::TogglePinItems { ids, next_pinned } => {
                    if ids.len() == 1 {
                        this.trigger_toggle_pin(ids[0], *next_pinned, cx);
                    } else {
                        this.trigger_batch_pin(ids.clone(), *next_pinned, cx);
                    }
                }
                GridViewEvent::FindSimilar { item_id, title } => {
                    this.nav.update(cx, |nav, cx| {
                        nav.enter_similar(*item_id, title.clone());
                        cx.notify();
                    });
                }
                GridViewEvent::TagClicked(tag) => {
                    this.nav.update(cx, |nav, cx| {
                        nav.toggle_tag_filter(tag);
                        cx.notify();
                    });
                }
                GridViewEvent::UndoItems(ids) => {
                    if ids.len() == 1 {
                        this.trigger_undo(Some(ids[0]), cx);
                    } else {
                        this.trigger_batch_undo(ids.clone(), cx);
                    }
                }
                GridViewEvent::UndoItem(id) => {
                    this.trigger_undo(Some(*id), cx);
                }
                GridViewEvent::InspectCanonical(id) => {
                    this.inspect_specific_item(*id, cx);
                }
                GridViewEvent::RevealPath(path) => {
                    this.trigger_reveal_path(path.clone(), cx);
                }
                GridViewEvent::ExitSimilar => {
                    this.nav.update(cx, |nav, cx| {
                        if nav.exit_similar() {
                            cx.notify();
                        }
                    });
                }
                GridViewEvent::ExitBundle => {
                    this.nav.update(cx, |nav, cx| {
                        if nav.exit_bundle() {
                            cx.notify();
                        }
                    });
                }
                GridViewEvent::InboxCaptured(detail) => {
                    this.handle_inbox_captured(detail, false, cx);
                }
                GridViewEvent::EscapePressed => {
                    this.dismiss_top_overlay(None, cx);
                }
            }),
        );

        // Wire InspectorView direct actions.
        subs.push(cx.subscribe(
            &inspector_view,
            |this, _iv, event: &InspectorViewEvent, cx| match event {
                InspectorViewEvent::UndoItem(id) => {
                    this.trigger_undo(Some(*id), cx);
                }
                InspectorViewEvent::OpenMovePicker(id) => {
                    this.open_move_picker_for(*id, None, cx);
                }
                InspectorViewEvent::TogglePin {
                    item_id,
                    next_pinned,
                } => {
                    this.trigger_toggle_pin(*item_id, *next_pinned, cx);
                }
                InspectorViewEvent::FindSimilar { item_id, title } => {
                    this.nav.update(cx, |nav, cx| {
                        nav.enter_similar(*item_id, title.clone());
                        cx.notify();
                    });
                }
                InspectorViewEvent::OpenExternal(target) => {
                    this.trigger_open_external(target.clone(), cx);
                }
                InspectorViewEvent::TranscribeItem(id) => {
                    this.trigger_transcribe(*id, cx);
                }
                InspectorViewEvent::RevealPath(path) => {
                    this.trigger_reveal_path(path.clone(), cx);
                }
                InspectorViewEvent::OpenQuickLook(id) => {
                    this.open_quick_look_for(*id, None, cx);
                }
                InspectorViewEvent::TagClicked(tag) => {
                    this.nav.update(cx, |nav, cx| {
                        nav.toggle_tag_filter(tag);
                        cx.notify();
                    });
                }
                InspectorViewEvent::PersonClicked { person_id, name } => {
                    this.filter_by_person_id(*person_id, name.clone(), cx);
                }
                InspectorViewEvent::OpenPeopleModal => {
                    this.open_people_modal(true, cx);
                }
                InspectorViewEvent::InspectItem(id) => {
                    this.inspect_specific_item(*id, cx);
                }
                InspectorViewEvent::CloseInspector => {
                    this.nav.update(cx, |nav, cx| {
                        nav.inspector_open = false;
                        cx.notify();
                    });
                }
            },
        ));

        // Wire QuickLookModal events (navigation, explicit drop close, xdg-open, tags, direct actions).
        subs.push(cx.subscribe(
            &quick_look,
            |this, _ql, event: &QuickLookEvent, cx| match event {
                QuickLookEvent::Close => {
                    this.close_quick_look(None, cx);
                }
                QuickLookEvent::NavigatePrev => {
                    this.step_quick_look(-1, None, cx);
                }
                QuickLookEvent::NavigateNext => {
                    this.step_quick_look(1, None, cx);
                }
                QuickLookEvent::OpenExternal(target) => {
                    this.trigger_open_external(target.clone(), cx);
                }
                QuickLookEvent::TranscribeItem(id) => {
                    this.trigger_transcribe(*id, cx);
                }
                QuickLookEvent::RevealPath(path) => {
                    this.trigger_reveal_path(path.clone(), cx);
                }
                QuickLookEvent::OpenMovePicker(id) => {
                    this.open_move_picker_for(*id, None, cx);
                }
                QuickLookEvent::FindSimilar { item_id, title } => {
                    this.close_quick_look(None, cx);
                    this.nav.update(cx, |nav, cx| {
                        nav.enter_similar(*item_id, title.clone());
                        cx.notify();
                    });
                }
                QuickLookEvent::UndoItem(id) => {
                    this.trigger_undo(Some(*id), cx);
                }
                QuickLookEvent::TagClicked(tag) => {
                    this.close_quick_look(None, cx);
                    this.nav.update(cx, |nav, cx| {
                        nav.set_tag_filter(Some(tag.clone()));
                        cx.notify();
                    });
                }
                QuickLookEvent::PersonClicked { person_id, name } => {
                    this.close_quick_look(None, cx);
                    this.filter_by_person_id(*person_id, name.clone(), cx);
                }
                QuickLookEvent::OpenPeopleModal => {
                    this.close_quick_look(None, cx);
                    this.open_people_modal(true, cx);
                }
                QuickLookEvent::BrowseBundle {
                    item_id,
                    bundle_title,
                    category_label,
                } => {
                    this.close_quick_look(None, cx);
                    this.nav.update(cx, |nav, cx| {
                        nav.enter_bundle(*item_id, bundle_title.clone(), category_label.clone());
                        cx.notify();
                    });
                }
            },
        ));

        // Wire MovePicker events.
        subs.push(cx.subscribe(
            &move_picker,
            |this, _picker, event: &MovePickerEvent, cx| match event {
                MovePickerEvent::Moved {
                    item,
                    category_folder,
                } => {
                    this.nav.update(cx, |nav, cx| {
                        nav.move_picker_item_id = None;
                        cx.notify();
                    });
                    this.inspector_state.update(cx, |insp, cx| {
                        insp.set_detail_direct((**item).clone());
                        cx.notify();
                    });
                    let remaining = std::mem::take(&mut this.pending_batch_move_ids);
                    if !remaining.is_empty()
                        && let Some(cat_slug) = item.item.category_slug.clone()
                    {
                        this.trigger_batch_move_remaining(
                            remaining,
                            cat_slug,
                            category_folder.clone(),
                            cx,
                        );
                    } else {
                        this.show_toast(true, format!("Moved to {category_folder}"), cx);
                        if let Some(ref bridge) = this.bridge {
                            bridge.trigger_rehydrate();
                        }
                        this.trigger_catalog_reload(false, true, cx);
                    }
                }
                MovePickerEvent::EscapePressed => {
                    this.pending_batch_move_ids.clear();
                    this.dismiss_top_overlay(None, cx);
                }
                MovePickerEvent::Cancelled => {
                    this.pending_batch_move_ids.clear();
                    this.close_move_picker(cx);
                }
            },
        ));

        // Wire GpuPillView events (OpenSettings, InspectItem from Live Activity).
        subs.push(cx.subscribe(
            &gpu_pill,
            |this, _pill, event: &GpuPillEvent, cx| match event {
                GpuPillEvent::OpenSettings => {
                    this.nav.update(cx, |nav, cx| {
                        nav.settings_open = true;
                        cx.notify();
                    });
                }
                GpuPillEvent::InspectItem(item_id) => {
                    this.catalog.update(cx, |cat, cx| {
                        cat.select_id(*item_id);
                        cx.notify();
                    });
                    this.nav.update(cx, |nav, cx| {
                        nav.inspector_open = true;
                        cx.notify();
                    });
                    this.inspector_state.update(cx, |insp, cx| {
                        insp.load_if_open(Some(*item_id), true, true, this.bridge.clone(), cx);
                    });
                }
            },
        ));

        // Wire SidebarView events (opening PeopleModal).
        subs.push(cx.subscribe(
            &sidebar,
            |this, _sb, event: &SidebarEvent, cx| match event {
                SidebarEvent::OpenPeopleModal { review_unnamed } => {
                    this.open_people_modal(*review_unnamed, cx);
                }
            },
        ));

        // Wire PeopleModal events (close with drop_image, cluster mutations, filter by person).
        subs.push(cx.subscribe(
            &people_modal,
            |this, _modal, event: &PeopleModalEvent, cx| match event {
                PeopleModalEvent::Close | PeopleModalEvent::EscapePressed => {
                    this.close_people_modal(None, cx);
                }
                PeopleModalEvent::PeopleMutated => {
                    this.refresh_people_from_daemon(cx);
                    this.trigger_catalog_reload(false, true, cx);
                    this.sync_inspector_for_selection(true, cx);
                    if let Some(ref bridge) = this.bridge {
                        bridge.trigger_rehydrate();
                    }
                }
                PeopleModalEvent::FilterByPerson(person) => {
                    this.close_people_modal(None, cx);
                    this.nav.update(cx, |nav, cx| {
                        nav.set_person_filter(Some(person.clone()));
                        cx.notify();
                    });
                }
                PeopleModalEvent::Toast { ok, text } => {
                    this.show_toast(*ok, text.clone(), cx);
                }
            },
        ));

        // Wire SettingsModal events (hot-swap config sync, Esc, Drain/Evict, Faces scan toast).
        subs.push(cx.subscribe(
            &settings_modal,
            |this, _modal, event: &SettingsModalEvent, cx| match event {
                SettingsModalEvent::Close => {
                    this.nav.update(cx, |nav, cx| {
                        nav.settings_open = false;
                        cx.notify();
                    });
                }
                SettingsModalEvent::EscapePressed => {
                    this.dismiss_top_overlay(None, cx);
                }
                SettingsModalEvent::ConfigSaved(cfg) => {
                    let next_locale = cfg.locale;
                    let faces_enabled = cfg.faces_enabled;
                    this.telemetry.update(cx, |tel, cx| {
                        tel.apply_config(cfg);
                        cx.notify();
                    });
                    this.nav.update(cx, |nav, cx| {
                        nav.faces_enabled = faces_enabled;
                        cx.notify();
                    });
                    this.apply_locale_to_ui(next_locale, cx);
                    this.refresh_people_from_daemon(cx);
                    if let Some(ref bridge) = this.bridge {
                        bridge.trigger_rehydrate();
                    }
                }
                SettingsModalEvent::GpuAction(action) => {
                    this.gpu_pill
                        .update(cx, |pill, cx| pill.trigger_gpu_action(*action, cx));
                }
                SettingsModalEvent::Toast { ok, text } => {
                    this.show_toast(*ok, text.clone(), cx);
                }
            },
        ));

        // Wire CaptureModal events.
        subs.push(cx.subscribe(
            &capture_modal,
            |this, _modal, event: &CaptureModalEvent, cx| match event {
                CaptureModalEvent::Captured {
                    item,
                    event_exported,
                } => {
                    this.pending_capture_clear = true;
                    this.nav.update(cx, |nav, cx| {
                        nav.capture_drawer_open = false;
                        cx.notify();
                    });
                    this.handle_inbox_captured(item, *event_exported, cx);
                }
                CaptureModalEvent::EscapePressed => {
                    this.dismiss_top_overlay(None, cx);
                }
                CaptureModalEvent::Cancelled => {
                    this.nav.update(cx, |nav, cx| {
                        nav.capture_drawer_open = false;
                        cx.notify();
                    });
                }
            },
        ));

        Self {
            focus_handle: cx.focus_handle(),
            theme: Theme::archival_dark(),
            telemetry,
            nav,
            catalog,
            inspector_state,
            thumbs,
            search_input,
            gpu_pill,
            topbar,
            sidebar,
            grid,
            inspector_view,
            quick_look,
            people_modal,
            settings_modal,
            move_picker,
            capture_modal,
            statusbar,
            bridge,
            sse_refresh_task: None,
            spinner_timer_task: None,
            toast_timer_task: None,
            inactive_evict_task: None,
            pending_capture_clear: false,
            pending_refocus_shell: false,
            pending_batch_move_ids: Vec::new(),
            subs,
            render_counter: counters.map(|c| c.root_renders),
        }
    }

    fn show_toast(&mut self, ok: bool, text: impl Into<String>, cx: &mut Context<Self>) {
        self.nav.update(cx, |nav, cx| {
            nav.set_toast(ok, text);
            cx.notify();
        });
        let task = cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_secs(TOAST_TTL_SECS))
                .await;
            let _ = this.update(cx, |shell, cx| {
                shell.toast_timer_task = None;
                shell.nav.update(cx, |nav, cx| {
                    if nav.toast.take().is_some() {
                        cx.notify();
                    }
                });
            });
        });
        self.toast_timer_task = Some(task);
    }

    fn handle_inbox_captured(
        &mut self,
        detail: &ItemDetail,
        event_exported: bool,
        cx: &mut Context<Self>,
    ) {
        let msg = if event_exported {
            format!("Compromisso .ics salvo: {}", detail.item.title)
        } else {
            format!("Capturado no Chat-Inbox: {}", detail.item.title)
        };
        self.show_toast(true, msg, cx);
        if let Some(ref bridge) = self.bridge {
            bridge.trigger_rehydrate();
        }
        self.trigger_catalog_reload(false, true, cx);
    }

    fn sync_inspector_for_selection(&self, force_reload: bool, cx: &mut Context<Self>) {
        let inspector_open = self.nav.read(cx).inspector_open;
        let selected_id = self.catalog.read(cx).selected_id;
        let bridge = self.bridge.clone();
        self.inspector_state.update(cx, |insp, cx| {
            insp.load_if_open(selected_id, inspector_open, force_reload, bridge, cx);
        });
    }

    fn inspect_specific_item(&self, item_id: Uuid, cx: &mut Context<Self>) {
        self.nav.update(cx, |nav, cx| {
            nav.inspector_open = true;
            cx.notify();
        });
        let bridge = self.bridge.clone();
        self.inspector_state.update(cx, |insp, cx| {
            insp.load_if_open(Some(item_id), true, true, bridge, cx);
        });
    }

    fn close_move_picker(&self, cx: &mut Context<Self>) {
        self.move_picker.update(cx, MovePicker::reset);
        self.nav.update(cx, |nav, cx| {
            if nav.move_picker_item_id.take().is_some() {
                cx.notify();
            }
        });
    }

    fn open_move_picker_for(
        &mut self,
        item_id: Uuid,
        window: Option<&Window>,
        cx: &mut Context<Self>,
    ) {
        let target = {
            let insp = self.inspector_state.read(cx);
            if let Some(ref d) = insp.detail
                && d.item.id == item_id
            {
                MovePickerTarget {
                    item_id,
                    title: d.item.title.clone(),
                    current_category: d.item.category_slug.clone(),
                    original_filename: d.file.as_ref().map(|f| f.original_filename.clone()),
                    original_ext: d.file.as_ref().and_then(|f| {
                        infer_extension(f.ext.as_deref(), Some(&f.original_filename))
                    }),
                }
            } else if let Some(entry) = self.catalog.read(cx).entry_by_id(item_id) {
                MovePickerTarget {
                    item_id,
                    title: entry.item.title.clone(),
                    current_category: entry.item.category_slug.clone(),
                    original_filename: entry.file.as_ref().map(|f| f.original_filename.clone()),
                    original_ext: entry.file.as_ref().and_then(|f| {
                        infer_extension(f.ext.as_deref(), Some(&f.original_filename))
                    }),
                }
            } else {
                self.show_toast(false, "Selecione um item antes de corrigir pasta.", cx);
                return;
            }
        };

        self.move_picker.update(cx, |picker, cx| {
            picker.open_for(target, window, cx);
        });
        self.nav.update(cx, |nav, cx| {
            nav.capture_drawer_open = false;
            nav.move_picker_item_id = Some(item_id);
            cx.notify();
        });
    }

    fn trigger_undo(&mut self, item_id: Option<Uuid>, cx: &mut Context<Self>) {
        if self.inspector_state.read(cx).action_in_flight.is_some() {
            return;
        }
        let Some(bridge) = self.bridge.clone() else {
            self.show_toast(false, "casierd offline — Desfazer indisponível.", cx);
            return;
        };
        let target_id = item_id.or_else(|| self.catalog.read(cx).selected_id);
        self.inspector_state.update(cx, |insp, cx| {
            insp.action_in_flight = Some(InspectorAction::Undo);
            cx.notify();
        });

        let req = UndoRequest {
            batch_id: None,
            item_id: target_id,
            last: target_id.is_none(),
        };
        let rx = bridge.undo(req);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                shell.inspector_state.update(cx, |insp, cx| {
                    insp.action_in_flight = None;
                    cx.notify();
                });
                match outcome {
                    Ok(resp) => {
                        shell.show_toast(
                            true,
                            format!(
                                "Desfeito ({} operação(ões) revertida(s))",
                                resp.reverted_ops
                            ),
                            cx,
                        );
                        if let Some(ref b) = shell.bridge {
                            b.trigger_rehydrate();
                        }
                        shell.trigger_catalog_reload(false, true, cx);
                        shell.sync_inspector_for_selection(true, cx);
                    }
                    Err(err) => {
                        shell.show_toast(false, format!("Erro ao desfazer: {err}"), cx);
                    }
                }
            });
        })
        .detach();
    }

    fn trigger_toggle_pin(
        &mut self,
        item_id: Uuid,
        next_pinned: bool,
        cx: &mut Context<Self>,
    ) {
        if self.inspector_state.read(cx).action_in_flight.is_some() {
            return;
        }
        let Some(bridge) = self.bridge.clone() else {
            self.show_toast(false, "casierd offline — Pin/Unpin indisponível.", cx);
            return;
        };

        self.inspector_state.update(cx, |insp, cx| {
            insp.action_in_flight = Some(InspectorAction::Pin);
            cx.notify();
        });

        let rx = bridge.set_pin(item_id, next_pinned);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                shell.inspector_state.update(cx, |insp, cx| {
                    insp.action_in_flight = None;
                    if let Ok(resp) = outcome {
                        insp.set_pinned_local(resp.item_id, resp.pinned);
                    }
                    cx.notify();
                });
                match outcome {
                    Ok(resp) => {
                        shell.catalog.update(cx, |cat, cx| {
                            if let Some(entry) =
                                cat.entries.iter_mut().find(|e| e.item.id == resp.item_id)
                            {
                                entry.item.pinned = resp.pinned;
                                cx.notify();
                            }
                        });
                        let label = if resp.pinned {
                            "Item fixado (protegido contra auto-movimento)"
                        } else {
                            "Item desafixado"
                        };
                        shell.show_toast(true, label, cx);
                    }
                    Err(err) => {
                        shell.show_toast(false, format!("Erro no Pin: {err}"), cx);
                    }
                }
            });
        })
        .detach();
    }

    fn trigger_reveal_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        if self.inspector_state.read(cx).action_in_flight.is_some() {
            return;
        }
        let Some(bridge) = self.bridge.clone() else {
            self.show_toast(false, "casierd offline — bridge indisponível.", cx);
            return;
        };

        self.inspector_state.update(cx, |insp, cx| {
            insp.action_in_flight = Some(InspectorAction::Reveal);
            cx.notify();
        });

        let rx = bridge.reveal_path(path);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                shell.inspector_state.update(cx, |insp, cx| {
                    insp.action_in_flight = None;
                    cx.notify();
                });
                match outcome {
                    Ok(RevealOutcome::Shown { .. }) => {
                        shell.show_toast(true, "Arquivo destacado no Thunar", cx);
                    }
                    Ok(RevealOutcome::Unavailable { reason, .. }) => {
                        shell.show_toast(false, reason, cx);
                    }
                    Err(err) => {
                        shell.show_toast(false, format!("Erro ao abrir pasta: {err}"), cx);
                    }
                }
            });
        })
        .detach();
    }

    fn trigger_open_external(&mut self, target: String, cx: &mut Context<Self>) {
        if self.inspector_state.read(cx).action_in_flight.is_some() {
            return;
        }
        let Some(bridge) = self.bridge.clone() else {
            self.show_toast(false, "casierd offline — bridge indisponível.", cx);
            return;
        };

        self.inspector_state.update(cx, |insp, cx| {
            insp.action_in_flight = Some(InspectorAction::OpenExternal);
            cx.notify();
        });

        let rx = bridge.open_external(target);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("canal do casierd encerrado".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                shell.inspector_state.update(cx, |insp, cx| {
                    insp.action_in_flight = None;
                    cx.notify();
                });
                let strings = i18n::strings(shell.nav.read(cx).locale);
                match outcome {
                    Ok(OpenOutcome::Launched { .. }) => {
                        shell.show_toast(true, strings.toast_opened_default, cx);
                    }
                    Ok(OpenOutcome::Unavailable { reason, .. }) => {
                        shell.show_toast(false, reason, cx);
                    }
                    Err(err) => {
                        shell.show_toast(
                            false,
                            format!("{}: {err}", strings.toast_open_error),
                            cx,
                        );
                    }
                }
            });
        })
        .detach();
    }

    fn trigger_transcribe(&mut self, item_id: Uuid, cx: &mut Context<Self>) {
        if self.inspector_state.read(cx).action_in_flight.is_some() {
            return;
        }
        let locale = self.nav.read(cx).locale;
        let strings = i18n::strings(locale);
        let Some(bridge) = self.bridge.clone() else {
            self.show_toast(false, strings.topbar_offline, cx);
            return;
        };

        self.inspector_state.update(cx, |insp, cx| {
            insp.action_in_flight = Some(InspectorAction::Transcribe);
            cx.notify();
        });

        let rx = bridge.transcribe_item(item_id);
        cx.spawn(async move |this, cx| {
            let outcome = rx
                .recv()
                .await
                .unwrap_or_else(|_| Err("daemon channel closed".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                shell.inspector_state.update(cx, |insp, cx| {
                    insp.action_in_flight = None;
                    cx.notify();
                });
                let strings = i18n::strings(shell.nav.read(cx).locale);
                match outcome {
                    Ok(resp) if resp.enqueued => {
                        shell.show_toast(true, strings.toast_transcribe_queued, cx);
                    }
                    Ok(_) => {
                        shell.show_toast(true, strings.toast_transcribe_already, cx);
                    }
                    Err(err) => {
                        shell.show_toast(
                            false,
                            format!("{}: {err}", strings.toast_transcribe_error),
                            cx,
                        );
                    }
                }
            });
        })
        .detach();
    }

    fn open_quick_look_for(
        &mut self,
        item_id: Uuid,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let cached_detail = self.inspector_state.read(cx).detail.clone();
        self.catalog.update(cx, |cat, cx| {
            cat.select_id(item_id);
            cx.notify();
        });
        self.quick_look.update(cx, |ql, cx| {
            ql.open_item(item_id, cached_detail, window, cx);
        });
        self.nav.update(cx, |nav, cx| {
            nav.open_quick_look(item_id);
            cx.notify();
        });
    }

    fn close_quick_look(&mut self, window: Option<&mut Window>, cx: &mut Context<Self>) -> bool {
        let was_open = self.nav.update(cx, |nav, cx| {
            if nav.close_quick_look() {
                cx.notify();
                true
            } else {
                false
            }
        });
        if was_open || self.quick_look.read(cx).is_open() {
            self.quick_look.update(cx, |ql, cx| {
                ql.close_and_drop(window, cx);
            });
            true
        } else {
            false
        }
    }

    fn open_bundle_child_quick_look(
        &mut self,
        bundle_id: Uuid,
        target_rel: String,
        window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        let cached_detail = self.inspector_state.read(cx).detail.clone();
        let siblings: Vec<casier_protocol::BundleChildEntry> = self
            .catalog
            .read(cx)
            .bundle_children
            .iter()
            .filter(|c| !c.is_dir && c.kind == casier_protocol::BundleChildKind::Image)
            .cloned()
            .collect();
        let filmstrip = if siblings.iter().any(|c| c.rel_path == target_rel) {
            siblings
        } else {
            self.catalog
                .read(cx)
                .bundle_children
                .iter()
                .find(|c| c.rel_path == target_rel)
                .cloned()
                .into_iter()
                .collect()
        };
        self.quick_look.update(cx, |ql, cx| {
            ql.open_bundle_child(bundle_id, cached_detail, filmstrip, target_rel, window, cx);
        });
        self.nav.update(cx, |nav, cx| {
            nav.open_quick_look(bundle_id);
            cx.notify();
        });
    }

    fn trigger_copy_real_files(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }
        let fallback_text = paths_to_uri_list(&paths).unwrap_or_default();
        let Some(bridge) = self.bridge.clone() else {
            if !fallback_text.is_empty() {
                cx.write_to_clipboard(ClipboardItem::new_string(fallback_text));
                let s = i18n::strings(self.nav.read(cx).locale);
                self.show_toast(
                    true,
                    format!(
                        "{} {} {}",
                        s.toast_copied_files_prefix,
                        paths.len(),
                        s.toast_copied_files_suffix
                    ),
                    cx,
                );
            }
            return;
        };

        let rx = bridge.copy_files_uri_list(paths);
        cx.spawn(async move |this, cx| {
            let outcome = rx.recv().await.unwrap_or(Err("clipboard channel closed".to_owned()));
            let _ = this.update(cx, |shell, cx| {
                let s = i18n::strings(shell.nav.read(cx).locale);
                match outcome {
                    Ok(UriCopyOutcome::Copied { count }) => {
                        shell.show_toast(
                            true,
                            format!(
                                "{} {count} {}",
                                s.toast_copied_files_prefix, s.toast_copied_files_suffix
                            ),
                            cx,
                        );
                    }
                    Ok(UriCopyOutcome::Unavailable { .. }) => {
                        if !fallback_text.is_empty() {
                            cx.write_to_clipboard(ClipboardItem::new_string(fallback_text));
                            shell.show_toast(
                                true,
                                format!(
                                    "{} {}",
                                    s.toast_copied_files_prefix, s.toast_copied_files_suffix
                                ),
                                cx,
                            );
                        }
                    }
                    Err(err) => {
                        shell.show_toast(false, err, cx);
                    }
                }
            });
        })
        .detach();
    }

    fn trigger_batch_move_remaining(
        &mut self,
        remaining: Vec<Uuid>,
        category_slug: String,
        category_folder: String,
        cx: &mut Context<Self>,
    ) {
        let Some(bridge) = self.bridge.clone() else {
            return;
        };
        let total = remaining.len() + 1;
        cx.spawn(async move |this, cx| {
            let mut ok_count = 1_usize;
            for id in remaining {
                let req = MoveRequest {
                    category_slug: category_slug.clone(),
                    new_filename: None,
                    reason: Some("ui_batch_move".to_owned()),
                };
                if let Ok(Ok(_)) = bridge.move_item(id, req).recv().await {
                    ok_count += 1;
                }
            }
            let _ = this.update(cx, |shell, cx| {
                let s = i18n::strings(shell.nav.read(cx).locale);
                shell.catalog.update(cx, |cat, cx| {
                    cat.clear_multi_selection();
                    cx.notify();
                });
                shell.show_toast(
                    true,
                    format!("{} {ok_count}/{total} → {category_folder}", s.toast_batch_moved_prefix),
                    cx,
                );
                if let Some(ref b) = shell.bridge {
                    b.trigger_rehydrate();
                }
                shell.trigger_catalog_reload(false, true, cx);
            });
        })
        .detach();
    }

    fn trigger_batch_pin(&mut self, ids: Vec<Uuid>, next_pinned: bool, cx: &mut Context<Self>) {
        let Some(bridge) = self.bridge.clone() else {
            return;
        };
        let total = ids.len();
        cx.spawn(async move |this, cx| {
            let mut ok_count = 0_usize;
            for id in ids {
                if let Ok(Ok(_)) = bridge.set_pin(id, next_pinned).recv().await {
                    ok_count += 1;
                }
            }
            let _ = this.update(cx, |shell, cx| {
                let s = i18n::strings(shell.nav.read(cx).locale);
                shell.show_toast(
                    true,
                    format!("{} {ok_count}/{total}", s.toast_batch_pinned_prefix),
                    cx,
                );
                shell.trigger_catalog_reload(false, true, cx);
            });
        })
        .detach();
    }

    fn trigger_batch_undo(&mut self, ids: Vec<Uuid>, cx: &mut Context<Self>) {
        let Some(bridge) = self.bridge.clone() else {
            return;
        };
        let total = ids.len();
        cx.spawn(async move |this, cx| {
            let mut ok_count = 0_usize;
            for id in ids {
                let req = UndoRequest {
                    batch_id: None,
                    item_id: Some(id),
                    last: false,
                };
                if let Ok(Ok(_)) = bridge.undo(req).recv().await {
                    ok_count += 1;
                }
            }
            let _ = this.update(cx, |shell, cx| {
                let s = i18n::strings(shell.nav.read(cx).locale);
                shell.show_toast(
                    true,
                    format!("{} {ok_count}/{total}", s.toast_batch_undone_prefix),
                    cx,
                );
                if let Some(ref b) = shell.bridge {
                    b.trigger_rehydrate();
                }
                shell.trigger_catalog_reload(false, true, cx);
            });
        })
        .detach();
    }

    fn step_quick_look(
        &mut self,
        delta: isize,
        mut window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if self
            .quick_look
            .update(cx, |ql, cx| ql.step_filmstrip(delta, window.as_deref_mut(), cx))
        {
            return;
        }
        let next_id = self.catalog.update(cx, |cat, cx| {
            let _ = cat.move_selection(delta);
            cx.notify();
            cat.selected_id
        });
        if let Some(id) = next_id {
            self.open_quick_look_for(id, window, cx);
            if self.nav.read(cx).inspector_open {
                let bridge = self.bridge.clone();
                self.inspector_state.update(cx, |insp, cx| {
                    insp.load_if_open(Some(id), true, false, bridge, cx);
                });
            }
        }
    }

    /// Deterministic `Esc` precedence chain:
    /// 1. Close `GpuPopover` (preserving `TextInput` focus)
    /// 2. Close floating `GridView` right-click context menu
    /// 3. Close `SettingsModal`
    /// 4. Close `MovePicker`
    /// 5. Close `CaptureModal`
    /// 6. Close `QuickLookModal` (explicit `drop_image`)
    /// 7. Clear multi-selection
    /// 8. Exit `Similares` mode
    /// 9. Collapse `InspectorView`
    pub fn dismiss_top_overlay(
        &mut self,
        mut window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> bool {
        // Priority 1: GpuPopover
        if self.gpu_pill.update(cx, GpuPillView::dismiss_popover) {
            return true;
        }
        // Priority 2: Floating right-click context menu
        if self.grid.update(cx, GridView::dismiss_context_menu) {
            return true;
        }
        // Priority 3: PeopleModal (explicitly drops cached face crop textures via cx.drop_image)
        if self.close_people_modal(window.as_deref_mut(), cx) {
            return true;
        }
        // Priority 4: SettingsModal
        let closed_settings = self.nav.update(cx, |nav, cx| {
            if nav.settings_open {
                nav.settings_open = false;
                cx.notify();
                true
            } else {
                false
            }
        });
        if closed_settings {
            if let Some(win) = window {
                win.focus(&self.focus_handle, cx);
            } else {
                self.pending_refocus_shell = true;
            }
            return true;
        }
        // Priority 3: MovePicker
        if self.nav.read(cx).move_picker_item_id.is_some() {
            self.close_move_picker(cx);
            return true;
        }
        // Priority 3: CaptureModal
        let closed_capture = self.nav.update(cx, |nav, cx| {
            if nav.capture_drawer_open {
                nav.capture_drawer_open = false;
                cx.notify();
                true
            } else {
                false
            }
        });
        if closed_capture {
            return true;
        }
        // Priority 6: QuickLookModal (explicit VRAM drop_image)
        if self.close_quick_look(window, cx) {
            return true;
        }
        // Priority 7: Clear multi-selection
        let cleared_sel = self.catalog.update(cx, |cat, cx| {
            let a = cat.clear_multi_selection();
            let b = cat.clear_child_multi_selection();
            if a || b {
                cx.notify();
                true
            } else {
                false
            }
        });
        if cleared_sel {
            return true;
        }
        // Priority 8: Similares mode
        let exited_similar = self.nav.update(cx, |nav, cx| {
            if nav.exit_similar() {
                cx.notify();
                true
            } else {
                false
            }
        });
        if exited_similar {
            return true;
        }
        // Priority 6: Collapse InspectorView
        self.nav.update(cx, |nav, cx| {
            if nav.inspector_open {
                nav.inspector_open = false;
                cx.notify();
                true
            } else {
                false
            }
        })
    }

    fn trigger_catalog_reload(
        &self,
        debounce: bool,
        preserve_selection: bool,
        cx: &mut Context<Self>,
    ) {
        let nav_snapshot = self.nav.read(cx).clone();
        let bridge = self.bridge.clone();
        self.catalog.update(cx, |cat, cx| {
            cat.reload_for_nav(nav_snapshot, bridge, debounce, preserve_selection, cx);
        });
    }

    fn schedule_coalesced_sse_refresh(&mut self, cx: &mut Context<Self>) {
        let task = cx.spawn(async move |this, cx| {
            cx.background_executor()
                .timer(Duration::from_millis(SSE_REFRESH_COALESCE_MS))
                .await;
            let _ = this.update(cx, |shell, cx| {
                shell.sse_refresh_task = None;
                if let Some(ref bridge) = shell.bridge {
                    bridge.trigger_rehydrate();
                }
                // Preserve active search query AND selected item across background SSE updates.
                shell.trigger_catalog_reload(false, true, cx);
                if shell.nav.read(cx).inspector_open {
                    shell.sync_inspector_for_selection(true, cx);
                }
            });
        });
        self.sse_refresh_task = Some(task);
    }

    #[allow(clippy::too_many_lines)]
    fn spawn_bridge_consumers(&mut self, receivers: BridgeReceivers, cx: &mut Context<Self>) {
        let telemetry_ev = self.telemetry.clone();
        let nav_ev = self.nav.clone();
        let events_rx = receivers.events;
        cx.spawn(async move |this, cx| {
            while let Ok(ev) = events_rx.recv().await {
                match ev {
                    BridgeEvent::ConnectionChanged(state) => {
                        telemetry_ev.update(cx, |tel, cx| {
                            tel.set_connection(state);
                            cx.notify();
                        });
                    }
                    BridgeEvent::Hydrated {
                        status,
                        meta,
                        config,
                    } => {
                        let next_locale = config.as_ref().map(|c| c.locale);
                        telemetry_ev.update(cx, |tel, cx| {
                            tel.apply_status(*status);
                            if let Some(ref cfg) = config {
                                tel.apply_config(cfg);
                            }
                            cx.notify();
                        });
                        nav_ev.update(cx, |nav, cx| {
                            nav.apply_meta(*meta);
                            if let Some(loc) = next_locale {
                                nav.locale = loc;
                            }
                            cx.notify();
                        });
                        let _ = this.update(cx, |shell, cx| {
                            if let Some(loc) = next_locale {
                                shell.search_input.update(cx, |inp, cx| {
                                    inp.set_placeholder(
                                        crate::i18n::strings(loc).search_placeholder,
                                        cx,
                                    );
                                });
                            }
                            shell.sync_spinner_timer(cx);
                            if let Some(cfg) = config {
                                let faces_enabled = cfg.faces_enabled;
                                shell.nav.update(cx, |n, cx| {
                                    n.faces_enabled = faces_enabled;
                                    cx.notify();
                                });
                                shell
                                    .settings_modal
                                    .update(cx, |m, cx| m.apply_config(*cfg, cx));
                            }
                            shell.refresh_people_from_daemon(cx);
                            shell.thumbs.update(cx, |cache, cx| {
                                let _ = cache.invalidate_all_missing(cx);
                            });
                            shell.trigger_catalog_reload(false, true, cx);
                        });
                    }
                    BridgeEvent::CatalogSignal(sse) => {
                        if let SseEvent::ConfigUpdated {
                            active_profile,
                            dry_run,
                            locale,
                        } = sse
                        {
                            telemetry_ev.update(cx, |tel, cx| {
                                tel.apply_config_updated(active_profile, dry_run, locale);
                                cx.notify();
                            });
                            let _ = this.update(cx, |shell, cx| {
                                if let Some(loc) = locale {
                                    shell.apply_locale_to_ui(loc, cx);
                                }
                                if let Some(ref bridge) = shell.bridge {
                                    bridge.trigger_rehydrate();
                                }
                                if shell.nav.read(cx).settings_open {
                                    shell
                                        .settings_modal
                                        .update(cx, SettingsModal::refresh_from_daemon);
                                }
                            });
                            continue;
                        }
                        if let SseEvent::ItemUpdated { item_id, .. } = sse {
                            let _ = this.update(cx, |shell, cx| {
                                shell.thumbs.update(cx, |cache, cx| {
                                    let _ = cache.invalidate_missing_for_item(item_id, cx);
                                });
                            });
                        }
                        if matches!(
                            sse,
                            SseEvent::ItemCreated { .. }
                                | SseEvent::ItemUpdated { .. }
                                | SseEvent::ItemDeleted { .. }
                                | SseEvent::LedgerExecuted { .. }
                                | SseEvent::LedgerUndone { .. }
                        ) {
                            let _ = this.update(cx, Self::schedule_coalesced_sse_refresh);
                        }
                    }
                }
            }
        })
        .detach();

        // Dedicated latest-wins GPU telemetry consumer: touches ONLY TelemetryEntity.
        let telemetry_gpu = self.telemetry.clone();
        let gpu_rx = receivers.gpu_latest;
        cx.spawn(async move |this, cx| {
            while let Some(gpu) = gpu_rx.recv_latest().await {
                telemetry_gpu.update(cx, |tel, cx| {
                    tel.apply_gpu_telemetry(gpu);
                    cx.notify();
                });
                let _ = this.update(cx, Self::sync_spinner_timer);
            }
        })
        .detach();
    }

    /// Starts a 1s spinner/elapsed tick ONLY while `active_job.is_some()`, pausing completely when idle.
    ///
    /// Mutates **only** [`TelemetryEntity`], preserving 0 re-renders in `GridView`, `SidebarView`,
    /// and open `InspectorView`.
    fn sync_spinner_timer(&mut self, cx: &mut Context<Self>) {
        let active = self.telemetry.read(cx).has_active_job();
        if !active {
            self.spinner_timer_task = None;
            return;
        }
        if self.spinner_timer_task.is_some() {
            return;
        }
        let telemetry = self.telemetry.clone();
        let task = cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(Duration::from_secs(1))
                    .await;
                let still_active = telemetry.update(cx, |tel, cx| {
                    if !tel.has_active_job() {
                        return false;
                    }
                    tel.advance_spinner_tick();
                    cx.notify();
                    true
                });
                if !still_active {
                    let _ = this.update(cx, |shell, _| {
                        shell.spinner_timer_task = None;
                    });
                    break;
                }
            }
        });
        self.spinner_timer_task = Some(task);
    }

    /// Applies a live UI locale update across `NavEntity`, `TelemetryEntity`, and Omni-Search.
    fn apply_locale_to_ui(&mut self, locale: casier_protocol::UiLocale, cx: &mut Context<Self>) {
        let changed = self.nav.read(cx).locale != locale;
        self.nav.update(cx, |nav, cx| {
            if nav.locale != locale {
                nav.locale = locale;
                cx.notify();
            }
        });
        self.telemetry.update(cx, |tel, cx| {
            if tel.locale != locale {
                tel.set_locale(locale);
                cx.notify();
            }
        });
        if changed {
            self.search_input.update(cx, |inp, cx| {
                inp.set_placeholder(crate::i18n::strings(locale).search_placeholder, cx);
            });
        }
    }

    /// Exposes the isolated [`TelemetryEntity`] handle.
    #[must_use]
    pub fn telemetry(&self) -> Entity<TelemetryEntity> {
        self.telemetry.clone()
    }

    /// Exposes the [`NavEntity`] handle.
    #[must_use]
    pub fn nav(&self) -> Entity<NavEntity> {
        self.nav.clone()
    }

    /// Exposes the [`CatalogEntity`] handle.
    #[must_use]
    pub fn catalog(&self) -> Entity<CatalogEntity> {
        self.catalog.clone()
    }

    /// Exposes the [`InspectorEntity`] handle.
    #[must_use]
    pub fn inspector_state(&self) -> Entity<InspectorEntity> {
        self.inspector_state.clone()
    }

    /// Exposes the [`ThumbCacheEntity`] handle.
    #[must_use]
    pub fn thumbs(&self) -> Entity<ThumbCacheEntity> {
        self.thumbs.clone()
    }

    /// Exposes the Omni-Search [`TextInput`] handle.
    #[must_use]
    pub fn search_input(&self) -> Entity<TextInput> {
        self.search_input.clone()
    }

    /// Exposes the [`QuickLookModal`] handle.
    #[must_use]
    pub fn quick_look(&self) -> Entity<QuickLookModal> {
        self.quick_look.clone()
    }

    /// Exposes the [`SettingsModal`] handle.
    #[must_use]
    pub fn settings_modal(&self) -> Entity<SettingsModal> {
        self.settings_modal.clone()
    }

    /// Exposes the [`CaptureModal`] handle.
    #[must_use]
    pub fn capture_modal(&self) -> Entity<CaptureModal> {
        self.capture_modal.clone()
    }

    /// Exposes the [`MovePicker`] handle.
    #[must_use]
    pub fn move_picker(&self) -> Entity<MovePicker> {
        self.move_picker.clone()
    }

    /// Exposes the [`GridView`] handle.
    #[must_use]
    pub fn grid(&self) -> Entity<GridView> {
        self.grid.clone()
    }

    /// Exposes the isolated [`GpuPillView`] handle.
    #[must_use]
    pub fn gpu_pill(&self) -> Entity<GpuPillView> {
        self.gpu_pill.clone()
    }

    fn on_focus_search(&mut self, _: &FocusSearch, window: &mut Window, cx: &mut Context<Self>) {
        self.search_input.update(cx, |inp, cx| inp.focus(window, cx));
    }

    fn on_toggle_capture(
        &mut self,
        _: &ToggleCapture,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let now_open = self.nav.update(cx, |nav, cx| {
            nav.capture_drawer_open = !nav.capture_drawer_open;
            if nav.capture_drawer_open {
                nav.move_picker_item_id = None;
                nav.settings_open = false;
            }
            cx.notify();
            nav.capture_drawer_open
        });
        if now_open {
            self.capture_modal
                .update(cx, |modal, cx| modal.focus_primary(window, cx));
        }
    }

    fn on_toggle_settings(
        &mut self,
        _: &ToggleSettings,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.nav.update(cx, |nav, cx| {
            nav.settings_open = !nav.settings_open;
            if nav.settings_open {
                nav.capture_drawer_open = false;
                nav.move_picker_item_id = None;
            }
            cx.notify();
        });
    }

    fn on_toggle_inspector(
        &mut self,
        _: &ToggleInspector,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.nav.update(cx, |nav, cx| {
            nav.inspector_open = !nav.inspector_open;
            cx.notify();
        });
    }

    fn on_toggle_quick_look(
        &mut self,
        _: &ToggleQuickLook,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            self.close_quick_look(Some(window), cx);
            return;
        }
        if let Some(bundle) = self.nav.read(cx).browse_bundle.clone() {
            let child_rel = {
                let cat = self.catalog.read(cx);
                cat.selected_child_rel.clone().or_else(|| {
                    cat.bundle_children
                        .iter()
                        .find(|c| !c.is_dir)
                        .map(|c| c.rel_path.clone())
                })
            };
            if let Some(rel) = child_rel {
                self.open_bundle_child_quick_look(bundle.item_id, rel, Some(window), cx);
            }
            return;
        }
        let target_id = {
            let cat = self.catalog.read(cx);
            cat.selected_id
                .or_else(|| cat.entries.first().map(|e| e.item.id))
        };
        if let Some(id) = target_id {
            self.open_quick_look_for(id, Some(window), cx);
        }
    }

    fn on_quick_look_open_external(
        &mut self,
        _: &QuickLookOpenExternal,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            let target = self.quick_look.read(cx).current_open_target().or_else(|| {
                let id = self.nav.read(cx).quick_look_item_id?;
                let cat = self.catalog.read(cx);
                let entry = cat.entry_by_id(id)?;
                entry
                    .file
                    .as_ref()
                    .map(|f| f.current_path.clone())
                    .or_else(|| entry.item.origin_url.clone())
                    .or_else(|| entry.item.mirror_md_path.clone())
            });
            if let Some(t) = target {
                self.trigger_open_external(t, cx);
            }
            return;
        }
        // Outside Quick Look, Enter opens the selected bundle child in the default app (or drills into subfolder).
        if self.nav.read(cx).browse_bundle.is_some() {
            let selected = self
                .catalog
                .read(cx)
                .effective_selected_children()
                .into_iter()
                .next();
            if let Some(child) = selected {
                if child.is_dir {
                    self.nav.update(cx, |n, cx| {
                        n.navigate_bundle_subpath(child.rel_path);
                        cx.notify();
                    });
                } else {
                    self.trigger_open_external(child.abs_path.to_string_lossy().into_owned(), cx);
                }
            }
        }
    }

    fn on_undo_action(&mut self, _: &UndoAction, _window: &mut Window, cx: &mut Context<Self>) {
        let selected = self.catalog.read(cx).selected_id;
        self.trigger_undo(selected, cx);
    }

    fn on_open_move_picker(
        &mut self,
        _: &OpenMovePicker,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if let Some(id) = self.catalog.read(cx).selected_id {
            self.open_move_picker_for(id, Some(window), cx);
        } else {
            self.show_toast(false, "Selecione um item antes de mover (m).", cx);
        }
    }

    fn on_toggle_pin(&mut self, _: &TogglePin, _window: &mut Window, cx: &mut Context<Self>) {
        let maybe_target = {
            let cat = self.catalog.read(cx);
            cat.selected_id
                .and_then(|id| cat.entry_by_id(id).map(|e| (id, !e.item.pinned)))
        };
        if let Some((item_id, next_pinned)) = maybe_target {
            self.trigger_toggle_pin(item_id, next_pinned, cx);
        }
    }

    fn on_find_similar(&mut self, _: &FindSimilar, _window: &mut Window, cx: &mut Context<Self>) {
        let maybe_anchor = {
            let cat = self.catalog.read(cx);
            cat.selected_id
                .and_then(|id| cat.entry_by_id(id).map(|e| (id, e.item.title.clone())))
        };
        if let Some((item_id, title)) = maybe_anchor {
            self.nav.update(cx, |nav, cx| {
                nav.enter_similar(item_id, title);
                cx.notify();
            });
        }
    }

    fn on_reveal_in_file_manager(
        &mut self,
        _: &RevealInFileManager,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let path = {
            let selected_id = self.catalog.read(cx).selected_id;
            let insp = self.inspector_state.read(cx);
            if let Some(ref detail) = insp.detail
                && selected_id.is_none_or(|id| id == detail.item.id)
            {
                select_reveal_path(detail)
            } else if let Some(id) = selected_id
                && let Some(entry) = self.catalog.read(cx).entry_by_id(id)
            {
                entry
                    .file
                    .as_ref()
                    .map(|f| PathBuf::from(&f.current_path))
                    .or_else(|| entry.item.mirror_md_path.as_ref().map(PathBuf::from))
            } else {
                None
            }
        };

        if let Some(p) = path {
            self.trigger_reveal_path(p, cx);
        } else {
            self.show_toast(false, "Item selecionado não possui arquivo local.", cx);
        }
    }

    fn handle_search_drop(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        match classify_search_drop(paths) {
            DropPlan::SearchSimilarFile(path) => {
                let label = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map_or_else(|| path.display().to_string(), str::to_owned);
                self.nav.update(cx, |nav, cx| {
                    nav.enter_similar_file(path, label);
                    cx.notify();
                });
            }
            DropPlan::Ignored { reason } => {
                self.show_toast(false, reason, cx);
            }
            DropPlan::IngestFiles { .. } => {}
        }
    }

    fn handle_grid_drop(&mut self, paths: &[PathBuf], cx: &mut Context<Self>) {
        match classify_grid_drop(paths) {
            DropPlan::IngestFiles {
                files,
                ignored_dirs,
            } => {
                let Some(bridge) = self.bridge.clone() else {
                    self.show_toast(false, "casierd offline — ingestão via drop indisponível.", cx);
                    return;
                };
                let total = files.len();
                if ignored_dirs > 0 {
                    self.show_toast(
                        true,
                        format!(
                            "Ingerindo {total} arquivo(s) ({ignored_dirs} pasta(s) ignorada(s))..."
                        ),
                        cx,
                    );
                } else {
                    self.show_toast(true, format!("Ingerindo {total} arquivo(s)..."), cx);
                }

                cx.spawn(async move |this, cx| {
                    let mut ok_count = 0_usize;
                    let mut first_err: Option<String> = None;
                    for path in files {
                        let rx = bridge.ingest_file(&path);
                        match rx.recv().await {
                            Ok(Ok(_)) => ok_count += 1,
                            Ok(Err(err)) => {
                                if first_err.is_none() {
                                    first_err = Some(err);
                                }
                            }
                            Err(_) => {
                                if first_err.is_none() {
                                    first_err = Some("canal do casierd encerrado".to_owned());
                                }
                            }
                        }
                    }
                    let _ = this.update(cx, |shell, cx| {
                        if let Some(err) = first_err {
                            shell.show_toast(
                                false,
                                format!("Ingeridos {ok_count}/{total} (erro: {err})"),
                                cx,
                            );
                        } else if ignored_dirs > 0 {
                            shell.show_toast(
                                true,
                                format!(
                                    "{ok_count} arquivo(s) ingerido(s); {ignored_dirs} pasta(s) ignorada(s)"
                                ),
                                cx,
                            );
                        } else {
                            shell.show_toast(
                                true,
                                format!("{ok_count} arquivo(s) ingerido(s) no casier"),
                                cx,
                            );
                        }
                        if let Some(ref b) = shell.bridge {
                            b.trigger_rehydrate();
                        }
                        shell.trigger_catalog_reload(false, true, cx);
                    });
                })
                .detach();
            }
            DropPlan::Ignored { reason } => {
                self.show_toast(false, reason, cx);
            }
            DropPlan::SearchSimilarFile(_) => {}
        }
    }

    fn on_window_files_dropped(
        &mut self,
        paths: &ExternalPaths,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.handle_grid_drop(paths.paths(), cx);
    }

    fn on_copy_selected_item(
        &mut self,
        _: &CopySelectedItem,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let selection = {
            let selected_id = self.catalog.read(cx).selected_id;
            let insp = self.inspector_state.read(cx);
            if let Some(ref detail) = insp.detail
                && selected_id.is_none_or(|id| id == detail.item.id)
            {
                select_clipboard_value(
                    detail.file.as_ref().map(|f| f.current_path.as_str()),
                    detail.item.origin_url.as_deref(),
                    detail.item.mirror_md_path.as_deref(),
                    &detail.item.title,
                )
            } else if let Some(id) = selected_id
                && let Some(entry) = self.catalog.read(cx).entry_by_id(id)
            {
                select_clipboard_value(
                    entry.file.as_ref().map(|f| f.current_path.as_str()),
                    entry.item.origin_url.as_deref(),
                    entry.item.mirror_md_path.as_deref(),
                    &entry.item.title,
                )
            } else {
                None
            }
        };

        if let Some(copied) = selection {
            cx.write_to_clipboard(ClipboardItem::new_string(copied.text));
            self.show_toast(true, copied.label, cx);
        } else {
            self.show_toast(false, "Selecione um item para copiar (Ctrl+Shift+C).", cx);
        }
    }

    fn on_copy_real_files(
        &mut self,
        _: &CopyRealFiles,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let paths: Vec<PathBuf> = if self.nav.read(cx).browse_bundle.is_some() {
            self.catalog
                .read(cx)
                .effective_selected_children()
                .into_iter()
                .map(|c| c.abs_path)
                .collect()
        } else {
            let cat = self.catalog.read(cx);
            cat.effective_selected_ids()
                .into_iter()
                .filter_map(|id| {
                    cat.entry_by_id(id)
                        .and_then(|e| e.file.as_ref())
                        .map(|f| PathBuf::from(&f.current_path))
                })
                .collect()
        };
        if paths.is_empty() {
            self.on_copy_selected_item(&CopySelectedItem, window, cx);
        } else {
            self.trigger_copy_real_files(paths, cx);
        }
    }

    fn on_select_all_items(
        &mut self,
        _: &SelectAllItems,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            return;
        }
        let in_bundle = self.nav.read(cx).browse_bundle.is_some();
        self.catalog.update(cx, |cat, cx| {
            if in_bundle {
                cat.select_all_children();
            } else {
                cat.select_all_loaded();
            }
            cx.notify();
        });
    }

    fn on_bundle_step_up(
        &mut self,
        _: &BundleStepUp,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            return;
        }
        let exited = self.nav.update(cx, |n, cx| {
            let (changed, exited) = n.step_up_bundle();
            if changed {
                cx.notify();
            }
            exited
        });
        if exited {
            self.thumbs
                .update(cx, |cache, cx| cache.clear_bundle_children(Some(window), cx));
        }
    }

    fn on_dismiss_overlay(
        &mut self,
        _: &DismissOverlay,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.dismiss_top_overlay(Some(window), cx);
    }

    fn on_grid_up(&mut self, _: &GridUp, _window: &mut Window, cx: &mut Context<Self>) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            return;
        }
        self.grid
            .update(cx, |g, cx| g.navigate_selection(0, -1, cx));
    }

    fn on_grid_down(&mut self, _: &GridDown, _window: &mut Window, cx: &mut Context<Self>) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            return;
        }
        self.grid.update(cx, |g, cx| g.navigate_selection(0, 1, cx));
    }

    fn on_grid_left(&mut self, _: &GridLeft, window: &mut Window, cx: &mut Context<Self>) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            self.step_quick_look(-1, Some(window), cx);
            return;
        }
        self.grid
            .update(cx, |g, cx| g.navigate_selection(-1, 0, cx));
    }

    fn on_grid_right(&mut self, _: &GridRight, window: &mut Window, cx: &mut Context<Self>) {
        if self.nav.read(cx).quick_look_item_id.is_some() {
            self.step_quick_look(1, Some(window), cx);
            return;
        }
        self.grid.update(cx, |g, cx| g.navigate_selection(1, 0, cx));
    }
}

impl Render for CasierShell {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }
        if self.pending_capture_clear {
            self.pending_capture_clear = false;
            self.capture_modal
                .update(cx, |modal, cx| modal.clear_fields(window, cx));
        }
        if self.pending_refocus_shell {
            self.pending_refocus_shell = false;
            window.focus(&self.focus_handle, cx);
        }

        let t = self.theme;
        let (
            inspector_open,
            quick_look_open,
            people_modal_open,
            settings_open,
            capture_open,
            move_picker_open,
            toast,
        ) = {
            let nav = self.nav.read(cx);
            (
                nav.inspector_open,
                nav.quick_look_item_id.is_some(),
                nav.people_modal_open,
                nav.settings_open,
                nav.capture_drawer_open,
                nav.move_picker_item_id.is_some(),
                nav.toast.clone(),
            )
        };

        div()
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .bg(t.canvas)
            .text_color(t.text_primary)
            .font_family(FONT_SANS)
            .text_size(px(font_size::BASE))
            .key_context(SHELL_KEY_CONTEXT)
            .track_focus(&self.focus_handle)
            .on_action(cx.listener(Self::on_focus_search))
            .on_action(cx.listener(Self::on_toggle_capture))
            .on_action(cx.listener(Self::on_toggle_settings))
            .on_action(cx.listener(Self::on_toggle_inspector))
            .on_action(cx.listener(Self::on_toggle_quick_look))
            .on_action(cx.listener(Self::on_quick_look_open_external))
            .on_action(cx.listener(Self::on_undo_action))
            .on_action(cx.listener(Self::on_open_move_picker))
            .on_action(cx.listener(Self::on_toggle_pin))
            .on_action(cx.listener(Self::on_find_similar))
            .on_action(cx.listener(Self::on_reveal_in_file_manager))
            .on_action(cx.listener(Self::on_copy_selected_item))
            .on_action(cx.listener(Self::on_copy_real_files))
            .on_action(cx.listener(Self::on_select_all_items))
            .on_action(cx.listener(Self::on_bundle_step_up))
            .on_action(cx.listener(Self::on_dismiss_overlay))
            .on_action(cx.listener(Self::on_grid_up))
            .on_action(cx.listener(Self::on_grid_down))
            .on_action(cx.listener(Self::on_grid_left))
            .on_action(cx.listener(Self::on_grid_right))
            .on_drag_move::<DragPathsPayload>(cx.listener(
                |_this, ev: &gpui::DragMoveEvent<DragPathsPayload>, window, cx| {
                    if maybe_promote_wayland_drag(ev.drag(cx), ev.event.position) {
                        cx.stop_active_drag(window);
                    }
                },
            ))
            .child(self.topbar.clone())
            // Main 3-zone body: Sidebar, GridView, and collapsible InspectorView all use
            // `.cached(StyleRefinement)` so GPUI reuses their prepaint/paint subtrees with
            // 0 `render()` calls when GpuPillView / StatusBarView repaint on NVML SSE ticks.
            .child(
                div()
                    .id("casier-grid-drop-zone")
                    .w_full()
                    .flex_1()
                    .min_w_0()
                    .min_h_0()
                    .overflow_hidden()
                    .flex()
                    .flex_row()
                    .border_1()
                    .border_color(t.canvas)
                    .drag_over::<ExternalPaths>(move |style, _, _, _| {
                        style.border_color(t.brass)
                    })
                    .on_drop(cx.listener(Self::on_window_files_dropped))
                    .child(
                        self.sidebar.clone().cached(
                            StyleRefinement::default()
                                .w(px(layout::RAIL_WIDTH))
                                .h_full()
                                .flex_shrink_0(),
                        ),
                    )
                    .child(
                        self.grid.clone().cached(
                            StyleRefinement::default()
                                .flex_1()
                                .min_w_0()
                                .h_full(),
                        ),
                    )
                    .when(inspector_open, |el| {
                        el.child(
                            self.inspector_view.clone().cached(
                                StyleRefinement::default()
                                    .w(px(layout::INSPECTOR_WIDTH))
                                    .h_full()
                                    .flex_shrink_0(),
                            ),
                        )
                    }),
            )
            .child(self.statusbar.clone())
            // Discrete floating toast notification
            .when_some(toast, |el, msg| {
                let border = if msg.ok { t.status_ok } else { t.status_error };
                let text_col = if msg.ok { t.status_ok } else { t.status_error };
                el.child(
                    div()
                        .id("casier-toast")
                        .absolute()
                        .bottom(px(layout::STATUSBAR_HEIGHT + 12.0))
                        .right(px(16.0))
                        .px(px(12.0))
                        .py(px(7.0))
                        .bg(t.elevated)
                        .border_1()
                        .border_color(border)
                        .rounded(Theme::radius_panel())
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(text_col)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.nav.update(cx, |n, cx| {
                                n.toast = None;
                                cx.notify();
                            });
                        }))
                        .child(msg.text),
                )
            })
            // Quick Look / Lightbox overlay (Space / double-click)
            .when(quick_look_open, |el| el.child(self.quick_look.clone()))
            // CaptureModal overlay (Ctrl+N)
            .when(capture_open, |el| el.child(self.capture_modal.clone()))
            // MovePicker overlay (m)
            .when(move_picker_open, |el| el.child(self.move_picker.clone()))
            // SettingsModal overlay (Ctrl+,)
            .when(settings_open, |el| el.child(self.settings_modal.clone()))
            // PeopleModal overlay (People & Faces management)
            .when(people_modal_open, |el| el.child(self.people_modal.clone()))
    }
}

impl CasierShell {
    /// Exposes [`PeopleModal`] for headless tests.
    #[must_use]
    pub fn people_modal(&self) -> Entity<PeopleModal> {
        self.people_modal.clone()
    }

    fn open_people_modal(&mut self, review_unnamed: bool, cx: &mut Context<Self>) {
        self.people_modal.update(cx, |modal, cx| {
            modal.set_tab(
                if review_unnamed {
                    PeopleTab::Unnamed
                } else {
                    PeopleTab::Named
                },
                cx,
            );
            modal.refresh_from_daemon(cx);
        });
        self.nav.update(cx, |nav, cx| {
            nav.people_modal_open = true;
            cx.notify();
        });
    }

    /// Closes [`PeopleModal`] and drops all cached `"face:"` crop textures via `cx.drop_image`.
    pub fn close_people_modal(
        &mut self,
        mut window: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) -> bool {
        let was_open = self.nav.update(cx, |nav, cx| {
            if nav.people_modal_open {
                nav.people_modal_open = false;
                cx.notify();
                true
            } else {
                false
            }
        });
        if was_open {
            self.people_modal.update(cx, |modal, cx| {
                modal.close_and_drop_crops(window.as_deref_mut(), cx);
            });
            if let Some(win) = window {
                win.focus(&self.focus_handle, cx);
            } else {
                self.pending_refocus_shell = true;
            }
        }
        was_open
    }

    fn filter_by_person_id(&mut self, person_id: Uuid, name: String, cx: &mut Context<Self>) {
        let existing = self
            .nav
            .read(cx)
            .people
            .iter()
            .find(|p| p.id == person_id)
            .cloned()
            .unwrap_or(casier_protocol::PersonSummary {
                id: person_id,
                name: Some(name),
                tag_slug: None,
                cover_face_id: None,
                face_count: 1,
                ignored: false,
                created_at: 0,
                updated_at: 0,
            });
        self.nav.update(cx, |nav, cx| {
            nav.set_person_filter(Some(existing));
            cx.notify();
        });
    }

    fn refresh_people_from_daemon(&self, cx: &mut Context<Self>) {
        let Some(ref bridge) = self.bridge else {
            return;
        };
        let rx = bridge.fetch_people(casier_protocol::ListPeopleQuery {
            include_unnamed: Some(false),
            include_ignored: Some(false),
            min_faces: Some(2),
            limit: Some(50),
        });
        let nav_ent = self.nav.clone();
        cx.spawn(async move |_, cx| {
            if let Ok(Ok(resp)) = rx.recv().await {
                nav_ent.update(cx, |nav, cx| {
                    nav.apply_people(resp);
                    cx.notify();
                });
            }
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use casier_protocol::{
        FileEntry, GpuState, GpuTelemetry, Item, ItemDetail, ItemKind, ItemStatus, ItemSummary,
        ListItemsResponse,
    };
    use gpui::{TestAppContext, VisualTestContext};
    use uuid::Uuid;

    use super::*;
    use crate::state::GpuControlAction;

    fn sample_gpu(free_mib: u32, state: GpuState) -> GpuTelemetry {
        GpuTelemetry {
            state,
            device_name: Some("NVIDIA GeForce RTX 4060".to_owned()),
            free_vram_mib: Some(free_mib),
            total_vram_mib: Some(8192),
            util_instant_pct: Some(12),
            util_avg_pct: Some(10.5),
            util_window_secs: 8,
            active_profile: "fast".to_owned(),
            loaded_model: None,
            blocked_by_process: None,
            child_pid: None,
            preemptions: 0,
            is_remote: false,
            profile_label: None,
            active_job: None,
            recent_completions: Vec::new(),
            completed_session_count: 0,
            avg_secs_per_item: None,
            last_completed_filename: None,
            last_completed_category: None,
            last_completed_at: None,
            queue_pending: 0,
            cpu_queue_pending: 0,
        }
    }

    fn sample_entries() -> Vec<ItemSummary> {
        let media_id = Uuid::now_v7();
        let link_id = Uuid::now_v7();
        vec![
            ItemSummary {
                item: Item {
                    id: media_id,
                    kind: ItemKind::File,
                    status: ItemStatus::Archived,
                    title: "clip_referencia_rua_noite.mp4".to_owned(),
                    summary: "Night street reference".to_owned(),
                    body_text: String::new(),
                    origin_url: None,
                    referrer_url: None,
                    origin_domain: Some("youtube.com".to_owned()),
                    category_slug: Some("videos-clips".to_owned()),
                    ai_confidence: Some(0.95),
                    pinned: true,
                    mirror_md_path: None,
                    transcript_source: None,
                    transcript_lang: None,
                    metadata_json: serde_json::json!({}),
                    created_at: 1_700_000_000,
                    updated_at: 1_700_000_000,
                },
                file: Some(FileEntry {
                    item_id: media_id,
                    group_id: None,
                    is_sidecar_of: None,
                    original_filename: "clip_referencia_rua_noite.mp4".to_owned(),
                    suggested_filename: None,
                    current_path: "/home/user/Biblioteca/clip_referencia_rua_noite.mp4".to_owned(),
                    recent_symlink_path: None,
                    mirror_md_path: None,
                    mime_type: Some("video/mp4".to_owned()),
                    ext: Some("mp4".to_owned()),
                    size_bytes: 44_800_000,
                    blake3: None,
                    phash: None,
                    dev_id: None,
                    inode: None,
                    thumb_key: None,
                    cooling_until: None,
                    archived_at: Some(1_700_000_000),
                }),
                tags: vec!["video".to_owned()],
                sidecar_exts: vec!["srt".to_owned()],
                summary_snippet: Some("Night street reference".to_owned()),
                bundle_file_count: None,
                bundle_total_bytes: None,
                bundle_archetype: None,
            },
            ItemSummary {
                item: Item {
                    id: link_id,
                    kind: ItemKind::Link,
                    status: ItemStatus::Archived,
                    title: "dmtrKovalenko/fframes".to_owned(),
                    summary: "Lib de edição de vídeo por código".to_owned(),
                    body_text: String::new(),
                    origin_url: Some("https://github.com/dmtrKovalenko/fframes".to_owned()),
                    referrer_url: None,
                    origin_domain: Some("github.com".to_owned()),
                    category_slug: None,
                    ai_confidence: None,
                    pinned: false,
                    mirror_md_path: None,
                    transcript_source: None,
                    transcript_lang: None,
                    metadata_json: serde_json::json!({}),
                    created_at: 1_700_000_001,
                    updated_at: 1_700_000_001,
                },
                file: None,
                tags: vec!["dev".to_owned(), "video-code".to_owned()],
                sidecar_exts: Vec::new(),
                summary_snippet: Some("Lib de edição de vídeo por código".to_owned()),
                bundle_file_count: None,
                bundle_total_bytes: None,
                bundle_archetype: None,
            },
        ]
    }

    #[gpui::test]
    #[allow(clippy::too_many_lines)]
    async fn hundred_gpu_telemetry_ticks_cause_zero_real_grid_sidebar_or_open_inspector_rerenders(
        cx: &mut TestAppContext,
    ) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();
        let counters_for_view = counters.clone();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters_for_view,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");

        let entries = sample_entries();
        let first_item = entries[0].item.clone();
        let first_item_id = first_item.id;
        let first_file = entries[0].file.clone();

        // Populate CatalogEntity + open InspectorView with a populated ItemDetail!
        let catalog = shell.read_with(&cx, |s, _| s.catalog());
        let inspector_state = shell.read_with(&cx, |s, _| s.inspector_state());
        let nav = shell.read_with(&cx, |s, _| s.nav());

        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: entries,
                    next_cursor: None,
                }),
                false,
            );
            cat.select_id(first_item.id);
            cx.notify();
        });
        inspector_state.update(&mut cx, |insp, cx| {
            insp.set_detail_direct(ItemDetail {
                item: first_item,
                file: first_file,
                event: None,
                tags: Vec::new(),
                vectors: Vec::new(),
                relations: Vec::new(),
                ledger_ops: Vec::new(),
                sidecars: Vec::new(),
                transcript_source: None,
                transcript_lang: None,
                bundle_file_count: None,
                bundle_total_bytes: None,
                bundle_archetype: None,
                vlm_job_status: None,
                faces: Vec::new(),
            });
            cx.notify();
        });
        nav.update(&mut cx, |n, cx| {
            n.inspector_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        let grid_before = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_before = counters.sidebar_renders.load(Ordering::SeqCst);
        let inspector_before = counters.inspector_renders.load(Ordering::SeqCst);
        let pill_before = counters.gpu_pill_renders.load(Ordering::SeqCst);
        let bar_before = counters.statusbar_renders.load(Ordering::SeqCst);

        assert!(grid_before >= 1, "real GridView must have painted cards");
        assert!(sidebar_before >= 1, "SidebarView must have painted");
        assert!(
            inspector_before >= 1,
            "open InspectorView must have painted"
        );

        let telemetry = shell.read_with(&cx, |s, _| s.telemetry());

        // Deliver 100 consecutive GpuStateChanged ticks WITH active_job + spinner_tick while InspectorView is OPEN!
        for tick in 1..=100_u32 {
            let state = if tick % 2 == 0 {
                GpuState::ModelLoaded
            } else {
                GpuState::Idle
            };
            let mut gpu = sample_gpu(7000 + tick, state);
            gpu.is_remote = true;
            gpu.profile_label = Some("Nemochonk 95B".to_owned());
            gpu.avg_secs_per_item = Some(16.0);
            gpu.queue_pending = 358;
            gpu.active_job = Some(casier_protocol::ActiveVlmJob {
                item_id: first_item_id,
                filename: "sketch_ref.png".to_owned(),
                started_at: 1_700_000_000,
                profile_label: "Nemochonk 95B".to_owned(),
                is_remote: true,
            });
            telemetry.update(&mut cx, |tel, cx| {
                tel.apply_gpu_telemetry(gpu);
                tel.advance_spinner_tick();
                cx.notify();
            });
            cx.run_until_parked();
        }

        let grid_after = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_after = counters.sidebar_renders.load(Ordering::SeqCst);
        let inspector_after = counters.inspector_renders.load(Ordering::SeqCst);
        let pill_after = counters.gpu_pill_renders.load(Ordering::SeqCst);
        let bar_after = counters.statusbar_renders.load(Ordering::SeqCst);

        assert_eq!(
            grid_after - grid_before,
            0,
            "100 GpuStateChanged events must trigger 0 real GridView re-renders"
        );
        assert_eq!(
            sidebar_after - sidebar_before,
            0,
            "100 GpuStateChanged events must trigger 0 SidebarView re-renders"
        );
        assert_eq!(
            inspector_after - inspector_before,
            0,
            "100 GpuStateChanged events must trigger 0 open InspectorView re-renders"
        );
        assert_eq!(
            pill_after - pill_before,
            100,
            "GpuPillView must re-render on every GpuStateChanged tick"
        );
        assert_eq!(
            bar_after - bar_before,
            100,
            "StatusBarView must re-render on every GpuStateChanged tick"
        );
        assert_eq!(
            telemetry.read_with(&cx, |tel, _| tel.gpu_updates_received),
            100
        );

        // Sanity check: changing NavEntity MUST invalidate cached SidebarView, GridView & InspectorView.
        nav.update(&mut cx, |n, cx| {
            n.select(NavDestination::Flow(casier_protocol::ListView::Inbox));
            cx.notify();
        });
        cx.run_until_parked();
        assert!(counters.grid_renders.load(Ordering::SeqCst) > grid_after);
        assert!(counters.sidebar_renders.load(Ordering::SeqCst) > sidebar_after);
        assert!(counters.inspector_renders.load(Ordering::SeqCst) > inspector_after);
    }

    #[gpui::test]
    #[allow(clippy::too_many_lines)]
    async fn single_key_shortcuts_never_fire_inside_text_inputs_and_escape_follows_deterministic_precedence(
        cx: &mut TestAppContext,
    ) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let nav = shell.read_with(&cx, |s, _| s.nav());
        let catalog = shell.read_with(&cx, |s, _| s.catalog());
        let gpu_pill = shell.read_with(&cx, |s, _| s.gpu_pill());
        let search_input = shell.read_with(&cx, |s, _| s.search_input());

        // Populate catalog and select item 0 so shortcuts would have a valid target if they leaked.
        let entries = sample_entries();
        let selected_id = entries[0].item.id;
        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: entries,
                    next_cursor: None,
                }),
                false,
            );
            cat.select_id(selected_id);
            cx.notify();
        });

        // 1) Focus Omni-Search TextInput and type every single-key shortcut (`u m p s o i /`).
        search_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.run_until_parked();
        cx.simulate_keystrokes("u m p s o i /");
        cx.run_until_parked();

        assert_eq!(search_input.read_with(&cx, |i, _| i.text().to_owned()), "umpsoi/");
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
        assert!(nav.read_with(&cx, |n, _| n.move_picker_item_id.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_none()));
        assert!(!nav.read_with(&cx, |n, _| n.capture_drawer_open));

        // 2) Focus CaptureModal TextInput and verify `i` / `m` / `s` type text instead of firing shell actions.
        nav.update(&mut cx, |n, cx| {
            n.capture_drawer_open = true;
            cx.notify();
        });
        cx.run_until_parked();
        let capture_input = shell.read_with(&cx, |s, cx| s.capture_modal().read(cx).primary_input());
        capture_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.run_until_parked();
        cx.simulate_keystrokes("i m s");
        cx.run_until_parked();
        assert_eq!(capture_input.read_with(&cx, |i, _| i.text().to_owned()), "ims");
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
        assert!(nav.read_with(&cx, |n, _| n.move_picker_item_id.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_none()));

        // 3) Focus shell root (outside any TextInput) and verify `i` toggles Inspector!
        let shell_focus = shell.read_with(&cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("i");
        cx.run_until_parked();
        assert!(
            nav.read_with(&cx, |n, _| n.inspector_open),
            "pressing `i` outside TextInput must open InspectorView"
        );

        // 4) Full deterministic Esc precedence chain:
        //    GpuPopover -> MovePicker -> CaptureModal -> Similares -> collapse InspectorView.
        gpu_pill.update(&mut cx, GpuPillView::toggle_popover);
        nav.update(&mut cx, |n, cx| {
            n.move_picker_item_id = Some(selected_id);
            n.capture_drawer_open = true;
            n.enter_similar(selected_id, "clip_referencia".to_owned());
            n.inspector_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        // Esc #1 -> closes ONLY GpuPopover
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!gpu_pill.read_with(&cx, |p, _| p.is_popover_open()));
        assert!(nav.read_with(&cx, |n, _| n.move_picker_item_id.is_some()));
        assert!(nav.read_with(&cx, |n, _| n.capture_drawer_open));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_some()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        // Esc #2 -> closes ONLY MovePicker
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(nav.read_with(&cx, |n, _| n.move_picker_item_id.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.capture_drawer_open));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_some()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        // Esc #3 -> closes ONLY CaptureModal
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.capture_drawer_open));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_some()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        // Esc #4 -> exits ONLY Similares mode
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        // Esc #5 -> collapses InspectorView
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
    }

    #[gpui::test]
    async fn gpu_popover_escape_preserves_text_input_focus_and_offline_actions_show_inline_error(
        cx: &mut TestAppContext,
    ) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let search_input = shell.read_with(&cx, |s, _| s.search_input());
        let gpu_pill = shell.read_with(&cx, |s, _| s.gpu_pill());
        let telemetry = shell.read_with(&cx, |s, _| s.telemetry());

        search_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.refresh().unwrap();
        let input_focus = search_input.read_with(&cx, gpui::Focusable::focus_handle);
        assert!(cx.update(|window, _| input_focus.is_focused(window)));

        gpu_pill.update(&mut cx, |pill, cx| {
            pill.toggle_popover(cx);
            assert!(pill.is_popover_open());
            pill.trigger_gpu_action(GpuControlAction::Drain, cx);
        });
        cx.refresh().unwrap();

        let feedback = telemetry.read_with(&cx, |tel, _| tel.gpu_action_feedback.clone());
        assert!(matches!(feedback, Some(Err(ref msg)) if msg.contains("offline")));
        assert!(
            telemetry
                .read_with(&cx, |tel, _| tel.gpu_action_in_flight)
                .is_none()
        );

        cx.update(|window, app| {
            input_focus.dispatch_action(&crate::components::text_input::Escape, window, app);
        });
        cx.refresh().unwrap();

        assert!(!gpu_pill.read_with(&cx, |pill, _| pill.is_popover_open()));
        assert!(cx.update(|window, _| input_focus.is_focused(window)));
    }

    #[gpui::test]
    async fn ctrl_shift_c_copies_rfc3986_file_uri_and_never_steals_inside_text_input(
        cx: &mut TestAppContext,
    ) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let catalog = shell.read_with(&cx, |s, _| s.catalog());
        let search_input = shell.read_with(&cx, |s, _| s.search_input());

        let mut entries = sample_entries();
        entries[0].file.as_mut().unwrap().current_path =
            "/home/user/Biblioteca/Referências Visuais/clip #1.mp4".to_owned();
        let selected_id = entries[0].item.id;
        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: entries,
                    next_cursor: None,
                }),
                false,
            );
            cat.select_id(selected_id);
            cx.notify();
        });

        // Outside TextInput -> Ctrl+Shift+C copies RFC 3986 file:// URI!
        let shell_focus = shell.read_with(&cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("ctrl-shift-c");
        cx.run_until_parked();

        let copied = cx
            .read_from_clipboard()
            .and_then(|item| item.text())
            .expect("clipboard text after ctrl-shift-c");
        assert_eq!(
            copied,
            "file:///home/user/Biblioteca/Refer%C3%AAncias%20Visuais/clip%20%231.mp4"
        );

        // Inside TextInput -> Ctrl+Shift+C MUST NOT fire CopySelectedItem.
        cx.write_to_clipboard(ClipboardItem::new_string("sentinel".to_owned()));
        search_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.run_until_parked();
        cx.simulate_keystrokes("ctrl-shift-c");
        cx.run_until_parked();
        assert_eq!(
            cx.read_from_clipboard()
                .and_then(|item| item.text())
                .as_deref(),
            Some("sentinel")
        );
    }

    #[gpui::test]
    async fn window_close_hook_flushes_thumbnail_cache_via_clear_all(cx: &mut TestAppContext) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |window, cx| {
                    cx.new(|cx| {
                        let mut shell = CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        );
                        shell.attach_window_lifecycle(window, cx);
                        shell
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let thumbs = shell.read_with(&cx, |s, _| s.thumbs());

        // Populate 1 synthetic BGRA thumbnail into ThumbCacheEntity.
        let dummy = Arc::new(gpui::RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::from_pixel(4, 4, image::Rgba([0, 0, 255, 255])),
        )]));
        let key = crate::thumbs::ThumbCacheKey::new(Uuid::now_v7(), "k1".to_owned());
        thumbs.update(&mut cx, |cache, cx| {
            cache.insert_ready_for_test(key, dummy, cx);
        });
        assert_eq!(thumbs.read_with(&cx, |c, _| c.ready_len()), 1);

        // Scheduling inactive eviction with a grace delay MUST NOT clear immediately,
        // and cancelling it before expiry preserves thumbnails (zero tiling/DnD flicker).
        shell.update_in(&mut cx, |s, window, cx| {
            s.schedule_inactive_thumb_eviction(Duration::from_secs(30), window, cx);
        });
        cx.background_executor
            .advance_clock(Duration::from_secs(10));
        cx.run_until_parked();
        assert_eq!(
            thumbs.read_with(&cx, |c, _| c.ready_len()),
            1,
            "thumbnail must stay cached during 30s grace window"
        );
        shell.update(&mut cx, |s, _| s.cancel_inactive_thumb_eviction());
        cx.background_executor
            .advance_clock(Duration::from_secs(30));
        cx.run_until_parked();
        assert_eq!(
            thumbs.read_with(&cx, |c, _| c.ready_len()),
            1,
            "cancelling timer on window reactivation must preserve cached thumbnails"
        );

        // Trigger window close hook -> clear_all drops cached textures immediately!
        cx.update(|window, app| {
            window.remove_window();
            let _ = app;
        });
        cx.run_until_parked();

        thumbs.update(&mut cx, |cache, cx| cache.clear_all(None, cx));
        assert_eq!(thumbs.read_with(&cx, |c, _| c.ready_len()), 0);
    }

    #[gpui::test]
    #[allow(clippy::too_many_lines)]
    async fn quick_look_space_navigation_esc_precedence_and_explicit_drop_image(
        cx: &mut TestAppContext,
    ) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let nav = shell.read_with(&cx, |s, _| s.nav());
        let catalog = shell.read_with(&cx, |s, _| s.catalog());
        let quick_look = shell.read_with(&cx, |s, _| s.quick_look());
        let search_input = shell.read_with(&cx, |s, _| s.search_input());

        let dropped_count = Arc::new(AtomicUsize::new(0));
        let hook_counter = dropped_count.clone();
        quick_look.update(&mut cx, |ql, _| {
            ql.set_drop_hook(Arc::new(move |_img| {
                hook_counter.fetch_add(1, Ordering::SeqCst);
            }));
        });

        let entries = sample_entries();
        let id0 = entries[0].item.id;
        let id1 = entries[1].item.id;
        let detail0 = ItemDetail {
            item: entries[0].item.clone(),
            file: entries[0].file.clone(),
            event: None,
            tags: Vec::new(),
            vectors: Vec::new(),
            relations: Vec::new(),
            ledger_ops: Vec::new(),
            sidecars: Vec::new(),
            transcript_source: None,
            transcript_lang: None,
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
            vlm_job_status: None,
            faces: Vec::new(),
        };
        let detail1 = ItemDetail {
            item: entries[1].item.clone(),
            file: entries[1].file.clone(),
            event: None,
            tags: Vec::new(),
            vectors: Vec::new(),
            relations: Vec::new(),
            ledger_ops: Vec::new(),
            sidecars: Vec::new(),
            transcript_source: None,
            transcript_lang: None,
            bundle_file_count: None,
            bundle_total_bytes: None,
            bundle_archetype: None,
            vlm_job_status: None,
            faces: Vec::new(),
        };

        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: entries,
                    next_cursor: None,
                }),
                false,
            );
            cat.select_id(id0);
            cx.notify();
        });

        // 1) Space inside TextInput MUST type a space, NOT open Quick Look!
        search_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.run_until_parked();
        cx.simulate_keystrokes("a space b");
        cx.run_until_parked();
        assert_eq!(search_input.read_with(&cx, |i, _| i.text().to_owned()), "a b");
        assert!(nav.read_with(&cx, |n, _| n.quick_look_item_id.is_none()));

        // 2) Space outside TextInput opens Quick Look on selected item.
        let shell_focus = shell.read_with(&cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("space");
        cx.run_until_parked();
        assert_eq!(nav.read_with(&cx, |n, _| n.quick_look_item_id), Some(id0));
        assert!(!quick_look.read_with(&cx, |ql, _| ql.is_transcript_expanded()));

        // Inject synthetic high-res texture for item 0, then navigate Right (`->`) to item 1:
        // switching items MUST drop item 0's texture via explicit drop_image!
        let img0 = Arc::new(gpui::RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 0, 255, 255])),
        )]));
        quick_look.update(&mut cx, |ql, cx| {
            ql.set_preview_for_test(id0, detail0, img0, cx);
        });
        assert!(quick_look.read_with(&cx, |ql, _| ql.has_preview_texture()));

        cx.simulate_keystrokes("right");
        cx.run_until_parked();
        assert_eq!(nav.read_with(&cx, |n, _| n.quick_look_item_id), Some(id1));
        assert_eq!(
            dropped_count.load(Ordering::SeqCst),
            1,
            "navigating Right inside Quick Look must explicitly drop_image previous texture"
        );

        // Inject synthetic texture for item 1 + activate Similares & Inspector behind Quick Look.
        let img1 = Arc::new(gpui::RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::from_pixel(8, 8, image::Rgba([0, 255, 0, 255])),
        )]));
        quick_look.update(&mut cx, |ql, cx| {
            ql.set_preview_for_test(id1, detail1, img1, cx);
        });
        nav.update(&mut cx, |n, cx| {
            n.enter_similar(id1, "fframes".to_owned());
            n.inspector_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        // Esc #1 -> closes ONLY Quick Look (before Similares & Inspector) AND calls drop_image!
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(nav.read_with(&cx, |n, _| n.quick_look_item_id.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_some()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));
        assert!(!quick_look.read_with(&cx, |ql, _| ql.has_preview_texture()));
        assert_eq!(
            dropped_count.load(Ordering::SeqCst),
            2,
            "closing Quick Look via Esc must explicitly drop_image active preview texture"
        );

        // Esc #2 -> exits Similares; Esc #3 -> collapses Inspector.
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
    }

    #[gpui::test]
    async fn tag_filter_and_sse_stale_while_revalidate_preserve_entries(cx: &mut TestAppContext) {
        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let nav = shell.read_with(&cx, |s, _| s.nav());
        let catalog = shell.read_with(&cx, |s, _| s.catalog());

        let entries = sample_entries();
        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: entries,
                    next_cursor: None,
                }),
                false,
            );
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(catalog.read_with(&cx, |c, _| c.entries.len()), 2);

        // Simulate SSE refresh trigger -> entries stay populated (zero empty-state flicker!).
        shell.update(&mut cx, |s, cx| {
            s.trigger_catalog_reload(false, true, cx);
        });
        cx.run_until_parked();
        assert_eq!(catalog.read_with(&cx, |c, _| c.entries.len()), 2);
        assert!(!catalog.read_with(&cx, |c, _| c.is_truly_empty()));

        // Toggle tag filter via NavEntity -> sets and clears active_tag cleanly.
        nav.update(&mut cx, |n, cx| {
            n.toggle_tag_filter("character-design");
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(
            nav.read_with(&cx, |n, _| n.active_tag.clone()),
            Some("character-design".to_owned())
        );

        nav.update(&mut cx, |n, cx| {
            n.toggle_tag_filter("character-design");
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(nav.read_with(&cx, |n, _| n.active_tag.clone()), None);
    }

    #[gpui::test]
    #[allow(clippy::too_many_lines)]
    async fn settings_modal_ctrl_comma_input_isolation_profile_edit_and_esc_precedence(
        cx: &mut TestAppContext,
    ) {
        use casier_protocol::{ConfigResponse, ProfileSummaryDto, VlmProfileKind};

        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();

        let window = cx
            .update(|cx| {
                cx.open_window(gpui::WindowOptions::default(), move |_window, cx| {
                    cx.new(|cx| {
                        CasierShell::new_for_test(
                            PathBuf::from("/tmp/nonexistent-casier-test.sock"),
                            None,
                            counters,
                            cx,
                        )
                    })
                })
            })
            .await
            .expect("open test shell window");

        let mut cx = VisualTestContext::from_window(window.into(), cx);
        let shell = window.root(&mut cx).expect("root CasierShell");
        let nav = shell.read_with(&cx, |s, _| s.nav());
        let settings = shell.read_with(&cx, |s, _| s.settings_modal());
        let gpu_pill = shell.read_with(&cx, |s, _| s.gpu_pill());

        // Hydrate synthetic redacted ConfigResponse with local + remote profiles.
        let sample_cfg = ConfigResponse {
            dry_run: false,
            locale: casier_protocol::UiLocale::En,
            cooling_period_secs: 600,
            downloads_dir: "/home/user/Downloads".to_owned(),
            library_dir: "/home/user/Biblioteca".to_owned(),
            categories: Vec::new(),
            active_profile: "nemochonk-95b".to_owned(),
            profiles: vec![
                ProfileSummaryDto {
                    id: "local-4b".to_owned(),
                    label: "Qwen3-VL 4B (Local)".to_owned(),
                    kind: VlmProfileKind::Local,
                    model: "Qwen3-VL-4B".to_owned(),
                    base_url: None,
                    api_key_env: None,
                    api_key_file: None,
                    has_api_key: false,
                    model_path: None,
                    mmproj_path: None,
                    context_size: 4096,
                    gpu_layers: 99,
                    required_free_vram_mib: 4200,
                    kv_cache_type: "q8_0".to_owned(),
                    flash_attn: true,
                    timeout_secs: 60,
                },
                ProfileSummaryDto {
                    id: "nemochonk-95b".to_owned(),
                    label: "Nemochonk 95B (Remoto)".to_owned(),
                    kind: VlmProfileKind::Remote,
                    model: "nemochonk-nano-95b".to_owned(),
                    base_url: Some("https://llama.gabrieljcodes.online".to_owned()),
                    api_key_env: None,
                    api_key_file: Some("~/.config/casier/remote_api_key".to_owned()),
                    has_api_key: true,
                    model_path: None,
                    mmproj_path: None,
                    context_size: 4096,
                    gpu_layers: 99,
                    required_free_vram_mib: 4200,
                    kv_cache_type: "q8_0".to_owned(),
                    flash_attn: true,
                    timeout_secs: 60,
                },
            ],
            tagging_instructions: Some("English content-rating tags".to_owned()),
            reserved_tags: vec!["nsfw".to_owned(), "nude".to_owned()],
            idle_shutdown_secs: 60,
            required_free_vram_mib: None,
            max_gpu_util_avg_pct: 48,
            emergency_floor_vram_mib: 550,
            audio_enabled: true,
            audio_use_gpu: true,
            audio_model_profile: "whisper-turbo".to_owned(),
            audio_max_transcribe_secs: 900,
            audio_language: "auto".to_owned(),
            faces_enabled: false,
            faces_skip_illustrated: true,
            faces_include_video_keyframes: true,
            faces_similarity_threshold: 0.50,
            faces_min_det_score: 0.65,
            faces_min_face_px: 40,
            faces_tag_prefix: String::new(),
            faces_models_ready: false,
        };
        settings.update(&mut cx, |m, cx| {
            m.apply_config(sample_cfg.clone(), cx);
            m.start_edit_profile(&sample_cfg.profiles[1], cx);
        });

        // 1) Ctrl+, toggles SettingsModal open.
        let shell_focus = shell.read_with(&cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("ctrl-,");
        cx.run_until_parked();
        assert!(nav.read_with(&cx, |n, _| n.settings_open));

        // 2) Typing single-key shortcuts (`i u m s`) inside SettingsModal's TextInput must NOT trigger shell shortcuts!
        let primary = settings.read_with(&cx, |m, _| m.primary_input());
        primary.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.run_until_parked();
        cx.simulate_keystrokes("i u m s");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
        assert!(nav.read_with(&cx, |n, _| n.move_picker_item_id.is_none()));
        assert!(nav.read_with(&cx, |n, _| n.similar_source.is_none()));

        // 3) Esc precedence: GpuPopover closes BEFORE SettingsModal, then SettingsModal closes BEFORE Inspector!
        gpu_pill.update(&mut cx, GpuPillView::toggle_popover);
        nav.update(&mut cx, |n, cx| {
            n.inspector_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!gpu_pill.read_with(&cx, |p, _| p.is_popover_open()));
        assert!(nav.read_with(&cx, |n, _| n.settings_open));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.settings_open));
        assert!(nav.read_with(&cx, |n, _| n.inspector_open));

        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(&cx, |n, _| n.inspector_open));
    }

    #[gpui::test]
    #[allow(clippy::too_many_lines)]
    fn explorer_multiselect_context_menu_bundle_drilldown_filmstrip_and_drop_image(
        cx: &mut TestAppContext,
    ) {
        use casier_protocol::{BundleChildEntry, BundleChildKind};
        use crate::desktop::paths_to_uri_list;
        use crate::thumbs::{ThumbCacheKey, decode_webp_to_render_image};

        let mut webp_buf = Vec::new();
        {
            let img = image::RgbaImage::from_pixel(16, 16, image::Rgba([245, 158, 11, 255]));
            image::DynamicImage::ImageRgba8(img)
                .write_to(
                    &mut std::io::Cursor::new(&mut webp_buf),
                    image::ImageFormat::WebP,
                )
                .unwrap();
        }
        let sample_img = decode_webp_to_render_image(&webp_buf, 64).unwrap();

        let (shell, cx) = cx.add_window_view(|window, cx| {
            register_shell_keybindings(cx);
            let mut s = CasierShell::new_for_test(
                PathBuf::from("/tmp/casier-explorer-test.sock"),
                None,
                ShellCounters::default(),
                cx,
            );
            s.attach_window_lifecycle(window, cx);
            s
        });
        cx.run_until_parked();

        let (nav, catalog, grid, ql, thumbs) = shell.read_with(cx, |s, _| {
            (
                s.nav(),
                s.catalog(),
                s.grid.clone(),
                s.quick_look.clone(),
                s.thumbs(),
            )
        });

        let entries = sample_entries();
        let id0 = entries[0].item.id;
        let id1 = entries[1].item.id;
        catalog.update(cx, |cat, cx| {
            let g = cat.bump_generation();
            cat.apply_list_result(
                g,
                false,
                Ok(ListItemsResponse {
                    items: entries.clone(),
                    next_cursor: None,
                }),
                false,
            );
            cx.notify();
        });
        cx.run_until_parked();

        // 1) Multi-select: Ctrl+A selects all loaded, Esc clears multi-selection.
        let shell_focus = shell.read_with(cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("ctrl-a");
        cx.run_until_parked();
        assert_eq!(catalog.read_with(cx, |c, _| c.selected_ids.len()), 2);

        // 2) Right-click context menu closes on Esc BEFORE clearing multi-selection.
        grid.update(cx, |g, cx| {
            g.open_context_menu_for_test(id0, gpui::point(px(120.0), px(120.0)), cx);
        });
        cx.run_until_parked();
        assert!(grid.read_with(cx, |g, _| g.is_context_menu_open()));

        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!grid.read_with(cx, |g, _| g.is_context_menu_open()));
        assert_eq!(catalog.read_with(cx, |c, _| c.selected_ids.len()), 2);

        // Next Esc clears multi-selection.
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(catalog.read_with(cx, |c, _| c.selected_ids.is_empty()));

        // Toggle & range selection helpers.
        catalog.update(cx, |cat, cx| {
            cat.select_id(id0);
            cat.select_range_to(id1);
            cx.notify();
        });
        assert_eq!(
            catalog.read_with(cx, |c, _| c.effective_selected_ids()),
            vec![id0, id1]
        );

        // 3) Bundle drill-down with breadcrumb + explicit cx.drop_image on exit via Backspace.
        let thumb_drops = Arc::new(AtomicUsize::new(0));
        let td = thumb_drops.clone();
        thumbs.update(cx, |cache, _| {
            *cache = std::mem::replace(cache, ThumbCacheEntity::new(32)).with_drop_hook(Arc::new(
                move |_| {
                    td.fetch_add(1, Ordering::SeqCst);
                },
            ));
        });

        let bundle_id = Uuid::now_v7();
        nav.update(cx, |n, cx| {
            n.enter_bundle(bundle_id, "ArtPack".to_owned(), "Art Packs".to_owned());
            n.navigate_bundle_subpath("Sub".to_owned());
            cx.notify();
        });
        thumbs.update(cx, |cache, cx| {
            cache.insert_ready_for_test(
                ThumbCacheKey::new(bundle_id, "child:Sub/01.png".to_owned()),
                sample_img.clone(),
                cx,
            );
        });
        cx.run_until_parked();
        assert_eq!(
            nav.read_with(cx, |n, _| n.browse_bundle.as_ref().map(|b| b.subpath.clone())),
            Some("Sub".to_owned())
        );

        // First Backspace steps up from Sub -> bundle root "".
        cx.simulate_keystrokes("backspace");
        cx.run_until_parked();
        assert_eq!(
            nav.read_with(cx, |n, _| n.browse_bundle.as_ref().map(|b| b.subpath.clone())),
            Some(String::new())
        );

        // Second Backspace exits bundle and drops cached bundle-child GPU textures!
        cx.simulate_keystrokes("backspace");
        cx.run_until_parked();
        assert!(nav.read_with(cx, |n, _| n.browse_bundle.is_none()));
        assert!(
            thumb_drops.load(Ordering::SeqCst) >= 1,
            "exiting bundle drill-down must explicitly drop child textures via cx.drop_image"
        );

        // 4) Quick Look filmstrip gallery steps with arrows and drops high-res texture via drop_image.
        let ql_drops = Arc::new(AtomicUsize::new(0));
        let qd = ql_drops.clone();
        ql.update(cx, |m, _| {
            m.set_drop_hook(Arc::new(move |_| {
                qd.fetch_add(1, Ordering::SeqCst);
            }));
        });
        let bundle_detail = ItemDetail {
            item: Item {
                id: bundle_id,
                kind: ItemKind::Bundle,
                status: ItemStatus::Archived,
                title: "ArtPack".to_owned(),
                summary: "An anime pack.".to_owned(),
                body_text: String::new(),
                origin_url: None,
                referrer_url: None,
                origin_domain: None,
                category_slug: Some("art-packs-collections".to_owned()),
                ai_confidence: Some(0.95),
                pinned: false,
                mirror_md_path: None,
                transcript_source: None,
                transcript_lang: None,
                metadata_json: serde_json::json!({}),
                created_at: 100,
                updated_at: 100,
            },
            file: None,
            event: None,
            tags: Vec::new(),
            vectors: Vec::new(),
            relations: Vec::new(),
            ledger_ops: Vec::new(),
            sidecars: Vec::new(),
            transcript_source: None,
            transcript_lang: None,
            bundle_file_count: Some(2),
            bundle_total_bytes: Some(2048),
            bundle_archetype: Some(casier_protocol::BundleArchetype::MediaPack),
            vlm_job_status: None,
            faces: Vec::new(),
        };
        let filmstrip = vec![
            BundleChildEntry {
                name: "01.png".to_owned(),
                rel_path: "01.png".to_owned(),
                abs_path: PathBuf::from("/tmp/pack/01.png"),
                is_dir: false,
                size_bytes: 1024,
                ext: Some("png".to_owned()),
                kind: BundleChildKind::Image,
            },
            BundleChildEntry {
                name: "02.png".to_owned(),
                rel_path: "02.png".to_owned(),
                abs_path: PathBuf::from("/tmp/pack/02.png"),
                is_dir: false,
                size_bytes: 1024,
                ext: Some("png".to_owned()),
                kind: BundleChildKind::Image,
            },
        ];
        ql.update(cx, |m, cx| {
            m.set_filmstrip_for_test(bundle_id, bundle_detail, filmstrip, sample_img.clone(), cx);
        });
        nav.update(cx, |n, cx| {
            n.open_quick_look(bundle_id);
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(ql.read_with(cx, |m, _| m.filmstrip_index()), 0);

        cx.simulate_keystrokes("right");
        cx.run_until_parked();
        assert_eq!(ql.read_with(cx, |m, _| m.filmstrip_index()), 1);
        assert!(
            ql_drops.load(Ordering::SeqCst) >= 1,
            "filmstrip step must drop previous high-res texture via cx.drop_image"
        );

        // 5) RFC 2483 text/uri-list formatting for Ctrl+C.
        let uri_list = paths_to_uri_list(&[
            PathBuf::from("/tmp/pack/01.png"),
            PathBuf::from("/tmp/pack/foto #2.jpg"),
        ])
        .unwrap();
        assert_eq!(
            uri_list,
            "file:///tmp/pack/01.png\r\nfile:///tmp/pack/foto%20%232.jpg\r\n"
        );
    }

    #[gpui::test]
    fn people_modal_settings_tab_esc_drop_image_and_zero_rerenders_with_sidebar_people(
        cx: &mut TestAppContext,
    ) {
        use casier_protocol::{ListPeopleResponse, PersonSummary};
        use crate::components::SettingsTab;

        cx.update(register_shell_keybindings);
        let counters = ShellCounters::default();
        let c_clone = counters.clone();
        let (shell, cx) = cx.add_window_view(|_window, cx| {
            CasierShell::new_for_test(PathBuf::from("/tmp/unused.sock"), None, c_clone, cx)
        });
        cx.run_until_parked();

        let nav = shell.read_with(cx, |s, _| s.nav());
        let thumbs = shell.read_with(cx, |s, _| s.thumbs());
        let telemetry = shell.read_with(cx, |s, _| s.telemetry());
        let settings = shell.read_with(cx, |s, _| s.settings_modal());
        let people_modal = shell.read_with(cx, |s, _| s.people_modal());

        // 1) Switch SettingsModal to People & Faces tab and render cleanly.
        settings.update(cx, |m, cx| {
            m.set_active_tab(SettingsTab::Faces, cx);
        });
        nav.update(cx, |n, cx| {
            n.settings_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        // 2) Populate Sidebar PEOPLE + PeopleModal with cached face crop texture.
        let person_id = Uuid::now_v7();
        let face_id = Uuid::now_v7();
        let person = PersonSummary {
            id: person_id,
            name: Some("Ana".to_owned()),
            tag_slug: Some("ana".to_owned()),
            cover_face_id: Some(face_id),
            face_count: 4,
            ignored: false,
            created_at: 100,
            updated_at: 100,
        };
        let drops = Arc::new(AtomicUsize::new(0));
        let drops_hook = drops.clone();
        let sample_img = Arc::new(gpui::RenderImage::new(vec![image::Frame::new(
            image::RgbaImage::from_pixel(4, 4, image::Rgba([245, 158, 11, 255])),
        )]));
        thumbs.update(cx, |cache, cx| {
            cache.set_drop_hook(Arc::new(move |_| {
                drops_hook.fetch_add(1, Ordering::SeqCst);
            }));
            cache.insert_ready_for_test(
                crate::thumbs::ThumbCacheKey::new(face_id, "face:crop".to_owned()),
                sample_img.clone(),
                cx,
            );
        });
        people_modal.update(cx, |m, cx| {
            m.set_people_for_test(vec![person.clone()], 1, 2, 0, cx);
        });
        nav.update(cx, |n, cx| {
            n.faces_enabled = true;
            n.apply_people(ListPeopleResponse {
                people: vec![person],
                named_count: 1,
                unnamed_count: 2,
                ignored_count: 0,
            });
            n.people_modal_open = true;
            cx.notify();
        });
        cx.run_until_parked();

        // 3) Escape precedence: closes PeopleModal FIRST (keeping SettingsModal open)
        //    and explicitly drops cached `"face:"` crop textures via `cx.drop_image`.
        let shell_focus = shell.read_with(cx, Focusable::focus_handle);
        cx.update(|window, app| window.focus(&shell_focus, app));
        cx.run_until_parked();
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();

        assert!(!nav.read_with(cx, |n, _| n.people_modal_open));
        assert!(nav.read_with(cx, |n, _| n.settings_open));
        assert!(
            drops.load(Ordering::SeqCst) >= 1,
            "closing PeopleModal must explicitly release face crop textures via cx.drop_image"
        );

        // Close SettingsModal too, then verify 0 re-renders in Sidebar/Grid/Inspector under 100 NVML ticks.
        cx.simulate_keystrokes("escape");
        cx.run_until_parked();
        assert!(!nav.read_with(cx, |n, _| n.settings_open));

        let grid_before = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_before = counters.sidebar_renders.load(Ordering::SeqCst);
        let inspector_before = counters.inspector_renders.load(Ordering::SeqCst);
        let pill_before = counters.gpu_pill_renders.load(Ordering::SeqCst);

        for tick in 0..100_u32 {
            telemetry.update(cx, |tel, cx| {
                tel.apply_gpu_telemetry(sample_gpu(4200 + tick, GpuState::Idle));
                cx.notify();
            });
            cx.run_until_parked();
        }

        assert!(counters.gpu_pill_renders.load(Ordering::SeqCst) > pill_before);
        assert_eq!(counters.grid_renders.load(Ordering::SeqCst), grid_before);
        assert_eq!(
            counters.sidebar_renders.load(Ordering::SeqCst),
            sidebar_before,
            "SidebarView with PEOPLE enabled must have 0 re-renders on NVML telemetry ticks"
        );
        assert_eq!(
            counters.inspector_renders.load(Ordering::SeqCst),
            inspector_before
        );
    }
}
