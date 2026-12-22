//! Root shell composing Topbar, Sidebar, Virtualized `GridView`, Collapsible Inspector, and `StatusBar`.
//!
//! **Render-isolation invariant:** [`CasierShell`] NEVER observes [`TelemetryEntity`].
//! All live `GpuStateChanged` updates route directly into [`TelemetryEntity`], repainting
//! strictly [`GpuPillView`] and [`StatusBarView`] while `SidebarView` and `GridView` stay
//! cached via `.cached(StyleRefinement)` with **0** re-renders.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use casier_protocol::SseEvent;
use gpui::{
    App, Context, Entity, FocusHandle, Focusable, KeyBinding, StyleRefinement, Subscription, Task,
    Window, actions, div, prelude::*, px,
};

use crate::bridge::{BridgeEvent, BridgeReceivers, DaemonBridge};
use crate::components::{GpuPillView, TextInput, TextInputEvent, register_text_input_keybindings};
use crate::state::{CatalogEntity, NavDestination, NavEntity, ReviewSubfilter, TelemetryEntity};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout};
use crate::thumbs::{DEFAULT_THUMB_LRU_CAPACITY, ThumbCacheEntity};
use crate::views::{GridView, SidebarView, StatusBarView, TopbarView};

const SHELL_KEY_CONTEXT: &str = "CasierShell";
const SSE_REFRESH_COALESCE_MS: u64 = 150;

actions!(
    casier_shell,
    [
        FocusSearch,
        ToggleCapture,
        ToggleInspector,
        DismissOverlay,
        GridUp,
        GridDown,
        GridLeft,
        GridRight,
    ]
);

/// Registers global keyboard shortcuts for `CasierShell` and `TextInput`.
pub fn register_shell_keybindings(cx: &mut App) {
    register_text_input_keybindings(cx);
    cx.bind_keys([
        KeyBinding::new("ctrl-k", FocusSearch, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("/", FocusSearch, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("ctrl-n", ToggleCapture, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("i", ToggleInspector, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("escape", DismissOverlay, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("up", GridUp, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("down", GridDown, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("left", GridLeft, Some(SHELL_KEY_CONTEXT)),
        KeyBinding::new("right", GridRight, Some(SHELL_KEY_CONTEXT)),
    ]);
}

/// Optional render counters attached in headless tests to assert strict entity isolation.
#[derive(Debug, Clone, Default)]
pub struct ShellCounters {
    pub root_renders: Arc<AtomicUsize>,
    pub grid_renders: Arc<AtomicUsize>,
    pub sidebar_renders: Arc<AtomicUsize>,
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
    thumbs: Entity<ThumbCacheEntity>,
    search_input: Entity<TextInput>,
    gpu_pill: Entity<GpuPillView>,
    topbar: Entity<TopbarView>,
    sidebar: Entity<SidebarView>,
    grid: Entity<GridView>,
    statusbar: Entity<StatusBarView>,
    bridge: Option<Arc<DaemonBridge>>,
    sse_refresh_task: Option<Task<()>>,
    _subs: Vec<Subscription>,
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
    search_mode: casier_protocol::SearchMode,
}

impl CasierShell {
    /// Constructs a live [`CasierShell`] connected to `casierd` over `socket_path`.
    pub fn new_live(socket_path: PathBuf, cx: &mut Context<Self>) -> Self {
        let (bridge, receivers) = DaemonBridge::start(&socket_path);
        let bridge = Arc::new(bridge);
        let mut shell = Self::build_internal(socket_path, Some(bridge), None, cx);
        shell.spawn_bridge_consumers(receivers, cx);
        shell.trigger_catalog_reload(false, false, cx);
        shell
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
        let thumbs = cx.new(|_| ThumbCacheEntity::new(DEFAULT_THUMB_LRU_CAPACITY));
        let search_input =
            cx.new(|cx| TextInput::new("Buscar visual, texto ou links... (Ctrl+K)", cx));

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
            let mut sb = SidebarView::new(nav.clone(), cx);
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
        let statusbar = cx.new(|cx| {
            let mut bar = StatusBarView::new(telemetry.clone(), nav.clone(), bridge.clone(), cx);
            if let Some(ref c) = counters {
                bar = bar.with_render_counter(c.statusbar_renders.clone());
            }
            bar
        });

        let mut subs = Vec::new();
        // Root observes ONLY nav structural toggles & query-key transitions — NEVER telemetry!
        let mut last_inspector = false;
        let mut last_capture = false;
        let mut last_query_key = {
            let st = nav.read(cx);
            NavQueryKey {
                destination: st.destination.clone(),
                review_subfilter: st.review_subfilter,
                search_mode: st.search_mode,
            }
        };
        subs.push(cx.observe(&nav, move |this, nav_entity, cx| {
            let (inspector_open, capture_open, next_key) = {
                let st = nav_entity.read(cx);
                (
                    st.inspector_open,
                    st.capture_drawer_open,
                    NavQueryKey {
                        destination: st.destination.clone(),
                        review_subfilter: st.review_subfilter,
                        search_mode: st.search_mode,
                    },
                )
            };
            if next_key != last_query_key {
                let view_changed = next_key.destination != last_query_key.destination;
                last_query_key = next_key;
                if view_changed {
                    // Explicit VRAM cleanup when navigating across views/categories.
                    this.thumbs.update(cx, |cache, cx| cache.clear_all(None, cx));
                }
                this.trigger_catalog_reload(false, false, cx);
            }
            if inspector_open != last_inspector || capture_open != last_capture {
                last_inspector = inspector_open;
                last_capture = capture_open;
                cx.notify();
            }
        }));

        // Wire TextInput events into NavEntity + debounced Omni-Search + Escape delegation.
        subs.push(cx.subscribe(
            &search_input,
            |this, _input, event: &TextInputEvent, cx| match event {
                TextInputEvent::Changed(query) => {
                    let q = query.clone();
                    let was_empty = this.nav.read(cx).search_query.trim().is_empty();
                    let is_now_empty = q.trim().is_empty();
                    this.nav.update(cx, |nav, cx| {
                        nav.search_query = q;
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
                        cx.notify();
                    });
                    this.trigger_catalog_reload(false, false, cx);
                }
                TextInputEvent::Escaped => {
                    // Priority 1: dismiss GpuPopover without corrupting TextInput focus!
                    let dismissed_popover =
                        this.gpu_pill.update(cx, GpuPillView::dismiss_popover);
                    if dismissed_popover {
                        return;
                    }
                    // Priority 2: close capture drawer if open.
                    let closed_drawer = this.nav.update(cx, |nav, cx| {
                        if nav.capture_drawer_open {
                            nav.capture_drawer_open = false;
                            cx.notify();
                            true
                        } else {
                            false
                        }
                    });
                    if closed_drawer {
                        return;
                    }
                    // Priority 3: close inspector if open.
                    this.nav.update(cx, |nav, cx| {
                        if nav.inspector_open {
                            nav.inspector_open = false;
                            cx.notify();
                        }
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
            thumbs,
            search_input,
            gpu_pill,
            topbar,
            sidebar,
            grid,
            statusbar,
            bridge,
            sse_refresh_task: None,
            _subs: subs,
            render_counter: counters.map(|c| c.root_renders),
        }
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
            });
        });
        self.sse_refresh_task = Some(task);
    }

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
                    BridgeEvent::Hydrated { status, meta } => {
                        telemetry_ev.update(cx, |tel, cx| {
                            tel.apply_status(status);
                            cx.notify();
                        });
                        nav_ev.update(cx, |nav, cx| {
                            nav.apply_meta(meta);
                            cx.notify();
                        });
                        let _ = this.update(cx, |shell, cx| {
                            shell.trigger_catalog_reload(false, true, cx);
                        });
                    }
                    BridgeEvent::CatalogSignal(sse) => {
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
        cx.spawn(async move |_this, cx| {
            while let Some(gpu) = gpu_rx.recv_latest().await {
                telemetry_gpu.update(cx, |tel, cx| {
                    tel.apply_gpu_telemetry(gpu);
                    cx.notify();
                });
            }
        })
        .detach();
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
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.nav.update(cx, |nav, cx| {
            nav.capture_drawer_open = !nav.capture_drawer_open;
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

    fn on_dismiss_overlay(
        &mut self,
        _: &DismissOverlay,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.gpu_pill.update(cx, GpuPillView::dismiss_popover) {
            return;
        }
        self.nav.update(cx, |nav, cx| {
            if nav.capture_drawer_open {
                nav.capture_drawer_open = false;
                cx.notify();
            } else if nav.inspector_open {
                nav.inspector_open = false;
                cx.notify();
            }
        });
    }

    fn on_grid_up(&mut self, _: &GridUp, _window: &mut Window, cx: &mut Context<Self>) {
        self.grid
            .update(cx, |g, cx| g.navigate_selection(0, -1, cx));
    }

    fn on_grid_down(&mut self, _: &GridDown, _window: &mut Window, cx: &mut Context<Self>) {
        self.grid.update(cx, |g, cx| g.navigate_selection(0, 1, cx));
    }

    fn on_grid_left(&mut self, _: &GridLeft, _window: &mut Window, cx: &mut Context<Self>) {
        self.grid
            .update(cx, |g, cx| g.navigate_selection(-1, 0, cx));
    }

    fn on_grid_right(&mut self, _: &GridRight, _window: &mut Window, cx: &mut Context<Self>) {
        self.grid.update(cx, |g, cx| g.navigate_selection(1, 0, cx));
    }
}

impl Render for CasierShell {
    #[allow(clippy::too_many_lines)]
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let t = self.theme;
        let nav = self.nav.read(cx);
        let inspector_open = nav.inspector_open;
        let capture_open = nav.capture_drawer_open;

        div()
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
            .on_action(cx.listener(Self::on_toggle_inspector))
            .on_action(cx.listener(Self::on_dismiss_overlay))
            .on_action(cx.listener(Self::on_grid_up))
            .on_action(cx.listener(Self::on_grid_down))
            .on_action(cx.listener(Self::on_grid_left))
            .on_action(cx.listener(Self::on_grid_right))
            .child(self.topbar.clone())
            // Optional compact Capture drawer sheet (Ctrl+N)
            .when(capture_open, |el| {
                el.child(
                    div()
                        .flex()
                        .flex_row()
                        .items_center()
                        .justify_between()
                        .px(px(14.0))
                        .py(px(8.0))
                        .bg(t.elevated)
                        .border_b_1()
                        .border_color(t.brass)
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .child("CAPTURA RÁPIDA (Link / Nota / Compromisso .ics — formulário completo no Marco 9)")
                        .child(
                            div()
                                .id("capture-drawer-close")
                                .px(px(6.0))
                                .py(px(2.0))
                                .bg(t.card)
                                .border_1()
                                .border_color(t.border_hairline)
                                .rounded(Theme::radius_control())
                                .text_color(t.text_secondary)
                                .hover(|s| s.bg(t.hover))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.nav.update(cx, |n, cx| {
                                        n.capture_drawer_open = false;
                                        cx.notify();
                                    });
                                }))
                                .child("Esc"),
                        ),
                )
            })
            // Main 3-zone body: Sidebar and real GridView use `.cached(StyleRefinement)` so GPUI
            // reuses their prepaint/paint subtrees with 0 `render()` or Taffy layout calls
            // when sibling views (GpuPillView / StatusBarView) repaint on NVML SSE ticks.
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_row()
                    .child(
                        self.sidebar.clone().cached(
                            StyleRefinement::default()
                                .w(px(layout::RAIL_WIDTH))
                                .h_full(),
                        ),
                    )
                    .child(
                        self.grid
                            .clone()
                            .cached(StyleRefinement::default().flex_1().h_full()),
                    )
                    .when(inspector_open, |el| {
                        el.child(
                            div()
                                .w(px(layout::INSPECTOR_WIDTH))
                                .h_full()
                                .p(px(14.0))
                                .bg(t.rail)
                                .border_l_1()
                                .border_color(t.border_hairline)
                                .flex()
                                .flex_col()
                                .gap(px(8.0))
                                .child(
                                    div()
                                        .font_family(FONT_MONO)
                                        .text_size(px(font_size::XS))
                                        .font_weight(gpui::FontWeight::SEMIBOLD)
                                        .text_color(t.text_secondary)
                                        .child("INSPETOR (COLAPSÁVEL · I / ESC)"),
                                )
                                .child(
                                    div()
                                        .text_size(px(font_size::SM))
                                        .text_color(t.text_muted)
                                        .child("Ações diretas, proveniência, análise VLM e histórico do ledger entram no Marco 9."),
                                ),
                        )
                    }),
            )
            .child(self.statusbar.clone())
    }
}

#[cfg(test)]
mod tests {
    use casier_protocol::{
        FileEntry, GpuState, GpuTelemetry, Item, ItemKind, ItemStatus, ItemSummary,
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
                    metadata_json: serde_json::json!({}),
                    created_at: 1_700_000_001,
                    updated_at: 1_700_000_001,
                },
                file: None,
                tags: vec!["dev".to_owned(), "video-code".to_owned()],
                sidecar_exts: Vec::new(),
            },
        ]
    }

    #[gpui::test]
    async fn hundred_gpu_telemetry_ticks_cause_zero_real_grid_or_sidebar_rerenders(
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

        // Populate real media + typographic items into CatalogEntity so real GridView renders cards.
        let catalog = shell.read_with(&cx, |s, _| s.catalog());
        catalog.update(&mut cx, |cat, cx| {
            let req_gen = cat.bump_generation();
            cat.apply_list_result(
                req_gen,
                false,
                Ok(ListItemsResponse {
                    items: sample_entries(),
                    next_cursor: None,
                }),
                false,
            );
            cx.notify();
        });
        cx.run_until_parked();

        let grid_before = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_before = counters.sidebar_renders.load(Ordering::SeqCst);
        let pill_before = counters.gpu_pill_renders.load(Ordering::SeqCst);
        let bar_before = counters.statusbar_renders.load(Ordering::SeqCst);

        assert!(grid_before >= 1, "real GridView must have painted cards");
        assert!(sidebar_before >= 1, "SidebarView must have painted");

        let telemetry = shell.read_with(&cx, |s, _| s.telemetry());
        let nav = shell.read_with(&cx, |s, _| s.nav());

        // Deliver 100 consecutive GpuStateChanged ticks against the REAL GridView!
        for tick in 1..=100_u32 {
            let state = if tick % 2 == 0 {
                GpuState::ModelLoaded
            } else {
                GpuState::Idle
            };
            telemetry.update(&mut cx, |tel, cx| {
                tel.apply_gpu_telemetry(sample_gpu(7000 + tick, state));
                cx.notify();
            });
            cx.run_until_parked();
        }

        let grid_after = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_after = counters.sidebar_renders.load(Ordering::SeqCst);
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

        // Sanity check: changing NavEntity MUST invalidate cached SidebarView and real GridView.
        nav.update(&mut cx, |n, cx| {
            n.select(NavDestination::Flow(casier_protocol::ListView::Inbox));
            cx.notify();
        });
        cx.run_until_parked();
        assert!(
            counters.grid_renders.load(Ordering::SeqCst) > grid_after,
            "real GridView cache must invalidate on NavEntity update"
        );
        assert!(
            counters.sidebar_renders.load(Ordering::SeqCst) > sidebar_after,
            "SidebarView cache must invalidate on NavEntity update"
        );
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
}
