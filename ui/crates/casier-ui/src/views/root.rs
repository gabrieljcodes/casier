//! Root shell composing Topbar, Sidebar, Central Viewport, Collapsible Inspector, and `StatusBar`.
//!
//! **Render-isolation invariant:** [`CasierShell`] NEVER observes [`TelemetryEntity`].
//! All live `GpuStateChanged` updates route directly into [`TelemetryEntity`], repainting
//! strictly [`GpuPillView`] and [`StatusBarView`] with **0** re-renders of the root shell,
//! sidebar, or central grid.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gpui::{
    App, Context, Entity, FocusHandle, Focusable, KeyBinding, StyleRefinement, Subscription,
    Window, actions, div, prelude::*, px,
};

use crate::bridge::{BridgeEvent, BridgeReceivers, DaemonBridge};
use crate::components::{GpuPillView, TextInput, TextInputEvent, register_text_input_keybindings};
use crate::state::{NavEntity, TelemetryEntity};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, layout};
use crate::views::{GridPlaceholderView, SidebarView, StatusBarView, TopbarView};

const SHELL_KEY_CONTEXT: &str = "CasierShell";

actions!(
    casier_shell,
    [FocusSearch, ToggleCapture, ToggleInspector, DismissOverlay]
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
    search_input: Entity<TextInput>,
    gpu_pill: Entity<GpuPillView>,
    topbar: Entity<TopbarView>,
    sidebar: Entity<SidebarView>,
    grid: Entity<GridPlaceholderView>,
    statusbar: Entity<StatusBarView>,
    _bridge: Option<Arc<DaemonBridge>>,
    _subs: Vec<Subscription>,
    render_counter: Option<Arc<AtomicUsize>>,
}

impl Focusable for CasierShell {
    fn focus_handle(&self, _cx: &App) -> FocusHandle {
        self.focus_handle.clone()
    }
}

impl CasierShell {
    /// Constructs a live [`CasierShell`] connected to `casierd` over `socket_path`.
    pub fn new_live(socket_path: PathBuf, cx: &mut Context<Self>) -> Self {
        let (bridge, receivers) = DaemonBridge::start(&socket_path);
        let bridge = Arc::new(bridge);
        let mut shell = Self::build_internal(socket_path, Some(bridge), None, cx);
        shell.spawn_bridge_consumers(receivers, cx);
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

    fn build_internal(
        socket_path: PathBuf,
        bridge: Option<Arc<DaemonBridge>>,
        counters: Option<ShellCounters>,
        cx: &mut Context<Self>,
    ) -> Self {
        let telemetry = cx.new(|_| TelemetryEntity::new(socket_path));
        let nav = cx.new(|_| NavEntity::default());
        let search_input = cx.new(|cx| TextInput::new("Buscar visual, texto ou links... (Ctrl+K)", cx));

        let gpu_pill = cx.new(|cx| {
            let mut pill = GpuPillView::new(telemetry.clone(), bridge.clone(), cx);
            if let Some(ref c) = counters {
                pill = pill.with_render_counter(c.gpu_pill_renders.clone());
            }
            pill
        });
        let topbar = cx.new(|cx| {
            TopbarView::new(nav.clone(), search_input.clone(), gpu_pill.clone(), cx)
        });
        let sidebar = cx.new(|cx| {
            let mut sb = SidebarView::new(nav.clone(), cx);
            if let Some(ref c) = counters {
                sb = sb.with_render_counter(c.sidebar_renders.clone());
            }
            sb
        });
        let grid = cx.new(|cx| {
            let mut g = GridPlaceholderView::new(nav.clone(), cx);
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
        // Root observes ONLY nav structural toggles (inspector/capture drawer), NEVER telemetry!
        let mut last_inspector = false;
        let mut last_capture = false;
        subs.push(cx.observe(&nav, move |_this, nav_entity, cx| {
            let state = nav_entity.read(cx);
            if state.inspector_open != last_inspector
                || state.capture_drawer_open != last_capture
            {
                last_inspector = state.inspector_open;
                last_capture = state.capture_drawer_open;
                cx.notify();
            }
        }));

        // Wire TextInput events into NavEntity + Escape delegation that preserves focus safely.
        subs.push(cx.subscribe(
            &search_input,
            |this, _input, event: &TextInputEvent, cx| match event {
                TextInputEvent::Changed(query) | TextInputEvent::Submitted(query) => {
                    let q = query.clone();
                    this.nav.update(cx, |nav, cx| {
                        nav.search_query = q;
                        cx.notify();
                    });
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
            search_input,
            gpu_pill,
            topbar,
            sidebar,
            grid,
            statusbar,
            _bridge: bridge,
            _subs: subs,
            render_counter: counters.map(|c| c.root_renders),
        }
    }

    fn spawn_bridge_consumers(&mut self, receivers: BridgeReceivers, cx: &mut Context<Self>) {
        let telemetry_ev = self.telemetry.clone();
        let nav_ev = self.nav.clone();
        let events_rx = receivers.events;
        cx.spawn(async move |_this, cx| {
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
                    }
                    BridgeEvent::CatalogSignal(_sse) => {
                        // Consumed by M8 CatalogEntity refresh coalescer.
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

    /// Exposes the isolated [`TelemetryEntity`] handle (used in tests and M8/M9).
    #[must_use]
    pub fn telemetry(&self) -> Entity<TelemetryEntity> {
        self.telemetry.clone()
    }

    /// Exposes the [`NavEntity`] handle.
    #[must_use]
    pub fn nav(&self) -> Entity<NavEntity> {
        self.nav.clone()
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
            // Main 3-zone body: Sidebar and Grid use `.cached(StyleRefinement)` so GPUI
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
                                        .child("Selecione um item na grade para ver proveniência, análise VLM e histórico do ledger."),
                                ),
                        )
                    }),
            )
            .child(self.statusbar.clone())
    }
}

#[cfg(test)]
mod tests {
    use casier_protocol::{GpuState, GpuTelemetry};
    use gpui::{TestAppContext, VisualTestContext};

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

    #[gpui::test]
    async fn hundred_gpu_telemetry_ticks_cause_zero_root_grid_or_sidebar_rerenders(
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

        // Ensure initial paint completed and cached subtrees are populated.
        cx.run_until_parked();

        let grid_before = counters.grid_renders.load(Ordering::SeqCst);
        let sidebar_before = counters.sidebar_renders.load(Ordering::SeqCst);
        let pill_before = counters.gpu_pill_renders.load(Ordering::SeqCst);
        let bar_before = counters.statusbar_renders.load(Ordering::SeqCst);

        assert!(grid_before >= 1, "grid must have painted at least once");
        assert!(sidebar_before >= 1, "sidebar must have painted at least once");

        let telemetry = shell.read_with(&cx, |s, _| s.telemetry());
        let nav = shell.read_with(&cx, |s, _| s.nav());

        // Deliver 100 consecutive GpuStateChanged updates; GPUI draws dirty frames on each
        // notify() without setting `window.refreshing`, exercising real `.cached()` subtree reuse.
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
            "100 GpuStateChanged events must trigger 0 GridView re-renders"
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

        // Sanity check: changing NavEntity MUST invalidate cached SidebarView and GridView.
        nav.update(&mut cx, |n, cx| {
            n.select(crate::state::NavDestination::Flow(
                casier_protocol::ListView::Inbox,
            ));
            cx.notify();
        });
        cx.run_until_parked();
        assert_eq!(
            counters.grid_renders.load(Ordering::SeqCst) - grid_after,
            1,
            "GridView cache must invalidate on NavEntity update"
        );
        assert_eq!(
            counters.sidebar_renders.load(Ordering::SeqCst) - sidebar_after,
            1,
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

        // 1. Focus Omni-Search TextInput.
        search_input.update_in(&mut cx, |inp, window, cx| inp.focus(window, cx));
        cx.refresh().unwrap();
        let input_focus = search_input.read_with(&cx, gpui::Focusable::focus_handle);
        let is_focused_before = cx.update(|window, _| input_focus.is_focused(window));
        assert!(is_focused_before, "TextInput must be focused");

        // 2. Open GpuPopover and trigger Drain while offline -> inline error, no crash/hang.
        gpu_pill.update(&mut cx, |pill, cx| {
            pill.toggle_popover(cx);
            assert!(pill.is_popover_open());
            pill.trigger_gpu_action(GpuControlAction::Drain, cx);
        });
        cx.refresh().unwrap();

        let feedback = telemetry.read_with(&cx, |tel, _| tel.gpu_action_feedback.clone());
        assert!(
            matches!(feedback, Some(Err(ref msg)) if msg.contains("offline")),
            "expected inline offline error feedback, got {feedback:?}"
        );
        assert!(
            telemetry
                .read_with(&cx, |tel, _| tel.gpu_action_in_flight)
                .is_none(),
            "in_flight lock must be cleared after offline error"
        );

        // 3. Dispatch Escape while TextInput is focused -> closes GpuPopover WITHOUT losing TextInput focus!
        cx.update(|window, app| {
            input_focus.dispatch_action(&crate::components::text_input::Escape, window, app);
        });
        cx.refresh().unwrap();

        assert!(
            !gpu_pill.read_with(&cx, |pill, _| pill.is_popover_open()),
            "Escape must dismiss open GpuPopover"
        );
        let is_focused_after = cx.update(|window, _| input_focus.is_focused(window));
        assert!(
            is_focused_after,
            "Dismissing GpuPopover via Escape must NOT corrupt TextInput focus"
        );
    }
}
