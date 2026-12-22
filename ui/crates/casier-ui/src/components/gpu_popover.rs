//! Isolated topbar NVML status pill and floating GPU control popover (`Drain` / `Evict`).
//!
//! `GpuPillView` observes **only** [`TelemetryEntity`], so live `GpuStateChanged` ticks every
//! 2–3s repaint only this compact pill (and popover when open) — never the root shell or grid.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use casier_protocol::GpuState;
use gpui::{
    Anchor, Context, Entity, Subscription, Window, anchored, deferred, div, prelude::*, px,
};

use crate::bridge::DaemonBridge;
use crate::state::{GpuControlAction, TelemetryEntity};
use crate::theme::{FONT_MONO, FONT_SANS, Theme, font_size, tabular_nums};

/// Topbar NVML status pill + floating `GpuPopover` anchored below it.
pub struct GpuPillView {
    telemetry: Entity<TelemetryEntity>,
    bridge: Option<Arc<DaemonBridge>>,
    popover_open: bool,
    theme: Theme,
    _subscription: Subscription,
    /// Optional render counter used by headless isolation tests.
    render_counter: Option<Arc<AtomicUsize>>,
}

impl GpuPillView {
    /// Creates a new [`GpuPillView`] observing `telemetry`.
    pub fn new(
        telemetry: Entity<TelemetryEntity>,
        bridge: Option<Arc<DaemonBridge>>,
        cx: &mut Context<Self>,
    ) -> Self {
        let subscription = cx.observe(&telemetry, |_this, _entity, cx| {
            cx.notify();
        });
        Self {
            telemetry,
            bridge,
            popover_open: false,
            theme: Theme::archival_dark(),
            _subscription: subscription,
            render_counter: None,
        }
    }

    /// Attaches an external render counter for headless render-isolation tests.
    #[must_use]
    pub fn with_render_counter(mut self, counter: Arc<AtomicUsize>) -> Self {
        self.render_counter = Some(counter);
        self
    }

    /// Returns whether the GPU control popover is currently open.
    #[must_use]
    pub const fn is_popover_open(&self) -> bool {
        self.popover_open
    }

    /// Closes the GPU control popover without touching focus (e.g. on global `Escape`).
    ///
    /// Returns `true` if the popover was open and got dismissed.
    pub fn dismiss_popover(&mut self, cx: &mut Context<Self>) -> bool {
        if !self.popover_open {
            return false;
        }
        self.popover_open = false;
        cx.notify();
        true
    }

    /// Toggles the GPU control popover open/closed without altering text input focus.
    pub fn toggle_popover(&mut self, cx: &mut Context<Self>) {
        self.popover_open = !self.popover_open;
        cx.notify();
    }

    /// Triggers `POST /v1/gpu/drain` or `POST /v1/gpu/evict`, locking buttons while in-flight
    /// and showing inline error feedback when `casierd` is offline.
    pub fn trigger_gpu_action(&mut self, action: GpuControlAction, cx: &mut Context<Self>) {
        let already_in_flight = self.telemetry.read(cx).gpu_action_in_flight.is_some();
        if already_in_flight {
            return;
        }

        let is_connected = self.telemetry.read(cx).connection.is_connected();
        if !is_connected {
            self.telemetry.update(cx, |tel, cx| {
                tel.finish_gpu_action(Err(format!(
                    "casierd offline — {} indisponível",
                    action.label()
                )));
                cx.notify();
            });
            return;
        }

        let Some(ref bridge) = self.bridge else {
            self.telemetry.update(cx, |tel, cx| {
                tel.finish_gpu_action(Err("daemon bridge não inicializado".to_owned()));
                cx.notify();
            });
            return;
        };

        self.telemetry.update(cx, |tel, cx| {
            tel.begin_gpu_action(action);
            cx.notify();
        });

        let rx = match action {
            GpuControlAction::Drain => bridge.gpu_drain(),
            GpuControlAction::Evict => bridge.gpu_evict(),
        };
        let telemetry = self.telemetry.clone();

        cx.spawn(async move |_this, cx| {
            let outcome = match rx.recv().await {
                Ok(Ok(resp)) => Ok((resp.state, resp.message)),
                Ok(Err(err)) => Err(err),
                Err(_) => Err("conexão interrompida antes da resposta".to_owned()),
            };
            telemetry.update(cx, |tel, cx| {
                tel.finish_gpu_action(outcome);
                cx.notify();
            });
        })
        .detach();
    }

    fn status_dot_color(&self, tel: &TelemetryEntity) -> gpui::Hsla {
        let t = self.theme;
        if !tel.connection.is_connected() {
            return t.status_error;
        }
        let Some(ref gpu) = tel.gpu else {
            return t.text_muted;
        };
        match gpu.state {
            GpuState::Idle => t.status_ok,
            GpuState::ModelLoaded | GpuState::CoolingDown | GpuState::BusyExternal => t.status_busy,
            GpuState::Disabled => t.text_muted,
            GpuState::Unavailable => t.status_error,
        }
    }

    #[allow(clippy::too_many_lines)]
    fn render_popover(&self, tel: &TelemetryEntity, cx: &mut Context<Self>) -> impl IntoElement {
        let t = self.theme;
        let in_flight = tel.gpu_action_in_flight;
        let offline = !tel.connection.is_connected();
        let profile = tel
            .gpu
            .as_ref()
            .map_or("—", |g| g.active_profile.as_str());
        let device = tel
            .gpu
            .as_ref()
            .and_then(|g| g.device_name.as_deref())
            .unwrap_or("NVML indisponível");
        let loaded_model = tel
            .gpu
            .as_ref()
            .and_then(|g| g.loaded_model.as_deref())
            .unwrap_or("nenhum (0 MiB)");
        let blocked = tel
            .gpu
            .as_ref()
            .and_then(|g| g.blocked_by_process.as_deref());
        let preemptions = tel.gpu.as_ref().map_or(0, |g| g.preemptions);
        let util_str = tel
            .gpu
            .as_ref()
            .and_then(|g| g.util_avg_pct)
            .map_or_else(|| "—".to_owned(), |u| format!("{u:.0}%"));
        let cpu_label = tel.cpu_ai.map_or_else(
            || "CPU AI: aguardando".to_owned(),
            |c| {
                format!(
                    "SigLIP2: {} ({}v) · E5: {} ({}v)",
                    if c.visual_loaded { "on" } else { "idle" },
                    c.visual_vectors,
                    if c.text_loaded { "on" } else { "idle" },
                    c.text_vectors
                )
            },
        );

        let drain_disabled = in_flight.is_some();
        let evict_disabled = in_flight.is_some();

        div()
            .w(px(320.0))
            .mt(px(6.0))
            .p(px(12.0))
            .bg(t.elevated)
            .border_1()
            .border_color(t.border_strong)
            .rounded(Theme::radius_panel())
            .flex()
            .flex_col()
            .gap(px(10.0))
            .text_color(t.text_primary)
            .font_family(FONT_SANS)
            .text_size(px(font_size::SM))
            .on_mouse_down_out(cx.listener(|this, _, _, cx| {
                this.dismiss_popover(cx);
            }))
            // Header
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .pb(px(8.0))
                    .border_b_1()
                    .border_color(t.border_hairline)
                    .child(
                        div()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::SM))
                            .child("CONTROLE GPU & FILAS"),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child(format!("perfil: {profile}")),
                    ),
            )
            // Telemetry grid
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .font_features(tabular_nums())
                    .child(kv_row("GPU", device, &t))
                    .child(kv_row("VRAM", &tel.vram_summary(), &t))
                    .child(kv_row("Util. média", &util_str, &t))
                    .child(kv_row("Modelo VLM", loaded_model, &t))
                    .child(kv_row(
                        "Fila jobs",
                        &format!(
                            "Q:{} · R:{} · F:{} · Preemp:{}",
                            tel.queued_jobs, tel.running_jobs, tel.failed_jobs, preemptions
                        ),
                        &t,
                    ))
                    .when_some(blocked, |el, proc_name| {
                        el.child(
                            div()
                                .mt(px(2.0))
                                .px(px(6.0))
                                .py(px(3.0))
                                .bg(t.brass_subtle)
                                .border_1()
                                .border_color(t.brass)
                                .rounded(Theme::radius_control())
                                .text_color(t.brass)
                                .child(format!("Cedida para processo externo: {proc_name}")),
                        )
                    }),
            )
            // CPU AI summary
            .child(
                div()
                    .px(px(6.0))
                    .py(px(4.0))
                    .bg(t.card)
                    .border_1()
                    .border_color(t.border_hairline)
                    .rounded(Theme::radius_control())
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_secondary)
                    .font_features(tabular_nums())
                    .child(cpu_label),
            )
            // Action buttons (Drain / Evict)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .gap(px(8.0))
                    .child(
                        div()
                            .id("gpu-action-drain")
                            .flex_1()
                            .px(px(10.0))
                            .py(px(6.0))
                            .bg(if drain_disabled || offline {
                                t.rail
                            } else {
                                t.card
                            })
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_control())
                            .text_center()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(if drain_disabled || offline {
                                t.text_muted
                            } else {
                                t.text_primary
                            })
                            .when(!drain_disabled, |el| {
                                el.hover(|s| s.bg(t.hover).border_color(t.border_strong))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.trigger_gpu_action(GpuControlAction::Drain, cx);
                                    }))
                            })
                            .child(if in_flight == Some(GpuControlAction::Drain) {
                                "Drenando..."
                            } else {
                                "Drain fila"
                            }),
                    )
                    .child(
                        div()
                            .id("gpu-action-evict")
                            .flex_1()
                            .px(px(10.0))
                            .py(px(6.0))
                            .bg(if evict_disabled || offline {
                                t.rail
                            } else {
                                t.card
                            })
                            .border_1()
                            .border_color(if offline {
                                t.border_hairline
                            } else {
                                t.brass
                            })
                            .rounded(Theme::radius_control())
                            .text_center()
                            .font_weight(gpui::FontWeight::MEDIUM)
                            .text_color(if evict_disabled || offline {
                                t.text_muted
                            } else {
                                t.brass
                            })
                            .when(!evict_disabled, |el| {
                                el.hover(|s| s.bg(t.brass_subtle))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.trigger_gpu_action(GpuControlAction::Evict, cx);
                                    }))
                            })
                            .child(if in_flight == Some(GpuControlAction::Evict) {
                                "Liberando..."
                            } else {
                                "Evict VRAM"
                            }),
                    ),
            )
            // Inline feedback / offline error banner
            .when_some(tel.gpu_action_feedback.as_ref(), |el, feedback| {
                let (color, msg) = match feedback {
                    Ok(ok) => (t.status_ok, ok.clone()),
                    Err(err) => (t.status_error, err.clone()),
                };
                el.child(
                    div()
                        .px(px(6.0))
                        .py(px(4.0))
                        .bg(t.canvas)
                        .border_1()
                        .border_color(color)
                        .rounded(Theme::radius_control())
                        .font_family(FONT_MONO)
                        .text_size(px(font_size::XS))
                        .text_color(color)
                        .child(msg),
                )
            })
    }
}

fn kv_row(label: &str, value: &str, t: &Theme) -> impl IntoElement {
    div()
        .flex()
        .flex_row()
        .justify_between()
        .gap(px(8.0))
        .child(div().text_color(t.text_muted).child(label.to_owned()))
        .child(div().text_color(t.text_primary).child(value.to_owned()))
}

impl Render for GpuPillView {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(ref counter) = self.render_counter {
            counter.fetch_add(1, Ordering::SeqCst);
        }

        let tel = self.telemetry.read(cx).clone();
        let t = self.theme;
        let dot_color = self.status_dot_color(&tel);
        let pill_text = if tel.connection.is_connected() {
            format!(
                "{} · {} · Q:{}",
                tel.gpu_state_label(),
                tel.vram_summary(),
                tel.queued_jobs
            )
        } else {
            "casierd offline".to_owned()
        };

        div()
            .relative()
            .child(
                div()
                    .id("topbar-gpu-pill")
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(6.0))
                    .h(px(28.0))
                    .px(px(9.0))
                    .bg(if self.popover_open { t.hover } else { t.card })
                    .border_1()
                    .border_color(if self.popover_open {
                        t.border_strong
                    } else {
                        t.border_hairline
                    })
                    .rounded(Theme::radius_control())
                    .hover(|s| s.bg(t.hover).border_color(t.border_strong))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_popover(cx);
                    }))
                    .child(div().w(px(6.0)).h(px(6.0)).bg(dot_color))
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_secondary)
                            .font_features(tabular_nums())
                            .child(pill_text),
                    ),
            )
            .when(self.popover_open, |el| {
                el.child(
                    deferred(
                        anchored()
                            .anchor(Anchor::TopRight)
                            .snap_to_window_with_margin(px(8.0))
                            .child(self.render_popover(&tel, cx)),
                    )
                    .priority(10),
                )
            })
    }
}
