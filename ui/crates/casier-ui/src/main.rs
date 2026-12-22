//! `casier-ui` — Native GPUI desktop thin client for `casierd` (Marco 6 spike & foundation).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use casier_client::CasierClient;
use casier_ui::fonts::register_runtime_fonts;
use casier_ui::theme::{
    BRAND_ACCENT_COL, BRAND_ACCENT_ROW, BRAND_GRID_COLS, BRAND_GRID_ROWS, FONT_MONO, FONT_SANS,
    Theme, font_size, layout, tabular_nums,
};
use clap::Parser;
use gpui::{
    App, AppContext, Bounds, Context, QuitMode, Render, RenderImage, Size, TitlebarOptions,
    Window, WindowBounds, WindowOptions, div, prelude::*, px,
};

/// Command-line flags for `casier-ui`.
#[derive(Debug, Parser)]
#[command(name = "casier-ui", version, about = "Native GPUI desktop client for casier")]
struct Args {
    /// Override `casierd` Unix Domain Socket path.
    #[arg(long)]
    socket: Option<PathBuf>,

    /// Focus existing instance and inspect an item by UUID or filesystem path (wired in M10).
    #[arg(long)]
    item: Option<String>,

    /// Optional automated Wayland/Vulkan smoke test timeout in milliseconds before clean quit.
    #[arg(long, hide = true)]
    smoke_exit_ms: Option<u64>,
}

struct SpikeShell {
    theme: Theme,
    fonts_loaded: usize,
    socket_display: String,
    daemon_probe: String,
    drop_image_verified: bool,
}

impl SpikeShell {
    fn new(fonts_loaded: usize, socket_display: String, daemon_probe: String) -> Self {
        Self {
            theme: Theme::archival_dark(),
            fonts_loaded,
            socket_display,
            daemon_probe,
            drop_image_verified: false,
        }
    }

    /// Smoke-verifies explicit `App::drop_image` eviction in GPUI 0.3.0.
    fn verify_drop_image_api(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.drop_image_verified {
            return;
        }
        // Empty frame set verifies the exact `cx.drop_image(Arc<RenderImage>, Option<&mut Window>)`
        // contract at compile & runtime without allocating GPU memory unnecessarily.
        let dummy = Arc::new(RenderImage::new(Vec::new()));
        cx.drop_image(dummy, Some(window));
        self.drop_image_verified = true;
    }

    fn render_brand_mark(&self) -> impl IntoElement {
        let mut grid = div()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .p(px(3.0))
            .bg(self.theme.canvas)
            .border_1()
            .border_color(self.theme.border_hairline)
            .rounded(Theme::radius_control());

        for row in 1..=BRAND_GRID_ROWS {
            let mut row_el = div().flex().flex_row().gap(px(2.0));
            for col in 1..=BRAND_GRID_COLS {
                let is_accent = row == BRAND_ACCENT_ROW && col == BRAND_ACCENT_COL;
                let fill = if is_accent {
                    self.theme.brass
                } else {
                    self.theme.card
                };
                let border = if is_accent {
                    self.theme.brass
                } else {
                    self.theme.border_hairline
                };
                row_el = row_el.child(
                    div()
                        .w(px(5.0))
                        .h(px(5.0))
                        .bg(fill)
                        .border_1()
                        .border_color(border),
                );
            }
            grid = grid.child(row_el);
        }
        grid
    }
    fn render_topbar(&self) -> impl IntoElement {
        let t = self.theme;
        div()
            .flex()
            .flex_row()
            .items_center()
            .justify_between()
            .h(px(layout::TOPBAR_HEIGHT))
            .px(px(14.0))
            .bg(t.chrome)
            .border_b_1()
            .border_color(t.border_hairline)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(10.0))
                    .child(self.render_brand_mark())
                    .child(
                        div()
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::MD))
                            .child("casier"),
                    )
                    .child(
                        div()
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.text_muted)
                            .child("v0.1.0 · gpui 0.3 · M6 spike"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .gap(px(8.0))
                    .child(
                        div()
                            .px(px(8.0))
                            .py(px(4.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_control())
                            .font_family(FONT_MONO)
                            .text_size(px(font_size::XS))
                            .text_color(t.status_ok)
                            .font_features(tabular_nums())
                            .child(format!(
                                "FONTS: {} · DROP_IMG: {}",
                                self.fonts_loaded,
                                if self.drop_image_verified { "OK" } else { "..." }
                            )),
                    )
                    .child(
                        div()
                            .px(px(10.0))
                            .py(px(5.0))
                            .bg(t.brass)
                            .text_color(t.text_inverse)
                            .rounded(Theme::radius_control())
                            .font_weight(gpui::FontWeight::SEMIBOLD)
                            .text_size(px(font_size::SM))
                            .child("Capturar"),
                    ),
            )
    }
}

impl Render for SpikeShell {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.verify_drop_image_api(window, cx);
        let t = self.theme;

        div()
            .flex()
            .flex_col()
            .size_full()
            .bg(t.canvas)
            .text_color(t.text_primary)
            .font_family(FONT_SANS)
            .text_size(px(font_size::BASE))
            .child(self.render_topbar())
            // Body
            .child(
                div()
                    .flex_1()
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        div()
                            .w(px(520.0))
                            .p(px(20.0))
                            .bg(t.card)
                            .border_1()
                            .border_color(t.border_hairline)
                            .rounded(Theme::radius_panel())
                            .flex()
                            .flex_col()
                            .gap(px(10.0))
                            .child(
                                div()
                                    .text_size(px(font_size::LG))
                                    .font_weight(gpui::FontWeight::SEMIBOLD)
                                    .child("Swiss Brutalism + Archival Brass · M6 Foundation"),
                            )
                            .child(
                                div()
                                    .text_color(t.text_secondary)
                                    .child("GPUI 0.3.0 / Wayland / wgpu Vulkan bootstrap verified."),
                            )
                            .child(
                                div()
                                    .font_family(FONT_MONO)
                                    .text_size(px(font_size::SM))
                                    .text_color(t.text_muted)
                                    .font_features(tabular_nums())
                                    .child(format!(
                                        "UDS: {} · {}",
                                        self.socket_display, self.daemon_probe
                                    )),
                            ),
                    ),
            )
            // Footer (24px)
            .child(
                div()
                    .flex()
                    .flex_row()
                    .items_center()
                    .justify_between()
                    .h(px(layout::STATUSBAR_HEIGHT))
                    .px(px(12.0))
                    .bg(t.chrome)
                    .border_t_1()
                    .border_color(t.border_hairline)
                    .font_family(FONT_MONO)
                    .text_size(px(font_size::XS))
                    .text_color(t.text_muted)
                    .font_features(tabular_nums())
                    .child("casierd · thin client · zero sqlite/onnx/nvml")
                    .child("M6 foundation ready"),
            )
    }
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let args = Args::parse();
    let socket_path = args
        .socket
        .unwrap_or_else(casier_protocol::default_uds_path);
    let socket_display = socket_path.display().to_string();

    if let Some(ref inspect_target) = args.item {
        tracing::info!(target = %inspect_target, "single-instance --item argument recorded (IPC wired in M10)");
    }

    // One-shot non-blocking UDS probe on a short-lived Tokio runtime verifying thin-client transport.
    let daemon_probe = probe_daemon_once(&socket_path);
    tracing::info!(socket = %socket_display, status = %daemon_probe, "initial casierd UDS probe");

    let smoke_exit_ms = args.smoke_exit_ms;
    gpui_platform::application()
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(move |cx: &mut App| {
            let font_report = register_runtime_fonts(cx);
            tracing::info!(
                files_loaded = font_report.files_loaded,
                dirs = ?font_report.scanned_dirs,
                "runtime font loader finished"
            );

            let bounds = Bounds::centered(None, Size::new(px(1180.0), px(760.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("casier".into()),
                    ..TitlebarOptions::default()
                }),
                app_id: Some("casier-ui".to_owned()),
                ..WindowOptions::default()
            };

            let socket_for_view = socket_display.clone();
            let probe_for_view = daemon_probe.clone();
            cx.open_window(options, move |_window, cx| {
                cx.new(|_cx| {
                    SpikeShell::new(font_report.files_loaded, socket_for_view, probe_for_view)
                })
            })
            .detach_and_log_err(cx);
            cx.activate(true);

            if let Some(ms) = smoke_exit_ms {
                cx.spawn(async move |cx| {
                    cx.background_executor()
                        .timer(Duration::from_millis(ms))
                        .await;
                    tracing::info!(smoke_exit_ms = ms, "M6 Wayland/Vulkan smoke test passed; quitting");
                    cx.update(|app| app.quit());
                })
                .detach();
            }
        });
}

fn probe_daemon_once(socket_path: &std::path::Path) -> String {
    let Ok(rt) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        return "tokio-init-error".to_owned();
    };
    let client = CasierClient::new(socket_path);
    rt.block_on(async move {
        match tokio::time::timeout(Duration::from_millis(300), client.status()).await {
            Ok(Ok(st)) => format!("casierd v{} ({} items)", st.version, st.total_items),
            Ok(Err(_)) | Err(_) => "offline (waiting for casierd)".to_owned(),
        }
    })
}
