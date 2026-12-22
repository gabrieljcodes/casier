//! `casier-ui` — Native GPUI desktop thin client for `casierd`.

use std::path::PathBuf;
use std::time::Duration;

use casier_ui::fonts::register_runtime_fonts;
use casier_ui::views::{CasierShell, register_shell_keybindings};
use clap::Parser;
use gpui::{
    App, AppContext, Bounds, QuitMode, Size, TaskExt, TitlebarOptions, WindowBounds, WindowOptions,
    px,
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

    if let Some(ref inspect_target) = args.item {
        tracing::info!(
            target = %inspect_target,
            "single-instance --item argument recorded (IPC wired in M10)"
        );
    }

    let smoke_exit_ms = args.smoke_exit_ms;
    gpui_platform::application()
        .with_quit_mode(QuitMode::LastWindowClosed)
        .run(move |cx: &mut App| {
            register_shell_keybindings(cx);

            let font_report = register_runtime_fonts(cx);
            tracing::info!(
                files_loaded = font_report.files_loaded,
                dirs = ?font_report.scanned_dirs,
                "runtime font loader finished"
            );

            let bounds = Bounds::centered(None, Size::new(px(1240.0), px(780.0)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                titlebar: Some(TitlebarOptions {
                    title: Some("casier".into()),
                    ..TitlebarOptions::default()
                }),
                app_id: Some("casier-ui".to_owned()),
                ..WindowOptions::default()
            };

            let sock = socket_path.clone();
            cx.open_window(options, move |_window, cx| {
                cx.new(|cx| CasierShell::new_live(sock, cx))
            })
            .detach_and_log_err(cx);
            cx.activate(true);

            if let Some(ms) = smoke_exit_ms {
                cx.spawn(async move |cx| {
                    cx.background_executor()
                        .timer(Duration::from_millis(ms))
                        .await;
                    tracing::info!(
                        smoke_exit_ms = ms,
                        "M7 Wayland/Vulkan shell smoke test passed; quitting"
                    );
                    cx.update(|app| app.quit());
                })
                .detach();
            }
        });
}
