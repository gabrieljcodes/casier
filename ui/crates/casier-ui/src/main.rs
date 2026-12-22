//! `casier-ui` — Native GPUI desktop thin client for `casierd`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use casier_ui::fonts::register_runtime_fonts;
use casier_ui::single_instance::{
    BindError, InstanceCommand, bind_single_instance, default_ui_socket_path,
    try_handoff_to_running,
};
use casier_ui::views::{CasierShell, register_shell_keybindings};
use clap::Parser;
use gpui::{
    App, AppContext, Bounds, QuitMode, Size, TitlebarOptions, WindowBounds, WindowHandle,
    WindowOptions, px,
};

/// Command-line flags for `casier-ui`.
#[derive(Debug, Parser)]
#[command(name = "casier-ui", version, about = "Native GPUI desktop client for casier")]
struct Args {
    /// Override `casierd` Unix Domain Socket path.
    #[arg(long)]
    socket: Option<PathBuf>,

    /// Override `casier-ui` single-instance control socket path.
    #[arg(long)]
    ui_socket: Option<PathBuf>,

    /// Focus existing instance and inspect an item by UUID or filesystem path.
    #[arg(long)]
    item: Option<String>,

    /// Optional automated Wayland/Vulkan smoke test timeout in milliseconds before clean quit.
    #[arg(long, hide = true)]
    smoke_exit_ms: Option<u64>,
}

fn main() -> ExitCode {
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
    let ui_socket_path = args.ui_socket.unwrap_or_else(default_ui_socket_path);
    let initial_cmd = args
        .item
        .as_ref()
        .map_or(InstanceCommand::Focus, |target| {
            InstanceCommand::InspectItem(target.clone())
        });

    // Pre-Vulkan single-instance probe: hand off to live primary instance with 0 MiB VRAM.
    match try_handoff_to_running(&ui_socket_path, &initial_cmd) {
        Ok(true) => {
            tracing::info!(
                ui_socket = %ui_socket_path.display(),
                cmd = ?initial_cmd,
                "handed off command to existing casier-ui instance before Vulkan init"
            );
            return ExitCode::SUCCESS;
        }
        Ok(false) => {}
        Err(err) => {
            tracing::warn!(
                error = %err,
                ui_socket = %ui_socket_path.display(),
                "single-instance handoff probe failed; attempting primary bind"
            );
        }
    }

    let (single_instance_guard, ipc_rx) = match bind_single_instance(&ui_socket_path) {
        Ok(pair) => (Some(pair.0), Some(pair.1)),
        Err(BindError::AlreadyRunning) => {
            if try_handoff_to_running(&ui_socket_path, &initial_cmd).unwrap_or(false) {
                return ExitCode::SUCCESS;
            }
            tracing::error!(
                ui_socket = %ui_socket_path.display(),
                "another casier-ui instance is running and did not accept handoff"
            );
            return ExitCode::FAILURE;
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                ui_socket = %ui_socket_path.display(),
                "continuing without single-instance control socket"
            );
            (None, None)
        }
    };

    run_gpui_app(socket_path, args.item, ipc_rx, args.smoke_exit_ms);
    drop(single_instance_guard);
    ExitCode::SUCCESS
}

fn run_gpui_app(
    socket_path: PathBuf,
    startup_item: Option<String>,
    ipc_rx: Option<async_channel::Receiver<InstanceCommand>>,
    smoke_exit_ms: Option<u64>,
) {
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
                // Exact parity with `casier.desktop` (`StartupWMClass=casier`, `Icon=casier`).
                app_id: Some("casier".to_owned()),
                ..WindowOptions::default()
            };

            let sock = socket_path.clone();
            let window_task = cx.open_window(options, move |window, cx| {
                cx.new(|cx| CasierShell::new_live(sock, window, cx))
            });

            cx.spawn(async move |cx| {
                let Ok(win) = window_task.await else {
                    tracing::error!("failed to open casier-ui main window");
                    return;
                };

                if let Some(target) = startup_item {
                    cx.update(|app| {
                        let _ = win.update(app, |shell, window, cx| {
                            shell.handle_instance_command(
                                InstanceCommand::InspectItem(target),
                                window,
                                cx,
                            );
                        });
                    });
                }

                if let Some(rx) = ipc_rx {
                    let win_ipc = win;
                    cx.spawn(async move |cx| {
                        while let Ok(cmd) = rx.recv().await {
                            cx.update(|app| {
                                let _ = win_ipc.update(app, |shell, window, cx| {
                                    shell.handle_instance_command(cmd, window, cx);
                                });
                            });
                        }
                    })
                    .detach();
                }

                if let Some(ms) = smoke_exit_ms {
                    run_smoke_exit(win, ms, cx).await;
                }
            })
            .detach();
            cx.activate(true);
        });
}

async fn run_smoke_exit(win: WindowHandle<CasierShell>, ms: u64, cx: &mut gpui::AsyncApp) {
    cx.background_executor()
        .timer(Duration::from_millis(ms))
        .await;
    cx.update(|app| {
        let _ = win.update(app, |shell, window, cx| {
            let entries = shell.catalog().read(cx).entries.len();
            let thumbs_before = shell.thumbs().read(cx).ready_len();
            let conn = shell.telemetry().read(cx).connection.clone();
            let insp_open = shell.nav().read(cx).inspector_open;
            let insp_id = shell.inspector_state().read(cx).requested_id;
            let thumbs_entity = shell.thumbs();
            thumbs_entity.update(cx, |cache, cx| cache.clear_all(Some(window), cx));
            let thumbs_after = thumbs_entity.read(cx).ready_len();
            tracing::info!(
                smoke_exit_ms = ms,
                entries_loaded = entries,
                thumbs_cached = thumbs_before,
                thumbs_after_clear = thumbs_after,
                inspector_open = insp_open,
                inspector_id = ?insp_id,
                connection = ?conn,
                "Wayland/Vulkan live smoke test passed; quitting cleanly"
            );
        });
        app.quit();
    });
}
