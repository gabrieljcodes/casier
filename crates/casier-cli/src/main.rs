//! `casier` CLI entrypoint talking to `casierd` over Unix Domain Socket.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use casier_cli::cli::{
    Cli, Command, ConfigCommand, FacesCommand, GpuCommand, ModelsCommand, SimilarArgs,
    ThunarCommand,
};
use casier_cli::client::{CasierClient, CliError};
use casier_cli::{
    build_inbox_request, config_cmd, format, resolve_ingest_path, select_reveal_path,
};
use casier_core::desktop::reveal::{FileRevealer, RevealOutcome, ZbusFileRevealer};
use casier_core::desktop::thunar::{
    default_uca_path, install_thunar_actions_with_ui, uninstall_thunar_actions,
};
use casier_core::doctor::{RealDoctorEnv, run_doctor};
use casier_core::models::{PullProgress, PullStatus, list_model_status, pull_models};
use casier_protocol::{
    ApiError, ErrorCode, IngestRequest, ItemStatus, ListItemsQuery, ModelStatusResponse,
    MoveRequest, RetriageRequest, SearchQuery, SimilarFileRequest, SimilarQuery, UndoRequest,
    expand_path,
};
use clap::Parser;
use http::StatusCode;
use serde::Serialize;
use uuid::Uuid;

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let json_output = cli.json;

    match run(cli).await {
        Ok(code) => code,
        Err(err) => {
            if json_output {
                let api_err = match &err {
                    CliError::Api { error, .. } => error.clone(),
                    other => ApiError {
                        code: ErrorCode::Internal,
                        message: other.to_string(),
                        details: None,
                    },
                };
                if let Ok(text) = serde_json::to_string(&api_err) {
                    eprintln!("{text}");
                } else {
                    eprintln!("error: {err}");
                }
            } else {
                eprintln!("error: {err}");
            }
            ExitCode::FAILURE
        }
    }
}

async fn run(cli: Cli) -> Result<ExitCode, CliError> {
    let config_path = config_cmd::resolve_config_path(cli.config.as_deref())?;

    if let Command::Config(config_args) = cli.command {
        run_config_command(&config_path, &config_args.command, cli.json)?;
        return Ok(ExitCode::SUCCESS);
    }

    let (config, _) = config_cmd::load_config_or_default(&config_path)?;
    match cli.command {
        Command::Models(models_args) => {
            run_models_command(&config, models_args.command, cli.json).await?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::Thunar(thunar_args) => {
            run_thunar_command(&thunar_args.command, cli.json)?;
            return Ok(ExitCode::SUCCESS);
        }
        Command::Doctor => {
            return run_doctor_command(&config, &config_path, cli.json).await;
        }
        _ => {}
    }

    let socket_path = config_cmd::resolve_socket_path(cli.socket.as_deref(), &config)?;
    let client = CasierClient::new(socket_path);
    run_client_command(&client, cli.command, cli.json).await?;
    Ok(ExitCode::SUCCESS)
}

#[allow(clippy::too_many_lines)]
async fn run_client_command(
    client: &CasierClient,
    command: Command,
    json_output: bool,
) -> Result<(), CliError> {
    match command {
        Command::Status => {
            let status = client.status().await?;
            emit(&status, json_output, format::format_status)
        }
        Command::Search(args) => {
            let query = SearchQuery {
                q: args.query,
                mode: args.mode.into(),
                kind: None,
                status: None,
                category_slug: args.category,
                tag: args.tag,
                limit: args.limit,
                cursor: None,
            };
            let resp = client.search(&query).await?;
            emit(&resp, json_output, format::format_search)
        }
        Command::Similar(args) => run_similar(client, args, json_output).await,
        Command::List(args) => {
            let query = ListItemsQuery {
                kind: args.kind.map(Into::into),
                status: args.status.map(Into::into),
                category: args.category,
                tag: args.tag,
                limit: args.limit,
                ..ListItemsQuery::default()
            };
            let resp = client.list_items(&query).await?;
            emit(&resp, json_output, format::format_item_list)
        }
        Command::Review(args) => run_review(client, args.limit, json_output).await,
        Command::Show { id } => {
            let detail = client.get_item(id).await?;
            emit(&detail, json_output, format::format_item_detail)
        }
        Command::Ingest(args) => {
            let path = resolve_ingest_path(&args.path)?;
            let req = IngestRequest {
                path,
                origin_url: None,
                referrer_url: None,
                suggested_filename: None,
                tags: Vec::new(),
                category_slug: None,
                now: args.now,
                dry_run: args.dry_run,
            };
            let resp = client.ingest(&req).await?;
            emit(&resp, json_output, format::format_ingest)
        }
        Command::Add(args) => {
            let req = build_inbox_request(&args);
            let resp = client.inbox_add(&req).await?;
            emit(&resp, json_output, format::format_inbox_response)
        }
        Command::DryRun => {
            let resp = client.dry_run().await?;
            emit(&resp, json_output, format::format_dry_run)
        }
        Command::Move(args) => {
            let req = MoveRequest {
                category_slug: args.category,
                new_filename: args.stem,
                reason: None,
            };
            let resp = client.move_item(args.id, &req).await?;
            emit(&resp, json_output, format::format_move)
        }
        Command::Pin { id } => {
            let resp = client.set_pin(id, true).await?;
            emit(&resp, json_output, format::format_pin)
        }
        Command::Unpin { id } => {
            let resp = client.set_pin(id, false).await?;
            emit(&resp, json_output, format::format_pin)
        }
        Command::Undo { target } => {
            let resp = execute_undo(client, &target).await?;
            emit(&resp, json_output, format::format_undo)
        }
        Command::WatchEvents => run_watch_events(client, json_output).await,
        Command::Gpu(gpu_args) => run_gpu_command(client, &gpu_args.command, json_output).await,
        Command::Retriage(args) => {
            let req = RetriageRequest {
                category: args.category,
                kind: args.kind,
                missing_summary: args.missing_summary,
                limit: args.limit,
            };
            let resp = client.retriage(&req).await?;
            emit(&resp, json_output, format::format_retriage)
        }
        Command::Transcribe { id } => {
            let item_id = Uuid::parse_str(id.trim()).map_err(|_| CliError::InvalidUuid {
                value: id.clone(),
            })?;
            let resp = client.transcribe_item(item_id).await?;
            emit(&resp, json_output, |r| {
                format!(
                    "transcribe item={}  job_id={}  enqueued={}  {}",
                    r.item_id, r.job_id, r.enqueued, r.message
                )
            })
        }
        Command::Faces(faces_args) => match faces_args.command {
            FacesCommand::Scan { limit } => {
                let resp = client
                    .scan_faces(&casier_protocol::FacesScanRequest { limit })
                    .await?;
                emit(&resp, json_output, |r| {
                    format!(
                        "faces scan enqueued={}  skipped_existing={}  skipped_illustrated={}  models_ready={}  {}",
                        r.enqueued,
                        r.skipped_existing,
                        r.skipped_illustrated,
                        r.models_ready,
                        r.message
                    )
                })
            }
        },
        Command::Reveal { target } => run_reveal(client, &target, json_output).await,
        Command::Config(_) | Command::Models(_) | Command::Thunar(_) | Command::Doctor => {
            unreachable!("handled above")
        }
    }
}

async fn run_reveal(
    client: &CasierClient,
    target: &str,
    json_output: bool,
) -> Result<(), CliError> {
    let path = if let Ok(id) = Uuid::parse_str(target) {
        let detail = client.get_item(id).await?;
        select_reveal_path(&detail).ok_or(CliError::NoRevealPath { id })?
    } else {
        PathBuf::from(resolve_ingest_path(&PathBuf::from(target))?)
    };

    let outcome = ZbusFileRevealer::new().reveal(&path).await?;
    if json_output {
        let payload = match outcome {
            RevealOutcome::Shown { path, uri } => serde_json::json!({
                "status": "shown",
                "path": path,
                "uri": uri,
            }),
            RevealOutcome::Unavailable { path, reason } => serde_json::json!({
                "status": "unavailable",
                "path": path,
                "reason": reason,
            }),
        };
        print_json(&payload)?;
    } else {
        println!("{}", format::format_reveal_outcome(&outcome));
    }
    Ok(())
}

fn run_thunar_command(command: &ThunarCommand, json_output: bool) -> Result<(), CliError> {
    let result = match command {
        ThunarCommand::InstallActions {
            uca_path,
            bin,
            with_ui,
            ui_bin,
            dry_run,
        } => {
            let resolved_uca = match uca_path {
                Some(path) => expand_path(path)?,
                None => default_uca_path(),
            };
            let resolved_bin = match bin {
                Some(path) => expand_path(path)?,
                None => std::env::current_exe().unwrap_or_else(|_| PathBuf::from("casier")),
            };
            let resolved_ui_bin = match ui_bin {
                Some(path) => Some(expand_path(path)?),
                None if *with_ui => {
                    let sibling = resolved_bin.with_file_name("casier-ui");
                    if sibling.is_file() {
                        Some(sibling)
                    } else {
                        Some(PathBuf::from("casier-ui"))
                    }
                }
                None => None,
            };
            install_thunar_actions_with_ui(
                &resolved_uca,
                &resolved_bin,
                resolved_ui_bin.as_deref(),
                *dry_run,
            )?
        }
        ThunarCommand::UninstallActions { uca_path, dry_run } => {
            let resolved_uca = match uca_path {
                Some(path) => expand_path(path)?,
                None => default_uca_path(),
            };
            uninstall_thunar_actions(&resolved_uca, *dry_run)?
        }
    };
    emit(&result, json_output, format::format_thunar_result)
}

async fn run_doctor_command(
    config: &casier_protocol::CasierConfig,
    config_path: &std::path::Path,
    json_output: bool,
) -> Result<ExitCode, CliError> {
    let cfg = config.clone();
    let cfg_path = config_path.to_path_buf();
    let report = tokio::task::spawn_blocking(move || run_doctor(&cfg, &cfg_path, &RealDoctorEnv))
        .await
        .map_err(|err| CliError::TaskJoin(err.to_string()))?;
    emit(&report, json_output, format::format_doctor_report)?;
    let code = u8::try_from(report.exit_code).unwrap_or(1);
    Ok(ExitCode::from(code))
}

async fn run_gpu_command(
    client: &CasierClient,
    command: &GpuCommand,
    json_output: bool,
) -> Result<(), CliError> {
    match *command {
        GpuCommand::Status => {
            let status = client.status().await?;
            emit(&status.gpu, json_output, format::format_gpu_status)
        }
        GpuCommand::Drain => {
            let resp = client.gpu_drain().await?;
            emit(&resp, json_output, format::format_gpu_action)
        }
        GpuCommand::Evict => {
            let resp = client.gpu_evict().await?;
            emit(&resp, json_output, format::format_gpu_action)
        }
    }
}

async fn run_similar(
    client: &CasierClient,
    args: SimilarArgs,
    json_output: bool,
) -> Result<(), CliError> {
    let resp = if let Ok(id) = Uuid::parse_str(&args.target) {
        let query = SimilarQuery {
            mode: Some(args.mode.into()),
            limit: args.limit,
            category: None,
            tag: None,
        };
        client.similar_item(id, &query).await?
    } else {
        let resolved = resolve_ingest_path(&PathBuf::from(&args.target))?;
        let req = SimilarFileRequest {
            path: PathBuf::from(resolved),
            limit: args.limit,
        };
        client.similar_file(&req).await?
    };
    emit(&resp, json_output, format::format_search)
}

async fn run_models_command(
    config: &casier_protocol::CasierConfig,
    command: ModelsCommand,
    json_output: bool,
) -> Result<(), CliError> {
    match command {
        ModelsCommand::List { verify } => {
            let cfg = config.clone();
            let models = tokio::task::spawn_blocking(move || list_model_status(&cfg, verify))
                .await
                .map_err(|err| CliError::TaskJoin(err.to_string()))?;
            let resp = ModelStatusResponse { models };
            emit(&resp, json_output, format::format_models_status)
        }
        ModelsCommand::Pull {
            mut ids,
            all,
            faces,
            verify,
        } => {
            if faces {
                ids.push("faces".to_owned());
            }
            if ids.is_empty() && !all {
                return Err(CliError::InvalidModelsArgs(
                    "specify one or more model IDs or pass --all / --faces".to_owned(),
                ));
            }
            let models_dir = expand_path(&config.paths.models_dir)?;
            let target_ids = if all { Vec::new() } else { ids };
            let outcomes = tokio::task::spawn_blocking(move || {
                let target_refs: Vec<&str> = target_ids.iter().map(String::as_str).collect();
                let mut last_artifact = String::new();
                let mut last_status: Option<PullStatus> = None;
                let mut last_reported_bytes = 0_u64;
                pull_models(&models_dir, &target_refs, verify, |progress| {
                    if !json_output {
                        print_pull_progress(
                            progress,
                            &mut last_artifact,
                            &mut last_status,
                            &mut last_reported_bytes,
                        );
                    }
                })
            })
            .await
            .map_err(|err| CliError::TaskJoin(err.to_string()))??;

            if json_output {
                let summary: Vec<serde_json::Value> = outcomes
                    .iter()
                    .map(|o| {
                        serde_json::json!({
                            "artifact_id": o.artifact_id,
                            "path": o.path,
                            "skipped": o.skipped,
                            "verified": o.verified,
                            "bytes": o.bytes,
                        })
                    })
                    .collect();
                print_json(&summary)?;
            } else {
                for outcome in &outcomes {
                    let action = if outcome.skipped {
                        "skipped"
                    } else {
                        "downloaded"
                    };
                    let verified = if outcome.verified { "yes" } else { "no" };
                    let size = format::format_model_size(Some(outcome.bytes), None);
                    println!(
                        "{action:<11} {}  {size}  verified={verified}",
                        outcome.artifact_id
                    );
                }
            }
            Ok(())
        }
    }
}

fn print_pull_progress(
    progress: &PullProgress,
    last_artifact: &mut String,
    last_status: &mut Option<PullStatus>,
    last_reported_bytes: &mut u64,
) {
    const PROGRESS_STEP_BYTES: u64 = 64 * 1024 * 1024;
    let changed = *last_artifact != progress.artifact_id || *last_status != Some(progress.status);
    if changed {
        last_artifact.clone_from(&progress.artifact_id);
        *last_status = Some(progress.status);
        *last_reported_bytes = 0;
    }

    match progress.status {
        PullStatus::Downloading => {
            if changed
                || progress
                    .downloaded_bytes
                    .saturating_sub(*last_reported_bytes)
                    >= PROGRESS_STEP_BYTES
            {
                let got = format::format_model_size(Some(progress.downloaded_bytes), None);
                let total = format::format_model_size(progress.total_bytes, None);
                println!("downloading {}  {got} / {total}", progress.artifact_id);
                *last_reported_bytes = progress.downloaded_bytes;
            }
        }
        PullStatus::Verifying => {
            if changed {
                println!("verifying   {}", progress.artifact_id);
            }
        }
        PullStatus::Skipped | PullStatus::Done => {}
    }
}

fn emit<T: Serialize>(
    value: &T,
    json_output: bool,
    render: impl FnOnce(&T) -> String,
) -> Result<(), CliError> {
    if json_output {
        print_json(value)?;
    } else {
        println!("{}", render(value));
    }
    Ok(())
}

async fn run_review(
    client: &CasierClient,
    limit: Option<usize>,
    json_output: bool,
) -> Result<(), CliError> {
    let needs_review = client
        .list_items(&ListItemsQuery {
            status: Some(ItemStatus::NeedsReview),
            limit,
            ..ListItemsQuery::default()
        })
        .await?;
    let cooling = client
        .list_items(&ListItemsQuery {
            status: Some(ItemStatus::Cooling),
            limit,
            ..ListItemsQuery::default()
        })
        .await?;
    if json_output {
        let combined = serde_json::json!({
            "needs_review": needs_review.items,
            "cooling": cooling.items,
        });
        print_json(&combined)?;
    } else {
        println!(
            "{}",
            format::format_review(&cooling.items, &needs_review.items)
        );
    }
    Ok(())
}

async fn run_watch_events(client: &CasierClient, json_mode: bool) -> Result<(), CliError> {
    let stream_fut = client.stream_events(|event| {
        let mut stdout = io::stdout().lock();
        if json_mode {
            let line = serde_json::to_string(&event)?;
            writeln!(stdout, "{line}").map_err(|err| CliError::Io {
                context: "writing SSE JSON line".to_owned(),
                source: err,
            })?;
        } else {
            writeln!(stdout, "{}", format::format_sse_event(&event)).map_err(|err| {
                CliError::Io {
                    context: "writing SSE event line".to_owned(),
                    source: err,
                }
            })?;
        }
        stdout.flush().map_err(|err| CliError::Io {
            context: "flushing stdout".to_owned(),
            source: err,
        })?;
        Ok(true)
    });

    tokio::select! {
        res = stream_fut => res?,
        _ = tokio::signal::ctrl_c() => {}
    }
    Ok(())
}

async fn execute_undo(
    client: &CasierClient,
    target: &str,
) -> Result<casier_protocol::UndoResponse, CliError> {
    if target.eq_ignore_ascii_case("last") {
        return client
            .undo(&UndoRequest {
                batch_id: None,
                item_id: None,
                last: true,
            })
            .await;
    }

    let id = Uuid::parse_str(target).map_err(|_| CliError::InvalidUndoTarget {
        value: target.to_owned(),
    })?;

    match client
        .undo(&UndoRequest {
            batch_id: Some(id),
            item_id: None,
            last: false,
        })
        .await
    {
        Err(CliError::Api {
            status: StatusCode::NOT_FOUND,
            ..
        }) => {
            client
                .undo(&UndoRequest {
                    batch_id: None,
                    item_id: Some(id),
                    last: false,
                })
                .await
        }
        other => other,
    }
}

fn run_config_command(
    config_path: &std::path::Path,
    command: &ConfigCommand,
    json_output: bool,
) -> Result<(), CliError> {
    match *command {
        ConfigCommand::Init { force } => {
            let written = config_cmd::init_config(config_path, force)?;
            if json_output {
                print_json(&serde_json::json!({ "path": written, "initialized": true }))?;
            } else {
                println!("initialized  {}", written.display());
            }
        }
        ConfigCommand::Show => {
            let (config, _) = config_cmd::load_config_or_default(config_path)?;
            if json_output {
                print_json(&config)?;
            } else {
                let toml_text = config.to_toml_string()?;
                print!("{toml_text}");
            }
        }
        ConfigCommand::Path => {
            if json_output {
                print_json(&serde_json::json!({ "path": config_path }))?;
            } else {
                println!("{}", config_path.display());
            }
        }
    }
    Ok(())
}

fn print_json<T: Serialize>(value: &T) -> Result<(), CliError> {
    let text = serde_json::to_string_pretty(value)?;
    println!("{text}");
    Ok(())
}
