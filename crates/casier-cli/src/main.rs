//! `casier` CLI entrypoint talking to `casierd` over Unix Domain Socket.

use std::io::{self, Write};
use std::process::ExitCode;

use casier_cli::cli::{Cli, Command, ConfigCommand};
use casier_cli::client::{CasierClient, CliError};
use casier_cli::{config_cmd, format, resolve_ingest_path};
use casier_protocol::{
    ApiError, ErrorCode, IngestRequest, ItemStatus, ListItemsQuery, MoveRequest, SearchQuery,
    UndoRequest,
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
        Ok(()) => ExitCode::SUCCESS,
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

async fn run(cli: Cli) -> Result<(), CliError> {
    let config_path = config_cmd::resolve_config_path(cli.config.as_deref())?;

    if let Command::Config(config_args) = cli.command {
        return run_config_command(&config_path, &config_args.command, cli.json);
    }

    let (config, _) = config_cmd::load_config_or_default(&config_path)?;
    let socket_path = config_cmd::resolve_socket_path(cli.socket.as_deref(), &config)?;
    let client = CasierClient::new(socket_path);

    match cli.command {
        Command::Status => {
            let status = client.status().await?;
            emit(&status, cli.json, format::format_status)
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
            emit(&resp, cli.json, format::format_search)
        }
        Command::List(args) => {
            let query = ListItemsQuery {
                kind: args.kind.map(Into::into),
                status: args.status.map(Into::into),
                category: args.category,
                tag: args.tag,
                limit: args.limit,
                cursor: None,
            };
            let resp = client.list_items(&query).await?;
            emit(&resp, cli.json, format::format_item_list)
        }
        Command::Review(args) => run_review(&client, args.limit, cli.json).await,
        Command::Show { id } => {
            let detail = client.get_item(id).await?;
            emit(&detail, cli.json, format::format_item_detail)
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
            emit(&resp, cli.json, format::format_ingest)
        }
        Command::DryRun => {
            let resp = client.dry_run().await?;
            emit(&resp, cli.json, format::format_dry_run)
        }
        Command::Move(args) => {
            let req = MoveRequest {
                category_slug: args.category,
                new_filename: args.stem,
                reason: None,
            };
            let resp = client.move_item(args.id, &req).await?;
            emit(&resp, cli.json, format::format_move)
        }
        Command::Pin { id } => {
            let resp = client.set_pin(id, true).await?;
            emit(&resp, cli.json, format::format_pin)
        }
        Command::Unpin { id } => {
            let resp = client.set_pin(id, false).await?;
            emit(&resp, cli.json, format::format_pin)
        }
        Command::Undo { target } => {
            let resp = execute_undo(&client, &target).await?;
            emit(&resp, cli.json, format::format_undo)
        }
        Command::WatchEvents => run_watch_events(&client, cli.json).await,
        Command::Config(_) => unreachable!("handled above"),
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
