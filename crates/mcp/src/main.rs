//! Native OpenFormosa tools. Only rmcp writes to stdout.
mod catalog;
mod engine;

use anyhow::{Context, Result};
use catalog::{Catalog, Request};
use clap::{Parser, ValueEnum};
use engine::Engine;
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
        ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
};
use serde_json::json;
use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, RecvTimeoutError, SyncSender, TrySendError},
    time::Duration,
};
use tokio::sync::oneshot;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Device {
    Auto,
    Cpu,
    Metal,
}

#[derive(Parser)]
#[command(version, about = "Serve local OpenFormosa models over MCP stdio")]
struct Options {
    /// Root containing the pinned model folders from the model guides.
    #[arg(long)]
    models_dir: PathBuf,
    /// Enable audio and image input. Only regular files directly inside this directory are readable.
    #[arg(long)]
    input_dir: Option<PathBuf>,
    /// Comma-separated allowlist. By default, discover all configured models.
    #[arg(long, value_enum, value_delimiter = ',')]
    models: Vec<catalog::Id>,
    /// Auto prefers Metal and allows CPU fallback.
    #[arg(long, value_enum, default_value = "auto")]
    device: Device,
    /// Release the resident model after this many idle seconds.
    #[arg(long, default_value_t = 300, value_parser = clap::value_parser!(u64).range(1..=86400))]
    idle_seconds: u64,
    /// Print an mcpServers JSON entry with absolute paths and exit without loading weights.
    #[arg(long)]
    print_config: bool,
}

impl Options {
    fn print_config(&self, catalog: &Catalog) -> Result<()> {
        fn absolute(path: &Path) -> Result<String> {
            path.canonicalize()?
                .into_os_string()
                .into_string()
                .ok()
                .context("MCP configuration needs UTF-8 paths")
        }
        // Pin today's selection. Installing another model won't silently expose it.
        let names = catalog
            .models
            .iter()
            .map(|id| id.to_possible_value().unwrap().get_name().to_owned())
            .collect::<Vec<_>>()
            .join(",");
        let mut args = vec![
            "--models-dir".to_owned(),
            absolute(&self.models_dir)?,
            "--models".to_owned(),
            names,
            "--device".to_owned(),
            self.device
                .to_possible_value()
                .unwrap()
                .get_name()
                .to_owned(),
            "--idle-seconds".to_owned(),
            self.idle_seconds.to_string(),
        ];
        if let Some(dir) = &self.input_dir {
            args.extend(["--input-dir".to_owned(), absolute(dir)?]);
        }
        let command = absolute(&std::env::current_exe()?)?;
        let config = json!({"mcpServers":{"openformosa":{"command":command, "args":args}}});
        println!("{}", serde_json::to_string_pretty(&config)?);
        Ok(())
    }
}

struct Job {
    request: Request,
    reply: oneshot::Sender<CallToolResult>,
}

struct Server {
    catalog: Catalog,
    jobs: SyncSender<Job>,
}

fn failure(message: impl Into<String>) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message)])
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build()).with_server_info(
            Implementation::new(env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION")),
        )
    }

    async fn list_tools(
        &self,
        _: Option<PaginatedRequestParams>,
        _: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(self.catalog.tools.clone()))
    }

    fn get_tool(&self, name: &str) -> Option<Tool> {
        self.catalog
            .tools
            .iter()
            .find(|tool| tool.name == name)
            .cloned()
    }

    async fn call_tool(
        &self,
        params: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let name = params.name.as_ref();
        if self.get_tool(name).is_none() {
            return Err(ErrorData::invalid_params("Unknown or disabled tool", None));
        }
        let args = params.arguments.unwrap_or_default();
        if name == "list_models" {
            if !args.is_empty() {
                return Ok(failure("list_models takes no arguments").into());
            }
            return Ok(CallToolResult::structured(json!({"models":self.catalog.models})).into());
        }
        let request = match self.catalog.parse(name, args) {
            Ok(request) => request,
            Err(_) => {
                return Ok(
                    failure("Invalid arguments. Check the tool schema and enabled models.").into(),
                );
            }
        };
        let (reply, result) = oneshot::channel();
        let result = match self.jobs.try_send(Job { request, reply }) {
            Err(TrySendError::Full(_)) => failure("Queue full. Retry later."),
            Err(TrySendError::Disconnected(_)) => {
                failure("Worker unavailable. Restart the server.")
            }
            Ok(()) => tokio::select! {
                _ = context.ct.cancelled() => failure("Cancelled"),
                output = result => output.unwrap_or_else(|_| failure("Worker stopped. Restart the server.")),
            },
        };
        Ok(result.into())
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let opts = Options::parse();
    let catalog = Catalog::discover(&opts)?;
    let directory = Engine::open_directory(&opts)?;
    if opts.print_config {
        return opts.print_config(&catalog);
    }
    let idle = Duration::from_secs(opts.idle_seconds);
    let (jobs, incoming) = mpsc::sync_channel::<Job>(4);
    let worker = std::thread::Builder::new()
        .name("inference".into())
        .spawn(move || {
            let mut engine = Engine::new(opts, directory);
            loop {
                match incoming.recv_timeout(idle) {
                    Ok(job) if !job.reply.is_closed() => {
                        let result = engine
                            .run(job.request, || job.reply.is_closed())
                            .unwrap_or_else(|error| {
                                // Keep detailed local diagnostics out of protocol replies.
                                eprintln!("OpenFormosa: {error:#}");
                                failure(
                                    error
                                        .downcast_ref::<engine::PublicError>()
                                        .map(ToString::to_string)
                                        .unwrap_or_else(|| {
                                            "Inference failed. Check the server diagnostics.".into()
                                        }),
                                )
                            });
                        let _ = job.reply.send(result);
                    }
                    Ok(_) => {}
                    Err(RecvTimeoutError::Timeout) => engine.unload(),
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        })?;
    let service = Server { catalog, jobs }
        .serve(rmcp::transport::stdio())
        .await?;
    service.waiting().await?;
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("Inference thread panicked"))?;
    Ok(())
}
