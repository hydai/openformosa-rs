//! Native OpenFormosa tools. Only rmcp writes to stdout.
mod batching;
mod catalog;
mod daemon;
mod engine;
mod manager;

use anyhow::{Context, Result};
use catalog::{Catalog, Id};
use clap::{Parser, ValueEnum};
use manager::Dispatcher;
use rmcp::{
    ErrorData, RoleServer, ServerHandler, ServiceExt,
    model::{
        CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, Implementation,
        ListToolsResult, PaginatedRequestParams, ServerCapabilities, ServerConfig, Tool,
    },
    service::RequestContext,
};
use serde_json::json;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Device {
    Auto,
    Cpu,
    Metal,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum BatchMode {
    #[default]
    Serial,
    Dynamic,
    Continuous,
}

#[derive(clap::Subcommand, Clone)]
enum Command {
    /// Bridge stdio to a running server owned by the same user.
    Connect { socket: PathBuf },
}

#[derive(Parser, Clone)]
#[command(
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true,
    version,
    about = "Serve local OpenFormosa models over MCP stdio"
)]
struct Options {
    #[command(subcommand)]
    command: Option<Command>,
    /// Listen for local clients on a Unix socket in a private directory.
    #[arg(long)]
    listen: Option<PathBuf>,
    /// Model IDs to verify and load before accepting clients (comma separated).
    #[arg(long, value_enum, value_delimiter = ',')]
    preload: Vec<Id>,
    /// Reservation budget in MiB. Shared mode estimates a budget from host memory by default.
    #[arg(long, value_parser=clap::value_parser!(u64).range(1..))]
    budget_mib: Option<u64>,
    /// Model cache entries (default 1 for stdio, 6 with --listen).
    #[arg(long, value_parser=clap::value_parser!(u8).range(1..=6))]
    max_resident: Option<u8>,
    /// Maximum number of distinct models serving requests concurrently.
    #[arg(long, default_value_t=2, value_parser=clap::value_parser!(u8).range(1..=6))]
    parallelism: u8,
    /// Barbet decode scheduling. Serial keeps the original single-session path.
    #[arg(long, value_enum, default_value = "serial")]
    batch_mode: BatchMode,
    /// Maximum active Barbet decode slots when batching is enabled.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u8).range(2..=4))]
    batch_size: u8,
    /// Maximum time to gather the first cohort, in milliseconds.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u64).range(0..=50))]
    batch_wait_ms: u64,

    /// Root containing the pinned model folders from the model guides.
    #[arg(long, required = true)]
    models_dir: Option<PathBuf>,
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
    fn root(&self) -> &Path {
        self.models_dir.as_deref().expect("required in server mode")
    }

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
            absolute(self.root())?,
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
        if let Some(socket) = &self.listen {
            args = vec![
                "connect".into(),
                daemon::address(socket)?
                    .to_str()
                    .context("non-UTF8 socket")?
                    .to_string(),
            ];
        } else {
            if let Some(n) = self.budget_mib {
                args.extend(["--budget-mib".into(), n.to_string()]);
            }
            if let Some(n) = self.max_resident {
                args.extend(["--max-resident".into(), n.to_string()]);
            }
            for id in &self.preload {
                args.extend([
                    "--preload".into(),
                    id.to_possible_value().unwrap().get_name().into(),
                ]);
            }
            args.extend([
                "--parallelism".into(),
                self.parallelism.to_string(),
                "--batch-mode".into(),
                self.batch_mode
                    .to_possible_value()
                    .unwrap()
                    .get_name()
                    .into(),
                "--batch-size".into(),
                self.batch_size.to_string(),
                "--batch-wait-ms".into(),
                self.batch_wait_ms.to_string(),
            ]);
        }
        let command = absolute(&std::env::current_exe()?)?;
        let config = json!({"mcpServers":{"openformosa":{"command":command, "args":args}}});
        println!("{}", serde_json::to_string_pretty(&config)?);
        Ok(())
    }
}

#[derive(Clone)]
struct Server {
    catalog: Catalog,
    jobs: Dispatcher,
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
            return Ok(CallToolResult::structured(
                json!({"models":self.catalog.models, "cache":self.jobs.status()}),
            )
            .into());
        }
        let request = match self.catalog.parse(name, args) {
            Ok(request) => request,
            Err(_) => {
                return Ok(
                    failure("Invalid arguments. Check the tool schema and enabled models.").into(),
                );
            }
        };
        let result = match self.jobs.submit(request) {
            Err(message) => failure(message),
            Ok(result) => tokio::select! {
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
    if let Some(Command::Connect { socket }) = &opts.command {
        return daemon::connect(socket).await;
    }
    let catalog = Catalog::discover(&opts)?;
    let directory = engine::open_directory(&opts)?;
    let limits = manager::Limits::new(&opts, &catalog)?;
    if opts.print_config {
        return opts.print_config(&catalog);
    }
    let listener = opts.listen.as_deref().map(daemon::bind).transpose()?;
    let (jobs, worker) = manager::start(opts, directory, limits)?;
    let server = Server {
        catalog,
        jobs: jobs.clone(),
    };
    let result = if let Some(socket) = listener {
        daemon::listen(socket, server).await
    } else {
        async {
            server
                .serve(rmcp::transport::stdio())
                .await?
                .waiting()
                .await?;
            Ok(())
        }
        .await
    };
    jobs.shutdown();
    worker
        .join()
        .map_err(|_| anyhow::anyhow!("model manager panicked"))?;
    result
}
