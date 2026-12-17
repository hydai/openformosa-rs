//! The socket carries the same line-delimited MCP stream as standalone stdio.
//! Each peer gets its own protocol service, request IDs and cancellation tokens.
use crate::Server;
use anyhow::{Context, Result, ensure};
use rmcp::ServiceExt;
use std::{
    fs,
    io::{self, Write},
    net::Shutdown,
    os::unix::fs::{MetadataExt, PermissionsExt},
    path::{Path, PathBuf},
};
use tokio::{
    net::{UnixListener, UnixStream},
    signal::unix::{Signal, SignalKind, signal},
    task::JoinSet,
};

fn uid() -> u32 {
    // SAFETY: geteuid has no pointer arguments or preconditions.
    unsafe { libc::geteuid() }
}

pub fn address(socket: &Path) -> Result<PathBuf> {
    let absolute = std::path::absolute(socket)?;
    let dir = absolute
        .parent()
        .context("Missing socket directory")?
        .canonicalize()?;
    let metadata = dir.metadata()?;
    ensure!(
        metadata.is_dir() && metadata.uid() == uid() && metadata.mode() & 0o077 == 0,
        "Use a private socket directory owned by this user (mode 0700)"
    );
    Ok(dir.join(absolute.file_name().context("Missing socket name")?))
}

struct Bound {
    path: PathBuf,
    inode: u64,
    device: u64,
}

impl Drop for Bound {
    fn drop(&mut self) {
        if let Ok(meta) = self.path.symlink_metadata()
            && (meta.dev(), meta.ino()) == (self.device, self.inode)
        {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub struct Listener {
    listener: UnixListener,
    bound: Bound,
    terminate: Signal,
    interrupt: Signal,
}

// Reserve the address before loading even one model. A second invocation
// targeting a live service must not allocate another copy of its weights.
pub fn bind(path: &Path) -> Result<Listener> {
    let path = address(path)?;
    let terminate = signal(SignalKind::terminate())?;
    let interrupt = signal(SignalKind::interrupt())?;
    // Never unlink a path left by another live process or an unexpected file.
    let listener = UnixListener::bind(&path)
        .context("Cannot bind socket. Check for a running server or a stale socket.")?;
    let meta = path.symlink_metadata()?;
    let bound = Bound {
        path: path.clone(),
        inode: meta.ino(),
        device: meta.dev(),
    };
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    Ok(Listener {
        listener,
        bound,
        terminate,
        interrupt,
    })
}

pub async fn listen(mut socket: Listener, server: Server) -> Result<()> {
    let mut connections = JoinSet::new();
    eprintln!("OpenFormosa listening on {}", socket.bound.path.display());
    loop {
        tokio::select! {
            _ = socket.terminate.recv() => break,
            _ = socket.interrupt.recv() => break,
            Some(_) = connections.join_next(), if !connections.is_empty() => {},
            incoming = socket.listener.accept() => {
                let (stream, _) = incoming?;
                if connections.len() >= 32 || !stream.peer_cred().is_ok_and(|cred| cred.uid() == uid()) {
                    continue;
                }
                let service = server.clone();
                connections.spawn(async move {
                    if let Ok(running) = service.serve(stream.into_split()).await {
                        let _ = running.waiting().await;
                    }
                });
            }
        }
    }
    connections.shutdown().await;
    Ok(())
}

pub async fn connect(path: &Path) -> Result<()> {
    let stream = UnixStream::connect(address(path)?)
        .await
        .context("Cannot connect to OpenFormosa. Start the daemon first.")?;
    ensure!(
        stream.peer_cred()?.uid() == uid(),
        "Unexpected socket owner"
    );
    let mut output = stream.into_std()?;
    output.set_nonblocking(false)?;
    let mut input = output.try_clone()?;
    // A blocked stdin read must not keep the proxy alive after the daemon exits.
    std::thread::Builder::new()
        .name("mcp-input".into())
        .spawn(move || {
            let _ = io::copy(&mut io::stdin().lock(), &mut input);
            let _ = input.shutdown(Shutdown::Write);
        })?;
    let mut stdout = io::stdout().lock();
    io::copy(&mut output, &mut stdout)?;
    stdout.flush()?;
    Ok(())
}
