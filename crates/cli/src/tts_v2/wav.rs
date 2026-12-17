//! Shared by the native CLI and the compatibility worker.
use anyhow::{Context, Result, ensure};
use openformosa_rs_runtime::{bluemagpie_v2::assembly::Marked, sha256};
use serde_json::{Value, json};
use std::{io::Write, path::Path, time::Instant};
use tempfile::NamedTempFile;

pub(super) use openformosa_rs_runtime::wav::encode_v2 as encode;

pub(super) fn save(path: &Path, marked: &Marked) -> Result<Value> {
    ensure!(marked.input != marked.output, "missing V2 watermark");
    let start = Instant::now();
    let (bytes, peak, clipped) = encode(&marked.samples)?;
    let hash = sha256(&bytes);
    let encode_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    publish(path, &bytes)?;
    Ok(
        json!({"bytes":bytes.len(), "sha256":hash, "peak":f64::from(peak),
            "clipped":clipped, "encode_ms":encode_ms, "write_ms":start.elapsed().as_secs_f64()*1000.}),
    )
}

pub(super) fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = NamedTempFile::new_in(path.parent().context("missing WAV folder")?)?;
    file.write_all(bytes)?;
    file.flush()?;
    // Only complete marked audio reaches the destination. This last step
    // rejects names created after the host's check, including dangling links.
    file.persist_noclobber(path)
        .map_err(|e| e.error)
        .context("cannot create new V2 WAV")?;
    Ok(())
}
