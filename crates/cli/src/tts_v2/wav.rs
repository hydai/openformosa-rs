//! Shared by the native CLI and the compatibility worker.
use anyhow::{Context, Result, ensure};
use openformosa_rs_runtime::{
    bluemagpie_v2::{acoustic::MAX_SEAL_SAMPLES, assembly::Marked},
    sha256,
};
use serde_json::{Value, json};
use std::{
    io::{Cursor, Write},
    path::Path,
    time::Instant,
};
use tempfile::NamedTempFile;

const RATE: u32 = 16_000;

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

// The pinned libsndfile converts to signed Q31 with ties to even, then keeps
// the high word. Direct 16-bit rounding or floor differs near code boundaries.
pub(super) fn pcm16(x: f32) -> i16 {
    (((x * 2_147_483_648.0).round_ties_even() as i32) >> 16) as i16
}

pub(super) fn encode(samples: &[f32]) -> Result<(Vec<u8>, f32, usize)> {
    ensure!(
        (1..=MAX_SEAL_SAMPLES).contains(&samples.len()),
        "invalid V2 WAV length"
    );
    let mut data = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    let mut writer = hound::WavWriter::new(
        &mut data,
        hound::WavSpec {
            channels: 1,
            sample_rate: RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    let mut peak = 0.0f32;
    let mut clipped = 0;
    for &x in samples {
        ensure!(x.abs() <= 1., "invalid V2 WAV amplitude");
        peak = peak.max(x.abs());
        clipped += usize::from(x.abs() == 1.);
        writer.write_sample(pcm16(x))?;
    }
    ensure!(peak > 0., "empty V2 WAV signal");
    writer.finalize()?;
    Ok((data.into_inner(), peak, clipped))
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
