//! WAV conversions shared by native clients. V1 and V2 use different quantization.
use crate::{
    bluemagpie_v2::acoustic::MAX_SEAL_SAMPLES,
    flash::{CHUNK, SAMPLE_RATE},
};
use anyhow::{Context, Result, ensure};
use std::io::{Cursor, Read};

/// Read mono 16 kHz PCM16 in the same chunks as the streaming recognizers.
pub fn read_asr(src: impl Read, mut consume: impl FnMut(&[i16]) -> Result<()>) -> Result<()> {
    let mut reader = hound::WavReader::new(src).context("invalid WAV header")?;
    let spec = reader.spec();
    ensure!(
        spec.channels == 1
            && spec.sample_rate == SAMPLE_RATE as u32
            && spec.bits_per_sample == 16
            && spec.sample_format == hound::SampleFormat::Int,
        "expected 16 kHz mono PCM16 WAV, got {spec:?}"
    );
    let mut batch = Vec::with_capacity(CHUNK);
    for sample in reader.samples::<i16>() {
        // Match soundfile -> float32 and load_audio()'s truncating conversion.
        batch.push((sample.context("invalid WAV data")? as f32 / 32768. * 32767.) as i16);
        if batch.len() == CHUNK {
            consume(&batch)?;
            batch.clear();
        }
    }
    if !batch.is_empty() {
        consume(&batch)?;
    }
    Ok(())
}

/// Encode a mono 48 kHz BlueMagpie V1 result.
pub fn encode_v1(samples: &[f32]) -> Result<Vec<u8>> {
    let mut bytes = Cursor::new(Vec::new());
    let mut writer = hound::WavWriter::new(
        &mut bytes,
        hound::WavSpec {
            channels: 1,
            sample_rate: crate::bluemagpie::SAMPLE_RATE,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )?;
    for &x in samples {
        ensure!(x.is_finite(), "nonfinite waveform");
        writer.write_sample((x * 32768.).round() as i16)?;
    }
    writer.finalize()?;
    Ok(bytes.into_inner())
}

// The pinned libsndfile converts to signed Q31 with ties to even, then keeps
// the high word. Direct 16-bit rounding or floor differs near code boundaries.
pub fn v2_pcm16(x: f32) -> i16 {
    (((x * 2_147_483_648.0).round_ties_even() as i32) >> 16) as i16
}

pub fn encode_v2(samples: &[f32]) -> Result<(Vec<u8>, f32, usize)> {
    ensure!(
        (1..=MAX_SEAL_SAMPLES).contains(&samples.len()),
        "invalid V2 WAV length"
    );
    let mut data = Cursor::new(Vec::with_capacity(44 + samples.len() * 2));
    let mut writer = hound::WavWriter::new(
        &mut data,
        hound::WavSpec {
            channels: 1,
            sample_rate: SAMPLE_RATE as u32,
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
        writer.write_sample(v2_pcm16(x))?;
    }
    ensure!(peak > 0., "empty V2 WAV signal");
    writer.finalize()?;
    Ok((data.into_inner(), peak, clipped))
}
