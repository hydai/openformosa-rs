//! Live chunk-boundary regression. Run separately from latency experiments.
#![cfg(target_os = "macos")]

use anyhow::Result;
use openformosa_rs_runtime::{Artifact, MAX_CONTEXT, MetalOptions, Model, greedy};
use std::path::Path;

#[test]
#[ignore = "requires Metal 4 and pinned model weights"]
fn metal_boundaries() -> Result<()> {
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../tests/fixtures/barbet-1024-128.json"))?;
    let seed: Vec<u32> = serde_json::from_value(fixture["input_ids"].clone())?;
    let ids = seed.repeat(8);
    let dir = std::env::var("BARBET_MODEL").unwrap_or_else(|_| {
        format!(
            "{}/../../.local/barbet-sft-75c13b1",
            env!("CARGO_MANIFEST_DIR")
        )
    });
    let model = Model::metal(
        Artifact::open(Path::new(&dir))?,
        false,
        MetalOptions {
            split_k: true,
            tensor_ops: true,
        },
    )?;
    assert!(model.session(MAX_CONTEXT + 1, 256).is_err());
    let mut incremental = model.session(MAX_CONTEXT, 256)?;
    let mut fresh = model.session(MAX_CONTEXT, 512)?;
    for stop in [1, 255, 256, 257, 511, 512, 513, 1024, 8192] {
        let start = incremental.position();
        let a = incremental.push(&ids[start..stop])?;
        fresh.reset();
        let b = fresh.push(&ids[..stop])?;
        assert_eq!(incremental.position(), stop);
        assert_eq!(fresh.position(), stop);
        let max = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        let rmse = (a
            .iter()
            .zip(&b)
            .map(|(x, y)| ((*x - *y) as f64).powi(2))
            .sum::<f64>()
            / a.len() as f64)
            .sqrt();
        let states = fresh.checkpoint()?;
        let mut differences = serde_json::Map::new();
        for (name, values) in incremental.checkpoint()? {
            assert_eq!(values.len(), states[&name].len());
            let reference = &states[&name];
            assert!(values.iter().chain(reference).all(|x| x.is_finite()));
            let error = values
                .iter()
                .zip(reference)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            // The block residual is diagnostic. Check the persistent caches
            // separately from logits and the unnormalized block output.
            if !name.starts_with("block_last/") {
                assert!(error <= 1e-4, "{stop} {name} cache error {error}");
            }
            differences.insert(name, serde_json::json!(error));
        }
        println!(
            "{}",
            serde_json::json!({"length":stop,"logit_max_abs":max,"logit_rmse":rmse,"greedy":[greedy(&a)?,greedy(&b)?],"state_max_abs":differences})
        );
        assert_eq!(greedy(&a)?, greedy(&b)?);
        assert!(
            max <= 1e-4 && rmse <= 3e-5,
            "length {stop}: max={max} rmse={rmse}"
        );
    }
    assert!(incremental.push(&ids[..1]).is_err());
    assert_eq!(incremental.position(), MAX_CONTEXT);
    Ok(())
}
