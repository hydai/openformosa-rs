//! Independently validate D56 against 428 epsilon-free D55 graphs, then time it.
mod support;

use anyhow::{Result, ensure};
use openformosa_rs_g2p::{Alphabet, compose::rmeps::MAX_LATTICE_BYTES, rule::Rule};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};
use support::Frame;

const CORPUS: &str = "dab64311e97b79fc89fd621eaacb3c6bbc6728782accc201f13af8f88a4afd93";

fn main() -> Result<()> {
    support::run(CORPUS, bench)
}

fn bench(rule: Rule<'_>, alphabet: &Alphabet, words: &[Frame<'_>]) -> Result<()> {
    let mut out = vec![0u8; MAX_LATTICE_BYTES];
    let mut counts = [0usize; 5];
    let mut maxima = [0usize; 5];
    for (i, (word, expected)) in words.iter().enumerate() {
        let graph = rule.project(&alphabet.graph(word)?)?;
        let (_, _, s, a) = graph.counts();
        let graph = graph.remove_epsilon()?;
        let (t, b) = graph.counts();
        let n = graph.write(&mut out)?;
        ensure!(
            Sha256::digest(&out[..n]).as_slice() == *expected,
            "removal drift at {i}, shape {s} {a} {t} {b}, bytes {n}"
        );
        for (j, v) in [s, a, t, b, n].into_iter().enumerate() {
            counts[j] += v;
            maxima[j] = maxima[j].max(v);
        }
    }
    println!(
        "428 lattices verified, projected states/arcs, retained states/arcs and bare bytes {counts:?} maxima {maxima:?} OK"
    );
    for rev in [false, true] {
        let mut times = [Vec::new(), Vec::new(), Vec::new()];
        for trial in 0..10 {
            let mut batch = [0u128; 3];
            let mut size = 0;
            for i in 0..words.len() {
                let word = words[if rev { words.len() - 1 - i } else { i }].0;
                let t = Instant::now();
                let result = rule.project(&alphabet.graph(black_box(word))?)?;
                batch[0] += t.elapsed().as_nanos();
                let t = Instant::now();
                let lattice = result.remove_epsilon()?;
                batch[1] += t.elapsed().as_nanos();
                let t = Instant::now();
                size += lattice.write(black_box(&mut out))?;
                batch[2] += t.elapsed().as_nanos();
            }
            ensure!(size == counts[4], "output length drift");
            if trial >= 2 {
                for (log, ns) in times.iter_mut().zip(batch) {
                    log.push(ns);
                }
            }
        }
        for (stage, mut times) in ["project", "remove", "write"].into_iter().zip(times) {
            println!("{stage} reverse {rev} 2 warmup, 8 batches of 428 ns {times:?}");
            times.sort_unstable();
            println!(
                "median us/word {:.4}",
                (times[3] + times[4]) as f64 / 856000.0
            );
        }
    }
    Ok(())
}
