//! Independently validate D55 against 428 projected D54 graphs, then time it.
mod support;

use anyhow::{Result, ensure};
use openformosa_rs_g2p::{Alphabet, compose::MAX_PROJECTED_BYTES, rule::Rule};
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};
use support::Frame;

const CORPUS: &str = "8a9e00dabcc6c6a0a7317a313592a72663435128164bbbea55ededc45debf7fd";

fn main() -> Result<()> {
    support::run(CORPUS, bench)
}

fn bench(rule: Rule<'_>, alphabet: &Alphabet, words: &[Frame<'_>]) -> Result<()> {
    let mut out = vec![0u8; MAX_PROJECTED_BYTES];
    let mut counts = [0usize; 5];
    let mut maxima = [0usize; 5];
    for (i, (word, expected)) in words.iter().enumerate() {
        let graph = rule.project(&alphabet.graph(word)?)?;
        let (s, a, t, b) = graph.counts();
        let n = graph.write(&mut out)?;
        ensure!(
            Sha256::digest(&out[..n]).as_slice() == *expected,
            "projection drift at {i}, shape {s} {a} {t} {b}, bytes {n}"
        );
        for (j, v) in [s, a, t, b, n].into_iter().enumerate() {
            counts[j] += v;
            maxima[j] = maxima[j].max(v);
        }
    }
    println!(
        "428 projected graphs verified, reachable states/arcs, retained states/arcs and bare bytes {counts:?} maxima {maxima:?} OK"
    );
    for rev in [false, true] {
        let mut times = Vec::new();
        for trial in 0..10 {
            let t = Instant::now();
            let mut size = 0;
            for i in 0..words.len() {
                let word = words[if rev { words.len() - 1 - i } else { i }].0;
                let result = rule.project(&alphabet.graph(black_box(word))?)?;
                size += result.write(black_box(&mut out))?;
            }
            let ns = t.elapsed().as_nanos();
            ensure!(size == counts[4], "output length drift");
            if trial >= 2 {
                times.push(ns);
            }
        }
        println!("reverse {rev} 2 warmup, 8 batches of 428 ns {times:?}");
        times.sort_unstable();
        println!(
            "median us/word {:.4}",
            (times[3] + times[4]) as f64 / 856000.0
        );
    }
    Ok(())
}
