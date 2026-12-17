//! Offline validation and timing of the D53 path decoder with no Python process.
use anyhow::{Context, Result, ensure};
use openformosa_rs_g2p::paths::{MAX_PATH_BYTES, PHONE_BYTES, Phones};
use sha2::{Digest, Sha256};
use std::{env, fs, hint::black_box, time::Instant};

const CORPUS: &str = "f8bfa9866b5f2b96e7e579cec4679be61190cd90b1290fcdedfd385e1808cbb5";
const REPLIES: &str = "708c7360cf21b98909de2aaf001f182b32dc794ac8ae418b81ccbaf6df757055";
const COUNT: usize = 428;

fn frames(mut data: &[u8]) -> Result<Vec<&[u8]>> {
    let mut graphs = Vec::with_capacity(COUNT);
    while !data.is_empty() {
        let (length, tail) = data.split_first_chunk::<8>().context("short length")?;
        let n = usize::try_from(u64::from_le_bytes(*length))?;
        ensure!(
            (1..=MAX_PATH_BYTES).contains(&n) && graphs.len() < COUNT,
            "bad path framing"
        );
        let (graph, rest) = tail.split_at_checked(n).context("short frame")?;
        graphs.push(graph);
        data = rest;
    }
    ensure!(graphs.len() == COUNT, "wrong frame count");
    Ok(graphs)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").expect("writing to String");
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        args.len() == 2,
        "usage: bench_g2p_paths phones.sym corpus.bin"
    );
    ensure!(
        fs::metadata(&args[0])?.len() == PHONE_BYTES as u64,
        "wrong table size"
    );
    let phones = Phones::load(&fs::read(&args[0])?)?;
    ensure!(fs::metadata(&args[1])?.len() == 448172, "wrong corpus size");
    let raw = fs::read(&args[1])?;
    ensure!(hex(&Sha256::digest(&raw)) == CORPUS, "corpus digest drift");
    let graphs = frames(&raw)?;
    let mut reply = vec![0; MAX_PATH_BYTES];
    let mut sha = Sha256::new();
    for graph in &graphs {
        let n = phones.write(graph, &mut reply)?;
        sha.update((n as u64).to_le_bytes());
        sha.update(&reply[..n]);
    }
    let digest = hex(&sha.finalize());
    ensure!(digest == REPLIES, "ordered reply digest drift");
    println!("428 Rust frames, 856 ordered candidates, replies SHA-256 {digest} OK");
    for reverse in [false, true] {
        let mut ns = Vec::new();
        for i in 0..16 {
            let start = Instant::now();
            for j in 0..COUNT {
                let k = if reverse { COUNT - 1 - j } else { j };
                let n = phones.write(black_box(graphs[k]), &mut reply)?;
                black_box(&reply[..n]);
            }
            let elapsed = start.elapsed().as_nanos();
            if i >= 4 {
                ns.push(elapsed);
            }
        }
        println!("reverse {reverse} 4 warmups, 12 batches of 428, ns {ns:?}");
        ns.sort_unstable();
        println!(
            "median ns/word {:.3}",
            (ns[5] + ns[6]) as f64 / (2 * COUNT) as f64
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds_and_counts() {
        assert!(frames(&[]).is_err());
        assert!(frames(&[0; 7]).is_err());
        assert!(frames(&u64::MAX.to_le_bytes()).is_err());
        assert!(frames(&0u64.to_le_bytes()).is_err());
        assert!(frames(&1u64.to_le_bytes()).is_err());
        let item = [1, 0, 0, 0, 0, 0, 0, 0, 7];
        assert!(frames(&item.repeat(COUNT - 1)).is_err());
        assert!(frames(&item.repeat(COUNT + 1)).is_err());
        assert_eq!(frames(&item.repeat(COUNT)).unwrap().len(), COUNT);
    }
}
