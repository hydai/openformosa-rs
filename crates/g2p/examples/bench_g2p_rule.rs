//! Check the full D54 rule and measure file read + validation without Pynini.
use anyhow::{Context, Result, ensure};
use openformosa_rs_g2p::{
    SYMBOL_BYTES,
    paths::PHONE_BYTES,
    rule::{ARCS, FST_BYTES, RULE_BYTES, Rule, STATES},
};
use sha2::{Digest, Sha256};
use std::{env, fmt::Write, fs, hint::black_box, process, time::Instant};

const SORTED: &str = "445173ac477b1ad587d978ca4fdffa76bad975124522d5e160bfa3b836ffae32";
const WARM: usize = 2;
const TRIALS: usize = 12;

fn rss_kib() -> Result<u64> {
    let output = process::Command::new("/bin/ps")
        .args(["-o", "rss=", "-p", &process::id().to_string()])
        .output()?;
    ensure!(output.status.success(), "could not measure own RSS");
    Ok(std::str::from_utf8(&output.stdout)?.trim().parse()?)
}

// Input epsilons leave the position in the spelling unchanged. Check their
// graph separately before making any acyclicity assumption in a composer.
fn epsilon_order(rule: Rule<'_>) {
    let mut incoming = vec![0u32; STATES];
    for id in 0..STATES as u32 {
        for edge in rule.state(id).unwrap().matching(0) {
            incoming[edge.next as usize] += 1;
        }
    }
    let mut ready: Vec<_> = (0..STATES).filter(|&i| incoming[i] == 0).collect();
    let mut layers = 0;
    let mut processed = 0;
    while processed < ready.len() {
        let end = ready.len();
        for i in processed..end {
            for edge in rule.state(ready[i] as u32).unwrap().matching(0) {
                let next = edge.next as usize;
                incoming[next] -= 1;
                if incoming[next] == 0 {
                    ready.push(next);
                }
            }
        }
        processed = end;
        layers += 1;
    }
    println!(
        "input epsilon topological scan {processed}/{STATES} states in {layers} layers, {} remaining",
        STATES - processed
    );
    // Nodes downstream from a cycle also survive. Test for a nonempty
    // return path from each of the few residual nodes in this pinned rule.
    let mut seen = vec![u32::MAX; STATES];
    let mut stack = Vec::new();
    let mut cycles = 0;
    let mut loops = 0;
    let mut min_cost = f32::INFINITY;
    for root in (0..STATES as u32).filter(|&i| incoming[i as usize] > 0) {
        let mut returns = false;
        stack.push(root);
        seen[root as usize] = root;
        while let Some(id) = stack.pop() {
            for edge in rule.state(id).unwrap().matching(0) {
                if id == root {
                    loops += usize::from(edge.next == root);
                    min_cost = min_cost.min(edge.cost);
                }
                returns |= edge.next == root;
                if seen[edge.next as usize] != root {
                    seen[edge.next as usize] = root;
                    stack.push(edge.next);
                }
            }
        }
        cycles += usize::from(returns);
    }
    println!(
        "input epsilon states on cycles {cycles}, self-loop arcs {loops}, minimum residual edge cost {min_cost}"
    );
}

fn verify(rule: Rule<'_>) -> Result<()> {
    let (mut finals, mut arcs, mut zero_in, mut zero_out) = (0usize, 0usize, 0usize, 0usize);
    let (mut ties, mut ranges, mut max_degree) = (0usize, 0usize, 0);
    ensure!(rule.start() == 0 && rule.state(STATES as u32).is_none());
    for id in 0..STATES as u32 {
        let s = rule.state(id).context("missing state")?;
        finals += usize::from(s.final_cost.is_finite());
        let mut original = s.arcs().peekable();
        max_degree = max_degree.max(original.len());
        let mut tied = false;
        while let Some(first) = original.peek() {
            let input = first.input;
            let group = s.matching(input);
            ensure!(group.len() > 0, "missing label");
            tied |= group.len() > 1;
            ranges += 1;
            for edge in group {
                let expected = original.next().context("too many matches")?;
                ensure!(
                    edge == expected && edge.cost.to_bits() == expected.cost.to_bits(),
                    "arc drift"
                );
                arcs += 1;
                zero_in += usize::from(edge.input == 0);
                zero_out += usize::from(edge.output == 0);
            }
            ensure!(
                original.peek().is_none_or(|e| e.input != input),
                "short match"
            );
        }
        ties += usize::from(tied);
    }
    ensure!((finals, arcs, zero_in, zero_out) == (300397, ARCS, 977460, 708437));
    println!(
        "verified {STATES} states, {arcs} arcs, {finals} finals, {zero_in} input and {zero_out} output epsilons OK"
    );
    println!("verified {ranges} label ranges, {ties} states with ties, max degree {max_degree} OK");
    let mut out = vec![0u8; FST_BYTES];
    ensure!(rule.write_fst(&mut out)? == FST_BYTES);
    let mut hex = String::with_capacity(64);
    for byte in Sha256::digest(&out[66..]) {
        write!(hex, "{byte:02x}")?;
    }
    ensure!(hex == SORTED, "restored rule hash");
    println!("verified vector {FST_BYTES} bytes, state and arc sha256 {hex} OK");
    drop(out);
    epsilon_order(rule);
    Ok(())
}

fn main() -> Result<()> {
    let args = env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(
        args.len() == 3,
        "usage: bench_g2p_rule rule.bin graphemes.sym phones.sym"
    );
    for (path, n) in args.iter().zip([RULE_BYTES, SYMBOL_BYTES, PHONE_BYTES]) {
        let meta = fs::metadata(path)?;
        ensure!(meta.is_file() && meta.len() == n as u64, "wrong file size");
    }
    let before = rss_kib()?;
    let mut read_ns = Vec::new();
    let mut load_ns = Vec::new();
    let mut total_ns = Vec::new();
    for i in 0..WARM + TRIALS {
        let start = Instant::now();
        let data = fs::read(&args[0])?;
        let g = fs::read(&args[1])?;
        let p = fs::read(&args[2])?;
        let read = start.elapsed();
        let rule = black_box(Rule::load(&data, &g, &p)?);
        let total = start.elapsed();
        if i == 0 {
            let retained = rss_kib()?;
            println!(
                "first read + validation {} ns, RSS before {before} retained {retained} KiB",
                total.as_nanos()
            );
        }
        if i >= WARM {
            read_ns.push(read.as_nanos());
            load_ns.push((total - read).as_nanos());
            total_ns.push(total.as_nanos());
        }
        if i == WARM + TRIALS - 1 {
            verify(rule)?;
        }
    }
    for (name, mut ns) in [
        ("read", read_ns),
        ("validate", load_ns),
        ("total", total_ns),
    ] {
        println!("{name} ns {ns:?}");
        ns.sort_unstable();
        let median = (ns[TRIALS / 2 - 1] + ns[TRIALS / 2]) as f64 / 2e6;
        println!("{name} median {median:.3} ms");
    }
    Ok(())
}
