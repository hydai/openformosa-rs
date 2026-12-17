//! Common pinned spelling and vector digest input for the offline G2P examples.
use anyhow::{Context, Result, ensure};
use openformosa_rs_g2p::{
    Alphabet, SYMBOL_BYTES,
    paths::PHONE_BYTES,
    rule::{RULE_BYTES, Rule},
};
use sha2::{Digest, Sha256};
use std::{env, fs};

pub type Frame<'a> = (&'a str, &'a [u8; 32]);

pub fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(out, "{byte:02x}").expect("writing to String");
    }
    out
}

fn frames(mut data: &[u8]) -> Result<Vec<Frame<'_>>> {
    let mut rows = Vec::new();
    while !data.is_empty() {
        let (size, tail) = data.split_first_chunk::<4>().context("length")?;
        let n = u32::from_le_bytes(*size) as usize;
        ensure!(n > 0 && rows.len() < 428, "invalid frame");
        let (text, tail) = tail.split_at_checked(n).context("text")?;
        let (digest, tail) = tail.split_first_chunk::<32>().context("hash")?;
        rows.push((std::str::from_utf8(text)?, digest));
        data = tail;
    }
    ensure!(rows.len() == 428, "corpus coverage");
    Ok(rows)
}

pub fn run(
    expected: &str,
    bench: impl FnOnce(Rule<'_>, &Alphabet, &[Frame<'_>]) -> Result<()>,
) -> Result<()> {
    let args: Vec<_> = env::args_os().skip(1).collect();
    ensure!(
        args.len() == 4,
        "expected rule.bin graphemes.sym phones.sym corpus.bin"
    );
    for (path, size) in args
        .iter()
        .zip([RULE_BYTES, SYMBOL_BYTES, PHONE_BYTES, 29444])
    {
        ensure!(fs::metadata(path)?.len() == size as u64, "bad file size");
    }
    let raw = fs::read(&args[0])?;
    let g = fs::read(&args[1])?;
    let rule = Rule::load(&raw, &g, &fs::read(&args[2])?)?;
    let alphabet = Alphabet::load(&g)?;
    let data = fs::read(&args[3])?;
    ensure!(hex(&Sha256::digest(&data)) == expected, "bad corpus");
    let words = frames(&data)?;
    bench(rule, &alphabet, &words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framing() {
        let mut frame = 1u32.to_le_bytes().to_vec();
        frame.extend([b'a'; 33]);
        let mut data = frame.repeat(428);
        assert_eq!(frames(&data).unwrap().len(), 428);
        data.push(0);
        assert!(frames(&data).is_err());
        data.truncate(data.len() - 2);
        assert!(frames(&data).is_err());
        assert!(frames(&[]).is_err());
        assert!(frames(&[0; 36]).is_err());
    }
}
