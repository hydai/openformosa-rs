//! D133. One literal draft, one all-or-nothing block after prefill.
//! Verify every input outside timed passes before accepting measurements.
use super::super::fixed::suffix;
use super::*;
use crate::{Artifact, HIDDEN, TOKENS, graph::draft::Decoder, ops::metal::Metal};

fn prompt(a: &Artifact, p: &Partial) -> Result<Vec<f32>> {
    let (first, last) = text::token_parts(a, text::STREAM, text::forced(&p.committed))?;
    let mut input = a.embeddings(&first)?;
    input.extend_from_slice(&p.audio);
    input.extend(a.embeddings(&last)?);
    ensure!(
        input.len() == p.prefill * HIDDEN
            && digest(&input, f32::to_le_bytes) == p.expected["input"],
        "wrong prompt"
    );
    Ok(input)
}

fn candidate(a: &Artifact, p: &Partial) -> Result<Vec<u32>> {
    let mut ids = a.encode(suffix(&p.prev, &p.committed))?;
    ids.truncate(8);
    ids.truncate(
        ids.iter()
            .position(|&id| id == crate::EOS)
            .unwrap_or(ids.len()),
    );
    Ok(ids)
}

fn audit(d: &mut Decoder<'_>, input: &[f32], p: &Partial) -> Result<()> {
    // Exercise each width, including an intentionally wrong LAST input.
    // No proposed KV row may affect the resumed serial path.
    for n in 2..=8 {
        let ids = &p.ids[..n];
        let (scores, _) = d.prefill(input)?;
        ensure!(text::select(&scores) == ids[0], "wrong seed");
        let before = d.states();
        let mut bad = ids.to_vec();
        bad[n - 1] = if ids[n - 1] == 0 { 1 } else { 0 };
        let rejected = d.verify(&bad)?;
        ensure!(
            rejected.0.is_none() && rejected.2.is_some() && d.states() == before,
            "failed to restore width {n}"
        );
        for (i, &id) in ids.iter().enumerate() {
            ensure!(
                d.step(id)?.0 == p.ids[i + 1],
                "serial mismatch after rollback"
            );
        }
        let serial = d.states();
        d.prefill(input)?;
        let accepted = d.verify(ids)?;
        ensure!(
            accepted.0 == Some(p.ids[n]) && accepted.2.is_none() && d.states() == serial,
            "verification changed KV or recurrent state at width {n}"
        );
    }
    Ok(())
}

#[derive(Default, serde::Serialize)]
struct Stats {
    offered: usize,
    checked: usize,
    accepted: usize,
    singles: usize,
    restores: usize,
    gpu_ms: f64,
    wall_ms: f64,
}

fn run(
    d: &mut Decoder<'_>,
    a: &Artifact,
    p: &Partial,
    input: &[f32],
    enabled: bool,
) -> Result<Stats> {
    let start = Instant::now();
    let mut stats = Stats::default();
    let draft = if enabled {
        candidate(a, p)?
    } else {
        Vec::new()
    };
    stats.offered = draft.len();
    let (scores, prefill) = d.prefill(input)?;
    stats.gpu_ms = prefill.gpu_ms;
    let first = text::select(&scores);
    let mut next = first;
    let mut ids = Vec::new();
    let mut generated = Vec::new();
    // The shortest loop stop in text::stop has 16 generated tokens. Still
    // check every accepted ID and never feed EOS or an unverified continuation.
    if draft.len() >= 2 && draft[0] == first {
        let (result, verify, restore) = d.verify(&draft)?;
        stats.checked = draft.len();
        stats.gpu_ms += verify.gpu_ms;
        if let Some(id) = result {
            for proposed in draft {
                ensure!(!text::stop(&mut generated, proposed), "early draft stop");
                ids.push(proposed);
            }
            stats.accepted = ids.len();
            next = id;
        } else {
            stats.restores = 1;
            stats.gpu_ms += restore.context("missing rollback")?.gpu_ms;
        }
    }
    loop {
        ids.push(next);
        if text::stop(&mut generated, next) || ids.len() == 160 {
            break;
        }
        let (id, t) = d.step(next)?;
        next = id;
        stats.singles += 1;
        stats.gpu_ms += t.gpu_ms;
    }
    let answer = text::forced(&p.committed);
    let result = format!("{answer}{}", a.decode(&generated, true)?)
        .trim()
        .to_string();
    stats.wall_ms = start.elapsed().as_secs_f64() * 1000.;
    let part = if text::drift(&p.language, &result) {
        String::new()
    } else {
        result
    };
    let committed = text::agree(&p.committed, &p.prev, &part);
    ensure!(
        ids == p.ids
            && digest(&scores[..TOKENS], f32::to_le_bytes) == p.expected["first"]
            && sha256(part.as_bytes()) == p.expected["partial"]
            && sha256(committed.as_bytes()) == p.expected["committed"]
            && stats.singles + stats.accepted + 1 == ids.len(),
        "wrong scores, choices, work or caption at {} packet {}",
        p.name,
        p.index
    );
    Ok(stats)
}

#[test]
#[ignore = "D117, D114 audio and authorized BlackBear Metal INT8. Run alone"]
fn verify_partials() -> Result<()> {
    let (local, card, _) = fixture()?;
    let (meta, reference, checksum) = baseline(&card)?;
    let model = Model::metal_int8(Snapshot::open(&local.join("blackbear-full-fb9e3fb"))?, true)?;
    ensure!(
        model.fallback.is_none() && meta["device"] == model.backend(),
        "wrong device"
    );
    let inputs = capture_partials(&local, &card, &reference, &model)?;
    let artifact = model.decoder.artifact;
    drop(model.decoder.network);
    drop(model.net);
    let graph = crate::graph::Graph::new(Metal::blackbear_int8(true)?, &artifact)?;
    graph.pack_int8()?;
    let mut d = graph.verifier()?;
    let pilot = inputs
        .iter()
        .find(|p| p.name == PILOT[0].0 && p.index == PILOT[0].1)
        .context("pilot missing")?;
    objc2::rc::autoreleasepool(|_| audit(&mut d, &prompt(&artifact, pilot)?, pilot))?;
    for p in &inputs {
        let input = prompt(&artifact, p)?;
        objc2::rc::autoreleasepool(|_| run(&mut d, &artifact, p, &input, true))?;
    }
    let dir = local.join("d133");
    fs::create_dir_all(&dir)?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
    let file = format!("draft-{stamp}.jsonl");
    let mut out = BufWriter::new(fs::File::create_new(dir.join(&file))?);
    eprintln!("{file}");
    let header = json!({"device":meta["device"],"revision":meta["revision"],"source":card["source"],
        "baseline":checksum,"width":8,"audited":[2,3,4,5,6,7,8],"preflight":inputs.len()});
    writeln!(out, "{header}")?;
    for (i, p) in inputs.iter().enumerate() {
        let input = prompt(&artifact, p)?;
        let order = if i % 2 == 0 { "ADDA" } else { "DAAD" };
        let mut runs = Vec::new();
        for variant in order.chars() {
            runs.push(objc2::rc::autoreleasepool(|_| {
                run(&mut d, &artifact, p, &input, variant == 'D')
            })?);
        }
        let row =
            json!({"name":p.name,"index":p.index,"signature":p.expected,"order":order,"runs":runs});
        writeln!(out, "{row}")?;
    }
    out.flush()?;
    Ok(())
}
