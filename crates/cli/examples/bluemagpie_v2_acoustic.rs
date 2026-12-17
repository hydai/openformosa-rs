//! Private pipe for V2 experiments. U/A/Z keep decoded audio here. L/N/Z
//! also keep score and sampling here. Y replaces L for timed utterances.
//! An output directory selects b/Y/x/z. Resident voice replaces G and b with v.
use anyhow::{Context, Result, ensure};
use openformosa_rs_runtime::bluemagpie_v2::acoustic::{
    AudioSeal, Conditions, DecoderMode, English, MAX_FRAMES, MAX_SEAL_SAMPLES, NumberHead,
    Renderer, VoicePrior,
};
use openformosa_rs_runtime::bluemagpie_v2::{
    Encoder, EncoderWeights,
    acoustic::{ScoreInput, TimingInput, Unit, VOICE_SIZE},
    assembly::{Assembly, Rendered, Sampled, Sampling},
    binding::{
        Bindings, ResidentVoice,
        switch::{Answers, CodeSwitch, IntegerPlan, Mandarin, NativePku, PkuRules, Selector},
    },
    markup::{Markup, Normalized},
    plain::Plain,
    plan, rules, split,
};
use serde_json::json;
use std::{
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};
#[path = "../src/rss.rs"]
mod rss;
#[path = "bluemagpie_v2_acoustic/startup.rs"]
mod startup;
#[path = "bluemagpie_v2_acoustic/wav.rs"]
mod wav;

fn read(src: &mut impl Read, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    src.read_exact(&mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect())
}
fn seconds(src: &mut impl Read) -> Result<Option<f64>> {
    let mut buf = [0; 8];
    src.read_exact(&mut buf)?;
    let s = f64::from_le_bytes(buf);
    Ok((s != -1.0).then_some(s))
}

fn sampling(src: &mut impl Read, expected_seed: Option<u32>) -> Result<Sampling> {
    let mut b = [0; 17];
    src.read_exact(&mut b)?;
    ensure!(b[16] <= 1, "invalid V2 tail switch");
    let seed = u32::from_le_bytes(b[0..4].try_into()?);
    ensure!(
        expected_seed.is_none_or(|s| s == seed),
        "resident voice flow seed mismatch"
    );
    Sampling::new(
        seed,
        u32::from_le_bytes(b[4..8].try_into()?) as usize,
        f64::from_le_bytes(b[8..16].try_into()?),
        b[16] == 1,
    )
}

fn rendered(r: &Rendered, frames: usize, count: usize) -> serde_json::Value {
    json!({"count":count,"edit":r.edit,"edit_ms":r.edit_ms,
        "peak_rss_bytes":rss::peak_rss_bytes(),
        "flow":{"op":"F","frames":frames,"wall_ms":r.flow_ms,"timing":r.flow_timing},
        "decode":{"op":"D","frames":r.edit.decoded_frames,"wall_ms":r.decode_ms,"timing":r.decode_timing}
    })
}

fn sampled(s: &Sampled, n: usize, count: usize) -> serde_json::Value {
    let mut reply = rendered(&s.rendered, s.trace.frames, 0);
    reply["score"] = json!({"frames":n,"units":count,"prefix":s.trace.prefix,
        "timing":s.score_timing,"wall_ms":s.score_ms});
    reply["sampling"] = json!(s.trace);
    reply["sample_ms"] = json!(s.sample_ms);
    reply
}

struct Pending {
    plan: Markup,
    // I must send the context decisions through O before any dictionary rewrite.
    needs_plain: bool,
    // Set only when O found an English compound candidate awaiting K.
    rewrite_limit: Option<usize>,
}

fn resolve_markup(plan: Markup, parts: Normalized) -> Result<serde_json::Value> {
    let start = Instant::now();
    let (controls, request) = match plan.resolve(parts) {
        Ok(pair) => pair,
        Err(error) => return Ok(json!({"error":error.to_string()})),
    };
    let resolve_ms = start.elapsed().as_secs_f64() * 1000.;
    let start = Instant::now();
    let cuts = request.split()?;
    let split_ms = start.elapsed().as_secs_f64() * 1000.;
    Ok(json!({"controls":controls, "resolve_ms":resolve_ms, "split":cuts, "split_ms":split_ms}))
}

fn markup_op(
    tag: u8,
    bytes: &[u8],
    pending: &mut Option<Pending>,
    head: Option<&mut NumberHead>,
    english: Option<&mut English>,
    encoder: Option<&Encoder>,
    cold: bool,
) -> Result<serde_json::Value> {
    if matches!(tag, b'M' | b'I' | b'H') {
        let raw = std::str::from_utf8(bytes)?;
        let start = Instant::now();
        return Ok(match Markup::scan(raw) {
            Ok(plan) => {
                let scan_ms = start.elapsed().as_secs_f64() * 1000.;
                let mut msg = json!({"runs":plan.runs(), "scan_ms":scan_ms});
                if matches!(tag, b'I' | b'H') {
                    let start = Instant::now();
                    let plans = match rules::prepare(raw, &plan) {
                        Ok(plans) => plans,
                        Err(error) => return Ok(json!({"error":error.to_string()})),
                    };
                    msg["rules_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
                    if tag == b'H' {
                        let start = Instant::now();
                        let head = head.ok_or_else(|| anyhow::anyhow!("missing V2 number head"))?;
                        let encoder =
                            encoder.ok_or_else(|| anyhow::anyhow!("missing V2 text encoder"))?;
                        let readings = head.read(encoder, raw, &plan, &plans, cold)?;
                        msg["head_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
                        msg["readings"] = json!(readings);
                    }
                    msg["plans"] = json!(plans);
                }
                *pending = Some(Pending {
                    plan,
                    needs_plain: tag != b'M',
                    rewrite_limit: None,
                });
                msg
            }
            Err(error) => json!({"error":error.to_string()}),
        });
    }
    let Pending {
        plan,
        needs_plain,
        rewrite_limit,
    } = pending
        .take()
        .ok_or_else(|| anyhow::anyhow!("missing V2 markup"))?;
    if tag == b'K' {
        if bytes.is_empty() {
            return Ok(json!({"cancelled":true}));
        }
        ensure!(!needs_plain, "missing V2 plain normalization");
        let parts: Normalized = serde_json::from_slice(bytes)?;
        ensure!(
            rewrite_limit.is_none_or(|n| n == parts.max_chars),
            "changed V2 chunk limit"
        );
        return resolve_markup(plan, parts);
    }
    let data: Plain = serde_json::from_slice(bytes)?;
    let start = Instant::now();
    let (mut parts, rewrite) = match data.normalize(plan.runs().len()) {
        Ok(value) => value,
        Err(error) => return Ok(json!({"error":error.to_string()})),
    };
    let plain_ms = start.elapsed().as_secs_f64() * 1000.;
    // The host needs these exact runs for the phone frontend in either case.
    let after = json!(parts.parts);
    let mut reply = if let Some(reader) = english {
        let start = Instant::now();
        let decisions = if rewrite {
            reader.rewrite(&mut parts.parts)?
        } else {
            vec![]
        };
        let english_ms = start.elapsed().as_secs_f64() * 1000.;
        let final_parts = json!(parts.parts);
        let mut response = resolve_markup(plan, parts)?;
        response["english"] = json!({"decisions":decisions,"english_ms":english_ms});
        response["final"] = final_parts;
        response
    } else if rewrite {
        *pending = Some(Pending {
            plan,
            needs_plain: false,
            rewrite_limit: Some(parts.max_chars),
        });
        json!({})
    } else {
        resolve_markup(plan, parts)?
    };
    reply["after"] = after;
    reply["rewrite"] = json!(rewrite);
    reply["plain_ms"] = json!(plain_ms);
    Ok(reply)
}

enum MandarinMode {
    Original,
    Integers,
    Spans,
    Pku(PkuRules),
    Tokenizer(Box<NativePku>),
}

// Read each bounded reply here, never as a top-level worker operation.
// A zero-sized response cancels only the outstanding frontend operation.
fn mandarin_reply(
    src: &mut impl Read,
    dst: &mut impl Write,
    q: serde_json::Value,
) -> Result<Vec<u8>> {
    let question = json!({"mandarin":q});
    writeln!(dst, "{question}")?;
    dst.flush()?;
    let mut header = [0; 9];
    src.read_exact(&mut header)?;
    let n = u32::from_le_bytes(header[1..5].try_into()?) as usize;
    if header[0] != b'w' || header[5..] != [0; 4] || n > split::MAX_BYTES {
        // Framing is lost. Never reinterpret the unread body as another command.
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid Mandarin callback").into());
    }
    ensure!(n > 0, "Mandarin callback cancelled");
    let mut data = vec![0; n];
    src.read_exact(&mut data)?;
    Ok(data)
}

fn mandarin(
    src: &mut impl Read,
    dst: &mut impl Write,
    q: &Mandarin,
    selector: Option<&Selector>,
    mode: &MandarinMode,
) -> Result<Answers> {
    let mut ask = |q| mandarin_reply(src, dst, q);
    if matches!(mode, MandarinMode::Original) {
        let data = ask(json!(q))?;
        return match selector {
            Some(s) => s.resolve(&data),
            None => Ok(serde_json::from_slice(&data)?),
        };
    }
    let selector = selector.context("missing V2 selection tables")?;
    let plan = IntegerPlan::new(q)?;
    if let MandarinMode::Tokenizer(model) = mode {
        return plan.resolve_tokenizer(selector, model, ask);
    }
    if let MandarinMode::Pku(rules) = mode {
        return plan.resolve_pku(selector, rules, ask);
    }
    let data = ask(json!(plan))?;
    if matches!(mode, MandarinMode::Spans) {
        plan.resolve_spans(selector, &data)
    } else {
        plan.resolve(selector, &data)
    }
}

fn frontend_error(err: anyhow::Error) -> Result<serde_json::Value> {
    if err.is::<io::Error>() {
        return Err(err);
    }
    Ok(json!({"error":err.to_string()}))
}

struct Speech {
    renderer: Renderer,
    bindings: Option<Bindings>,
    english: Option<English>,
    head: Option<NumberHead>,
    prior: Option<VoicePrior>,
    seal: Option<AudioSeal>,
}

fn load_speech(
    args: &[std::ffi::OsString],
    mode: DecoderMode,
    startup: &mut startup::Startup,
) -> Result<Speech> {
    let (folder, decoder) = (Path::new(&args[1]), Path::new(&args[2]));
    let mut m = match args[3].to_str() {
        Some("cpu") => Renderer::cpu_with_decoder(folder, decoder, mode)?,
        #[cfg(target_os = "macos")]
        Some(device @ ("metal" | "tensor")) => {
            Renderer::metal_with_decoder(folder, decoder, device == "tensor", mode)?
        }
        _ => anyhow::bail!("unknown or unsupported device"),
    };
    startup.split(
        "renderer",
        &[("speech_metal", m.load.metal), ("decoder", m.load.decoder)],
    )?;
    if let Some(dir) = args.get(4) {
        m.load_timing(Path::new(dir))?;
    }
    startup.mark("timing")?;
    let bindings = args
        .get(12)
        .map(|dir| Bindings::load(Path::new(dir)))
        .transpose()?;
    startup.mark("bindings")?;
    let english = args
        .get(11)
        .map(|dir| English::load(Path::new(dir)))
        .transpose()?;
    startup.mark("english")?;
    let head = args
        .get(10)
        .map(|dir| NumberHead::load(Path::new(dir)))
        .transpose()?;
    startup.mark("number_head")?;
    let prior = if let Some(dir) = args.get(7) {
        Some(match args[8].to_str() {
            Some("cpu") => VoicePrior::cpu(Path::new(dir))?,
            #[cfg(target_os = "macos")]
            Some("metal") => VoicePrior::metal(Path::new(dir))?,
            _ => anyhow::bail!("unsupported prior backend"),
        })
    } else {
        None
    };
    startup.mark("voice_prior")?;
    let seal = args
        .get(9)
        .map(|dir| AudioSeal::cpu(Path::new(dir)))
        .transpose()?;
    startup.mark("watermark")?;
    Ok(Speech {
        renderer: m,
        bindings,
        english,
        head,
        prior,
        seal,
    })
}

fn main() -> Result<()> {
    let mut startup = startup::Startup::new();
    let mut args: Vec<_> = std::env::args_os().collect();
    let decoder_mode = if args.len() == 22 && args[21] == "preload-decoder" {
        DecoderMode::Preload
    } else {
        DecoderMode::Sequential
    };
    let direct = (args.len() == 22 && args[21] == "direct-bf16")
        || (decoder_mode == DecoderMode::Preload && args[3] != "cpu");
    let preload = direct
        || decoder_mode == DecoderMode::Preload
        || (args.len() == 22 && args[21] == "preload-encoder");
    ensure!(
        !direct || args[3] == "metal" || args[3] == "tensor",
        "direct BF16 requires mixed Metal text"
    );
    if preload {
        args.pop();
    }
    ensure!(
        matches!(args.len(), 4..=6)
            || (matches!(args.len(), 7 | 9..=19 | 21)
                && args[6] == "mixed"
                && args.get(14).is_none_or(|x| x == "resident-voice")),
        "expected BUNDLE CODEC cpu|metal|tensor [TIMING [ENCODER [mixed [VOICE cpu|metal [SEAL [HEAD [ENGLISH [BINDING [WAV_DIR [resident-voice [SWITCH [READING [integers|spans|pku-rules PKU|tokenizer PKU FEATURES MODEL [preload-encoder|direct-bf16|preload-decoder]]]]]]]]]]]]]]"
    );
    ensure!(
        (args.len() == 19) == args.get(17).is_some_and(|s| s == "pku-rules"),
        "pku-rules requires one PKU table directory"
    );
    ensure!(
        (args.len() == 21) == args.get(17).is_some_and(|s| s == "tokenizer"),
        "tokenizer requires PKU rules, features and model"
    );
    startup.mark("arguments")?;
    let mandarin_mode = match args.get(17) {
        Some(s) if s == "tokenizer" => MandarinMode::Tokenizer(Box::new(NativePku::load(
            Path::new(&args[18]),
            Path::new(&args[19]),
            Path::new(&args[20]),
        )?)),
        Some(s) if s == "pku-rules" => MandarinMode::Pku(PkuRules::load(Path::new(&args[18]))?),
        None => MandarinMode::Original,
        Some(s) if s == "integers" => MandarinMode::Integers,
        Some(s) if s == "spans" => MandarinMode::Spans,
        Some(_) => anyhow::bail!("unknown Mandarin mode"),
    };
    startup.mark("pku")?;
    let wav_dir = args.get(13).map(std::fs::canonicalize).transpose()?;
    ensure!(
        wav_dir.as_ref().is_none_or(|dir| dir.is_dir()),
        "invalid V2 WAV directory"
    );
    startup.mark("directory")?;
    let folder = Path::new(&args[1]);
    let mut switch = args
        .get(15)
        .map(|dir| CodeSwitch::load(Path::new(dir)))
        .transpose()?;
    startup.mark("switch")?;
    let selector = args
        .get(16)
        .map(|dir| Selector::load(Path::new(dir)))
        .transpose()?;
    startup.mark("selector")?;
    let mut resident = args
        .get(14)
        .map(|_| ResidentVoice::load(folder))
        .transpose()?;
    startup.mark("resident_voice")?;
    let (speech, weights) = if preload {
        let path = Path::new(&args[5]);
        let (speech, weights) = startup.alongside(
            || EncoderWeights::open(path),
            |timer| load_speech(&args, decoder_mode, timer),
        )?;
        (speech, Some(weights))
    } else {
        (load_speech(&args, decoder_mode, &mut startup)?, None)
    };
    let Speech {
        renderer: m,
        mut bindings,
        mut english,
        mut head,
        prior,
        seal,
    } = speech;
    let mixed = args.len() >= 7;
    let encoder = if let Some(dir) = args.get(5) {
        let path = Path::new(dir);
        let e = match (args[3].to_str(), weights) {
            (Some("cpu"), Some(w)) => w.cpu_mixed()?,
            #[cfg(target_os = "macos")]
            (Some(mode @ ("metal" | "tensor")), Some(w)) if direct => {
                w.metal_mixed_direct(mode == "tensor")?
            }
            #[cfg(target_os = "macos")]
            (Some(mode @ ("metal" | "tensor")), Some(w)) => w.metal_mixed(mode == "tensor")?,
            (Some("cpu"), None) if mixed => Encoder::cpu_mixed(path)?,
            (Some("cpu"), None) => Encoder::cpu(path)?,
            #[cfg(target_os = "macos")]
            (Some(mode @ ("metal" | "tensor")), None) if mixed => {
                Encoder::metal_mixed(path, mode == "tensor")?
            }
            #[cfg(target_os = "macos")]
            (Some(mode @ ("metal" | "tensor")), None) => Encoder::metal(path, mode == "tensor")?,
            _ => anyhow::bail!("unsupported encoder backend"),
        };
        ensure!(e.backend == m.backend, "inconsistent V2 devices");
        Some(e)
    } else {
        None
    };
    if let Some(e) = &encoder {
        let parts = [
            ("encoder_metal", e.load.metal),
            ("encoder_artifact", e.load.artifact),
        ];
        // In preload mode the artifact belongs to the background timeline.
        startup.split("encoder_graph", if preload { &parts[..1] } else { &parts })?;
    }
    let (mut src, mut dst) = (io::stdin().lock(), io::BufWriter::new(io::stdout().lock()));
    let mut info = json!({"backend":m.backend,"protocol":1,"timing_model":args.len()>=5,"text_encoder":encoder.is_some(),"mixed_text":mixed,"voice_backend":prior.as_ref().map(|voice|&voice.backend),"watermark_backend":seal.as_ref().map(|_|"cpu")});
    if bindings.is_some() {
        info["binding"] = json!(true);
    }
    if wav_dir.is_some() {
        info["wav"] = json!("pcm16");
    }
    if selector.is_some() {
        info["native_reading"] = json!(true);
    }
    if !matches!(mandarin_mode, MandarinMode::Original) {
        info["native_integers"] = json!(true);
    }
    if matches!(mandarin_mode, MandarinMode::Tokenizer(_)) {
        info["native_tokenizer"] = json!(true);
    }
    if matches!(
        mandarin_mode,
        MandarinMode::Pku(_) | MandarinMode::Tokenizer(_)
    ) {
        info["native_pku_rules"] = json!(true);
    }
    if matches!(
        mandarin_mode,
        MandarinMode::Spans | MandarinMode::Pku(_) | MandarinMode::Tokenizer(_)
    ) {
        info["native_spans"] = json!(true);
    }
    if switch.is_some() {
        info["code_switch"] = json!(true);
    }
    if resident.is_some() {
        info["resident_voice"] = json!(true);
    }
    if english.is_some() {
        info["english"] = json!("cpu");
    }
    if head.is_some() {
        info["number_head"] = json!("cpu");
    }
    if preload {
        info["speech_load"] = json!(&m.load.speech);
        info["encoder_upload"] = json!(&encoder.as_ref().context("preloaded encoder")?.load.upload);
    }
    startup.finish(&mut info)?;
    writeln!(dst, "{info}")?;
    dst.flush()?;
    let mut assembly: Option<Assembly> = None;
    let mut pending: Option<Pending> = None;
    loop {
        let mut tag = [0u8; 1];
        if src.read(&mut tag)? == 0 {
            ensure!(
                bindings.as_ref().is_none_or(Bindings::is_empty),
                "unfinished bound chunks"
            );
            ensure!(assembly.is_none(), "unfinished V2 utterance");
            ensure!(pending.is_none(), "unfinished V2 markup");
            break;
        }
        let mut header = [0u8; 8];
        src.read_exact(&mut header)?;
        let n = u32::from_le_bytes(header[..4].try_into()?) as usize;
        let steps = u32::from_le_bytes(header[4..].try_into()?) as usize;
        if wav_dir.is_some() {
            let bind = if resident.is_some() {
                tag[0] == b'v' || (switch.is_some() && tag[0] == b'f')
            } else {
                matches!(tag[0], b'G' | b'b')
            };
            ensure!(
                bind || matches!(tag[0], b'H' | b'O' | b'K' | b'Y' | b'x' | b'z'),
                "unexpected operation in V2 WAV mode"
            );
        } else {
            ensure!(tag[0] != b'v', "missing resident voice mode");
        }
        if bindings.as_ref().is_some_and(|b| !b.is_empty()) {
            ensure!(
                if assembly.is_some() {
                    tag[0] == b'x'
                } else {
                    matches!(tag[0], b'b' | b'v' | b'Y' | b'f')
                },
                "unexpected operation with bound chunks"
            );
        }
        if let Some(active) = &assembly {
            let allowed = match tag[0] {
                b'E' | b'Q' | b'R' | b'P' | b'Z' | b'z' => true,
                b'N' | b'x' => active.uses_sampling(),
                b'S' | b'A' => !active.uses_sampling(),
                _ => false,
            };
            ensure!(allowed, "unexpected operation during V2 assembly");
        } else {
            ensure!(tag[0] != b'N', "missing V2 sampling session");
        }
        // NumberReader may call the encoder between scanning and normalization.
        // After the compound lookup only the final runs (or cancellation) are legal.
        if let Some(state) = &pending {
            ensure!(
                tag[0] == b'K' || (state.rewrite_limit.is_none() && matches!(tag[0], b'E' | b'O')),
                "unexpected operation during V2 markup"
            );
        }
        if (matches!(tag[0], b'M' | b'I' | b'H' | b'Y') || (tag[0] == b'K' && n == 0))
            && let Some(head) = head.as_mut()
        {
            head.clear_states();
        }
        if matches!(tag[0], b'M' | b'I' | b'H' | b'O' | b'K') {
            ensure!(
                n <= split::MAX_BYTES
                    && (steps == 0 || (tag[0] == b'H' && steps == 1))
                    && (tag[0] != b'O' || n > 0),
                "invalid V2 markup request"
            );
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let reply = markup_op(
                tag[0],
                &bytes,
                &mut pending,
                head.as_mut(),
                english.as_mut(),
                encoder.as_ref(),
                steps == 1,
            )?;
            writeln!(dst, "{reply}")?;
            dst.flush()?;
            continue;
        }
        if tag[0] == b'f' {
            let (Some(front), Some(e), Some(en)) = (&mut switch, &encoder, &english) else {
                anyhow::bail!("missing code-switch models")
            };
            ensure!(
                steps == 0 && (1..=split::MAX_BYTES).contains(&n),
                "invalid frontend request"
            );
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let reply = front
                .frontend(serde_json::from_slice(&bytes)?, e, en, |q| {
                    mandarin(&mut src, &mut dst, q, selector.as_ref(), &mandarin_mode)
                })
                .or_else(frontend_error)?;
            writeln!(dst, "{reply}")?;
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'b' | b'v' | b'x') {
            let (Some(binding), Some(e), Some(head), Some(english)) = (
                bindings.as_mut(),
                encoder.as_ref(),
                head.as_mut(),
                english.as_mut(),
            ) else {
                anyhow::bail!("missing V2 binding models")
            };
            let reply = if tag[0] != b'x' {
                ensure!(
                    n <= split::MAX_BYTES
                        && steps
                            <= if switch.is_some() {
                                7
                            } else if tag[0] == b'v' {
                                3
                            } else {
                                1
                            },
                    "invalid V2 binding packet"
                );
                if n == 0 {
                    ensure!(steps == 0, "invalid binding cancellation");
                    binding.clear();
                    if let Some(voice) = resident.as_mut() {
                        voice.clear();
                        head.clear_states();
                    }
                    json!({"cancelled":true})
                } else {
                    // v bit 1: first chunk, prefixed by a 32-bit flow seed.
                    // Bit 0 requests the same alignment trace as b.
                    let seed = if steps & 2 != 0 {
                        let mut buf = [0; 4];
                        src.read_exact(&mut buf)?;
                        Some(u32::from_le_bytes(buf))
                    } else {
                        None
                    };
                    let mut bytes = vec![0; n];
                    src.read_exact(&mut bytes)?;
                    // Bit 2 requests the mixed frontend. Resolve before changing
                    // voice or binding state so a rejected input can be retried.
                    let (request, report) = if steps & 4 != 0 {
                        let Some(front) = &mut switch else {
                            anyhow::bail!("missing mixed frontend")
                        };
                        match front.bind(serde_json::from_slice(&bytes)?, e, english, |q| {
                            mandarin(&mut src, &mut dst, q, selector.as_ref(), &mandarin_mode)
                        }) {
                            Ok((request, report)) => (request, Some(report)),
                            Err(err) => {
                                writeln!(dst, "{}", frontend_error(err)?)?;
                                dst.flush()?;
                                continue;
                            }
                        }
                    } else {
                        (serde_json::from_slice(&bytes)?, None)
                    };
                    let supplied;
                    let (voice, receipt) = if let Some(state) = resident.as_mut() {
                        let Some(prior) = prior.as_ref() else {
                            anyhow::bail!("missing V2 voice prior")
                        };
                        state.bind(prior, seed, &request)?
                    } else {
                        supplied = read(&mut src, VOICE_SIZE)?;
                        (supplied.as_slice(), None)
                    };
                    let mut reply =
                        binding.prepare(request, voice, e, &m, (head, english), steps & 1 != 0)?;
                    if let Some(report) = report {
                        reply["switch"] = report;
                    }
                    if let Some(mut voice) = receipt {
                        voice["peak_rss_bytes"] = json!(rss::peak_rss_bytes());
                        reply["voice"] = voice;
                    }
                    reply
                }
            } else {
                ensure!(n == 0 && steps == 0, "unexpected bound render data");
                let Some(active) = assembly.as_mut() else {
                    anyhow::bail!("unscheduled bound render")
                };
                let r = binding.render_next(e, &m, active)?;
                let mut v = sampled(&r.sampled, r.plan.ticks.div_ceil(2), r.units);
                v["plan"] = json!(r.plan);
                v["reencoded"] = json!(r.reencoded);
                if let Some(trace) = r.trace {
                    v["score_trace"] = trace;
                }
                v
            };
            writeln!(dst, "{reply}")?;
            dst.flush()?;
            continue;
        }
        if tag[0] == b'Q' {
            ensure!(
                (1..=128).contains(&n) && steps == 0,
                "invalid English request"
            );
            let reader = english
                .as_mut()
                .ok_or_else(|| anyhow::anyhow!("missing English reader"))?;
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let start = Instant::now();
            let mut reply = reader.read(std::str::from_utf8(&bytes)?)?;
            reply["wall_ms"] = json!(start.elapsed().as_secs_f64() * 1000.);
            writeln!(dst, "{reply}")?;
            dst.flush()?;
            continue;
        }
        if tag[0] == b'C' {
            ensure!(
                (1..=split::MAX_BYTES).contains(&n) && steps == 0,
                "invalid V2 split request"
            );
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let request: split::Request = serde_json::from_slice(&bytes)?;
            let start = Instant::now();
            let cuts = request.split()?;
            let split_ms = start.elapsed().as_secs_f64() * 1000.;
            writeln!(dst, "{}", json!({"split":cuts, "split_ms":split_ms}))?;
            dst.flush()?;
            continue;
        }
        if tag[0] == b'Y' {
            ensure!(
                seal.is_some() && (1..=262_144).contains(&n) && steps <= 1,
                "invalid V2 layout request"
            );
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let settings = sampling(
                &mut src,
                resident.as_ref().map(ResidentVoice::seed).transpose()?,
            )?;
            let request = serde_json::from_slice(&bytes)?;
            let start = Instant::now();
            let (active, layout) = Assembly::scheduled(&request, steps == 1, settings)?;
            if let Some(binding) = bindings.as_mut() {
                binding.schedule(&request, &layout)?;
            }
            let layout_ms = start.elapsed().as_secs_f64() * 1000.;
            assembly = Some(active);
            writeln!(dst, "{}", json!({"layout":layout, "layout_ms":layout_ms}))?;
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'U' | b'L') {
            ensure!(
                seal.is_some() && (1..=MAX_FRAMES).contains(&n) && steps <= 1,
                "invalid V2 assembly request"
            );
            let duration = seconds(&mut src)?;
            let starts = (0..n)
                .map(|_| seconds(&mut src))
                .collect::<Result<Vec<_>>>()?;
            assembly = Some(if tag[0] == b'L' {
                Assembly::sampled(&starts, duration, steps == 1, sampling(&mut src, None)?)?
            } else {
                Assembly::new(&starts, duration, steps == 1)?
            });
            writeln!(dst, "{}", json!({"chunks":n}))?;
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'Z' | b'z') {
            ensure!(
                steps == 16000 && (tag[0] == b'z' || n == 0),
                "invalid V2 finalization"
            );
            let target = if tag[0] == b'z' {
                let Some(dir) = &wav_dir else {
                    anyhow::bail!("missing V2 WAV directory")
                };
                Some(wav::Destination::read(dir, &mut src, n)?)
            } else {
                None
            };
            let (Some(active), Some(generator)) = (assembly.take(), seal.as_ref()) else {
                anyhow::bail!("no active V2 utterance")
            };
            let marked = active.finish(generator)?;
            if let Some(binding) = bindings.as_mut() {
                binding.clear();
            }
            if let Some(voice) = resident.as_mut() {
                voice.clear();
            }
            let mut reply = json!({"count":marked.samples.len(),"sample_rate":16000,"backend":"cpu",
                "pad":marked.pad,"overflow":marked.overflow,"input":marked.input,"output":marked.output,
                "wall_ms":marked.wall_ms});
            if let Some(target) = target {
                reply["wav"] = target.save(&marked)?;
            }
            reply["peak_rss_bytes"] = json!(rss::peak_rss_bytes());
            writeln!(dst, "{reply}")?;
            if wav_dir.is_none() {
                for v in marked.samples {
                    dst.write_all(&v.to_le_bytes())?;
                }
            }
            dst.flush()?;
            continue;
        }
        if tag[0] == b'W' {
            ensure!(
                (1..=MAX_SEAL_SAMPLES).contains(&n) && steps == 16000,
                "invalid AudioSeal request"
            );
            let generator = seal
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("missing V2 AudioSeal"))?;
            let samples = read(&mut src, n)?;
            let start = Instant::now();
            let audio = generator.apply(&samples)?;
            writeln!(
                dst,
                "{}",
                json!({"count":audio.len(),"sample_rate":16000,"backend":"cpu",
                "wall_ms":start.elapsed().as_secs_f64()*1000.,"peak_rss_bytes":rss::peak_rss_bytes()})
            )?;
            for v in audio {
                dst.write_all(&v.to_le_bytes())?;
            }
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'G' | b'J') {
            ensure!(n < 1 << 31 && steps == 32, "invalid prior request");
            let Some(prior) = &prior else {
                anyhow::bail!("missing V2 voice prior")
            };
            let voice = prior.sample_voice(n as u32, tag[0] == b'J')?;
            writeln!(
                dst,
                "{}",
                json!({"count":voice.embedding.len(),"trace_count":voice.path.len(),"timing":voice.timing,"wall_ms":voice.wall_ms,"peak_rss_bytes":rss::peak_rss_bytes()})
            )?;
            for v in voice.path.iter().chain(&voice.embedding) {
                dst.write_all(&v.to_le_bytes())?;
            }
            dst.flush()?;
            continue;
        }
        if tag[0] == b'P' {
            ensure!(
                (1..=1_048_576).contains(&n) && steps == 0,
                "invalid plan request size"
            );
            let mut bytes = vec![0; n];
            src.read_exact(&mut bytes)?;
            let request = serde_json::from_slice(&bytes)?;
            let result = match &mut assembly {
                Some(active) => active.plan(&request)?,
                None => plan::plan(&request)?,
            };
            writeln!(dst, "{}", serde_json::to_string(&result)?)?;
            dst.flush()?;
            continue;
        }
        ensure!(
            (1..=MAX_FRAMES).contains(&n),
            "frame count outside 1..{MAX_FRAMES}"
        );
        if matches!(tag[0], b'E' | b'B') {
            ensure!(steps == 0, "invalid encoder request");
            let Some(e) = &encoder else {
                anyhow::bail!("missing V2 text encoder")
            };
            let mut bytes = vec![0u8; 4 * n];
            src.read_exact(&mut bytes)?;
            let ids: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let start = Instant::now();
            if tag[0] == b'B' {
                let (trace, timing) = e.trace(&ids)?;
                let counts: Vec<_> = trace.iter().map(|(k, v)| (k, v.len())).collect();
                writeln!(
                    dst,
                    "{}",
                    json!({"layers":counts,"timing":timing,
                    "wall_ms":start.elapsed().as_secs_f64()*1000.,"peak_rss_bytes":rss::peak_rss_bytes()})
                )?;
                for v in trace.values().flatten() {
                    dst.write_all(&v.to_le_bytes())?;
                }
                dst.flush()?;
                continue;
            }
            let cached = head.as_mut().and_then(|h| h.take_states(&ids));
            let reused = cached.is_some();
            let (x, timing) = match cached {
                Some(x) => (x, Default::default()),
                None => e.states(&ids)?,
            };
            let mut reply = json!({"count":x.len(),"timing":timing,
                "wall_ms":start.elapsed().as_secs_f64()*1000.,"peak_rss_bytes":rss::peak_rss_bytes()});
            if head.is_some() {
                reply["head_reuse"] = json!(reused);
            }
            writeln!(dst, "{reply}")?;
            for v in x {
                dst.write_all(&v.to_le_bytes())?;
            }
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'R' | b'V') {
            ensure!(
                n >= 2 && steps == 0 && args.len() >= 5,
                "invalid timing request"
            );
            let mut bytes = vec![0u8; 8 * n];
            src.read_exact(&mut bytes)?;
            let ids: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| u32::from_le_bytes(*b))
                .collect();
            let r = m.predict(
                &TimingInput {
                    ids: &ids[..n],
                    ends: &ids[n..],
                    states: &read(&mut src, n * 1536)?,
                    speaker: &read(&mut src, 192)?,
                },
                tag[0] == b'V',
            )?;
            writeln!(
                dst,
                "{}",
                json!({"count":[r.logits.len(),r.hidden.len()],"d":r.raw_duration,
                "duration":r.duration,"pause":r.pause,"timing":r.timing,"wall_ms":r.wall_ms,
                "peak_rss_bytes":rss::peak_rss_bytes()})
            )?;
            for x in r.logits.iter().chain(&r.hidden) {
                dst.write_all(&x.to_le_bytes())?;
            }
            dst.flush()?;
            continue;
        }
        if matches!(tag[0], b'S' | b'T' | b'N') {
            let count = steps;
            ensure!((1..=2 * n).contains(&count), "invalid unit count");
            let mut units = Vec::with_capacity(count);
            for _ in 0..count {
                let mut bytes = [0; 16];
                src.read_exact(&mut bytes)?;
                let get =
                    |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
                units.push(Unit {
                    phone: get(0),
                    language: get(4),
                    ticks: get(8),
                    stress: get(12),
                });
            }
            ensure!(
                units.iter().map(|u| u.ticks).sum::<usize>() == 2 * n,
                "inconsistent score length"
            );
            let input = ScoreInput {
                units: &units,
                states: &read(&mut src, count * 1536)?,
                voice: &read(&mut src, VOICE_SIZE)?,
            };
            if tag[0] == b'N' {
                let active = assembly
                    .as_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing V2 sampling session"))?;
                let s = active.render_units(&m, &input)?;
                let reply = sampled(&s, n, count);
                writeln!(dst, "{reply}")?;
                dst.flush()?;
                continue;
            }
            let r = m.score(&input, tag[0] == b'T')?;
            let values = [r.hard, r.context, r.global_pair, r.controls, r.score];
            writeln!(
                dst,
                "{}",
                json!({"count":values.each_ref().map(|v|v.len()),"timing":r.timing,
                "wall_ms":r.wall_ms,"peak_rss_bytes":rss::peak_rss_bytes()})
            )?;
            for data in values {
                for x in data {
                    dst.write_all(&x.to_le_bytes())?;
                }
            }
            dst.flush()?;
            continue;
        }
        let result = match tag[0] {
            b'F' | b'A' => {
                ensure!(tag[0] == b'F' || assembly.is_some(), "missing V2 assembly");
                let conditions = Conditions {
                    hard: &read(&mut src, n * 768)?,
                    context: &read(&mut src, n * 768)?,
                    global_pair: &read(&mut src, 2 * 1024)?,
                    known: &read(&mut src, n * 32)?,
                    scale: &read(&mut src, n)?,
                    noise: &read(&mut src, n * 32)?,
                    steps,
                };
                if let Some(active) = &mut assembly {
                    let r = active.render(&m, &conditions)?;
                    let tail = active.prefix();
                    writeln!(dst, "{}", rendered(&r, n, tail.len()))?;
                    for x in tail {
                        dst.write_all(&x.to_le_bytes())?;
                    }
                    dst.flush()?;
                    continue;
                }
                m.flow(&conditions)?
            }
            b'D' if steps == 0 => m.decode(&read(&mut src, n * 32)?)?,
            _ => anyhow::bail!("invalid operation"),
        };
        writeln!(
            dst,
            "{}",
            json!({"count":result.values.len(),"velocity":result.first_velocity.len(),
            "timing":result.timing,"wall_ms":result.wall_ms,"peak_rss_bytes":rss::peak_rss_bytes()})
        )?;
        for x in result.values.iter().chain(&result.first_velocity) {
            dst.write_all(&x.to_le_bytes())?;
        }
        dst.flush()?;
    }
    Ok(())
}
