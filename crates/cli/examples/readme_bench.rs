//! Resident benchmark worker. Use the optional stage profiles separately from README timings.
use anyhow::{Result, bail, ensure};
use openformosa_rs_runtime::{
    Artifact, MetalOptions, Model, blackbear, bluemagpie,
    bluemagpie_v2::synthesis::{Device, FlowOptions, Options, Synthesizer, VoiceDevice},
    flash, sikadeer,
};
use serde_json::json;
use std::{
    io::{self, BufRead, Write},
    path::Path,
    time::Instant,
};

const SENTENCE: &str = "早安，今天我們一起去花蓮看海。";
const PROMPT: &str = "搭上開往花蓮的火車，窗外的";

fn pcm() -> Result<Vec<i16>> {
    let mut wav = hound::WavReader::open("docs/demos/bluemagpie-v2.wav")?;
    let spec = wav.spec();
    ensure!(spec.sample_rate == 16000 && spec.channels == 1 && spec.bits_per_sample == 16);
    Ok(wav.samples().collect::<Result<_, _>>()?)
}

fn serve<T: serde::Serialize>(mut run: impl FnMut() -> Result<T>) -> Result<()> {
    serve_report(|| Ok((run()?, None::<()>)))
}

fn serve_report<T: serde::Serialize, U: serde::Serialize>(
    mut run: impl FnMut() -> Result<(T, Option<U>)>,
) -> Result<()> {
    println!("ready");
    io::stdout().flush()?;
    for request in io::stdin().lock().lines() {
        ensure!(request?.is_empty());
        let start = Instant::now();
        let (output, report) = run()?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        let mut row = json!({"ms":ms, "result":output});
        if let Some(report) = report {
            row["profile"] = serde_json::to_value(report)?;
        }
        println!("{row}");
        io::stdout().flush()?;
    }
    Ok(())
}

// Keep timing and raw frame checks outside the regular README measurement path.
fn profile_flash(options: flash::MetalOptions) -> Result<()> {
    let input = pcm()?;
    let asset = flash::Snapshot::open(Path::new(".local/blackbear-flash-fp32"))?;
    let model = flash::Model::metal_with_options(asset, false, options)?;
    let mut reusable = model.session("zh")?;
    println!("ready");
    io::stdout().flush()?;
    for command in io::stdin().lock().lines() {
        let command = command?;
        let start = Instant::now();
        let elapsed = || start.elapsed().as_secs_f64() * 1000.;
        let mut fresh = match command.as_str() {
            "fresh" => Some(model.session("zh")?),
            "reset" => {
                reusable.reset();
                None
            }
            _ => bail!("expected fresh or reset"),
        };
        let stream = fresh.as_mut().unwrap_or(&mut reusable);
        let setup = elapsed();
        let mut events = Vec::new();
        for chunk in input.chunks(flash::CHUNK) {
            for event in stream.push(chunk)? {
                events.push((event, elapsed()));
            }
        }
        let event = stream.finish()?;
        events.push((event, elapsed()));
        drop(fresh);
        let ms = elapsed();
        let response = json!({
            "ms": ms, "setup_ms": setup,
            "at_ms": events.iter().map(|(_,t)| *t).collect::<Vec<_>>(),
            "result": events.iter().map(|(e,_)| &e.text).collect::<Vec<_>>(),
            "frames": events.iter().map(|(e,_)| &e.frame_ids).collect::<Vec<_>>(),
            "ctc": events.iter().map(|(e,_)| &e.ids).collect::<Vec<_>>(),
            "timing": events.iter().map(|(e,_)| e.timing).collect::<Vec<_>>(),
        });
        println!("{response}");
        io::stdout().flush()?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let mode = args.get(3).map(String::as_str);
    let stages = matches!(mode, Some("stages" | "stages-tensor"));
    let scalar_exp = mode == Some("stages-scalar-exp");
    let tiled = mode == Some("tensor-16x32-overlap");
    let mps = mode == Some("tts-auto-mps");
    let auto = mode == Some("tts-auto") || mps;
    let rng = if mps {
        openformosa_rs_runtime::TtsRng::Mps
    } else {
        openformosa_rs_runtime::TtsRng::Cpu
    };
    let tensor = tiled || mode == Some("stages-tensor");
    ensure!(
        args.len() == 3
            || (args.len() == 4
                && match args[1].as_str() {
                    "sikadeer" => (stages || scalar_exp) && !tensor && args[2] == "cpu",
                    "v1" | "v2" => auto && args[2] == "metal",
                    "v1-capped" => !mps && (stages || auto) && args[2] == "metal",
                    "v2-fixed" => !mps && (stages || tiled || auto) && args[2] == "metal",
                    _ => false,
                }),
        "use readme_bench MODEL cpu|metal [stages|stages-tensor|tensor-16x32-overlap|tts-auto|tts-auto-mps|stages-scalar-exp]"
    );
    let metal = match args[2].as_str() {
        "metal" => true,
        "cpu" => false,
        _ => bail!("expected cpu or metal"),
    };
    let opts = MetalOptions {
        split_k: false,
        tensor_ops: false,
    };
    match args[1].as_str() {
        "barbet" => {
            let asset = Artifact::open(Path::new(".local/barbet-sft-75c13b1"))?;
            let model = if metal {
                Model::metal(asset, false, opts)?
            } else {
                Model::cpu(asset)?
            };
            serve(|| {
                let ids = model.artifact.prompt(PROMPT, false)?;
                let mut session = model.session(ids.len() + 7, 256)?;
                let tokens = session.generate(&ids, 8)?;
                Ok((model.artifact.decode(&tokens, true)?, tokens))
            })
        }
        "flash-profile"
        | "flash-profile-tensor"
        | "flash-profile-pool"
        | "flash-profile-auto"
        | "flash-profile-metal" => {
            ensure!(metal, "Flash profile requires Metal");
            // Pin the D102 controls even as production defaults change.
            let options = match args[1].as_str() {
                "flash-profile-auto" => flash::MetalOptions::default(),
                "flash-profile-metal" => flash::MetalOptions {
                    tensor_ops: Some(false),
                    ..flash::MetalOptions::default()
                },
                mode => flash::MetalOptions {
                    tensor_ops: Some(mode != "flash-profile"),
                    reuse_workspace: mode == "flash-profile-pool",
                    gpu_argmax: false,
                },
            };
            profile_flash(options)
        }
        "flash" => {
            let input = pcm()?;
            let asset = flash::Snapshot::open(Path::new(".local/blackbear-flash-fp32"))?;
            let model = if metal {
                flash::Model::metal_with_options(asset, false, flash::MetalOptions::default())?
            } else {
                flash::Model::cpu(asset)?
            };
            serve(|| {
                let mut stream = model.session("zh")?;
                let mut events = Vec::new();
                for packet in input.chunks(flash::CHUNK) {
                    events.extend(stream.push(packet)?.into_iter().map(|event| event.text));
                }
                events.push(stream.finish()?.text);
                Ok(events)
            })
        }
        "blackbear" => {
            let input = pcm()?;
            let asset = blackbear::Snapshot::open(Path::new(".local/blackbear-full-fb9e3fb"))?;
            let model = if metal {
                blackbear::Model::metal(asset, false, opts)?
            } else {
                blackbear::Model::cpu(asset)?
            };
            serve(|| {
                let mut stream =
                    model.session(blackbear::Options::default(), blackbear::Mode::Incremental)?;
                let mut events = Vec::new();
                for packet in input.chunks(flash::CHUNK) {
                    events.extend(
                        stream
                            .push(packet)?
                            .into_iter()
                            .map(|e| (e.committed, e.partial, e.final_text)),
                    );
                }
                let e = stream.finish()?;
                events.push((e.committed, e.partial, e.final_text));
                Ok(events)
            })
        }
        "sikadeer" => {
            let image = sikadeer::Image::open(Path::new("docs/demos/hualien.png"))?;
            let asset = sikadeer::Snapshot::open(Path::new(".local/sikadeer-e6c04dc"))?;
            let model = if metal {
                sikadeer::Model::metal(asset, false, opts)?
            } else {
                sikadeer::Model::cpu_with_vector_exp(asset, !scalar_exp)?
            };
            serve_report(|| {
                let (out, profile) = if stages || scalar_exp {
                    let (out, profile) = model.read_profiled(&image, sikadeer::Task::Text, 96)?;
                    (out, Some(profile))
                } else {
                    (model.read(&image, sikadeer::Task::Text, 96)?, None)
                };
                Ok(((out.text, out.metrics.generated, out.stop), profile))
            })
        }
        "v1" | "v1-capped" => {
            let options = bluemagpie::Options {
                rng,
                max_patches: if args[1] == "v1-capped" { 18 } else { 160 },
                ..bluemagpie::Options::default()
            };
            let asset = bluemagpie::Snapshot::open(Path::new(".local/magpie-fp32"))?;
            let model = if auto {
                let model = bluemagpie::Model::auto(asset)?;
                ensure!(model.small_dit, "automatic V1 route did not select 16x32");
                model
            } else if metal {
                bluemagpie::Model::metal(asset, false, tensor)?
            } else {
                bluemagpie::Model::cpu(asset)?
            };
            serve_report(|| {
                let mut speech = model.speak(SENTENCE, None, options)?;
                ensure!(speech.chunks.len() == 1);
                if auto {
                    let chunk = &speech.chunks[0];
                    ensure!(
                        !mps || chunk.reason != "max_len",
                        "V1 failed to stop naturally"
                    );
                    ensure!(chunk.flow_small_dispatches == 9 * 12 * 7 * chunk.patches);
                }
                let result = (speech.audio.len(), speech.chunks[0].patches);
                Ok((result, if stages { speech.chunks.pop() } else { None }))
            })
        }
        "v2" | "v2-fixed" => {
            let device = if tensor {
                Device::Tensor
            } else if metal {
                Device::Metal
            } else {
                Device::Cpu
            };
            let mut model = if auto {
                let (model, selected, _) =
                    Synthesizer::load_auto(Path::new(".local"), VoiceDevice::Cpu)?;
                ensure!(
                    selected == Device::Tensor,
                    "automatic V2 route did not select TensorOps"
                );
                model
            } else if tiled {
                let flow = FlowOptions {
                    small_tiles: true,
                    ..FlowOptions::default()
                };
                let mut m = Synthesizer::load_with_flow(
                    Path::new(".local"),
                    device,
                    VoiceDevice::Cpu,
                    flow,
                )?;
                m.set_voice_overlap(true)?;
                m
            } else {
                Synthesizer::load(Path::new(".local"), device)?
            };
            if args[1] == "v2-fixed" {
                let options = Options {
                    duration: Some(2.68),
                    fit: openformosa_rs_runtime::bluemagpie_v2::layout::Fit::Fill,
                    ..Options::default()
                };
                model.set_plan_profiling(stages);
                return serve_report(|| {
                    let (speech, stats) = model.synthesize(SENTENCE, &options)?;
                    ensure!(speech.pad == 0 && speech.overflow == 0);
                    ensure!(stats.flow_frames == [134] && speech.samples.len() == 42880);
                    if tiled || auto {
                        ensure!(
                            stats.flow_small_dispatches > 0 && stats.voice_overlap,
                            "requested V2 path was not dispatched"
                        );
                    }
                    if stages {
                        Ok((
                            (speech.samples.len(), stats.flow_frames.clone()),
                            Some(stats),
                        ))
                    } else {
                        Ok(((speech.samples.len(), stats.flow_frames), None))
                    }
                });
            }
            let options = Options {
                rng,
                ..Options::default()
            };
            serve(|| {
                let (speech, stats) = model.synthesize(SENTENCE, &options)?;
                if auto {
                    ensure!(stats.flow_small_dispatches > 0 && stats.voice_overlap);
                }
                if mps {
                    ensure!(
                        speech.pad == 0
                            && speech.overflow == 0
                            && stats.flow_frames.len() == 1
                            && stats.flow_frames[0] * 320 == speech.samples.len(),
                        "V2 natural length does not match the Flow workload"
                    );
                }
                Ok(speech.samples.len())
            })
        }
        _ => bail!("unknown model"),
    }
}

#[test]
fn defaults_match_the_paired_torch_requests() {
    // Keep this in sync with tools/reference/readme_torch.py if the defaults move.
    let asr = blackbear::Options::default();
    assert_eq!(asr.language, "zh");
    assert!(asr.hotwords.is_empty() && asr.instruction.is_none());
    assert_eq!(asr.limit, 448);
    assert_eq!(flash::CHUNK, 10_240);

    let v1 = bluemagpie::Options::default();
    assert_eq!(v1.rng, openformosa_rs_runtime::TtsRng::Cpu);
    assert_eq!((v1.seed, v1.steps, v1.cfg), (314159, 10, 2.0));
    assert_eq!((v1.max_chars, v1.max_patches), (80, 160));

    let v2 = Options::default();
    assert_eq!(v2.rng, openformosa_rs_runtime::TtsRng::Cpu);
    assert_eq!((v2.seed, v2.steps, v2.cfg), (17, 8, 2.5));
    assert_eq!(v2.max_chars, 60);
    assert!(!v2.continuity && v2.duration.is_none());
    assert_eq!(
        v2.fit,
        openformosa_rs_runtime::bluemagpie_v2::layout::Fit::Auto
    );
}
