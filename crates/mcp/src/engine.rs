//! Owned by one worker thread. Metal models never cross the async thread boundary.
use crate::{
    Device, Options,
    catalog::{Id, Input, MAX_SECONDS, Request},
};
use anyhow::{Context, Result, ensure};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use openformosa_rs_runtime::{
    self as rt, blackbear, bluemagpie,
    bluemagpie_v2::synthesis::{self as v2, Synthesizer, VoiceDevice},
    flash, wav,
};
use rmcp::model::{CallToolResult, ContentBlock};
#[cfg(feature = "ocr")]
use rt::sikadeer;
use rustix::fs::{Mode, OFlags, openat};
use serde_json::json;
use std::{
    ffi::OsStr,
    fmt,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

/// Only these fixed diagnostics are safe to send to an agent. Other errors may
/// contain full local paths, prompts or details of the user's model assets.
#[derive(Debug)]
pub struct PublicError(&'static str);

impl fmt::Display for PublicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

enum Model {
    Flash(Box<flash::Model>),
    Blackbear(Box<blackbear::Model>),
    V1(Box<bluemagpie::Model>),
    V2(Box<Synthesizer>),
    Barbet(Box<rt::Model>),
    #[cfg(feature = "ocr")]
    Sikadeer(Box<sikadeer::Model>),
}

impl Model {
    fn load(id: Id, opts: &Options) -> Result<Self> {
        let path = id.path(&opts.models_dir);
        let auto = opts.device == Device::Auto;
        let cpu = opts.device == Device::Cpu;
        Ok(match id {
            Id::Flash => {
                let snapshot = flash::Snapshot::open(&path)?;
                let model = if cpu {
                    flash::Model::cpu(snapshot)?
                } else {
                    flash::Model::metal_with_options(snapshot, auto, Default::default())?
                };
                if let Some(reason) = &model.tensor_fallback {
                    eprintln!("Flash TensorOps unavailable: {reason}");
                }
                Self::Flash(Box::new(model))
            }
            Id::Blackbear => {
                let snapshot = blackbear::Snapshot::open(&path)?;
                Self::Blackbear(Box::new(if cpu {
                    blackbear::Model::cpu(snapshot)?
                } else {
                    blackbear::Model::metal(snapshot, auto, Default::default())?
                }))
            }
            Id::V1 => {
                let snapshot = bluemagpie::Snapshot::open(&path)?;
                Self::V1(Box::new(match opts.device {
                    Device::Auto => bluemagpie::Model::auto(snapshot)?,
                    Device::Metal => bluemagpie::Model::metal(snapshot, false, false)?,
                    Device::Cpu => bluemagpie::Model::cpu(snapshot)?,
                }))
            }
            Id::V2 => Self::V2(Box::new(match opts.device {
                Device::Auto => {
                    let (model, _, fallback) = Synthesizer::load_auto(&path, VoiceDevice::Cpu)?;
                    if let Some(reason) = fallback {
                        eprintln!("V2 fallback: {reason}");
                    }
                    model
                }
                Device::Cpu => Synthesizer::load(&path, v2::Device::Cpu)?,
                Device::Metal => Synthesizer::load(&path, v2::Device::Metal)?,
            })),
            Id::Barbet => {
                let artifact = rt::Artifact::open(&path)?;
                Self::Barbet(Box::new(if cpu {
                    rt::Model::cpu(artifact)?
                } else {
                    rt::Model::metal(artifact, auto, Default::default())?
                }))
            }
            #[cfg(feature = "ocr")]
            Id::Sikadeer => {
                let snapshot = sikadeer::Snapshot::open(&path)?;
                Self::Sikadeer(Box::new(if cpu {
                    sikadeer::Model::cpu(snapshot)?
                } else {
                    sikadeer::Model::metal(snapshot, auto, Default::default())?
                }))
            }
        })
    }

    fn backend(&self) -> (&str, Option<&str>) {
        match self {
            Self::Flash(m) => (&m.backend, m.fallback.as_deref()),
            Self::Blackbear(m) => (m.backend(), m.fallback.as_deref()),
            Self::V1(m) => (&m.backend, m.fallback.as_deref()),
            Self::V2(m) => (m.backend(), None),
            Self::Barbet(m) => (&m.backend, m.fallback.as_deref()),
            #[cfg(feature = "ocr")]
            Self::Sikadeer(m) => (m.backend(), m.fallback.as_deref()),
        }
    }
}

// Take only a basename and perform the lookup relative to the already open
// directory. O_NOFOLLOW also covers a symlink swapped in during a request.
fn input(dir: Option<&File>, name: &str) -> Result<File> {
    ensure!(
        !name.starts_with('.') && Path::new(name).file_name() == Some(OsStr::new(name)),
        "Expected a single non-hidden file name"
    );
    let flags = OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | OFlags::NONBLOCK;
    let file = File::from(openat(
        dir.context("Input disabled")?,
        name,
        flags,
        Mode::empty(),
    )?);
    ensure!(file.metadata()?.is_file(), "Expected regular file");
    Ok(file)
}

fn audio(file: File) -> Result<Vec<i16>> {
    let mut samples = Vec::new();
    const MAX_SAMPLES: usize = MAX_SECONDS * flash::SAMPLE_RATE;
    // Also bound non-audio chunks and files growing during the read.
    let mut reader = BufReader::new(file).take((2 * MAX_SAMPLES + 65536) as u64);
    wav::read_asr(&mut reader, |batch| {
        ensure!(samples.len() + batch.len() <= MAX_SAMPLES, "Audio too long");
        samples.extend_from_slice(batch);
        Ok(())
    })?;
    ensure!(!samples.is_empty(), "Empty WAV");
    Ok(samples)
}

pub struct Engine {
    opts: Options,
    directory: Option<File>,
    current: Option<(Id, Model)>,
}

impl Engine {
    pub fn open_directory(opts: &Options) -> Result<Option<File>> {
        let directory = opts
            .input_dir
            .as_ref()
            .map(|path| {
                rustix::fs::open(
                    path,
                    OFlags::DIRECTORY | OFlags::RDONLY | OFlags::CLOEXEC,
                    Mode::empty(),
                )
                .map(File::from)
            })
            .transpose()
            .context("Cannot open --input-dir")?;
        Ok(directory)
    }

    pub fn new(opts: Options, directory: Option<File>) -> Self {
        Self {
            opts,
            directory,
            current: None,
        }
    }

    pub fn unload(&mut self) {
        self.current = None;
    }

    fn model(&mut self, id: Id, cancelled: &impl Fn() -> bool) -> Result<&mut Model> {
        ensure!(!cancelled(), "Cancelled");
        if self
            .current
            .as_ref()
            .is_none_or(|(loaded, _)| *loaded != id)
        {
            self.unload();
            let model = Model::load(id, &self.opts).context(PublicError(
                "Model verification or initialization failed. Check local assets and device.",
            ))?;
            let (backend, fallback) = model.backend();
            if let Some(reason) = fallback {
                eprintln!("{id:?} fallback: {reason}");
            }
            eprintln!("Loaded {id:?} on {backend}");
            self.current = Some((id, model));
        }
        ensure!(!cancelled(), "Cancelled");
        Ok(&mut self.current.as_mut().unwrap().1)
    }

    pub fn run(
        &mut self,
        request: Request,
        cancelled: impl Fn() -> bool,
    ) -> Result<CallToolResult> {
        let id = request.model;
        let cached = self
            .current
            .as_ref()
            .is_some_and(|(loaded, _)| *loaded == id);
        // Validate local input before evicting a working model or loading weights.
        let mut sound = None;
        let mut output = match request.input {
            Input::Audio { filename, language } => {
                let pcm = input(self.directory.as_ref(), &filename).and_then(audio)
                    .context(PublicError("Cannot read audio. Use a regular 16 kHz mono PCM16 WAV in the input directory, up to 300 seconds."))?;
                let text = match self.model(id, &cancelled)? {
                    Model::Flash(model) => {
                        let mut session = model.session(&language)?;
                        if pcm.len() <= flash::CAPACITY {
                            session.transcribe(&pcm)?.text
                        } else {
                            for chunk in pcm.chunks(flash::CHUNK) {
                                ensure!(!cancelled(), "Cancelled");
                                session.push(chunk)?;
                            }
                            session.finish()?.text
                        }
                    }
                    Model::Blackbear(model) => model.transcribe(
                        &pcm,
                        blackbear::Options {
                            language,
                            ..Default::default()
                        },
                    )?,
                    _ => unreachable!(),
                };
                json!({"text":text})
            }
            Input::Speech(text) => {
                let (bytes, rate) = match self.model(id, &cancelled)? {
                    Model::V1(model) => {
                        let speech = model.speak(&text, None, Default::default())?;
                        (wav::encode_v1(&speech.audio)?, bluemagpie::SAMPLE_RATE)
                    }
                    Model::V2(model) => {
                        let (speech, _) = model.synthesize(&text, &v2::Options::default())?;
                        ensure!(speech.input != speech.output, "Missing V2 watermark");
                        (wav::encode_v2(&speech.samples)?.0, 16000)
                    }
                    _ => unreachable!(),
                };
                sound = Some(ContentBlock::audio(STANDARD.encode(bytes), "audio/wav"));
                json!({"sample_rate":rate,"watermark":if id == Id::V2 {Some("AudioSeal")} else {None}})
            }
            Input::Prompt {
                prompt,
                max_new_tokens,
            } => {
                let Model::Barbet(model) = self.model(id, &cancelled)? else {
                    unreachable!()
                };
                let tokens = model.artifact.prompt(&prompt, false)?;
                let mut session = model.session(tokens.len() + max_new_tokens - 1, 256)?;
                let generated = session.generate(&tokens, max_new_tokens)?;
                json!({"text": model.artifact.decode(&generated, true)?})
            }
            #[cfg(feature = "ocr")]
            Input::Image(filename) => {
                let image = input(self.directory.as_ref(), &filename).and_then(sikadeer::Image::from_reader)
                    .context(PublicError("Cannot read image. Use a regular JPEG or PNG in the input directory, up to 32 MiB and 24 MP."))?;
                let Model::Sikadeer(model) = self.model(id, &cancelled)? else {
                    unreachable!()
                };
                let result = model.read(&image, sikadeer::Task::Text, 96)?;
                json!({"text":result.text,"stop":result.stop})
            }
        };
        output["model"] = json!(id);
        output["backend"] = json!(self.current.as_ref().unwrap().1.backend().0);
        output["cache_hit"] = json!(cached);
        let mut result = CallToolResult::structured(output);
        result.content.extend(sound);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};

    #[test]
    fn inputs_are_anchored_to_the_open_directory() -> Result<()> {
        let root = tempfile::tempdir()?;
        let path = root.path().join("input");
        fs::create_dir(&path)?;
        fs::create_dir(path.join("nested"))?;
        fs::write(root.path().join("outside"), "private")?;
        fs::write(path.join("聲音.wav"), "original")?;
        fs::write(path.join(".hidden"), "private")?;
        symlink("../outside", path.join("link.wav"))?;
        let directory = File::open(&path)?;
        let outside = root.path().join("outside");
        for name in [
            "../outside",
            "nested",
            "link.wav",
            "./聲音.wav",
            ".hidden",
            outside.to_str().unwrap(),
            "",
        ] {
            assert!(input(Some(&directory), name).is_err(), "{name}");
        }
        assert!(input(None, "聲音.wav").is_err());
        fs::rename(&path, root.path().join("moved"))?;
        fs::create_dir(&path)?;
        fs::write(path.join("聲音.wav"), "replacement")?;
        let mut data = String::new();
        input(Some(&directory), "聲音.wav")?.read_to_string(&mut data)?;
        assert_eq!(data, "original");
        Ok(())
    }
}
