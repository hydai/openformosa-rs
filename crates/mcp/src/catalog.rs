//! Build the schema from the same model allowlist used by tools/call.
use crate::Options;
use anyhow::{Result, ensure};
use clap::ValueEnum;
use rmcp::model::{JsonObject, Tool, ToolAnnotations};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::{Path, PathBuf};

const ASR: &str = "transcribe_audio";
const TTS: &str = "synthesize_speech";
const TEXT: &str = "generate_text";
const LANGUAGES: [&str; 6] = ["zh", "nan", "hak", "en", "ja", "auto"];
pub const MAX_SECONDS: usize = 300;
pub const MAX_CHARS: usize = 80;
const MAX_PROMPT: usize = 4096;
const MAX_TOKENS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Id {
    Flash,
    Blackbear,
    V2,
    V1,
    Barbet,
    #[cfg(feature = "ocr")]
    Sikadeer,
}

impl Id {
    pub fn path(self, root: &Path) -> PathBuf {
        match self {
            Self::Flash => root.join("blackbear-flash-fp32"),
            Self::Blackbear => root.join("blackbear-full-fb9e3fb"),
            Self::V2 => root.to_owned(),
            Self::V1 => root.join("magpie-fp32"),
            Self::Barbet => root.join("barbet-sft-75c13b1"),
            #[cfg(feature = "ocr")]
            Self::Sikadeer => root.join("sikadeer-e6c04dc"),
        }
    }

    fn tool(self) -> &'static str {
        match self {
            Self::Flash | Self::Blackbear => ASR,
            Self::V1 | Self::V2 => TTS,
            Self::Barbet => TEXT,
            #[cfg(feature = "ocr")]
            Self::Sikadeer => "ocr_image",
        }
    }

    // Discovery should neither load weights nor imply they passed verification.
    fn present(self, opts: &Options) -> bool {
        let marker = match self {
            Self::Flash => "manifest.json",
            Self::Blackbear => "acoustic.safetensors",
            Self::V2 => "magpie-v2-native/frontend.json",
            Self::V1 => "export.json",
            Self::Barbet => "model.safetensors",
            #[cfg(feature = "ocr")]
            Self::Sikadeer => "model.safetensors",
        };
        let needs_input = matches!(self.tool(), ASR | "ocr_image");
        (!needs_input || opts.input_dir.is_some()) && self.path(opts.root()).join(marker).is_file()
    }
}

#[derive(Clone)]
pub struct Catalog {
    pub models: Vec<Id>,
    pub tools: Vec<Tool>,
}

#[derive(Debug)]
pub enum Input {
    Audio {
        filename: String,
        language: String,
    },
    Speech(String),
    Prompt {
        prompt: String,
        max_new_tokens: usize,
    },
    #[cfg(feature = "ocr")]
    Image(String),
}

pub struct Request {
    pub model: Id,
    pub input: Input,
}

fn tool(name: &'static str, description: &str, properties: Value, required: &[&str]) -> Tool {
    let schema = json!({"type":"object", "properties":properties, "required":required, "additionalProperties":false});
    Tool::new(
        name,
        description.to_owned(),
        schema.as_object().unwrap().clone(),
    )
    .annotate(ToolAnnotations::new().read_only(true).open_world(false))
}

fn filename() -> Value {
    json!({"type":"string","minLength":1,"maxLength":255,
           "description":"Single file name in the configured input directory. No paths or symlinks."})
}

impl Catalog {
    pub fn discover(opts: &Options) -> Result<Self> {
        for &id in &opts.models {
            ensure!(
                id.present(opts),
                "{id:?} is unavailable. Check --models-dir and, for audio or image input, --input-dir."
            );
        }
        let models: Vec<_> = Id::value_variants()
            .iter()
            .copied()
            .filter(|id| (opts.models.is_empty() || opts.models.contains(id)) && id.present(opts))
            .collect();
        ensure!(
            !models.is_empty(),
            "No models found. Check --models-dir, --input-dir for audio/images and the ocr build feature."
        );
        let mut tools = vec![tool(
            "list_models",
            "List configured local models, cache occupancy, memory budget and load count.",
            json!({}),
            &[],
        )];
        for name in [ASR, TTS, TEXT, "ocr_image"] {
            let ids: Vec<_> = models.iter().filter(|id| id.tool() == name).collect();
            let Some(first) = ids.first() else { continue };
            let selection = json!({"type":"string","enum":ids,"default":first});
            tools.push(match name {
                ASR => tool(ASR, &format!("Transcribe a mono 16 kHz PCM16 WAV, up to {MAX_SECONDS} seconds. Returns the final transcript."),
                    json!({"filename":filename(),"model":selection,
                        "language":{"type":"string","enum":LANGUAGES,"default":"zh"}}), &["filename"]),
                TTS => tool(TTS, "Synthesize short speech and return an audio/wav block. V2 retains AudioSeal. V1 uses no speaker vector.",
                    json!({"text":{"type":"string","minLength":1,"maxLength":MAX_CHARS},"model":selection}), &["text"]),
                TEXT => tool(TEXT, "Continue a prompt locally with Barbet 1B (greedy decoding).",
                    json!({"prompt":{"type":"string","minLength":1,"maxLength":MAX_PROMPT},
                        "max_new_tokens":{"type":"integer","minimum":1,"maximum":MAX_TOKENS,"default":64}}), &["prompt"]),
                "ocr_image" => tool("ocr_image", "Read text from a JPEG or PNG with SikaDeer (32 MiB, 24 MP maximum).",
                    json!({"filename":filename()}), &["filename"]),
                _ => unreachable!(),
            });
        }
        Ok(Self { models, tools })
    }

    pub fn parse(&self, name: &str, mut args: JsonObject) -> Result<Request> {
        let mut choices = self.models.iter().copied().filter(|id| id.tool() == name);
        let model = match args.remove("model") {
            Some(value) => {
                ensure!(matches!(name, ASR | TTS), "Unexpected model argument");
                let id: Id = serde_json::from_value(value)?;
                ensure!(choices.any(|v| v == id), "Model unavailable for this tool");
                id
            }
            None => choices
                .next()
                .ok_or_else(|| anyhow::anyhow!("Tool unavailable"))?,
        };
        let input = match model {
            Id::Flash | Id::Blackbear => {
                let language = args.remove("language").unwrap_or(json!("zh"));
                let language: String = serde_json::from_value(language)?;
                ensure!(
                    LANGUAGES.contains(&language.as_str()),
                    "Unsupported language"
                );
                Input::Audio {
                    filename: string(&mut args, "filename", 255)?,
                    language,
                }
            }
            Id::V1 | Id::V2 => Input::Speech(string(&mut args, "text", MAX_CHARS)?),
            Id::Barbet => {
                let max_new_tokens =
                    serde_json::from_value(args.remove("max_new_tokens").unwrap_or(json!(64)))?;
                ensure!(
                    (1..=MAX_TOKENS).contains(&max_new_tokens),
                    "Invalid token count"
                );
                Input::Prompt {
                    prompt: string(&mut args, "prompt", MAX_PROMPT)?,
                    max_new_tokens,
                }
            }
            #[cfg(feature = "ocr")]
            Id::Sikadeer => Input::Image(string(&mut args, "filename", 255)?),
        };
        ensure!(args.is_empty(), "Unexpected argument");
        Ok(Request { model, input })
    }
}

fn string(args: &mut JsonObject, key: &str, limit: usize) -> Result<String> {
    let Some(Value::String(value)) = args.remove(key) else {
        anyhow::bail!("Expected {key}")
    };
    ensure!(
        !value.trim().is_empty() && value.chars().count() <= limit,
        "Invalid {key} length"
    );
    Ok(value)
}
