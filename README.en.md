# openformosa-rs

[繁體中文](README.md) · **English**

**Run six [OpenFormosa](https://openformosa.com/projects/) models offline on an Apple silicon Mac.**

Use the CLI or the [native MCP server](docs/mcp.md) for text generation, speech recognition, OCR, and speech synthesis. Both use Accelerate, Metal, and Metal 4 TensorOps on supported Macs. Some models need Python for initial conversion. Inference runs without Python or PyTorch.

[Quick start](#quick-start) · [Connect an agent](#connect-an-agent) · [Performance](#performance) · [Demos](#demos) · [Docs](#docs) · [License](#license)

## Models

| Model guide | Task | CLI |
|---|---|---|
| [Barbet 1B](docs/native.md) | Text and chat | `run` |
| [BlackBear-Flash](docs/flash.md) | Live speech to text | `asr` |
| [BlackBear-ASR](docs/blackbear.md) | Speech to text | `blackbear` |
| [SikaDeer OCR](docs/sikadeer.md) | Image to text | `ocr` |
| [BlueMagpie V1](docs/bluemagpie.md) | 48 kHz voice | `tts` |
| [BlueMagpie V2](docs/bluemagpie-v2.md) | 16 kHz voice | `tts-v2` |

## Quick start

Complete a sentence with Barbet 1B. You'll need Git, Xcode or its Command Line Tools, [rustup](https://rustup.rs/), and the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli).

**1. Build the CLI**

```sh
git clone https://github.com/hydai/openformosa-rs.git
cd openformosa-rs
cargo build --release --locked -p openformosa-rs
```

**2. Download the model and run it on the CPU**

Check access and terms on the [Barbet model page](https://huggingface.co/OpenFormosa/barbet-1b-structured-sft). Run `hf auth login` if required. The download is about 2.1 GiB.

```sh
model=.local/barbet-sft-75c13b1
hf download OpenFormosa/barbet-1b-structured-sft \
  --revision 75c13b17b811475afbffa7fd390b2acf19ed8f1a \
  --local-dir "$model" \
  config.json generation_config.json tokenizer.json \
  tokenizer_config.json added_tokens.json special_tokens_map.json \
  merges.txt vocab.json chat_template.jinja model.safetensors

target/release/openformosa-rs run --model "$model" \
  --device cpu --max-new-tokens 8 \
  --prompt '搭上開往花蓮的火車，窗外的'
```

The CLI prints only the continuation. To run on the GPU, change `--device cpu` to `--device metal` in the last command.

```text
景色，讓我想起小時候的回憶。
```

## Connect an agent

After the quick start, run these commands and add the generated `openformosa` entry to your agent's `mcpServers`. The agent starts the native server over stdio. Repeated calls reuse the loaded model.

```sh
cargo build --release --locked -p openformosa-mcp
target/release/openformosa-mcp --models-dir .local --input-dir docs/demos --print-config
```

Barbet alone enables `generate_text`. Speech and image tools depend on local models and the input directory. OCR also requires `--features ocr`. [Tool parameters and examples in Chinese](docs/mcp.md)

**To share one model across agents**, start a [local daemon](docs/mcp.md#多個-agent-共用模型) under the same macOS account and use `connect` in each agent. Barbet supports optional continuous batching. [Four-agent measurements](docs/records/2026-12-18-shared-inference.md)

## Performance

**Speedup = upstream PyTorch time ÷ Rust time.** We ran the short demos on an Apple M5 Max with two warmups and eight timed rounds in alternating order. The table uses median request times and excludes model loading.

| Model | CPU | GPU |
|---|---:|---:|
| Barbet 1B | 1.96× | 1.25× |
| BlackBear-Flash | 1.84× | 1.33× |
| BlackBear-ASR | 2.39× | 2.34× |
| SikaDeer OCR | 1.10× | 1.20× |
| BlueMagpie V1 | 1.19× | 1.26× |
| BlueMagpie V2 | 5.79× | 1.47× |

The GPU column compares PyTorch MPS with Rust Metal. Both BlueMagpie GPU benchmarks use `--rng mps` on the Rust side to match PyTorch's random draws and natural output lengths. The audio demos use the default `--rng cpu`, so their durations differ.

[Timings, test conditions, and commands](docs/benchmarks.md)

## Demos

Follow a trip to Hualien, Taiwan, without downloading weights. All six examples ran on the same Mac. To reproduce one, follow its [model guide](#models) and run the commands from the repository root.

### SikaDeer OCR reads a trip notice

![A trip along the Hualien coast. Meet at Hualien Station at 9 a.m. A train runs along the Pacific coast.](docs/demos/hualien.png)

SikaDeer reads the title, meeting time, and station from the full image.

```text
花蓮海線小旅行
集合時間 上午九點
集合地點 花蓮車站
```

<details>
<summary>Run OCR on the notice</summary>

This requires [OpenCV 5 and pkg-config](docs/sikadeer.md). Read `output.text` in the JSON response.

```sh
cargo build --release --locked -p openformosa-rs --features ocr
target/release/openformosa-rs ocr \
  --model .local/sikadeer-e6c04dc \
  --input docs/demos/hualien.png \
  --task text --device metal --max-new-tokens 96
```

</details>

### Barbet 1B continues the story

We ran the quick start prompt on Metal. The **eight new tokens** complete a sentence about a train ride bringing back childhood memories.

> 搭上開往花蓮的火車，窗外的**景色，讓我想起小時候的回憶。**

<details>
<summary>Generate the continuation on the GPU</summary>

```sh
target/release/openformosa-rs run \
  --model .local/barbet-sft-75c13b1 \
  --device metal --max-new-tokens 8 \
  --prompt '搭上開往花蓮的火車，窗外的'
```

</details>

### BlueMagpie speaks the same greeting in two voices

> 早安，今天我們一起去花蓮看海。

“Good morning. Let's go see the ocean in Hualien today.”

Click a waveform to listen. Both clips are **AI-generated speech**. Neither uses a reference recording.

**V1** · 48 kHz · Empty speaker token · [Download WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav)

[![Play BlueMagpie V1, 2.88 seconds](docs/demos/bluemagpie-v1.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav)

**V2** · 16 kHz · Sampled voice with an AudioSeal watermark · [Download WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav)

[![Play BlueMagpie V2, 2.68 seconds](docs/demos/bluemagpie-v2.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav)

<details>
<summary>Generate and play the clips on your Mac</summary>

Each command creates a new file. You can run either version independently after setting `out` and `line`.

```sh
out=$(mktemp -d .local/demo.XXXXXXXX)
line='早安，今天我們一起去花蓮看海。'

target/release/openformosa-rs tts \
  --model .local/magpie-fp32 --device auto \
  --text "$line" --seed 314159 --steps 10 --cfg 2 \
  --output "$out/v1.wav"
afplay "$out/v1.wav"

target/release/openformosa-rs tts-v2 \
  --assets .local --device auto \
  --text "$line" --seed 17 --steps 8 --cfg 2.5 \
  --output "$out/v2.wav"
afplay "$out/v2.wav"
```

</details>

### BlackBear transcribes the same recording

Both models processed the [V2 clip](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav) in streaming mode. These are the unedited final transcripts.

| Model | Transcript |
|---|---|
| BlackBear-Flash | 早安今天一起去花蓮看海 |
| BlackBear-ASR | 早安，今天我們一起去花蓮看海。 |

For this sentence, Flash omitted “我們” (“we”) and the punctuation. The full model kept both.

<details>
<summary>Stream the bundled audio through either recognizer</summary>

You only need the recognition model you want to test. The repository includes the 16 kHz WAV.

```sh
wav=docs/demos/bluemagpie-v2.wav
target/release/openformosa-rs asr \
  --model .local/blackbear-flash-fp32 \
  --input "$wav" --language zh --device metal --stream
target/release/openformosa-rs blackbear \
  --model .local/blackbear-full-fb9e3fb \
  --input "$wav" --language zh --device metal --stream
```

Flash emits `committed` events and returns the transcript in `payload.text` on the `final` event. The full model updates tentative captions with `partial` events and returns the transcript in `payload.final`.

</details>

## Docs

The model guides and engineering notes are in Traditional Chinese.

- [Model revisions and access](docs/sources.md) · [Demo assets and original outputs](docs/records/2026-12-17-demos.md)
- [Benchmarks and hardware requirements](docs/benchmarks.md) · [Validation results and limitations](docs/records/milestones.md)
- [Build and test guide](docs/handoff.md) · [Development history](docs/records/2026-12-17-history.md) · [Design decisions](docs/decisions.md)

## License

This is an independently maintained Rust port. Original code is licensed under [Apache-2.0](LICENSE). Retain the [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md) when redistributing it.

The models have a separate [acceptable use policy](https://openformosa.com/acceptable-use/). **The three speaker vectors distributed with BlueMagpie V1 and speech generated with those vectors are for research only.** Obtain permission to use a voice and clearly label publicly shared synthetic speech as AI-generated.
