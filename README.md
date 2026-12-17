# openformosa-rs

**繁體中文** · [English](README.en.md)

**在 Apple Silicon Mac 上，用 Rust 離線執行六款 [OpenFormosa](https://openformosa.com/projects/) 模型。**

透過 CLI 或[原生 MCP 服務](docs/mcp.md)執行文字生成、語音辨識、OCR 與語音合成。底層使用 Accelerate 和 Metal，在相容的 Mac 上也能啟用 Metal 4 TensorOps。部分模型首次轉檔需要 Python，推論時無需 Python 或 PyTorch。

[快速開始](#快速開始) · [串接 Agent](#串接-agent) · [效能](#效能) · [免下載示範](#花蓮示範) · [文件](#文件) · [授權](#授權)

## 支援模型

| 模型與手冊 | 用途 | 指令 |
|---|---|---|
| [Barbet 1B](docs/native.md) | 續寫、對話 | `run` |
| [BlackBear-Flash](docs/flash.md) | 串流聽寫 | `asr` |
| [BlackBear-ASR](docs/blackbear.md) | 語音轉文字 | `blackbear` |
| [SikaDeer OCR](docs/sikadeer.md) | 文件辨識 | `ocr` |
| [BlueMagpie V1](docs/bluemagpie.md) | 48 kHz 合成 | `tts` |
| [BlueMagpie V2](docs/bluemagpie-v2.md) | 16 kHz 合成 | `tts-v2` |

## 快速開始

先用 Barbet 1B 續寫一句話。需要 Git、Xcode 或 Command Line Tools、[rustup](https://rustup.rs/) 和 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)。

**1. 建置 CLI**

```sh
git clone https://github.com/hydai/openformosa-rs.git
cd openformosa-rs
cargo build --release --locked -p openformosa-rs
```

**2. 下載模型並在 CPU 執行**

確認 [Barbet 的存取權與使用條件](https://huggingface.co/OpenFormosa/barbet-1b-structured-sft)，需要登入時執行 `hf auth login`。下載量約 2.1 GiB。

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

CLI 只印出續寫的部分。要試用 GPU，把最後一個命令的 `--device cpu` 換成 `--device metal`。

```text
景色，讓我想起小時候的回憶。
```

## 串接 Agent

完成快速開始後，執行下列指令，將輸出的 `openformosa` 設定加入 Agent 的 `mcpServers`。Agent 會用 stdio 啟動原生服務，連續呼叫可重用模型。

```sh
cargo build --release --locked -p openformosa-mcp
target/release/openformosa-mcp --models-dir .local --input-dir docs/demos --print-config
```

只安裝 Barbet 就能用 `generate_text`。語音與圖片工具會依本機模型和輸入目錄啟用。OCR 另需 `--features ocr`。[工具參數與範例](docs/mcp.md)

**多個 Agent 共用一份模型**時，請在同一個 macOS 帳號下啟動[共用服務](docs/mcp.md#多個-agent-共用模型)，讓各 Agent 透過 `connect` 連線。Barbet 可開啟連續批次解碼。[四個 Agent 的實測](docs/records/2026-12-18-shared-inference.md)

## 效能

**倍率 = 原版 PyTorch 耗時 ÷ Rust 耗時**。在 Apple M5 Max 上跑下方短範例，各暖機 2 次，再交替測 8 輪。取單次請求的中位數，排除模型載入時間。

| 模型 | CPU | GPU |
|---|---:|---:|
| Barbet 1B | 1.96× | 1.25× |
| BlackBear-Flash | 1.84× | 1.33× |
| BlackBear-ASR | 2.39× | 2.34× |
| SikaDeer OCR | 1.10× | 1.20× |
| BlueMagpie V1 | 1.19× | 1.26× |
| BlueMagpie V2 | 5.79× | 1.47× |

GPU 欄比較 PyTorch MPS 與 Rust Metal。兩款 BlueMagpie 的 GPU 測試用 `--rng mps` 對齊亂數與生成長度。試聽檔使用預設的 `--rng cpu`，所以時長不同。

[查看各模型耗時、測試條件與重跑指令](docs/benchmarks.md)

## 花蓮示範

跟著六款模型到花蓮看海。以下都是同一台 Mac 的實際輸出，可直接看圖和試聽。要重跑示範，請先依[模型手冊](#支援模型)準備權重，再從專案根目錄執行。

### SikaDeer OCR 讀取集合告示

![花蓮海線小旅行。上午九點在花蓮車站集合。右側是太平洋沿岸的列車。](docs/demos/hualien.png)

SikaDeer 從整張圖讀出三行文字。

```text
花蓮海線小旅行
集合時間 上午九點
集合地點 花蓮車站
```

<details>
<summary>重跑圖片辨識</summary>

另需 [OpenCV 5 和 pkg-config](docs/sikadeer.md)。辨識結果在 JSON 的 `output.text`。

```sh
cargo build --release --locked -p openformosa-rs --features ocr
target/release/openformosa-rs ocr \
  --model .local/sikadeer-e6c04dc \
  --input docs/demos/hualien.png \
  --task text --device metal --max-new-tokens 96
```

</details>

### Barbet 1B 續寫旅途的第一句

用 Metal 重跑快速開始的提示。粗體是模型續寫的 8 個 token。

> 搭上開往花蓮的火車，窗外的**景色，讓我想起小時候的回憶。**

<details>
<summary>在 GPU 上重跑續寫</summary>

```sh
target/release/openformosa-rs run \
  --model .local/barbet-sft-75c13b1 \
  --device metal --max-new-tokens 8 \
  --prompt '搭上開往花蓮的火車，窗外的'
```

</details>

### BlueMagpie 用兩種聲音說早安

> 早安，今天我們一起去花蓮看海。

點波形即可試聽。兩段都是 **AI 合成語音**，未使用真人參考錄音。

**V1** · 48 kHz · 空語者標記 · [下載 WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav)

[![試聽 BlueMagpie V1，2.88 秒](docs/demos/bluemagpie-v1.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav)

**V2** · 16 kHz · 音色先驗與 AudioSeal 浮水印 · [下載 WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav)

[![試聽 BlueMagpie V2，2.68 秒](docs/demos/bluemagpie-v2.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav)

<details>
<summary>重跑合成並在 Mac 上播放</summary>

每個命令都會建立新檔。可只執行已準備好模型的那一版。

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

### BlackBear 辨識同一段語音

兩個模型都串流辨識上面的 [V2 語音](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav)。下表保留各自的最終輸出。

| 模型 | 逐字稿 |
|---|---|
| BlackBear-Flash | 早安今天一起去花蓮看海 |
| BlackBear-ASR | 早安，今天我們一起去花蓮看海。 |

這一句裡，Flash 省略了「我們」和標點，完整版保留了兩者。

<details>
<summary>用隨附的音檔重跑串流辨識</summary>

只需準備想測的辨識模型。16 kHz 的合成語音已隨專案附上。

```sh
wav=docs/demos/bluemagpie-v2.wav
target/release/openformosa-rs asr \
  --model .local/blackbear-flash-fp32 \
  --input "$wav" --language zh --device metal --stream
target/release/openformosa-rs blackbear \
  --model .local/blackbear-full-fb9e3fb \
  --input "$wav" --language zh --device metal --stream
```

Flash 的 `committed` 事件會逐段送出文字，最終結果在 `final` 事件的 `payload.text`。完整版用 `partial` 更新暫定字幕，最終結果在 `payload.final`。

</details>

## 文件

- [模型來源與存取權](docs/sources.md) · [示範素材與原始輸出](docs/records/2026-12-17-demos.md)
- [效能與硬體需求](docs/benchmarks.md) · [各階段實測與限制](docs/records/milestones.md)
- [建置、測試與交接](docs/handoff.md) · [開發歷史](docs/records/2026-12-17-history.md) · [技術決策](docs/decisions.md)

## 授權

本專案是獨立維護的 Rust 移植版。原創程式碼採用 [Apache-2.0](LICENSE)。散布時請保留 [NOTICE](NOTICE) 和[第三方授權與來源](THIRD_PARTY_NOTICES.md)。

模型另有[使用政策](https://openformosa.com/acceptable-use/)。**BlueMagpie V1 隨附的三個語者向量和用它們合成的語音僅供研究**。請取得語音使用授權，公開合成語音時清楚標明 AI 生成。
