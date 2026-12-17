# openformosa-rs

在 Apple Silicon Mac 上離線執行 [OpenFormosa](https://openformosa.com/projects/) 的文字、語音和文件模型。這是獨立維護的 Rust 移植版，推論使用 Rust、Accelerate 和 Metal。部分模型首次準備時需要 Python 轉檔。

## 六個模型實測 · 花蓮海線小旅行

[讀告示](#sikadeer-ocr-讀取集合告示) · [文字續寫](#barbet-1b-續寫旅途的第一句) · [試聽兩版語音](#bluemagpie-用兩種聲音說早安) · [比對逐字稿](#blackbear-辨識同一段語音)

以下結果在同一台 M5 Max 上以 Metal 實測。看圖、試聽都不需要下載模型。想在自己的 Mac 重跑，請先[建置 CLI](#建置與第一次執行)，再依各模型連結準備權重。

### SikaDeer OCR 讀取集合告示

![花蓮海線小旅行。上午九點在花蓮車站集合。右側是太平洋沿岸的列車。](docs/demos/hualien.png)

[SikaDeer OCR](docs/sikadeer.md) 直接讀取整張圖，輸出三行文字。

```text
花蓮海線小旅行
集合時間 上午九點
集合地點 花蓮車站
```

<details>
<summary>用這張圖重跑 OCR</summary>

需要 OpenCV 5 和 pkg-config。看 JSON 的 `output.text` 欄位。

```sh
cargo build --release --locked -p openformosa-rs --features ocr
target/release/openformosa-rs ocr --model .local/sikadeer-e6c04dc \
  --input docs/demos/hualien.png --task text --device metal --max-new-tokens 96
```

</details>

### Barbet 1B 續寫旅途的第一句

輸入「搭上開往花蓮的火車，窗外的」，粗體是 [Barbet 1B Structured SFT](docs/native.md) 接著生成的 8 個 token。

> 搭上開往花蓮的火車，窗外的**景色，讓我想起小時候的回憶。**

<details>
<summary>重跑文字續寫</summary>

```sh
target/release/openformosa-rs run --model .local/barbet-sft-75c13b1 \
  --device metal --prompt '搭上開往花蓮的火車，窗外的' --max-new-tokens 8
```

</details>

### BlueMagpie 用兩種聲音說早安

> 早安，今天我們一起去花蓮看海。

點波形可用瀏覽器試聽 **AI 合成語音**（透過 jsDelivr），也可以直接從 GitHub 下載 WAV。兩版都沒有使用真人參考錄音。

| [BlueMagpie V1](docs/bluemagpie.md) · 48 kHz | [BlueMagpie V2](docs/bluemagpie-v2.md) · 16 kHz |
|:---:|:---:|
| [![試聽 V1，2.88 秒](docs/demos/bluemagpie-v1.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav) | [![試聽 V2，2.68 秒](docs/demos/bluemagpie-v2.svg)](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav) |
| [下載 V1 WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v1.wav) · 空語者標記 | [下載 V2 WAV](https://raw.githubusercontent.com/hydai/openformosa-rs/393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav) · 音色先驗與 AudioSeal 浮水印 |

<details>
<summary>重跑兩版合成並在 Mac 上播放</summary>

兩個命令都會建立新檔。可只執行已準備好模型的那一版。

```sh
out=$(mktemp -d .local/demo.XXXXXXXX)
line='早安，今天我們一起去花蓮看海。'

target/release/openformosa-rs tts --model .local/magpie-fp32 \
  --device metal --text "$line" --seed 314159 --steps 10 --cfg 2 --output "$out/v1.wav"
afplay "$out/v1.wav"

target/release/openformosa-rs tts-v2 --assets .local \
  --device metal --text "$line" --seed 17 --steps 8 --cfg 2.5 --output "$out/v2.wav"
afplay "$out/v2.wav"
```

</details>

### BlackBear 辨識同一段語音

把同一段 [V2 語音](https://cdn.jsdelivr.net/gh/hydai/openformosa-rs@393879ebd65612f5feeac7b6f214b6a7644d72fb/docs/demos/bluemagpie-v2.wav) 交給兩個模型串流辨識。以下保留原始的最終文字。

| 模型 | 最終逐字稿 |
|---|---|
| [BlackBear-Flash](docs/flash.md) | 早安今天一起去花蓮看海 |
| [BlackBear-ASR](docs/blackbear.md) | 早安，今天我們一起去花蓮看海。 |

這一句裡，Flash 漏了「我們」，也沒有標點。完整版保留了這兩字和標點。[示範紀錄](docs/records/2026-12-17-demos.md)列出選例、版本和限制，其他語料的結果見[各階段量測](docs/records/milestones.md)。

<details>
<summary>用隨附的 V2 音檔重跑串流辨識</summary>

只需準備要測的辨識模型，不用安裝 BlueMagpie。

- Flash 的 `committed` 事件依序送出 `早`、`安今天`、`一起去花蓮`、`看海`。最終逐字稿在 `final` 事件的 `payload.text`。
- 完整版的 `partial` 事件會更新暫定字幕，從「早」到「早安，今天我們一起去花蓮看海」。最終逐字稿在 `final` 事件的 `payload.final`。

```sh
wav=docs/demos/bluemagpie-v2.wav
target/release/openformosa-rs asr --model .local/blackbear-flash-fp32 \
  --input "$wav" --language zh --device metal --stream
target/release/openformosa-rs blackbear --model .local/blackbear-full-fb9e3fb \
  --input "$wav" --language zh --device metal --stream
```

</details>

## 建置與第一次執行

安裝 Xcode 或 Command Line Tools、rustup，再複製倉庫並建置。工具鏈版本見 [rust-toolchain.toml](rust-toolchain.toml)。第一次需連網下載依賴。

```sh
git clone https://github.com/hydai/openformosa-rs.git
cd openformosa-rs
cargo build --release --locked -p openformosa-rs
target/release/openformosa-rs --help
```

[準備 Barbet 的十個檔案](docs/native.md)後，先在 CPU 生成文字。模型載入期間請勿替換或截斷映射中的檔案。

```sh
model=.local/barbet-sft-75c13b1
target/release/openformosa-rs inspect --model "$model" --prompt '搭上開往花蓮的火車，窗外的'
target/release/openformosa-rs run --model "$model" --device cpu \
  --prompt '搭上開往花蓮的火車，窗外的' --max-new-tokens 8
```

| 模型 | 指令 | 已支援範圍 |
|---|---|---|
| [Barbet 1B Structured SFT](docs/native.md) | `inspect`、`run`、`bench` | 文字續寫、單輪對話、固定長度比對 |
| [BlackBear-Flash](docs/flash.md) | `asr` | 16 kHz 單聲道 PCM16 WAV、整段或串流 |
| [BlackBear-ASR](docs/blackbear.md) | `blackbear` | 任務版 Barbet、提示、增量字幕和最終結果 |
| [SikaDeer OCR](docs/sikadeer.md) | `ocr` | 選用 OpenCV 5，支援橫排、直排、表單與整頁 |
| [BlueMagpie V1](docs/bluemagpie.md) | `tts` | 48 kHz 合成，預設使用空語者標記 |
| [BlueMagpie V2](docs/bluemagpie-v2.md) | `tts-v2` | 16 kHz 單程序、批次、先驗音色與 AudioSeal 浮水印 |

一般 GPU 可用 `--device metal`。Metal 4 TensorOps 需要相容 GPU 及 macOS 26，啟用方式依指令而異。Flash 的 Core ML／ANE 測試仍有輸出偏差。完整版長音訊的暫定字幕可能落後播放。詳見[實測條件與限制](docs/records/milestones.md)。

## 開發與授權

```sh
cargo test --release --locked --workspace --all-targets
python3 -B tools/check_plan.py
python3 -B tools/check_release.py
```

- [開發與實驗歷史](docs/records/2026-12-17-history.md) · [各階段量測](docs/records/milestones.md) · [技術決策與實驗結果](docs/decisions.md)
- [交接與重跑](docs/handoff.md) · [需求](docs/requirements.md) · [規格](docs/spec.md) · [實作](docs/implementation.md) · [驗收](docs/validation.md)
- 本專案原創程式碼採 [Apache-2.0](LICENSE)。散布時請保留 [NOTICE](NOTICE) 和[第三方授權與來源](THIRD_PARTY_NOTICES.md)。
- 下載前先讀[模型清單](docs/sources.md)和 [OpenFormosa 使用政策](https://openformosa.com/acceptable-use/)。**BlueMagpie V1 隨附的三個語者向量和用它們合成的語音僅供研究**。請取得語音使用授權，公開合成語音時清楚標明 AI 生成。
