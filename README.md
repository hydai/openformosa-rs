# openformosa-rs

在 Apple Silicon Mac 上離線執行 [OpenFormosa](https://openformosa.com/projects/) 的文字、語音和文件模型。這是獨立維護的 Rust 移植版，推論使用 Rust、Accelerate 和 Metal。部分模型首次準備時需要 Python 轉檔。

## 六個模型實測 · 花蓮海線小旅行

[讀告示](#sikadeer-ocr-讀取集合告示) · [文字續寫](#barbet-1b-續寫旅途的第一句) · [試聽兩版語音](#bluemagpie-用兩種聲音說早安) · [比對逐字稿](#blackbear-辨識同一段語音) · [效能比較](#效能比較)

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

兩個命令都會建立新檔。可只執行已準備好模型的那一版。示範使用預設的 `--rng cpu`。在支援 Metal 的 macOS 15 以上版本，加上 `--rng mps` 可重跑下方 GPU 自然生成的案例。

```sh
out=$(mktemp -d .local/demo.XXXXXXXX)
line='早安，今天我們一起去花蓮看海。'

target/release/openformosa-rs tts --model .local/magpie-fp32 \
  --device auto --text "$line" --seed 314159 --steps 10 --cfg 2 --output "$out/v1.wav"
afplay "$out/v1.wav"

target/release/openformosa-rs tts-v2 --assets .local \
  --device auto --text "$line" --seed 17 --steps 8 --cfg 2.5 --output "$out/v2.wav"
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

## 效能比較

在同一台 M5 Max（128 GiB、macOS 26.7.3）上，用上方示範的輸入、相同版本的權重與相同解碼參數，比較 **OpenFormosa 原版 PyTorch → openformosa-rs**。模型載入後，兩邊各暖機 2 次，再交替先後順序測 8 輪。表中是單次請求的中位耗時，單位為毫秒，越低越好。

**倍率 = 上游耗時 ÷ Rust 耗時**。大於 1 代表 Rust 較快，小於 1 代表上游較快。BlueMagpie 自然生成使用與上游相同的亂數來源。CPU 欄沿用預設值，GPU 欄在 Rust 加上 `--rng mps`。

| 模型與工作負載 | CPU（上游 → Rust，ms） | 倍率 | GPU（MPS → Metal，ms） | 倍率 |
|---|---:|---:|---:|---:|
| Barbet 1B · 8 tokens | 625.7 → 319.6 | 1.96× | 136.8 → 109.6 | 1.25× |
| BlackBear-Flash · 串流 | 218.5 → 118.6 | 1.84× | 33.7 → 25.3 | 1.33× |
| BlackBear-ASR · 串流 | 4,127.8 → 1,730.3 | 2.39× | 1,655.4 → 708.8 | 2.34× |
| SikaDeer OCR · 整圖 | 3,049.6 → 2,766.7 | 1.10× | 709.8 → 592.3 | 1.20× |
| BlueMagpie V1 · 自然停止 | 5,871.7 → 4,949.7 | 1.19× | 2,015.3 → 1,605.6 | **1.26×** |
| BlueMagpie V1 · 上限 18 區塊 | 5,839.7 → 4,947.8 | 1.18× | 1,609.7 → 1,255.8 | 1.28× |
| BlueMagpie V2 · 自然時長 | 9,546.9 → 1,648.0 | 5.79× | 271.0 → 184.7 | **1.47×** |
| BlueMagpie V2 · 固定 2.68 秒 | 9,530.1 → 1,646.4 | 5.79× | 279.4 → 186.8 | 1.50× |

- BlackBear-ASR 辨識 2.68 秒語音，CPU 和 GPU 設定下的倍率分別為 **2.39×**、**2.34×**。SikaDeer OCR 一次辨識整張告示時，CPU 和 GPU 分別為 **1.10×**、**1.20×**。[其他影像尺寸與直排測試](docs/records/2026-12-17-resident-optimizations.md)另列。
- Flash 每句建立新 session，重用提示投影和聲學工作區，在 GPU 選字。這台 Mac 會自動啟用 TensorOps。另測 144 對，MPS 與 Rust 的中位數為 33.1 和 25.0 ms。[查看首段延遲、一般 Metal 與啟動時間](docs/records/2026-12-17-flash-optimizations.md)。
- [GPU 自然生成對照](docs/records/2026-12-17-mps-rng.md)核對了兩邊的 MPS 亂數。V1 都自然停在第 24 塊（3.84 秒），V2 都產生 129 幀（2.58 秒）。兩款各 8 輪，Rust 每輪耗時都較短。其他種子仍可能因數值取整而產生不同時長。
- 上限與固定時長兩列沿用 Rust 預設亂數，控制生成量。V1 可能因上限而截短，等長也不代表音質相同。
- [語音合成的 GPU 測試](docs/records/2026-12-17-resident-optimizations.md)使用 `--device auto`。這台 Mac 的 V1 和 V2 都選到 TensorOps 與 16×32 分塊，V2 另將音色取樣與文字編碼並行。舊版一般 Metal 的等量倍率為 [V1 0.44×、V2 0.77×](docs/records/2026-12-17-performance.md)。

<details>
<summary>為什麼預設的 GPU 語音示範會省略倍率？</summary>

`--device auto` 選擇模型運算後端。為了保留既有種子的聲音，Rust 預設在所有後端使用 `--rng cpu`。上游在 GPU 使用 MPS 取樣，即使種子相同也會抽到不同的值。[交換噪音的實驗](docs/records/2026-12-17-speech-lengths.md)解釋了以下兩組原始結果。兩邊生成量不同，因此保留耗時並省略倍率。

| 示範的預設設定 | 時長（上游 → Rust） | 耗時（上游 → Rust，ms） | 倍率 |
|---|---:|---:|---:|
| V1 · 自然停止 | 3.84 → 2.88 秒 | 2,064.1 → 1,235.5 | — |
| V2 · 自然時長 | 2.58 → 2.68 秒 | 410.1 → 296.8 | — |

</details>

GPU 欄包含各自留在 CPU 的步驟。這些結果只涵蓋本頁短範例，未計入啟動與權重載入。各模型的參數、耗時範圍與重跑命令可查閱[六款模型的原始對照](docs/records/2026-12-17-performance.md)、[Flash](docs/records/2026-12-17-flash-optimizations.md) 和[兩款語音合成與 OCR](docs/records/2026-12-17-resident-optimizations.md)。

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

Flash 與兩款語音合成的 `--device auto` 會先試用相容的 Metal 4 TensorOps。一般 Metal 可用 `--device metal`，Flash 另加 `--ordinary-metal`。TensorOps 需要相容 GPU 及 macOS 26。Flash 的 Core ML／ANE 測試仍有輸出偏差。完整版長音訊的暫定字幕可能落後播放。詳見[實測條件與限制](docs/records/milestones.md)。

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
