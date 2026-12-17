# openformosa-rs

在 Apple Silicon Mac 上離線執行 [OpenFormosa](https://openformosa.com/projects/) 的文字、語音和文件模型。這是獨立維護的 Rust 移植版。推論用 Rust、Accelerate 和 Metal，部分模型在首次準備時用 Python 轉檔。模型與測試錄音須另外取得。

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
target/release/openformosa-rs inspect --model "$model" --prompt '臺灣的玉山'
target/release/openformosa-rs run --model "$model" --device cpu \
  --prompt '臺灣最高的山是' --max-new-tokens 32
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
