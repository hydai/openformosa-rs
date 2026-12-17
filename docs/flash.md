# BlackBear-Flash

[取得模型存取權](sources.md)後執行。可用隨附的 [V2 合成語音](demos/bluemagpie-v2.wav)或自備檔案，`--features-only` 不需要模型。輸入須為單聲道 16 kHz PCM16，整段最長 17.92 秒。

```sh
cli=target/release/openformosa-rs
wav=docs/demos/bluemagpie-v2.wav
"$cli" asr --features-only --input "$wav"
hf download OpenFormosa/blackbear-flash-asr \
  --revision a5e204d67e99cf551a0036d79b6b72a770c4190b \
  --local-dir .local/blackbear-flash-fp32 \
  manifest.json config.json tokenizer.json model.safetensors
"$cli" asr --model .local/blackbear-flash-fp32 --input "$wav" --language zh --device metal --stream
```

移除 `--stream` 比較整段，`--language nan` 用於臺語轉中文。`--device auto` 和 `--device metal` 會在相容的 Mac 上優先使用 TensorOps。固定版本見[清單](../references/blackbear-flash.json)。本機對照可用 [capture_flash.py](../tools/reference/capture_flash.py) 建立合成樣本，或用 [flash_release.py](../tools/reference/flash_release.py) 配合固定版 Python 環境、FFmpeg 及[公開測試集](../references/flash-speech.json)產生 `.local/flash-real/official`。其中 `--fetch` 會下載資料，請先確認使用條件。這批外部資料的錄音及逐字稿不隨附。

FFT 來源見 [pocketfft](../crates/runtime/vendor/pocketfft/README.md)。在重新選擇後端前，依 [V05](validation.md#v05-blackbear-flash) 比對低能量頻帶、logits、CTC 輸出與辨識誤差。

## 串流與 Metal 效能

`asr` 會在驗證本機權重的同時準備 Metal。macOS 26 及相容的 Metal 4 GPU 可用 TensorOps 加速符合形狀的矩陣，其餘運算沿用一般 Metal 核心。準備 TensorOps 失敗時改試一般 Metal。只有 `--device auto` 可在 Metal 初始化失敗後改用 CPU。實際後端、TensorOps 是否已就緒及回退原因寫到 stderr，串流 JSON 保持原格式。

在 Rust 程式中，用 `Model::metal_with_options(snapshot, false, MetalOptions::default())?` 選擇相同的 GPU 策略。常駐模型可直接為每句建立 `model.session("zh")?`。同語言的提示投影會重用，工作區隨輸入增長。釋放 session 後，模型最多保留一份閒置工作區。跨語言或同時進行的串流各自維護音訊、CTC 和文字。若要連續沿用同語言的 session，仍可在每句 `finish()?` 後呼叫 `reset()`。

| 選項 | 適用情境 |
|---|---|
| `--device metal --tensor-ops` | 要求 TensorOps 可用，初始化失敗直接回報 |
| `--no-tensor-ops` | 限用一般 Metal，保留工作區重用和 GPU 選字 |
| `--no-workspace-cache` | 每句重做提示投影，一次配置最大工作區 |
| `--cpu-argmax` | 取回每幀的完整分數，在 CPU 選出最高分的類別 |
| `--serial-load` | 依序驗證權重並準備 Metal，供比較啟動耗時 |

以下組合可重跑優化前的策略。移除最後四個選項即可測預設路徑。測試常駐模型時請用[分項實驗與重跑命令](records/2026-12-17-flash-optimizations.md)，每次重開 CLI 會連同權重驗證與初始化一起計時。

```sh
target/release/openformosa-rs asr --model .local/blackbear-flash-fp32 \
  --input docs/demos/bluemagpie-v2.wav --language zh --device metal --stream \
  --no-tensor-ops --no-workspace-cache --cpu-argmax --serial-load
```
