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

移除 `--stream` 比較整段，`--language nan` 用於臺語轉中文。Metal 4 可加 `--tensor-ops`。固定版本見[清單](../references/blackbear-flash.json)。本機對照可用 [capture_flash.py](../tools/reference/capture_flash.py) 建立合成樣本，或用 [flash_release.py](../tools/reference/flash_release.py) 配合固定版 Python 環境、FFmpeg 及[公開測試集](../references/flash-speech.json)產生 `.local/flash-real/official`。其中 `--fetch` 會下載資料，請先確認使用條件。這批外部資料的錄音及逐字稿不隨附。

FFT 來源見 [pocketfft](../crates/runtime/vendor/pocketfft/README.md)。在重新選擇後端前，依 [V05](validation.md#v05-blackbear-flash) 比對低能量頻帶、logits、CTC 輸出與辨識誤差。

## 縮短首段延遲

在同一個常駐模型上依序處理同一語言的多句語音時，保留 `model.session("zh")?` 的結果。每句送完後呼叫 `finish()?` 取得最後文字，下一句前呼叫 `reset()`。這會清除上一句的語音和解碼狀態，同時保留提示投影和工作區。不同語言或同時進行的串流各用自己的 session。

若使用支援 Metal 4 TensorOps 的 Mac，可試下面的命令。這會加快部分矩陣運算，對首段和後續區塊的影響不同。實測條件與重跑方式見 [Flash GPU 延遲診斷](records/2026-12-17-flash-gpu.md)。

```sh
target/release/openformosa-rs asr --model .local/blackbear-flash-fp32 \
  --input docs/demos/bluemagpie-v2.wav --language zh --device metal --stream --tensor-ops
```
