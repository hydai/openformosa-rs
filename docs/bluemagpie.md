# BlueMagpie V1

先閱讀 [V1 語者用途限制](../crates/runtime/src/bluemagpie/NOTICE)與[上游政策](https://openformosa.com/acceptable-use/)。以下只下載一般權重，使用模型學到的空語者標記。V1 與 V2 的模型、CLI 和取樣率不同。

```sh
hf download OpenFormosa/BlueMagpie-TTS --revision b395556e062d45131d7df27d81a62c02f3a85783 --local-dir .local/magpie-b395556 config.json tokenizer.json tokenizer_config.json release_metadata.json audiovae.pth pytorch_model.bin
uv run --no-project --python 3.12 --with torch==2.11.0 --with numpy==2.4.3 \
  python -B tools/reference/convert_bluemagpie.py .local/magpie-fp32
target/release/openformosa-rs tts --model .local/magpie-fp32 --device metal \
  --text '早安，臺灣。' --output .local/hello.wav
```

[轉換器](../tools/reference/convert_bluemagpie.py)先驗證[檔案](../references/bluemagpie-v1.json)，使用 `weights_only=True` 讀取，再比對[匯出摘要](../references/bluemagpie-export.json)。推論使用 `config.json`、`tokenizer.json` 和 `model.safetensors`，輸出 48 kHz 單聲道 PCM16 WAV。指定新檔名並檢查停止與截斷狀態。
