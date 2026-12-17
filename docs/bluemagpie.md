# BlueMagpie V1

先閱讀 [V1 語者用途限制](../crates/runtime/src/bluemagpie/NOTICE)與[上游政策](https://openformosa.com/acceptable-use/)。以下只下載一般權重，使用模型學到的空語者標記。V1 與 V2 的模型、CLI 和取樣率不同。

```sh
hf download OpenFormosa/BlueMagpie-TTS --revision b395556e062d45131d7df27d81a62c02f3a85783 --local-dir .local/magpie-b395556 config.json tokenizer.json tokenizer_config.json release_metadata.json audiovae.pth pytorch_model.bin
uv run --no-project --python 3.12 --with torch==2.11.0 --with numpy==2.4.3 \
  python -B tools/reference/convert_bluemagpie.py .local/magpie-fp32
target/release/openformosa-rs tts --model .local/magpie-fp32 --device auto \
  --text '早安，臺灣。' --output .local/hello.wav
```

預設 `--device auto` 先嘗試 Metal 4 TensorOps，聲學 DiT 的 22 列輸入使用 16×32 分塊，其餘矩陣維持原有配置。管線建立失敗才改試一般 Metal，最後回退至 CPU。輸出 JSON 會列出實際的 `backend`、`tensor_ops`、`flow_tile`、回退原因與各段的 `flow_small_dispatches`。

手動重跑可用 `--device metal`、`--device metal --tensor-ops`（通用 64×64）或 `--device metal --tensor-ops --flow-tile 16x32`。指定上述任一組都要求建立對應的管線。純 CPU 使用 `--device cpu`。

AudioVAE 仍在 CPU 上執行。載入時將 19 組深度卷積權重依照各個取樣位置重排，大型張量的 Snake、偏差、深度卷積與最後輸出可在多條執行緒上處理獨立時間列。設定 `RAYON_NUM_THREADS=1` 可停用逐列平行化。Accelerate 的矩陣乘法另受 `VECLIB_MAXIMUM_THREADS` 控制。

[轉換器](../tools/reference/convert_bluemagpie.py)先驗證[檔案](../references/bluemagpie-v1.json)，使用 `weights_only=True` 讀取，再比對[匯出摘要](../references/bluemagpie-export.json)。推論使用 `config.json`、`tokenizer.json` 和 `model.safetensors`，輸出 48 kHz 單聲道 PCM16 WAV。指定新檔名並檢查停止與截斷狀態。
