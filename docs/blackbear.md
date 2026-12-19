# BlackBear-ASR 完整版

完整版與 Flash 須[分別取得存取權](sources.md)。載入器需要同一版本的聲學網路與任務文字模型。一般 SFT 無法代替。以下使用隨附的 [V2 合成語音](demos/bluemagpie-v2.wav)，也可換成自己的 16 kHz 單聲道 PCM16 WAV。

```sh
export BLACKBEAR_MODEL="$PWD/.local/blackbear-full-fb9e3fb"
hf download OpenFormosa/blackbear-asr \
  --revision fb9e3fb4b2fa596eb7222d17755205b800ac83ce --local-dir "$BLACKBEAR_MODEL" \
  SHA256SUMS config.json encoder_config.yaml acoustic.safetensors \
  barbet/config.json barbet/tokenizer.json barbet/model.safetensors
target/release/openformosa-rs blackbear --model "$BLACKBEAR_MODEL" \
  --input docs/demos/bluemagpie-v2.wav --device metal --stream
```

每次串流工作階段最多 30 秒。長檔移除 `--stream` 以停頓切分。加 `--tensor-ops` 需 Metal 4。請區分已確認、暫定與最終文字。最終文字一致仍可能有字幕積壓。

實驗選項 `--prefetch-kv` 讓單列注意力一次讀取八個位置的 K/V，適用於 `--device metal`。可加 `--tensor-ops`，不能同時加 `--split-k`。省略即可使用原版。這個選項不會跨字幕保留舊的音訊狀態。數據及限制見 [D115](records/2026-12-19-blackbear-stages.md)。

```sh
target/release/openformosa-rs blackbear --model "$BLACKBEAR_MODEL" \
  --input docs/demos/bluemagpie-v2.wav --device metal --stream --prefetch-kv
```

若有額外約 734 MiB 的記憶體，可試用 `--int8-mlp`。完整版仍載入原版 FP32 權重，在記憶體裡另建一份供逐 token 解碼用的 INT8 MLP。預填保留 FP32。這個選項能減少解碼時讀取的資料量，但會增加常駐空間。量化可能改變選字，重要逐字稿請用預設模式核對。[D116 實驗](records/2026-12-19-blackbear-quant.md)列出測試範圍、記憶體與限制。

```sh
target/release/openformosa-rs blackbear --model "$BLACKBEAR_MODEL" \
  --input docs/demos/bluemagpie-v2.wav --device metal --stream --int8-mlp
```

`--int8-mlp` 必須明確指定 `--device metal`，可加 `--tensor-ops`，不能合用 `--prefetch-kv` 或 `--split-k`。不需另行轉檔，省略選項就能回到 FP32。CLI 的字幕格式和 MCP 預設不變。

增量字幕可用 `--reuse-prefix` 試驗跨更新的狀態重用。以連續兩次字幕為例，解碼器能跳過指令和已經處理過、內容完全相同的聲學向量。新音訊與文字後綴仍會重算。結尾一律重新轉錄整段錄音。每條串流另需約 5.61 MiB 的 Mamba 狀態及一份前綴輸入。適用範圍與計時見 [D117](records/2026-12-19-blackbear-prefix.md)。

```sh
target/release/openformosa-rs blackbear --model "$BLACKBEAR_MODEL" \
  --input docs/demos/bluemagpie-v2.wav --device metal --stream --reuse-prefix
```

此選項需要 `--device metal --stream`，可加 `--tensor-ops`。與 `--replay`、`--int8-mlp`、`--prefetch-kv`、`--split-k` 互斥。省略時每次字幕都完整預填。

在 Mac 檢查字幕延遲時，使用 [D114 的原速回放與分段計時](records/2026-12-19-blackbear-profile.md)。範例程式 `blackbear_stream` 的 `--profile` 會分開量測聲學編碼、語言模型預填與後續逐步解碼。一般 CLI 和 MCP 不啟用這項診斷。

M5 Max 上的 30 段原速測試，以下為兩個次序各自相對同後端 FP32 的交付 P95 降幅。INT8 的程序記憶體峰值多約 735–740 MiB。前綴重用占用較少額外記憶體，只有一般 Metal 的暫定字幕在兩個次序都超過重跑波動。

| 原速測試 | INT8 暫定 | INT8 結尾 | 前綴重用暫定 | 前綴重用結尾 |
|---|---:|---:|---:|---:|
| [一般 Metal](records/2026-12-19-blackbear-metal-paced.md) | 19.4%–22.1% | 23.0%–26.0% | 2.8%–6.4% | 未達標 |
| [TensorOps](records/2026-12-19-blackbear-paced.md) | 17.4%–20.0% | 22.4%–27.9% | 未達標 | 未達標 |

重跑時用 `--trial paced-once` 在一個程序內按原速連續播完 30 段，保留前一段錄音造成的等待。原有 `--trial paced` 會連續跑四輪，每輪輪換起始錄音。

[參考工具](../tools/reference/capture_blackbear.py)供開發者在固定版 Python 環境另建對照。需同時備妥上游 BlackBear、[Barbet](native.md) 程式與權重。正式語音驗證另讀 [Flash](flash.md) 本機產出的 `reference.json` 及三段音訊。版本見[模型清單](../references/blackbear-asr.json)。
