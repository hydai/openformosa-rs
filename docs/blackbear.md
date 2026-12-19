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

在 Mac 檢查字幕延遲時，使用 [D114 的原速回放與分段計時](records/2026-12-19-blackbear-profile.md)。範例程式 `blackbear_stream` 的 `--profile` 會分開量測聲學編碼、語言模型預填與後續逐步解碼。一般 CLI 和 MCP 不啟用這項診斷。

[參考工具](../tools/reference/capture_blackbear.py)供開發者在固定版 Python 環境另建對照。需同時備妥上游 BlackBear、[Barbet](native.md) 程式與權重。正式語音驗證另讀 [Flash](flash.md) 本機產出的 `reference.json` 及三段音訊。版本見[模型清單](../references/blackbear-asr.json)。
