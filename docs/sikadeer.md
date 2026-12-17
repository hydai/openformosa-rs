# SikaDeer OCR

CPU 視覺編碼器會按列分配注意力、偏差與 GELU、深度卷積及正規化。macOS 使用 Accelerate 向量指數函數。指定 `--device cpu --scalar-exp` 可改用純量指數，`RAYON_NUM_THREADS=1` 可停用逐列平行化。兩者可獨立控制。向量和純量的浮點數末位可能不同。Metal 的注意力核心不受這兩項 CPU 設定影響。

另裝 OpenCV 5 及 pkg-config。若系統找不到 `opencv5.pc`，請把它的目錄加入 `PKG_CONFIG_PATH`。依[模型清單](sources.md)取得存取權，下例用隨附的[花蓮告示](demos/hualien.png)整張讀圖。

```sh
pkg-config --modversion opencv5
cargo build --release --locked -p openformosa-rs --features ocr
rev=e6c04dcb17a9a38ddc8fbdcb53152b5087dc5012
model=.local/sikadeer-e6c04dc
hf download OpenFormosa/sikadeer-ocr --revision "$rev" --local-dir "$model" \
  SHA256SUMS config.json charset.json barbet/config.json barbet/tokenizer.json model.safetensors
target/release/openformosa-rs ocr --model "$model" --input docs/demos/hualien.png --task text --device metal --max-new-tokens 96
```

橫排單行用 `line`，直排用 `vertical`，表單用 `kv`，全圖直接辨識用 `text`。`page` 提供切行座標、解碼器與 CTC 結果及分歧。人工核對缺乏原文依據的欄位。隨附[合成文字](../tests/fixtures/sikadeer-print.txt)對應上游合成樣本，未附原圖。版本見[清單](../references/sikadeer-ocr.json)。
