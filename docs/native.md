# Barbet 文字推論

依[來源清單](sources.md)準備 Hugging Face CLI。以下從專案根目錄執行，Python 3.11 以上即可查核快照。Rust 載入器會再查核版本與資料布局。

```sh
mkdir -p .local
model=.local/barbet-sft-75c13b1
model_rev=75c13b17b811475afbffa7fd390b2acf19ed8f1a
hf download OpenFormosa/barbet-1b-structured-sft \
  config.json generation_config.json tokenizer.json tokenizer_config.json \
  added_tokens.json special_tokens_map.json merges.txt vocab.json \
  chat_template.jinja model.safetensors \
  --revision "$model_rev" --local-dir "$model"
python3 tools/check_plan.py --snapshot "$model"
cargo build --release --locked -p openformosa-rs
cli=target/release/openformosa-rs
"$cli" inspect --model "$model" --prompt '臺灣的玉山'
"$cli" run --model "$model" --device metal --prompt '臺灣最高的山是' --max-new-tokens 32
"$cli" bench --model "$model" --device metal --split-k --tensor-ops --verify
```

`run` 預設續寫原文。`--chat` 使用單輪模板。[短提示案例](../tests/fixtures/barbet-short.json)展示模型輸出限制。最後一行需要 Metal 4，普通 GPU 可移除兩項最佳化旗標。CPU 用 `--device cpu`。

`bench` 使用[固定 1024 + 128 案例](../tests/fixtures/barbet-1024-128.json)，greedy 生成不因 EOS 停止。報告時把載入、預填、首 token 和解碼時間分開。完整 logits 的額外對照需要自行產生參考張量。
