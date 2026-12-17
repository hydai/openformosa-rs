# BlueMagpie V2

原生 `tts-v2` 只需要已驗證的模型與本機轉檔。使用內建音色先驗，輸出 16 kHz 單聲道 PCM16，整句編輯完畢後加一次 AudioSeal 浮水印。標記語法及語言支援以 [CLI](../crates/cli/src/main.rs) 和[測試輸入](../tests/fixtures/bluemagpie-v2-speech.json)為準。請遵循[使用政策及資料限制](../THIRD_PARTY_NOTICES.md)。

## 使用已轉換的資產

從工作區根目錄執行，指定尚不存在的輸出檔。預設 `--device auto` 會先嘗試 Metal 4 TensorOps。文字與聲學管線都能建立時，短矩陣使用 16×32，CPU 音色取樣與文字編碼並行。長矩陣保留原路徑。任一管線無法建立時改試一般 Metal，再回退至 CPU。非 macOS 直接選 CPU。權重、上傳或推論錯誤會直接回報。

`--device cpu` 可重現原本的 CPU 執行方式。指定 `--device metal` 或 `--device tensor` 會固定後端，預設依序取樣和編碼。手動指定 `tensor` 時預設為 64×64。要測試特定分塊、融合、音色並行或 GPU 計時，請明確指定支援的 GPU 後端。JSON 的 `device`、`flow_tile` 和 `timing.voice_overlap` 反映實際選擇，`fallback` 在管線回退時說明原因。音色指定 `--voice-device metal` 時不使用 CPU 並行取樣。

```sh
target/release/openformosa-rs tts-v2 --assets .local --device auto \
  --text '早安，臺灣。' --output .local/hello-v2.wav
```

`--rng cpu` 在所有推論後端沿用既有的取樣。加上 `--rng mps` 會同時切換音色先驗和聲學 Flow，對應 PyTorch 2.11.0 的 MPS。每句只抽一次音色，使用種子低 31 位元。Flow 每段的種子為原始值加上 `7919 × 段號`，段號從 0 起算。MPS 保留完整 64 位元，CPU 沿用低 32 位元。每段一次抽完包含延續前綴的所有幀。

`--rng mps` 需要 macOS 15 以上和可用的 Metal 裝置，失敗時直接回報。即使指定 `--device cpu` 或 `--voice-device cpu`，MPS 亂數仍在 GPU 產生。輸出 JSON 的 `rng` 與模型的 `device`、`voice_backend` 各自記錄。[查看樣本比對與效能](records/2026-12-17-mps-rng.md)。

`--batch` 每行可獨立選擇，例如 `{"text":"早安，臺灣。","output":"hello-mps.wav","options":{"seed":17,"rng":"mps"}}`。省略 `options.rng` 的請求使用 `cpu`，命令列的 `--rng` 僅用於單句。

以下批次範例在 Metal 4 重用已載入的模型，一行一個 JSON 請求。`--flow-tile 16x32` 與 `--overlap-voice` 可手動重現自動選到 TensorOps 的設定。每次測速應固定請求間隔。

```sh
root="$PWD"
out=$(mktemp -d "$root/.local/tts-v2.XXXXXXXX")
(
  cd "$out" || exit 1
  "$root/target/release/openformosa-rs" tts-v2 --assets "$root/.local" --device tensor --flow-tile 16x32 --overlap-voice --batch <<'JSONL'
{"text":"今天的 meeting 改到下午三點。","output":"mixed.wav"}
{"text":"明天8:30出發。全程12-15公里。","options":{"max_chars":10,"continuity":true},"output":"agenda.wav"}
JSONL
)
```

## 首次轉檔

先依[來源清單](sources.md)取得 V2 和專用 Barbet 快照權限。以下為 macOS arm64 的已測版本組合，需 Git、uv、HF CLI 及 micromamba。每節從根目錄執行，使用全新目錄。上游安裝器會在獨立 checkout 中建立連結。模型程式和轉換器都應先檢閱再執行。

### 建立獨立環境

下列下載位置會更新，SHA-256 固定為 micromamba 2.10.0。若不符請停下來核對發布版本，不要跳過檢查。

```sh
(
set -e
mkdir -p .local/magpie-tools
curl -fLsS --retry 2 https://micro.mamba.pm/api/micromamba/osx-arm64/latest \
  -o .local/magpie-tools/micromamba.tar.bz2
echo 'acef4eaab19ec2174ad5a449e5aad981ca326270db819502ff096a92fc31caa6  .local/magpie-tools/micromamba.tar.bz2' | shasum -a 256 -c -
tar -xjf .local/magpie-tools/micromamba.tar.bz2 -C .local/magpie-tools bin/micromamba
MAMBA_ROOT_PREFIX="$PWD/.local/magpie-tools/root" .local/magpie-tools/bin/micromamba \
  --no-rc create -y -p "$PWD/.local/magpie-env" -c conda-forge python=3.12.16 pynini=2.1.7 openfst=1.8.4
uv pip install --python .local/magpie-env/bin/python \
  torch==2.11.0 torchaudio==2.11.0 numpy==2.4.3 scipy==1.18.1 \
  soundfile==0.14.0 soxr==1.1.0 safetensors==0.8.0 \
  transformers==5.24.1 tokenizers==0.23.3 huggingface-hub==2.5.0 \
  jinja2==3.1.6 onnxruntime==1.32.0 einops==0.8.2 pyyaml==6.0.4 \
  audioseal==0.2.1 spacy-pkuseg==1.0.2 dragonmapper==0.3.0 hanziconv==0.3.2 zhon==2.1.1
)
```

### 取得並核對程式、權重與語言表

```sh
(
set -e
git clone --no-checkout https://github.com/OpenFormosa/BlueMagpie-TTS-v2.git .local/BlueMagpie-TTS-v2 && git -C .local/BlueMagpie-TTS-v2 switch --detach 458703a48557e323c15956ba1819e5e9877a9567
hf download OpenFormosa/BlueMagpie-TTS-v2 --revision 7b54570fb8b4b06a77b065fb71a3a970d1f6a8a0 --local-dir .local/magpie-v2-7b54570
hf download OpenFormosa/barbet-1b-structured-sft --revision 25f6d3f1b6e0ce24e14c6f57ea12fc5d461df521 --local-dir .local/barbet-sft-25f6d3f
python3 -B tools/reference/bluemagpie_v2.py --prepare
.local/magpie-env/bin/python -B .local/BlueMagpie-TTS-v2/scripts/install_assets.py --bundle .local/magpie-v2-7b54570
python3 -B tools/reference/bluemagpie_v2.py --tables
export PKUSEG_HOME="$PWD/.local/magpie-tools/pkuseg"
.local/magpie-env/bin/python -B -c 'import spacy_pkuseg; spacy_pkuseg.pkuseg(postag=True)'
)
```

[查核器](../tools/reference/bluemagpie_v2.py)固定兩個版本與各檔案雜湊。上游 `SHA256SUMS` 中的 `README.md` 與該版實際內容不同，工具同時固定這兩份檔案並只接受已知差異。PKU 斷詞與詞性模型會在首次準備時下載，之後由[轉換器](../tools/reference/magpie_engine.py)核對壓縮檔和展開內容。

### 建立十五組本機資產

```sh
(
set -e
py=.local/magpie-env/bin/python
for part in decoder timing voice seal head english binding switch reading pku features tokenizer
do
  "$py" -B "tools/reference/convert_magpie_$part.py" ".local/magpie-v2-$part"
done
"$py" -B tools/reference/export_magpie_rule.py .local/magpie-v2-g2p-rule
"$py" -B tools/reference/export_magpie_syllable.py .local/magpie-v2-syllable
"$py" -B tools/reference/export_magpie_native.py .local/magpie-v2-native
)
```

若已完成部分轉檔，確認其版本與輸出後只執行缺少的步驟。輸出須和 `references/bluemagpie-v2-*.json` 一致。保留原始快照和轉換目錄，請勿將語料、模型、私人錄音或衍生表格加入原始碼包。
