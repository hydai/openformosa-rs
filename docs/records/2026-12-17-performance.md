# 2026-12-17．I14 六個模型與上游 PyTorch 的效能對照

## 對照與目的

[R04–R10](../requirements.md)、[S04–S10](../spec.md)、[I14](../implementation.md)、[V04–V10](../validation.md)、[D101](../decisions.md)。在同一台 Mac 上，跑[首頁示範](2026-12-17-demos.md)的一次完整請求。衡量模型常駐時，原生執行和 OpenFormosa 上游 PyTorch 各需多少時間。各工作負載分開比較。

## 實作與選擇

- 本次用 `6911310` 的測速工具、`181e074` 的推論程式與[已固定的模型](../sources.md)。[驅動程式](../../tools/reference/compare_demos.py)先依序啟動[上游 Python 程序](../../tools/reference/readme_torch.py)與 [Rust 程序](../../crates/cli/examples/readme_bench.rs)。兩邊均載好模型後才送件，每次只有一方執行，請求間不額外等待。每個模型、每組後端都換新程序。
- M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1，batch 1。兩邊各暖機 2 次，再交錯跑 8 對。第 1、3、5、7 對先跑 PyTorch，其他先跑 Rust。公開值為各自 8 次的中位數。倍率以未四捨五入的上游中位數除以 Rust 中位數，低於 1 表示本次 Rust 較慢。不同模型的倍率不能合併成整體效能。
- 計時從記憶體中的文字、PCM16 或 RGB 開始，包含請求內的前處理、狀態建立、模型計算和解碼，直到主機拿到文字或完整音訊。PyTorch 關閉梯度，MPS 在起訖點同步。排除權重驗證、載入、檔案讀寫、程序間傳輸及 WAV 編碼。每次合成包含聲學採樣及解碼，V2 包含讀音處理、音色取樣及 AudioSeal。
- CPU 組兩邊都指定 CPU。另一組分別指定 MPS 和一般 Metal，關閉 PyTorch 的自動 CPU 回退，Rust 不開 Split-K、TensorOps 或額外的音色並行。各自保留上游與本專案的分工。例如上游 BlackBear 的 MPS 串流程式會在 CPU 跑編碼器和 bridge。Rust V1 的 AudioVAE、V2 的音色先驗和浮水印嵌入使用 CPU。數字代表完整管線，包含同步與主機工作。
- PyTorch 設 4 條運算執行緒，兩邊設 `OMP_NUM_THREADS=4`、`VECLIB_MAXIMUM_THREADS=4`、`RAYON_NUM_THREADS=4`，實際排程由各庫決定。Barbet、Flash、BlackBear、SikaDeer 和 V1 以 FP32 推論。V2 文字端沿用 BF16 權重與各實作的混合精度路徑，Flow 為 FP32。V1 在建立 KV 前指定 FP32，未載入受限語者向量。未測 MLX、量化或其他後端組合。

本文記錄 D101 當時的版本。後續 [D103](2026-12-17-flash-optimizations.md) 更改 Flash 的預設路徑，首頁和目前的 `readme_bench flash metal` 已採用新設定。重現原表的 Flash 組請用 `6f74440` 的測速程式。首頁的 V1、V2 和 SikaDeer CPU 已有[後續測試](2026-12-17-resident-optimizations.md)。重現本頁這三款模型的原設定可用 `c227de6`，該版的 V1 尚未重排 AudioVAE 權重，OCR 也未啟用逐列平行化。

## 工作量與輸出核對

| 案例 | 相同的輸入與設定 | 對照方式 |
|---|---|---|
| V04 Barbet | 「搭上開往花蓮的火車，窗外的」，無聊天模板，greedy 8 個 token，用 KV 快取 | 文字與 8 個 ID 逐一比對 |
| V05 BlackBear-Flash | [2.68 秒 V2 語音](../demos/bluemagpie-v2.wav)，16 kHz，國語，greedy CTC | 四段新增文字與最後逐字稿 |
| V06 BlackBear-ASR | 同一 PCM，國語，增量編碼，不加熱詞，暫定上限 160、最終上限 448 | 五個事件的已確認、暫定、最終欄位 |
| V07 SikaDeer OCR | [1160 × 392 告示](../demos/hualien.png)，`text`，上限 96 | 三行文字、18 個生成 token 的數量和 EOS |
| V08 BlueMagpie V1 | 「早安，今天我們一起去花蓮看海。」，空語者，seed 314159，10 步，CFG 2，區塊上限 160 或 18 | 48 kHz 樣本數與生成區塊數 |
| V08 BlueMagpie V2 | 同一句，音色先驗，seed 17，8 步，CFG 2.5，單段，自然時長或固定 2.68 秒，保留浮水印 | 16 kHz 樣本數，固定時長另比對 Flow 幀數 |

兩款辨識模型都直接送入相同的 10,240 樣本區塊和末段 1,920 樣本，避免路徑式載入造成取樣值二次縮放。不等待音訊實時播放。表中是整段運算時間，無法據此推算字幕落後時間。語音合成的種子相同仍可能因裝置和取樣實作而有差異。對齊生成工作量只用於計時，不能證明音訊逐樣本一致或兩者品質相等。

## 重跑與結果

下表為 8 次正式請求的中位數，括號內為最小至最大耗時。最後一欄是配對中 Rust 耗時較短的次數。輸出長度不同的列保留原始耗時，倍率和次數以「—」標示。兩邊的耗時範圍重疊時，建議在目標硬體重測。

| 工作負載 | 路徑 | 上游 PyTorch，ms | Rust，ms | 倍率 | Rust 較快 |
|---|---|---:|---:|---:|---:|
| Barbet 1B · 8 tokens | CPU | 625.7（618.1–646.6） | 319.6（316.8–322.2） | 1.96× | 8/8 |
| Barbet 1B · 8 tokens | MPS → Metal | 136.8（135.3–140.4） | 109.6（109.3–111.0） | 1.25× | 8/8 |
| BlackBear-Flash · 串流 | CPU | 226.2（223.5–229.3） | 113.1（112.6–115.2） | 2.00× | 8/8 |
| BlackBear-Flash · 串流 | MPS → Metal | 33.5（31.2–41.7） | 35.4（33.2–57.2） | 0.95× | 0/8 |
| BlackBear-ASR · 串流 | CPU | 4,127.8（4,104.8–4,282.5） | 1,730.3（1,716.3–1,846.3） | 2.39× | 8/8 |
| BlackBear-ASR · 串流 | MPS → Metal | 1,655.4（1,634.8–1,673.9） | 708.8（690.9–733.7） | 2.34× | 8/8 |
| SikaDeer OCR · 整圖 | CPU | 2,956.2（2,915.3–3,048.7） | 5,433.0（5,387.9–7,942.9） | 0.54× | 0/8 |
| SikaDeer OCR · 整圖 | MPS → Metal | 709.8（681.2–739.6） | 592.3（572.6–610.3） | 1.20× | 8/8 |
| BlueMagpie V1 · 自然停止 | CPU | 5,681.2（5,641.4–5,791.9） | 4,989.9（4,961.2–5,104.9） | 1.14× | 8/8 |
| BlueMagpie V1 · 自然停止 | MPS → Metal | 2,044.8（1,969.1–2,107.5） | 3,543.6（3,503.4–3,604.1） | — | — |
| BlueMagpie V1 · 上限 18 區塊 | CPU | 5,588.5（5,569.5–5,923.2） | 4,956.2（4,939.5–4,972.4） | 1.13× | 8/8 |
| BlueMagpie V1 · 上限 18 區塊 | MPS → Metal | 1,557.9（1,506.9–1,603.3） | 3,514.9（3,482.7–3,554.0） | 0.44× | 0/8 |
| BlueMagpie V2 · 自然時長 | CPU | 9,546.9（9,477.4–9,732.9） | 1,648.0（1,637.4–1,662.3） | 5.79× | 8/8 |
| BlueMagpie V2 · 自然時長 | MPS → Metal | 269.3（262.3–308.7） | 352.4（349.6–357.3） | — | — |
| BlueMagpie V2 · 固定 2.68 秒 | CPU | 9,530.1（9,380.9–9,814.8） | 1,646.4（1,638.9–1,670.7） | 5.79× | 8/8 |
| BlueMagpie V2 · 固定 2.68 秒 | MPS → Metal | 269.6（260.7–319.9） | 351.7（349.0–354.0） | 0.77× | 0/8 |

### 判讀與限制

- 16 組測試共 128 對正式請求，其中 14 組每一對都通過上表的工作量核對。文字續寫、兩款串流辨識與整張告示辨識的核對欄位在 CPU、GPU 皆相同。Flash 辨識少了「我們」，兩邊結果一致，仍有辨識錯誤。
- V1 的自然停止上限為 160 個區塊。CPU 都在 18 個區塊停止。GPU 上，原版在 24 個區塊（3.84 秒）停止，Rust 在 18 個區塊（2.88 秒）停止。另將兩邊上限設成 18，兩組後端每次都生成 138,240 個樣本。原版在 MPS 上可能被截斷。此列只比較生成同樣數量區塊的耗時。
- V2 的自然時長在 CPU 上都是 2.68 秒。GPU 上，原版為 2.58 秒，Rust 為 2.68 秒。固定時長時兩邊都指定 `duration=2.68`、`fit=fill`，每次都合成一段 134 幀的 Flow 輸出，得到 42,880 個樣本，無溢出。固定 2.68 秒的 CPU 倍率為 5.79×，GPU 為 0.77×。
- BlackBear-ASR 兩組的 Rust 耗時都降低一半以上。SikaDeer 的 CPU 組和 V1 限長的 GPU 組各有 8 對 Rust 較慢。Flash 的 GPU 組兩邊中位數只差 1.9 毫秒，耗時範圍有重疊。要找出差異來源，還需要各階段的時間與更多輸入。
- 這次只測常駐請求延遲。兩個程序同時持有權重，沒有量單獨常駐時的記憶體、功耗或吞吐量。原始逐輪資料留在 `.local/perf-readme/paired/`，未列入發行清單。

### 準備上游環境

由專案根目錄開始。先按[模型來源](../sources.md)確認授權，再依 [Barbet](../native.md)、[Flash](../flash.md)、[BlackBear](../blackbear.md)、[SikaDeer](../sikadeer.md)、[V1](../bluemagpie.md)、[V2](../bluemagpie-v2.md) 準備固定權重及本機轉檔。V2 的上游程式、環境和詞庫沿用 V2 手冊。BlackBear 參考載入器也需要 Barbet。以下命令適用於新目錄。若已有上游副本，請核對提交和檔案，勿直接覆蓋。

```sh
mkdir -p .local
while read -r repo rev; do
  git clone --no-checkout "https://github.com/OpenFormosa/$repo.git" ".local/$repo" &&
    git -C ".local/$repo" switch --detach "$rev" || break
done <<'REPOS'
Barbet 576e9aefb0f0571d93c839bda01c94ac8abd20a2
blackbear-flash-asr 093daca8dead58a745c62c57f6e38db6e12dd088
blackbear-asr 504dd66659859d184ad48d6aa502c74898298830
sikadeer-ocr 79a74331ff611cd45c6935a15fe7464139fbca0d
BlueMagpie-TTS 1aef3579454af9bea0323a35f68a916684012759
REPOS
cp -n references/Barbet.uv.lock .local/Barbet/uv.lock
cmp references/Barbet.uv.lock .local/Barbet/uv.lock
uv sync --project .local/Barbet --python 3.12.12 --extra mlx --frozen
hf download OpenFormosa/sikadeer-ocr --revision e6c04dcb17a9a38ddc8fbdcb53152b5087dc5012 \
  --local-dir .local/sikadeer-e6c04dc \
  barbet/configuration_barbet.py barbet/modeling_barbet.py barbet/megatron_long_context.py
```

SikaDeer 參考實作會核對[發行版三份額外 Python 原始碼](../../references/sikadeer-ocr.json)的 SHA-256 才匯入。先檢閱這些檔案。首次使用 uv 連網快取補充套件，後續驅動程式使用 `--offline`。Barbet、Flash、BlackBear 使用 Python 3.12.12、PyTorch 2.15.0、Transformers 5.27.1。SikaDeer 和 V1 的 Transformers 為 4.57.6。V2 使用另一個 Python 3.12.16 環境、PyTorch 2.11.0 和 Transformers 5.24.1。

```sh
py=.local/Barbet/.venv/bin/python
uv run --no-project --python "$py" --with opencv-python-headless==5.1.0.95 \
  --with rapidfuzz==3.14.7 --with jsonschema==4.26.0 --with transformers==4.57.6 \
  python -B -c 'import cv2, torch, transformers'
uv run --no-project --python "$py" --with einops==0.8.1 --with numpy==2.3.5 \
  --with librosa==0.11.0 --with transformers==4.57.6 \
  python -B -c 'import einops, torch, transformers'
```

### 執行與判讀

安裝 OpenCV 5、pkg-config 與指定的 Rust 工具鏈，建置後逐組執行。此範例需要 OCR 功能。只重跑某一組時，可指定 `--models flash` 或 `--backends gpu`。請勿同時跑其他測速工作。原始 JSONL 留在本機。

```sh
cargo build --release --locked -p openformosa-rs --features ocr --example readme_bench
out=$(mktemp -d .local/performance.XXXXXXXX)
python3 -B tools/reference/compare_demos.py --backends gpu cpu \
  --warmup 2 --rounds 8 > "$out/paired.jsonl"
grep '"summary"' "$out/paired.jsonl"
```

每組負數回合為暖機。正式回合從 0 開始，`torch.ms` 和 `rust.ms` 以毫秒計，`result` 為上述核對欄位。`summary.matched` 要求整組正式回合的結果相符。若為 `false`，保留時間和差異，`ratio` 留空。測試規則見[回歸測試](../../tools/test_compare_demos.py)。

### 工具與發行檢查

依[交接步驟](../handoff.md#從乾淨的工作區驗證)跑格式、兩組 Rust 測試和 Python 檢查。另對測速範例執行下列命令。

```sh
cargo clippy --release --offline --locked -p openformosa-rs --features ocr --example readme_bench --no-deps -- -D warnings
cargo test --release --offline --locked --workspace --all-targets --all-features
```

Rust 預設功能通過 231 項、忽略 40 項，開啟全部功能通過 240 項、忽略 48 項。兩組各自計數。忽略項目需另備裝置或輸入。Python 17 項、格式、Clippy、文件連結、需求對照、138 個套件授權及 316 個公開檔案檢查通過。從逐輪結果重算兩張表的 32 個中位數、範圍與 14 個倍率，確認另外兩格未列倍率。

## 留給下一位

沿用同一組權重與輸入，換晶片、變更引擎或改變執行緒設定時請重新量測兩邊。這張表不涵蓋冷啟動、長上下文、不同語言、批次吞吐量或品質基準。若要據此改變預設值，先按 [V09](../validation.md#v09-端到端對照) 擴大負載並確認重跑波動。
