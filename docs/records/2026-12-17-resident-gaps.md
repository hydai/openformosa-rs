# 2026-12-17．I13 SikaDeer CPU 與 BlueMagpie GPU 的效能差距

## 對照與目的

[R07、R08、R09](../requirements.md) · [S07、S08、S09](../spec.md) · [I10、I11、I12、I13](../implementation.md) · [V07、V08、V09](../validation.md) · [D104](../decisions.md)

[Flash 優化](2026-12-17-flash-optimizations.md)推送至 `eb6c147` 後，[首頁](../../README.md)的 14 組等量對照還有 3 組 Rust 較慢。這次先重跑原有版本，再用 `c1bd559` 的分段工具定位瓶頸。V2 可以直接使用現有選項，V1 和 OCR 的候選改法只在獨立副本驗證。

| 重跑項目 | 上游，ms | Rust，ms | 上游 ÷ Rust | 逐對多花，ms | Rust 較慢 |
|---|---:|---:|---:|---:|---:|
| SikaDeer CPU 整圖 | 2,932.6 | 5,379.2 | 0.55× | 2,447.6 | 8/8 |
| BlueMagpie V1 GPU，上限 18 區塊 | 1,555.5 | 3,529.2 | 0.44× | 1,970.7 | 8/8 |
| BlueMagpie V2 GPU，固定 2.68 秒 | 280.1 | 351.6 | 0.80× | 71.6 | 8/8 |

順序反轉後三組仍落後。原表另有兩組 GPU 自然長度，V1 上游 24 區塊、Rust 18 區塊，V2 上游 2.58 秒、Rust 2.68 秒。兩組都與對應的等量測試共用主要運算路徑，但生成量不同，保留原始觀察，不再多計兩次輸贏。V1 上限 18 可能截短原版朗讀。

## 實作與選擇

- M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1。準備方式、上游環境與執行緒設定沿用 [D101](2026-12-17-performance.md#準備上游環境)。batch 1，CPU 兩邊均設 4 執行緒，GPU 比較 PyTorch MPS 與 Rust Metal 的完整請求，含各自的主機工作。兩個模型常駐、先後順序輪替、每次只有一方執行。預設每組暖機 2 對、測 8 對，另有標示者依該組說明。
- [SikaDeer](../../references/sikadeer-ocr.json) 上游 `79a74331`，權重 `e6c04dcb`。使用 [1160×392 告示](../demos/hualien.png)，SHA-256 為 `cc08ce79d157d622fa3a7212ed0bbcf0b26ba8f22aa87a591bbc32fa73730d16`。任務 `text`，生成上限 96，不額外跑單行 CTC。
- 兩款語音輸入都是「早安，今天我們一起去花蓮看海。」[V1](../../references/bluemagpie-v1.json) 上游 `1aef3579`，權重 `b395556e`，FP32、空語者、種子 314159、10 步、CFG 2。[V2](../../references/bluemagpie-v2.json) 上游 `458703a4`，權重 `7b54570f`，BF16 文字矩陣、FP32 Flow、先驗音色、種子 17、8 步、CFG 2.5、`fit=fill`，保留 AudioSeal。
- [Rust 測速程序](../../crates/cli/examples/readme_bench.rs)的 `stages` 模式讀取原有合成計時，OCR 透過 [read_profiled](../../crates/runtime/src/sikadeer/mod.rs) 另外量測牆鐘時間。[上游程序](../../tools/reference/readme_torch.py)驗證來源後才在記憶體中掛上[計時函式](../../tools/reference/stage_profile.py)，沒有改寫上游檔案。MPS 會在階段邊界額外同步。各階段僅作診斷，整句倍率採用未插入這些同步點的 [compare_demos.py](../../tools/reference/compare_demos.py)。
- 表中時間取中位數，倍率為上游中位數除以 Rust 中位數。配對差先在同輪用 Rust 減上游再取中位數，正值表示 Rust 較慢。總時間不能從個別中位數精確相加還原。GPU 執行時間已含在等待及整段時間內，V2 的音色時間也包含在規劃內。

## 重跑與結果

### SikaDeer CPU

| 階段 | 上游，ms | Rust，ms | 配對差，ms |
|---|---:|---:|---:|
| 視覺編碼與投影 | 962.9 | 3,630.4 | +2,671.1 |
| Barbet 預填至首次詞表投影 | 1,323.5 | 1,163.4 | −160.7 |
| 逐 token 解碼 | 669.8 | 604.5 | −64.5 |

兩邊都是 509 個前綴 token、18 個輸出 token，文字與 EOS 一致。**差距集中在圖片轉成視覺 token 這一步**。每輪 Rust 的語言模型預填與解碼都較快。上游的解碼欄同時包含最後轉成文字，Rust 將這一小段列入剩餘時間。

[視覺網路](../../crates/runtime/src/sikadeer/vision.rs)補齊後是 26×74 格，共 1,924 列。[CPU 注意力](../../crates/runtime/src/sikadeer/ops.rs)每層 12 頭，分 128 列做兩次矩陣乘法，中間逐列遮罩、取最大值、指數與歸一化。另有多處在加偏差後逐元素用 `libm::erff` 算 GELU。主要矩陣乘法已走 Accelerate。

在隔離副本中圍住 `Cpu::op` 及注意力的 softmax 迴圈計時。暖機 2 次、測 5 次，每次取回相同文字。12 層注意力合計中位 1,142 ms，其中 softmax 含遮罩 927 ms。三段的偏差加 GELU 分別為 336、655、6 ms。上游另量影像編碼內的 `scaled_dot_product_attention` 約 165 ms、`gelu` 約 22 ms。上游的 GELU 計時不含前置加偏差。插入細部計時後 Rust 的視覺段本身降至 2,588 ms，兩批執行條件及編譯結果有差異，不能用這批數字精確分攤原來的 2,671 ms。

以目前版本作為對照，在另一份執行檔中分別打開兩個平行運算開關。每列仍按原順序計算，只把互不相依的列交給 Rayon。五個常駐程序各暖機 2 次，正式 5 輪輪換位置。

| Rust 路徑 | 視覺，ms | 整張，ms |
|---|---:|---:|
| 目前版本 | 3,604.6 | 5,382.2 |
| 實驗版，兩項皆關 | 3,636.5 | 5,425.8 |
| 只平行處理 softmax 與遮罩 | 1,948.6 | 3,719.1 |
| 只平行處理偏差與 GELU | 2,907.4 | 4,692.8 |
| 兩項皆開 | 1,211.1 | 3,042.8 |

35 次輸出都符合上游的文字、生成長度與停止原因。原本即使設定四條執行緒，兩個逐列迴圈仍在單一執行緒上執行。只改這兩處就能消除大部分差距，先做注意力可省下最多時間。兩項皆開時視覺編碼仍慢於上游，整張時間接近的原因是後面的語言模型較快。

### BlueMagpie V1 GPU

| 階段 | 上游，ms | Rust 一般 Metal，ms | 配對差，ms |
|---|---:|---:|---:|
| 18 次聲學生成（Flow） | 948.8 | 2,604.4 | +1,655.0 |
| AudioVAE 解碼 | 60.9 | 309.3 | +248.7 |
| 其餘，含文字與區塊間工作 | 568.7 | 635.4 | +66.2 |

[聲學取樣](../../crates/runtime/src/bluemagpie/acoustic.rs)的 10 步跳過第 1 步。每區塊呼叫 9 次 [DiT](../../crates/runtime/src/bluemagpie/mini.rs)，每次有 12 層，每層 7 個矩陣投影，合計 18 × 9 × 12 × 7 = 13,608 次。每次輸入只有正負兩組條件各 11 列。一般 Metal 按 16 列對齊至 32 列，Flow 的 2,604.4 ms 內就有 2,552.2 ms 在 GPU 上執行。最大的差距來自反覆執行小矩陣運算。

改用既有 TensorOps（CLI 為 `tts --device metal --tensor-ops`），13,608 次投影全部派送成功。與 MPS 同輪量到的 Flow 為 951.9 → 1,070.7 ms，AudioVAE 為 53.5 → 307.9 ms，含額外同步的整句為 1,569.0 → 1,773.9 ms。通用 TensorOps 會把 22 列補到 64 列。實驗版讓 DiT 補到 32 列，對零偏移且輸出欄數為 32 倍數的矩陣重用 [V2 的 16×32 核心](../../crates/runtime/src/bluemagpie_v2/flow.metal)。另以三個 Rust 程序輪替，暖機 2 輪、正式 6 輪。

| Rust 路徑 | Flow，ms | 其中 GPU，ms | AudioVAE，ms | 整句，ms |
|---|---:|---:|---:|---:|
| 一般 Metal | 2,596.5 | 2,540.3 | 312.1 | 3,567.0 |
| 通用 TensorOps | 1,078.4 | 1,021.8 | 311.7 | 1,847.5 |
| TensorOps 加 16×32 分塊 | 693.5 | 628.8 | 309.5 | 1,480.5 |

24 次都生成 18 個區塊、138,240 個 48 kHz 樣本。Rust FP32 小端序原始樣本的 SHA-256 均為 `d3354cc4b9bfcaa6517de63c672f69c0c8a40952dbb2bebf9b9824eea83f5f94`。窄分塊同時改變了填補量與矩陣核心，無法由此再分辨兩者各貢獻多少。

加速 Flow 後，[AudioVAE](../../crates/runtime/src/bluemagpie/vae.rs) 成了與上游差距最大的階段。上游在 MPS 解碼，Rust 的 VAE 在 CPU 上執行。隔離計時 5 次，43 次 Snake 活化合計約 161 ms，深度卷積約 62 ms，轉置卷積約 46 ms，逐點卷積約 20 ms。三種 Rust 路徑的 VAE 時間都在 310 ms 左右，改變 Flow 分塊對它幾乎沒有幫助。

### BlueMagpie V2 GPU

| 階段 | 上游，ms | Rust 一般 Metal，ms | 配對差，ms |
|---|---:|---:|---:|
| 文字與音色規劃 | 121.9 | 86.4 | −35.0 |
| Flow | 130.3 | 220.4 | +90.1 |
| 解碼 | 6.7 | 11.6 | +4.9 |
| AudioSeal | 10.5 | 29.6 | +19.4 |
| 其餘 | 0.0 | 5.8 | +5.8 |

固定時長的上游先做自然規劃，再做一次指定時長的規劃。音色先驗耗時 53.6 → 32.9 ms，包含在規劃中。Rust 另列的樂譜處理約 5.1 ms 算在其餘，上游包含在規劃中。**主要差距仍是 Flow**，Rust 其中 210.8 ms 在 GPU 執行。浮水印由上游 MPS、Rust 四執行緒 CPU 計算。只開 TensorOps 後，同輪測得 Flow 130.3 → 142.7 ms，浮水印 10.8 → 29.2 ms。此時規劃省下的時間足以補回後段差距。

另用 `tts-v2 --batch` 開五個常駐程序，暖機 2 輪後以正反順序輪換 20 輪。下表採用 `timing.synthesis_ms`，不含 WAV 寫檔。小分塊版本的 592 次 Flow TensorOps 派送中有 576 次使用 16×32。

| Rust 路徑 | 規劃，ms | Flow，ms | 其中 GPU，ms | 整句，ms |
|---|---:|---:|---:|---:|
| 一般 Metal | 102.1 | 221.8 | 211.5 | 381.2 |
| 一般 Metal 加並行音色 | 78.0 | 232.4 | 211.4 | 364.5 |
| TensorOps | 74.4 | 150.6 | 132.9 | 274.0 |
| TensorOps 加 16×32 | 77.7 | 111.9 | 93.2 | 235.3 |
| TensorOps 加 16×32 及並行音色 | 48.2 | 107.9 | 93.2 | 200.7 |

從一般 Metal 起依序啟用 TensorOps、16×32、並行音色，整句配對中位數依次減少 101.9、41.3、32.9 ms，各有 20、16、18 輪改善。並行音色縮短規劃時間，對 Flow 的 GPU 執行時間幾乎沒有影響。含暖機共 110 個 WAV 都有 AudioSeal、42,880 個 16 kHz 樣本及 134 個 Flow 幀，沒有補長或超長，檔案 SHA-256 均為 `4bd5b27139550df421d85019af45f009fc93d40adf4f72910e10a8672a948125`。

### 與上游直接配對

將前述候選設定分別與上游重新配對。每組暖機 4 對、正式 24 對，每方各先跑 12 次。這裡沒有額外的階段同步。V1 的實驗執行檔還會在計時內計算音訊雜湊，整句時間包含這筆成本。

| 運算與設定 | 上游，ms | Rust，ms | 上游 ÷ Rust | Rust 較快 | 上游先跑時差值，ms | Rust 先跑時差值，ms |
|---|---:|---:|---:|---:|---:|---:|
| SikaDeer CPU，兩個迴圈平行化，實驗版 | 2,971.4 | 2,982.9 | 0.996× | 8/24 | +25.8 | +22.7 |
| V1 GPU，TensorOps 加小分塊，實驗版 | 1,557.7 | 1,402.3 | 1.11× | 24/24 | −94.2 | −220.5 |
| V2 GPU，一般 Metal | 275.1 | 352.0 | 0.78× | 0/24 | +67.2 | +78.0 |
| V2 GPU，TensorOps 加小分塊及並行音色，現有選項 | 276.8 | 183.6 | 1.51× | 24/24 | −92.4 | −90.4 |

- OCR 首批 8 對為 2,985.3 → 2,950.4 ms，Rust 贏 5 對。延長後兩種順序都略慢，**接近打平，尚未穩定領先**。V1 首批 8 對為 1,559.3 → 1,377.5 ms，8 對都較快。延長後仍全部較快，但先後順序會影響改善幅度。兩批 V1 實驗音訊都與前述 Rust 版本的雜湊一致。
- V2 的選項已可直接使用。五組原生批次程序與上表的雙程序執行間隔不同，兩組結果各自判讀。上表倍率都取自同一批的兩邊時間。依 [D97](../history/experiments.md#d97)，要在不同句長、分段與間歇負載再驗證預設值。
- 這些結果只涵蓋載入後的單次推論。沒有重測啟動時間、記憶體峰值、長文、其他晶片或音質。音訊雜湊只比較 Rust 各版本。上游對照檢查生成量，仍需另外評估音質與自然停止行為。

### 重跑步驟

本頁記錄 `c227de6` 的隔離實驗，以下步驟及補丁以這個提交為準。新版已整合對應改動，重跑新版請依[正式版對照](2026-12-17-resident-optimizations.md)，無須再次套用補丁。

在儲存庫根目錄依 [D101](2026-12-17-performance.md#準備上游環境)備齊權重、參考程式、Python 套件、OpenCV 與建置相依。以下區塊依序在同一個 shell 執行。暫時加入算子計時的副本僅供探索，下面的步驟重現分段計時與各項改動的效果。實驗需要支援 TensorOps 的 Mac。原始逐輪結果在本機 `.local/gap-analysis/`，重跑時另開目錄。檔名以 `base`、`stages`、`pair`、`trial` 區分一般、分段、加長與實驗版測試。負數回合為暖機。

```sh
set -eu
out=$(mktemp -d .local/gaps.XXXXXXXX)
export CARGO_TARGET_DIR="$PWD/$out/target" CARGO_BUILD_BUILD_DIR="$PWD/$out/build"
cargo build --release --locked --offline -p openformosa-rs --features ocr --example readme_bench
for model in sikadeer v1-capped v2-fixed; do
  backend=gpu
  if [ "$model" = sikadeer ]; then backend=cpu; fi
  python3 -B tools/reference/compare_demos.py --models "$model" --backends "$backend" \
    --warmup 2 --rounds 8 > "$out/$model-base.jsonl"
  python3 -B tools/reference/stage_profile.py "$model" > "$out/$model-stages.jsonl"
  if [ "$backend" = gpu ]; then
    python3 -B tools/reference/stage_profile.py "$model" --tensor-ops \
      > "$out/$model-stages-tensor.jsonl"
  fi
done
python3 -B tools/reference/compare_demos.py --models v2-fixed --backends gpu \
  --warmup 4 --rounds 24 > "$out/v2-pair-base.jsonl"
python3 -B tools/reference/compare_demos.py --models v2-fixed --backends gpu \
  --tensor-16x32-overlap --warmup 4 --rounds 24 > "$out/v2-pair-tile.jsonl"
```

以下將[實驗補丁](../../tools/reference/resident_trials.patch)只套到新建的原始碼副本。Python 仍在原目錄讀取權重，透過 `CARGO_TARGET_DIR` 選擇執行檔。實驗開關以環境變數是否存在判斷，要關閉就移除該變數。離開子 shell 即恢復上方的建置目錄與執行檔。

```sh
(
  mkdir "$out/src"
  cp -R Cargo.toml Cargo.lock rust-toolchain.toml crates tests references "$out/src/"
  git apply --check --directory="$out/src" tools/reference/resident_trials.patch
  git apply --directory="$out/src" tools/reference/resident_trials.patch
  export CARGO_TARGET_DIR="$PWD/$out/trial-target" CARGO_BUILD_BUILD_DIR="$PWD/$out/trial-build"
  cargo build --manifest-path "$out/src/Cargo.toml" --release --locked --offline \
    -p openformosa-rs --features ocr --example readme_bench
  OF_TRIAL_V1_TILE=1 python3 -B tools/reference/compare_demos.py \
    --models v1-capped --backends gpu --warmup 4 --rounds 24 \
    > "$out/trial-v124.jsonl" 2> "$out/trial-v124.log"
  grep 'V1 FP32' "$out/trial-v124.log" | sort | uniq -c
  OF_TRIAL_OCR_ATTN=1 OF_TRIAL_OCR_GELU=1 python3 -B tools/reference/compare_demos.py \
    --models sikadeer --backends cpu --warmup 4 --rounds 24 > "$out/trial-ocr24.jsonl"
)
grep '"summary"' "$out"/*.jsonl
```

要逐項檢查，可在子 shell 內用 `python3 -B tools/reference/stage_profile.py sikadeer` 搭配任一或兩個 OCR 開關。V1 使用 `python3 -B tools/reference/stage_profile.py v1-capped --tensor-ops`，分開測試有無 `OF_TRIAL_V1_TILE=1`。分段結果的 `delta_ms` 是同輪 Rust 減上游的中位數，負值代表 Rust 較快。一般配對的 `ratio` 則越大越好。僅在 `matched` 為真時採計。

V2 可用以下方式在 CLI 重現單一設定。五組對照分別使用 `--device metal`、加上 `--overlap-voice`、`--device tensor`、再加 `--flow-tile 16x32`，最後兩項同時開啟。每個程序保留到整批完成。依 [orders](../../tools/reference/flash_profile.py) 產生的 10 個排列跑兩輪，共 20 次正式請求。產出位置留在本機。

```sh
cargo build --release --locked --offline -p openformosa-rs
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4
printf '{"text":"早安，今天我們一起去花蓮看海。","output":"%s/out.wav","options":{"duration":2.68,"fit":"fill"}}\n' "$out" |
  "$CARGO_TARGET_DIR/release/openformosa-rs" tts-v2 --assets .local --batch \
    --device tensor --flow-tile 16x32 --overlap-voice
shasum -a 256 "$out/out.wav"
```

### 驗收與限制

| 驗收 | 觀察 | 判定 |
|---|---|---|
| V07 OCR | 一般 Rust 與套用兩個開關的副本各跑 `sikadeer::tests::full_parity`。七組輸入在 CPU、Metal、TensorOps 的文字與數值檢查各 21/21 通過 | 這組資料通過 |
| V08 V1 | 套用分塊補丁，在 TensorOps 跑 `bluemagpie::tests::parity`。一般、研究語者、混合文字、截斷四例通過中間張量容差、停止條件及樣本檢查 | 限既有測資，未公開研究語者或其輸出 |
| V08 V2 | 五組 CLI 路徑對這句的加印 WAV 完全一致 | 限本機與這個輸入 |
| V09 | 上游與 Rust 分開常駐，重新核對分段工作量，另量未增加同步的請求 | 可定位這三組差距，尚未驗證跨裝置表現 |

具備 [V1](../bluemagpie.md) 及 [OCR](../sikadeer.md) 的本機參考資料後，另跑以下兩個實驗版測試。測速只使用空語者。驗證的語者資料依原授權限研究使用。

```sh
(
  export CARGO_TARGET_DIR="$PWD/$out/trial-target" CARGO_BUILD_BUILD_DIR="$PWD/$out/trial-build"
  export MAGPIE_MODEL_DIR="$PWD/.local/magpie-fp32" MAGPIE_RUN_DIR="$PWD/.local/magpie-run"
  MAGPIE_DEVICES=tensor OF_TRIAL_V1_TILE=1 cargo test --release --locked --offline \
    --manifest-path "$out/src/Cargo.toml" -p openformosa-rs-runtime --features ocr \
    --lib bluemagpie::tests::parity -- --ignored --exact --nocapture
  mkdir -p "$out/src/.local/sikadeer-ocr"
  cp -R .local/sikadeer-ocr/examples "$out/src/.local/sikadeer-ocr/"
  export SIKADEER_MODEL="$PWD/.local/sikadeer-e6c04dc" SIKADEER_TEST_DIR="$PWD/.local/deer-v1"
  OF_TRIAL_OCR_ATTN=1 OF_TRIAL_OCR_GELU=1 cargo test --release --locked --offline \
    --manifest-path "$out/src/Cargo.toml" -p openformosa-rs-runtime --features ocr \
    --lib sikadeer::tests::full_parity -- --ignored --exact --nocapture
)
```

依[交接步驟](../handoff.md#從乾淨的工作區驗證)執行格式、測試與發行檢查。Rust 工作區預設功能 236 項通過、42 項忽略，全部功能 245 項通過、50 項忽略。兩組各自計數。另跑上述實機測試，測速範例與 runtime 的 Clippy、28 項 Python 測試、文件連結、138 個套件授權、322 個公開檔案及 36 項排除規則均通過。沒有把權重、參考捕捉、私人路徑或原始日誌納入公開清單。另在乾淨副本套用補丁，重跑 V1 的小分塊分段測試及上方 V2 CLI 範例，兩個音訊雜湊均與紀錄一致。

## 留給下一位

1. **V2** 已有完整 CLI 選項。先用 [D97](../history/experiments.md#d97) 的單段、多段和間歇請求重跑三個開關，核對加印音訊、超長與補長情形。跨句長與間隔仍有改善，才考慮變更預設。
2. **V1** 優先把小矩陣派送改為可選的正式路徑。保留一般 Metal 和通用 TensorOps 對照，加入不同上限、自然停止、長句與多段測試。另測 VAE 的 Snake 向量化與卷積成本。
3. **SikaDeer** 先以不同解析度、行數、直排與表單測試遮罩及 GELU 平行化。保留單執行緒對照，量測小圖啟動平行工作所增加的時間。若要再降低視覺耗時，可再比較向量化指數與誤差函數，同時驗收數值、字錯率與記憶體。
