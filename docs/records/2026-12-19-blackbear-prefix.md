# 2026-12-19．I13 BlackBear 增量字幕的前綴重用

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D117](../decisions.md)

## 對照與目的

接續 `73a5877`。[D114](2026-12-19-blackbear-profile.md) 每次更新都重設文字解碼器，預填占該次原速試驗暫定字幕處理時間的 23.0%。[D116](2026-12-19-blackbear-quant.md) 量化的是預填之後逐字解碼的 MLP。本次只測預填，使用 FP32，關閉 INT8、K/V 預取和 Split-K，維持每 640 ms 一次暫定字幕及整段結尾。

以第二次更新為例。第一次送入 18 列指令、8 列聲學向量及至少 6 列文字後綴。第二次在同樣的 26 列之後追加 8 列聲學向量，接著才是後綴。若沿用上一次最後一個字的狀態，新音訊會被接在舊回答之後。這個實驗的保存點是上一段音訊的末列。

## 實作與選擇

- [文字解碼](../../crates/runtime/src/blackbear/text.rs)仍建立完整輸入，以完整長度加生成上限檢查容量。只有同一條增量串流的暫定事件才嘗試重用。[前綴檢查](../../crates/runtime/src/graph/prefix.rs)要求輸入變長，且保留下來的每個 FP32 值都要逐位相等。相同列數、縮短或任一位改變都會從零開始。新增列與整個後綴放不進一次 256 列預填時，清掉保存點，回到一般分段重算。
- [解碼圖](../../crates/runtime/src/graph.rs)重用 22 層既有 K/V 的前段，新列從舊位置往後寫，旋轉位置編碼沿用絕對位置。舊回答佔用的列不再可見。7 層 Mamba2 的卷積與 SSM 狀態會隨每個字改變，不能只倒退位置。
- [Metal 派送](../../crates/runtime/src/ops/metal.rs)先在獨立狀態上執行到音訊末列。在同一個命令緩衝區複製該狀態到工作副本，再用[同一套卷積與掃描核心](../../crates/runtime/src/ops/barbet.metal)運算剩餘的文字列。每個暫定預填多 28 次複製與 28 次後綴派送，不新增主機等待點。預填後的單步解碼僅更新工作副本。
- 每條啟用的串流在首次暫定時配置額外的 7 × (3,328 × 4 + 3,072 × 64) × 4 = 5,877,760 位元組（約 5.61 MiB）狀態，不複製整份 K/V。另保留逐位核對用的輸入，這批最長 154 列。30 秒上限時最後一筆暫定為 386 列，每列 1,536 個 FP32 值，最多 2,371,584 位元組有效資料。配置容量、程序峰值與有效長度須分開看。
- [串流工作階段](../../crates/runtime/src/blackbear/mod.rs)在重設時清除保存點。完整重播、整段轉錄與最後解碼全部走原路徑。診斷透過 `last_reused_rows()` 讀最新一次實際跳過的列數。一般 CLI 的字幕格式和 MCP 預設保持不變。

## 前綴與輸出驗證

[診斷程式](../../crates/runtime/src/blackbear/prefix_bench.rs)讀取每次真正送入的嵌入，在記憶體中逐位比較相鄰事件。只記錄列數、雜湊和時間。30 段錄音有 210 次暫定與 30 次結尾，共選字 2,009 步。兩種 Metal 設定各自核對原版與重用版，240 次事件的輸入、首組有效詞表分數、生成 ID、步數、暫定與已確認文字全部相同。兩邊都符合 D114 四輪字幕以及上游最終文字。沒有 CPU 回退。

| 暫定字幕的工作量 | 完整重算 | 前綴重用 | 減少 |
|---|---:|---:|---:|
| 邏輯預填列 | 14,984 | 4,344 | 71.01% |
| 一般 Metal 每 16 列補齊 | 15,888 | 5,056 | 68.18% |
| TensorOps 每 64 列補齊 | 20,224 | 13,440 | 33.54% |

首筆共 30 次必須完整預填。其餘 180 次都能跳過 18 列指令及之前所有聲學向量，共 3,240 列指令與 7,400 列聲學向量。一般 Metal 的 180 次都減少投影矩陣的列數，TensorOps 只有 81 次。補齊只套用在獨立的密集投影，表中比例不能直接換算成節省的時間。

30 次結尾另有 2,502 列。雖然 1,680 列舊聲學向量仍然相同，轉錄指令從第 2 列就不同，每次只有第 1 列共用。整段重算保留最後一次暫定字幕，不跳過任何一步。

合成 PCM 另測每個後端 46 個連續更新，包含超過 256 列的輸入。另一個工作區獨立從零算到音訊邊界，逐位比對每次 44 份 K/V、7 份卷積與 7 份 SSM，兩種後端共 5,336 份緩衝區相符。第 1、2、29、30、31、46 次更新另比對完整預填首組分數。第 2、31 次更新前各插入另一條串流的一個靜音區塊，兩條串流的重用位置均相符。取消後禁止繼續推送，重設後以單次推送兩個完整區塊驗證，再檢查結尾及重播的重用列數為零。

## 完整串流測速

每種設定依原版 A1、重用 B1、重用 B2、原版 A2 各開一個 release 程序。每趟只載入一次模型，兩個語言工作階段。啟動含驗證、建模與建立工作階段，沒有清除檔案快取。首次暫定才建立的保存點計入處理時間。關閉分段計時，按相同次序連送 30 段，保留第一筆推論。總處理時間加總每筆開始服務至結束的主機時間，排除啟動、讀檔、寫紀錄和等待音訊的時間。暫定 P95 取排序後第 200 筆，結尾取第 29 筆。記憶體峰值取 macOS 的 `ri_lifetime_max_phys_footprint`。

| 模式 | 次序 | 啟動 | 總處理時間 | 暫定 P95 | 結尾 P95 | 峰值 |
|---|---|---:|---:|---:|---:|---:|
| TensorOps | A1 | 5.519 s | 31.237 s | 228.8 ms | 454.8 ms | 6,989.2 MiB |
| TensorOps | B1 | 2.430 s | 30.745 s | 221.3 ms | 454.9 ms | 7,003.6 MiB |
| TensorOps | B2 | 2.666 s | 31.762 s | 229.6 ms | 455.8 ms | 7,006.3 MiB |
| TensorOps | A2 | 2.548 s | 37.463 s | 277.0 ms | 531.7 ms | 6,994.7 MiB |
| 一般 Metal | A1 | 3.033 s | 48.873 s | 352.6 ms | 616.9 ms | 6,998.7 MiB |
| 一般 Metal | B1 | 2.460 s | 44.905 s | 321.2 ms | 614.7 ms | 7,005.6 MiB |
| 一般 Metal | B2 | 2.875 s | 44.428 s | 297.8 ms | 598.5 ms | 7,007.0 MiB |
| 一般 Metal | A2 | 2.408 s | 46.694 s | 318.4 ms | 606.2 ms | 6,990.9 MiB |

八趟的 240 筆事件各自對上 D114 四輪的音訊列數、生成步數、暫定和已確認文字。每趟候選跳過 10,640 列，原版為零，首筆和結尾都從零開始。以兩次節省均大於同組原版重跑差為門檻，計算使用未取整數值。

| 設定 | 正序 A1−B1 | 反序 A2−B2 | 原版重跑差 | 較快段數（正序／反序） | 判定 |
|---|---:|---:|---:|---:|---|
| TensorOps | 0.491 s（1.57%） | 5.702 s（15.22%） | 6.227 s | 17／30、30／30 | 未通過 |
| 一般 Metal | 3.969 s（8.12%） | 2.265 s（4.85%） | 2.179 s | 28／30、28／30 | 本輪通過 |

一般 Metal 的 180 次後續暫定分別省 3.256、2.139 秒。反向總節省只比原版波動多 86 ms。即使沒有重用結尾，兩個方向的 30 次結尾合計也分別少了 604、284 ms。TensorOps 反向的結尾也有 874 ms 差距，兩趟原版的聲學 GPU 時間從 5.119 增至 6.682 秒。無法把總時間差全部歸因於前綴重用。沒有逐時脈、溫度或耗電量數據。兩種後端的比較都只對本機本次連送成立。

診斷建置的兩次單向核對另有相反趨勢。210 筆暫定預填主機耗時合計，TensorOps 為 5.982 → 5.300 秒，一般 Metal 為 13.612 → 15.218 秒。這組含分段計時、測試分數複製及額外雜湊，且一般 Metal 測試期間有編譯工作。僅用來核對工作量與品質，不列入正式速度判定。

## 固定混講輸入的首 ID 診斷

完整串流的 TensorOps 重跑差偏大。依 [V06](../validation.md)另取 D115 的 `mixed-03` 共 13 次暫定，先完整解碼取得每筆真正使用的聲學向量、文字前綴、有效詞表分數與第一個 ID。用同一個常駐模型與分開的工作區重播，只產生第一個 ID，每次都比對分數位元和 ID。前一次完整解碼的文字已經固定，截短的診斷輸出不會成為下一筆的輸入。

各暖機一趟後跑四輪 A1、B1、B2、A2。計時從進入文字解碼到選出第一個 ID，包含斷詞、組合輸入、重設或比對前綴、預填及測試建置複製首組分數。不含聲學編碼、後續 token 和最後字幕。每欄先按趟加總，再取各設定八趟中位數。節省按正反方向分別取四輪配對差的中位數，波動取四輪原版絕對差的中位數，單位為 ms。

| 設定 | 原版列數 | 每趟筆數 | 原版 → 重用 | 正序／反序節省 | 波動 | 判定 |
|---|---|---:|---:|---:|---:|---|
| 一般 Metal | 全部 | 13 | 1,059.85 → 780.95 | 232.82／236.19 | 131.39 | 通過 |
| 一般 Metal | 1–64 | 5 | 336.96 → 302.82 | 63.35／19.56 | 124.71 | 未通過 |
| 一般 Metal | 65–128 | 5 | 379.51 → 295.52 | 73.98／73.12 | 33.21 | 通過 |
| 一般 Metal | 129 以上 | 3 | 302.77 → 181.70 | 95.20／152.90 | 47.49 | 通過 |
| TensorOps | 全部 | 13 | 589.77 → 424.21 | 179.26／150.79 | 75.97 | 通過 |
| TensorOps | 1–64 | 5 | 166.04 → 165.60 | 7.75／−0.03 | 29.74 | 未通過 |
| TensorOps | 65–128 | 5 | 235.02 → 161.59 | 85.42／63.49 | 38.25 | 通過 |
| TensorOps | 129 以上 | 3 | 184.88 → 96.80 | 88.49／85.90 | 13.08 | 通過 |

前五次即使縮短輸入，TensorOps 仍需處理一個 64 列區塊。後八次的兩組節省均超過原版波動。每輪實驗的兩種設定各核對 16 趟 × 13 筆，合計 416 筆計時事件，另有暖機 52 筆。

將診斷程式的分包方式換成固定大小陣列、加上 528 個樣本的尾包檢查後，獨立重跑。兩輪的首組有效分數與第一個 ID 均符合完整解碼。複測時一般 Metal 的 13 筆合計中位數為 758.70 → 722.47 ms，兩方向省 32.94／39.22 ms，原版波動 4.40 ms。TensorOps 為 392.32 → 328.97 ms，省 63.74／62.70 ms，原版波動 1.11 ms。

複測的 65–128 列和 129 列以上兩組仍通過。前五次短輸入在一般 Metal 省 −0.83／5.11 ms，未達標。TensorOps 短輸入省 3.16／2.69 ms，超過這次波動 0.86 ms。前後兩輪差異明顯，且只有一段混講，預填長度與語音位置同時變化，尚不能將 64 列訂為通用切換點。

```sh
python3 -B tools/reference/blackbear_prefix.py .local/d117/first-1797688128164.jsonl
python3 -B tools/reference/blackbear_prefix.py .local/d117/first-1797688551367.jsonl
```

## 重跑方式

從根目錄執行。實機為 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依[完整版手冊](../blackbear.md)準備授權的 FP32 模型 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。沿用 [D115 的錄音與雜湊](2026-12-19-blackbear-stages.md#重跑方式)及 [D116 的正式整合參考](2026-12-19-blackbear-quant.md#重跑方式)。30 段 16 kHz 單聲道 PCM16 合計 144.91 秒，暫定與結尾分別上限 160、448 步，沒有熱詞。參考清單 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。逐筆報告、原始音訊和模型只放在忽略目錄。

### 核對分數和狀態

```sh
cargo build --release --locked --offline --example blackbear_stream --bin openformosa-rs
cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::prefix_bench:: -- --ignored --test-threads=1 --nocapture
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" \
  cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  blackbear::tests::audio_prefix_parity -- --ignored --exact --nocapture
```

以測試顯示的檔名代入。沒有 [D114 原速紀錄](2026-12-19-blackbear-profile.md#重跑方式)時可移除 `--baseline` 和路徑，仍會檢查成對的輸出及工作量。第一次量前綴的 `prefix-m4-1797687046820.jsonl` 尚未包含重用計數，未混入成對分析。

```sh
python3 -B tools/reference/blackbear_prefix.py --baseline .local/d114/baseline.jsonl \
  .local/d117/prefix-m4-false-1797687238750.jsonl .local/d117/prefix-m4-true-1797687205200.jsonl
python3 -B tools/reference/blackbear_prefix.py --baseline .local/d114/baseline.jsonl \
  .local/d117/prefix-metal-false-1797687273160.jsonl .local/d117/prefix-metal-true-1797687327159.jsonl
```

### 完整串流

以下程式建立新目錄保護舊檔。本次檔案直接在 `.local/d117/` 下，使用相同的檔名。序列執行，關閉額外計時與原速等待。

```sh
(
  set -e
  dir=".local/d117/recheck-$(date +%s)"
  mkdir -p "$dir"
  for backend in m4 metal; do
    for run in a1 b1 b2 a2; do
      set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
        --reference .local/ice-speech/reference.json --trial sweep
      if [ "$backend" = m4 ]; then set -- "$@" --tensor-ops; fi
      case "$run" in b*) set -- "$@" --reuse-prefix ;; esac
      target/release/examples/blackbear_stream "$@" --output "$dir/$backend-$run.jsonl"
    done
    python3 -B tools/reference/blackbear_stages.py --reuse-prefix \
      --baseline .local/d114/baseline.jsonl "$dir/$backend-a1.jsonl" "$dir/$backend-b1.jsonl" \
      "$dir/$backend-b2.jsonl" "$dir/$backend-a2.jsonl"
  done
)
```

### CLI 與回歸檢查

```sh
(
  set -e
  dir=".local/d117/cli-$(date +%s)"
  mkdir -p "$dir"
  set -- blackbear --model .local/blackbear-full-fb9e3fb \
    --input docs/demos/bluemagpie-v2.wav --device metal --stream
  target/release/openformosa-rs "$@" > "$dir/control"
  target/release/openformosa-rs "$@" --reuse-prefix > "$dir/prefix"
  target/release/openformosa-rs "$@" --tensor-ops > "$dir/m4"
  target/release/openformosa-rs "$@" --tensor-ops --reuse-prefix > "$dir/m4-prefix"
  for setting in prefix m4 m4-prefix; do cmp "$dir/control" "$dir/$setting"; done
)
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
cargo clippy --release --locked --offline -p openformosa-rs-runtime -p openformosa-rs --all-targets
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --check
```

## 驗收與限制

| 項目 | 驗收條件 | 實測 | 判定 |
|---|---|---|---|
| V06 工作量與品質 | 保留最後暫定及結尾，每筆輸入、分數、ID、步數與字幕相符 | 兩種後端各自核對 30 段共 240 筆、2,009 步。每趟命中 180 次，只重用指令與聲學列 | 通過 |
| V06 狀態 | 與獨立重算逐位相等，各工作階段隔離 | 合成音訊每個後端 46 個保存點，交錯兩條串流、取消、重設、連送兩包、重播及結尾均通過 | 通過 |
| V06 正式模型 | 上游文字、數值容差、熱詞、提示詞、靜音、邊界及長檔 | 一般 Metal、TensorOps 各 9 案 × 整段、增量、重播，另各 1 長檔。54 + 2 組通過，214 筆事件的步數與字幕均符合 D114 | 通過 |
| V06 CLI | 開關與 TensorOps 四種組合的示範輸出一致 | 每次 4 筆暫定和 1 筆結尾，JSONL 逐位元組相同 | 通過 |
| V09 連送 | 正反兩個次序節省都超過原版重跑差 | 一般 Metal 通過，TensorOps 未通過 | 僅手動選用 |
| V06 原速交付 | 比較暫定與結尾交付 P95、逾時次數與積壓 | 本次使用無等待連送，D114 原速紀錄只作輸出核對 | 未測 |

正式模型紀錄為 `.local/ice-release-v2/prefix-{native,long}-1797688189.jsonl`，逐案比對 D114 的 `{native,long}-1797682754.jsonl`。CLI 紀錄在 `.local/d117/cli-1797688237/`。常規 Rust 測試 254 項通過、66 項略過，Python 65 項通過。Clippy 既有 [batch.rs](../../crates/runtime/src/graph/batch.rs#L171) 警告與本實驗無關。

## 留給下一位

先用 `--device metal --stream --reuse-prefix` 對照相同參數的完整預填，關掉選項即可回到原路徑。未改預設，也未與 D115、D116 的核心合用。不同機型、其他語料和原速交付仍需獨立驗證。測原速時將上述 `--trial sweep` 換成 `--trial paced`，各次使用新檔名，分開交給 [D114 分析工具](../../tools/reference/blackbear_profile.py)核對，不能混用兩種設定。

P4 先固定 D115 的混講末包，沿用 FP32 全量預填。分開量測 logits 回讀、CPU 選字、命令提交與等待。若原型把選字移進 GPU，逐步核對有效詞表範圍、同分取最小 ID、EOS、重複截斷和長度上限，再與原版交錯測速。不要把 GPU 執行同主機等待重複計入節省量。
