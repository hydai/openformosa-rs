# 2026-12-19．I13 BlackBear 逐步解碼的 MLP 權重量化

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D116](../decisions.md)

## 對照與目的

從 `fbc1411` 接續 [D115](2026-12-19-blackbear-stages.md)。在 Apple M5 Max、128 GiB、macOS 26.7.3 上，MLP 投影占逐 token GPU 派送時間的 45.3%–47.8%。把同一份 FP32 輸入共用給多個輸出欄，速度沒有穩定改善。這輪要測的是減少每步讀取的權重能省多少時間，並查明換成壓縮權重後會在哪一筆字幕選到不同的字。

預填保留原本的矩陣運算，另建單步解碼用的權重。這個設計可以隔離量化與預填的影響，代價是增加常駐記憶體。所有數據來自同一台 Mac。未量測硬體快取命中率、實際記憶體頻寬或耗電量。

## 實作與選擇

- [圖上的權重](../../crates/runtime/src/graph.rs)逐層取得 gate、up 與 down 三個投影，確認 87 個不同的緩衝區各有 1,536 × 5,120 個 FP32 值。原始矩陣共 2,736,783,360 位元組。
- [Metal 打包與點積](../../crates/runtime/src/ops/mlp_int8.metal)以連續 128 或 32 個值為一組，儲存一個 FP32 尺度與有號整數。每次載入模型只打包一次，不寫回模型目錄。正負權重共用最大絕對值，用最接近的整數編碼，平手往遠離零的方向取整。全零組保留零值。
- [派送](../../crates/runtime/src/ops/metal.rs)以單一 ID 的 `Embed` 識別解碼，只有本次命令內的 MLP 單列投影讀取 INT8。即使用單列嵌入完成預填，也不會切換精度。每個 SIMD lane 讀四個碼，還原成 FP32 做原來的點積及歸約。保留 FP32 激活值、快取和選字。沒有沿用上一筆字幕的狀態。
- [測試](../../crates/runtime/src/blackbear/quant_bench.rs)以同一份常駐圖輪流派送原版和候選。核對每步替換 87 次，對照組沒有自動選到其他核心。固定案例比較首組分數的位元、每步 ID、步數及最後文字。整批逐次核對首組分數雜湊、ID 雜湊、音訊列數、暫定和已確認文字。首組分數由預填產生，相同也不能推論後續每一個 logit 都相同。
- [分析工具](../../tools/reference/blackbear_quant.py)保留不一致事件。在固定案例只要一筆生成 ID、文字或步數不同，就不列該案例的等效速度。30 段語音以每段交替先後檢查品質，通過後另以無額外計時的 [release 回放](../../crates/cli/examples/blackbear_stream.rs)量完整串流。
- 公開選項只提供每組 32 個值的 INT8。Rust 入口為 [Model::metal_int8](../../crates/runtime/src/blackbear/mod.rs)，[CLI](../../crates/cli/src/blackbear.rs) 需 `--device metal --int8-mlp`。與 `--split-k` 和 `--prefetch-kv` 互斥。使用 `Timing` 結構常值的呼叫端要補入 `int8_mlp_calls` 或使用預設值。此欄跳過序列化，另在回放記錄中列出。省略選項可回到原路徑。

## 固定案例與品質

沿用 D115 混講樣本的 33 ms 末包。分別重播最後的暫定字幕和結尾。暫定預填後有 13 步，結尾預填後有 34 步。各暖機一次後，以原版、候選、候選、原版為一輪，共四輪。表中是整次解碼主機時間中位數，含預填和文字選擇，不含聲學編碼。節省量為原版減候選，按方向各取四個差值的中位數。波動為每輪兩次原版時間絕對差的中位數。

| INT8 組大小 | 事件 | FP32 → INT8 | 正序 / 反序節省 | 原版波動 | 單步 GPU 加總中位數 |
|---|---|---|---|---|---|
| 128 | 暫定 | 180.85 → 135.23 ms | 43.60 / 46.62 ms | 1.12 ms | 136.51 → 89.86 ms |
| 128 | 結尾 | 406.34 → 283.66 ms | 123.55 / 122.93 ms | 1.84 ms | 355.06 → 232.91 ms |
| 32 | 暫定 | 180.95 → 137.07 ms | 42.91 / 44.04 ms | 0.78 ms | 135.83 → 91.76 ms |
| 32 | 結尾 | 405.12 → 290.10 ms | 114.87 / 115.52 ms | 0.64 ms | 352.40 → 237.84 ms |

兩種 INT8 在這兩個事件都通過。但把測試擴大到 30 段 240 次更新後，每組 128 個值的版本有三筆 ID 不同。從 0 起算，`mixed-01` 第 15 筆的最終文字和步數改變，`mixed-03` 第 6 筆的暫定字幕改變，`zh-09` 第 3 筆的步數改變但顯示文字相同。總步數由 2,009 變成 2,008。只看固定事件或只驗最終文字都會漏掉差異。

每組 32 個值的版本在這 240 次事件沒有差異。這一點只對這批輸入成立，其他音訊、提示、機型仍可能改變選字。

加入 INT4 對照後獨立重跑 INT8 每組 32 個值。240 次輸出與 ID 仍完全相符。這次固定暫定案例的中位數為 215.09 → 200.68 ms，兩方向省 11.63、15.77 ms，均小於原版波動 16.18 ms。結尾 472.56 → 401.09 ms，兩方向省 84.79、60.60 ms，高於波動 29.36 ms。這輪固定測試整體未達標。保留為選用功能，不保證單次暫定字幕一定較快。

## 轉換與記憶體

| 組大小 | 額外權重與尺度 | 打包主機耗時 | 其中 GPU 時間 | 額外展開實驗 |
|---|---:|---:|---:|---:|
| INT8 × 128 | 705,576,960 B | 44.82 ms | 6.82 ms | 3.39 ms |
| INT8 × 32 | 769,720,320 B | 47.77 ms | 9.80 ms | 3.64 ms |

打包時間自配置緩衝區開始，到同批 87 個轉換派送完成。前後實測程序實體記憶體差分別為 672.91、734.06 MiB。展開實驗把 87 個矩陣依序還原至同一塊 FP32 暫存，暖機一輪後取五輪 GPU 時間中位數。它包含寫回完整矩陣的成本。正式核心只展開當下使用的四個值，不能用表中數據直接推算核心內的解量化時間。

## 30 段完整串流對照

使用 `--trial sweep`。每組依序原版 A1、每組 32 值的 INT8 B1、同設定 B2、原版 A2，各自建立一個新程序，按相同順序送完 30 段共 144.91 秒的錄音。每個程序只載入一次，計入第一筆推論，關閉原速等待和分段計時。總處理時間為事件開始到完成的加總，含聲學編碼和解碼，排除讀檔、建模與寫紀錄。P95 各取 210 次暫定的第 200 筆及 30 次結尾的第 29 筆。這次量的是連送時的運算成本，沒有測原速交付延遲。

| 設定 | 次序 | 總處理時間 | 暫定 P95 | 結尾 P95 | 啟動 | 實體記憶體峰值 |
|---|---|---:|---:|---:|---:|---:|
| TensorOps | A1 | 31.188 s | 226.4 ms | 455.7 ms | 2.454 s | 6,992.9 MiB |
| TensorOps | B1 | 25.142 s | 173.4 ms | 335.8 ms | 2.548 s | 7,726.0 MiB |
| TensorOps | B2 | 25.185 s | 170.7 ms | 335.0 ms | 2.455 s | 7,725.7 MiB |
| TensorOps | A2 | 34.076 s | 245.7 ms | 484.7 ms | 2.498 s | 6,991.7 MiB |
| 一般 Metal | A1 | 46.213 s | 320.6 ms | 605.5 ms | 2.459 s | 6,991.2 MiB |
| 一般 Metal | B1 | 38.634 s | 258.7 ms | 486.0 ms | 2.471 s | 7,724.1 MiB |
| 一般 Metal | B2 | 38.180 s | 267.9 ms | 448.7 ms | 2.420 s | 7,724.9 MiB |
| 一般 Metal | A2 | 46.254 s | 324.6 ms | 644.2 ms | 2.428 s | 6,989.6 MiB |

啟動為快照驗證、建模及建立工作階段的總時間，含候選的量化成本。沒有清除系統檔案快取。峰值取 macOS 的 `ri_lifetime_max_phys_footprint`，不同於前述只在打包前後取樣的差額。

| 後端 | A1−B1 | A2−B2 | 原版重跑差 | 兩個方向勝出 |
|---|---:|---:|---:|---|
| TensorOps | 6.046 s，19.38% | 8.891 s，26.09% | 2.888 s | 各 30/30 段 |
| 一般 Metal | 7.580 s，16.40% | 8.074 s，17.46% | 0.040 s | 各 30/30 段 |

首輪八次皆與 D114 四輪原速基準的音訊列數、解碼步數、已確認和暫定文字相同，30 段最終文字逐一符合上游。每次 240 個事件、2,009 步，扣除預填後有 1,769 個單步。每次候選共 153,903 次 INT8 投影，原版為零。未選用 K/V 預取、Split-K 或 CPU 回退。

| 語料，每組 10 段 | 單步數 | TensorOps 正序 / 反序節省 | 一般 Metal 正序 / 反序節省 |
|---|---:|---:|---:|
| 混講 | 1,536 | 21.92% / 28.00% | 19.27% / 20.26% |
| 臺語 | 69 | 8.26% / 17.35% | 5.52% / 8.07% |
| 國語 | 164 | 12.92% / 21.72% | 9.83% / 10.08% |

混講占 86.8% 單步，分組用來辨認工作量差異，不能推論語言本身的影響。另有 32 個事件在預填後就結束，沒有用到新核心。這些事件在 TensorOps 反序也有 11.78% 的時間差。該次聲學 GPU 合計從原版的 5.932 秒降至 5.133 秒，雖然聲學程式相同。兩方向都超過原版波動，但不能把較大的差距全部歸因於量化。

### TensorOps 獨立複測

沿用上述語料、順序與計時範圍，另跑一輪 TensorOps。四趟的字幕和步數都符合 D114，每趟 INT8 仍有 153,903 次替換。原始紀錄為 `.local/d116/confirm-{a1,b1,b2,a2}.jsonl`。

| 次序 | 總處理時間 | 暫定 P95 | 結尾 P95 | 聲學 GPU 合計 | 解碼 GPU 合計 |
|---|---:|---:|---:|---:|---:|
| A1 | 31.730 s | 236.3 ms | 471.4 ms | 5.177 s | 24.748 s |
| B1 | 27.142 s | 183.0 ms | 346.0 ms | 5.333 s | 19.050 s |
| B2 | 32.347 s | 248.3 ms | 501.5 ms | 5.925 s | 20.374 s |
| A2 | 40.293 s | 330.6 ms | 565.8 ms | 7.319 s | 29.855 s |

正序 13/30 段較快，總計省 4.588 秒（14.46%）。混講省 5.113 秒，臺語與國語分別多花 0.235、0.290 秒。反序 30/30 段較快，總計省 7.946 秒（19.72%）。兩個差值都小於 FP32 重跑差 8.563 秒，這輪未通過速度門檻。兩次 FP32 的聲學與解碼時間都變長，尚未確認原因。首輪的百分比不能當成穩定增益。

## INT4 的取捨

INT8 每組 32 個值通過初篩後，以[測試專用的 INT4](../../crates/runtime/src/ops/mlp_int4.metal)保留一樣的分組，每組用一個 FP32 尺度，整數範圍 −7 至 7，兩個碼共用一個位元組。需要額外 427,622,400 B，實測程序多用 407.81 MiB。打包耗時 48.58 ms，其中 GPU 9.16 ms，單獨展開中位數 3.24 ms。

固定暫定案例的兩個方向各省 37.97 和 15.19 ms，原版波動已有 30.18 ms。結尾的 35 步雖然長度相同，生成 ID 和文字已經改變，故不列節省量。完整語料 30 段有 12 段出現差異，240 個事件有 38 筆至少一個核對欄位不同，其中 29 筆暫定字幕、5 段最終文字有變，總步數由 2,009 變成 2,045。先前確認的文字一旦改變，就可能改變下一次暫定的文字前綴。觀察到的 10 次首組分數差異全部緊接在已確認文字不同的事件之後。INT4 未通過，僅保留測試。

## 重跑方式

使用 Rust 1.100.1、Python 3.15.3。從專案根目錄依[完整版手冊](../blackbear.md)準備授權快照 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。沿用 [D115 資料與雜湊](2026-12-19-blackbear-stages.md#重跑方式)。30 段為 16 kHz 單聲道 PCM16，暫定上限 160 步，結尾 448 步，未給熱詞。錄音、權重、正式驗證參考與原始報告都在忽略目錄，未隨原始碼發行。合成矩陣測試只需 Metal 4，不需模型。

```sh
cargo build --release --locked --offline --example blackbear_stream --bin openformosa-rs
cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  ops::metal::mlp_int8::packed_gemv_matches_expanded_weights -- --ignored --exact --nocapture
cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::quant_bench:: -- --ignored --test-threads=1 --nocapture
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" \
  cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  blackbear::tests::int8_mlp_parity -- --ignored --exact --nocapture
```

上述診斷完成只表示資料收齊。以執行時顯示的報告檔名替換下列參數，查看最外層的 `passed` 與 `corpus.differences`。早期兩份 INT8 報告尚未把格式寫入檔名。

```sh
python3 -B tools/reference/blackbear_quant.py .local/d116/mlp-128-1797685168604.jsonl
python3 -B tools/reference/blackbear_quant.py .local/d116/mlp-32-1797685239797.jsonl
python3 -B tools/reference/blackbear_quant.py .local/d116/mlp-Int4-32-1797685847436.jsonl
python3 -B tools/reference/blackbear_quant.py .local/d116/mlp-Int8-32-1797685935160.jsonl
```

正式串流使用下列指令，序列執行，避免同時執行其他測速。若缺 D114 四輪原速基準，可以省略 `--baseline` 和路徑，只做組內核對。原始報告在 `.local/d116/`，前綴為 `m4` 和 `metal`。

```sh
(
  set -e
  dir=".local/d116/recheck-$(date +%s)"
  mkdir -p "$dir"
  for backend in m4 metal; do
    for run in a1 b1 b2 a2; do
      set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
        --reference .local/ice-speech/reference.json --trial sweep
      if [ "$backend" = m4 ]; then set -- "$@" --tensor-ops; fi
      case "$run" in b*) set -- "$@" --int8-mlp ;; esac
      target/release/examples/blackbear_stream "$@" --output "$dir/$backend-$run.jsonl"
    done
    python3 -B tools/reference/blackbear_stages.py --int8-mlp \
      --baseline .local/d114/baseline.jsonl "$dir/$backend-a1.jsonl" "$dir/$backend-b1.jsonl" \
      "$dir/$backend-b2.jsonl" "$dir/$backend-a2.jsonl"
  done
)
```

### CLI 與回歸檢查

```sh
(
  set -e
  dir=".local/d116/cli-$(date +%s)"
  mkdir -p "$dir"
  set -- blackbear --model .local/blackbear-full-fb9e3fb \
    --input docs/demos/bluemagpie-v2.wav --device metal --stream
  target/release/openformosa-rs "$@" > "$dir/control"
  target/release/openformosa-rs "$@" --int8-mlp > "$dir/int8"
  target/release/openformosa-rs "$@" --tensor-ops > "$dir/m4"
  target/release/openformosa-rs "$@" --tensor-ops --int8-mlp > "$dir/m4-int8"
  for setting in int8 m4 m4-int8; do cmp "$dir/control" "$dir/$setting"; done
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

## 驗收

| 案例 | 預期 | 結果 | 判定 |
|---|---|---|---|
| V06 合成矩陣 | 處理零值、極值、正負半整數、尺度邊界與輸出位移 | 兩種 MLP 輸入寬度和三種格式的還原值都符合純量參考，融合與先展開再點積的結果相同 | 通過 |
| V06 正式整合 | 國語、臺語、混講、熱詞、提示詞、靜音、邊界與長音檔均符合上游 | 一般 Metal 與 TensorOps 各驗 9 案 × 整段、增量、重算。54 組與 2 組長檔通過。214 次事件對上 FP32 步數與字幕，共 135,720 次 INT8 派送 | 通過 |
| V06 示範音訊 | 開關與 TensorOps 四種組合保留輸出 | 四次各 4 筆暫定、1 筆結尾，JSONL 逐行相同 | 通過 |
| V09 選字與速度 | 保留生成 ID 和字幕，兩個次序均超過原版重跑差 | INT8 每組 32 個值在固定初測與首輪連送達標。獨立複測的暫定案例與 TensorOps 連送均未通過速度門檻。其他兩個候選輸出不同 | 限手動選用 |

正式整合的兩階段紀錄為 `.local/d116/release32-1797685365124.jsonl` 與 `.local/ice-release-v2/int8-mlp-{native,long}-1797686263.jsonl`。後者對照 D114 的 `{native,long}-1797682754.jsonl`。正式路徑另核對每個事件的實際派送數與數值誤差上限。常規工作區 252 項通過、59 項略過。Python 59 項通過。Clippy 剩下 [batch.rs 的既有警告](../../crates/runtime/src/graph/batch.rs#L171)。測試建置特有的展開函式已隔離，另外建置並執行一般 release，確認不會依賴測試核心。

## 留給下一位

先保留預設的 FP32 和完整字幕頻率。重跑原速時用 `--trial paced` 取代 `--trial sweep`，兩組分開交給 [D114 工具](../../tools/reference/blackbear_profile.py)。使用不同的檔名，先比對事件與輸出，再看 640 ms 期限、交付 P95 和最後事件的等待。還需要其他機型、更多音訊和提示詞的證據。P3 先比對相鄰兩次字幕的指令、聲學嵌入和回答前綴，逐筆量出完全相同的範圍。未確認前維持解碼器重設。P4 再單獨處理非同步選字。
