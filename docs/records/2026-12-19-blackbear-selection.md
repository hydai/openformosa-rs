# 2026-12-19．I13 BlackBear 每步選字要等多久

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D118](../decisions.md)

## 對照與目的

從 `73a5877` 加上 [D117](2026-12-19-blackbear-prefix.md)（整理為 `fd446f7`）接續。這輪關閉重用、INT8、K/V 預取和 Split-K，固定使用完整 FP32 模型。[D115](2026-12-19-blackbear-stages.md) 的混講錄音最後只剩 33 ms，仍要產生一次暫定字幕和一份整段結尾。兩次各預填 148、128 列，再分別執行 13、34 次單列解碼。

每步選字前，主機會等候一個 Metal 命令緩衝區完成，再把 114,944 個分數複製到 Rust，檢查數值並找出下一個 ID。先量哪些時間可以省，再分別試 GPU 選字、提前編碼下一步，以及兩項合用。

**決定保留測試原型。** 兩項合用能縮短 GPU 執行以外的時間。以整次解碼驗收，TensorOps 首輪通過、複測未通過，一般 Metal 剛好相反。這一輪沒有新增公開開關，也沒有改變 CLI、MCP 的解碼策略。

## 單步成本

[診斷程式](../../crates/runtime/src/blackbear/selection_bench.rs)先用一般增量串流取得音訊向量、提示與已確認文字。暖機後八輪交替暫定與結尾次序，兩次各量到 16 筆預填及 376 個單列步驟。從進入共用解碼圖量到主機選出 ID，包括檢查所有分數。組合提示、工作區重設、停止判斷及轉回文字在此段計時之外。首次量測在拆出命令編碼函式前，複測在拆出後。兩份都保留，不能由差值推斷重構的成本。

| TensorOps | 單列中位數／P95 | 預填中位數／P95 | 單列 GPU 占比 | 單列回讀、檢查與選字合計 |
|---|---:|---:|---:|---:|
| 首次 | 10.985／11.285 ms | 34.843／37.908 ms | 94.27% | 1.76% |
| 複測 | 14.003／18.243 ms | 62.848／434.503 ms | 95.44% | 1.43% |

下表為單列步驟。每欄中位數獨立計算，占比以各項耗時總和除以同趟 376 步主機總時間。P95 取由小到大第 ⌈0.95 × 筆數⌉ 筆。

| 不重疊區間 | 首次中位數 | 首次占比 | 複測中位數 | 複測占比 |
|---|---:|---:|---:|---:|
| 主機編碼命令 | 0.1220 ms | 1.28% | 0.1566 ms | 1.10% |
| 呼叫提交到 GPU 開始 | 0.1907 ms | 1.81% | 0.1974 ms | 1.36% |
| GPU 執行 | 10.3599 ms | 94.27% | 13.3048 ms | 95.44% |
| GPU 結束到等待返回 | 0.0962 ms | 0.86% | 0.0932 ms | 0.64% |
| 從共用緩衝區複製分數 | 0.0188 ms | 0.15% | 0.0110 ms | 0.10% |
| 有限值檢查 | 0.0468 ms | 0.44% | 0.0404 ms | 0.30% |
| CPU 選字 | 0.1180 ms | 1.17% | 0.1467 ms | 1.03% |
| 其他主機工作與計時 | 0.0025 ms | 0.03% | 0.0037 ms | 0.03% |

`wait_ms` 從提交前量到等待返回，首次占 96.94%，複測占 97.45%。這段包含 GPU 執行。單看 `commit()` 呼叫中位數為 0.0029、0.0049 ms，也可能和 GPU 重疊。兩項都不再加進上表。複測有一筆預填的 GPU 時間達 432.96 ms，保留此筆。沒有同步量頻率、溫度或全機 GPU 負載，無法判定波動成因。

## 實作與選擇

- [共用解碼圖](../../crates/runtime/src/graph.rs)分開主機輸入、命令編碼、提交及回讀。一般路徑照原順序執行。[文字解碼](../../crates/runtime/src/blackbear/text.rs)讓正式路徑和實驗共用同分處理、EOS 及重複截斷。
- [Metal 選字](../../crates/runtime/src/ops/selection.metal)先讓每個 SIMD 群組處理 128 個分數，再合併 898 筆候選。全部 114,944 項都要是有限值，只有最前面 114,822 項可以勝出。同分保留最小 ID。選出的 ID 可用 FP32 精確表示，寫回下一步的 ID 緩衝區。無效值用 −1 回報。主機每步從共用緩衝區複製 4 位元組，原本為 459,776 位元組。這是複製長度，無法據此推算硬體記憶體流量。
- [提前編碼](../../crates/runtime/src/graph/selection.rs)趁目前的 GPU 命令執行時，在主機綁定下一步的管線、緩衝區與位置參數。此時不能寫入下一個 ID 或旋轉位置向量。[提交函式](../../crates/runtime/src/ops/selection.rs)在正常或錯誤路徑都等待當前命令完成。每步仍須讀取 ID 並由主機檢查停止條件。到達已知長度上限就不再編碼。提早停止則丟棄尚未提交的命令。
- 實驗限單次預填能容納的 2–256 列。測試版以原有投影工作區存放中間候選。不預測下一個字，也沒有同時執行兩步的推論。未處理跨批預填、批次續寫或跨串流的排程。

## 固定輸入交錯測速

每次先用普通 FP32 模型擷取同一組輸入和預期結果。控制組與候選共用一份測試圖和命令提交函式。控制組同步編碼、回讀全詞表並由 CPU 選字。四種設定各預跑 1 步、3 步及正常上限，檢查首組有效詞表分數位元與逐步 ID。GPU 選字的預跑會另讀整份分數、在 CPU 重選。計時輪關掉這次額外回讀，仍比對所有生成 ID、步數和文字。

每個後端各用兩個獨立程序。每個程序測四輪，輪換三個候選的順序。每一組跑 A1、B1、B2、A2，A 是控制組，B 是候選。每次先暫定再結尾，計時含組合提示、重設、預填、逐步解碼、停止判斷與文字還原，排除聲學編碼和事後驗證。每個程序共 96 筆事件。

[分析工具](../../tools/reference/blackbear_selection.py)按事件分開計算。下表均為 ms，正序／反序節省取 A1 − B1、A2 − B2 各四個差值的中位數。括號內是同一組四輪 |A1 − A2| 的中位數。負值代表變慢。兩方向都要嚴格超過各自事件的波動，暫定和結尾都符合才算通過當次初篩。

| 後端與程序 | 候選 | 暫定節省（波動） | 結尾節省（波動） | 判定 |
|---|---|---:|---:|---|
| TensorOps 首輪 | GPU 選字 | 0.53／1.63（0.82） | 4.49／6.97（2.04） | 未通過 |
| TensorOps 首輪 | 提前編碼 | 0.62／2.56（1.61） | 4.48／6.40（2.58） | 未通過 |
| TensorOps 首輪 | 合用 | 3.73／3.60（1.52） | 8.65／8.72（2.37） | 通過 |
| TensorOps 複測 | GPU 選字 | 2.45／2.73（6.38） | 9.37／0.83（23.87） | 未通過 |
| TensorOps 複測 | 提前編碼 | 8.26／−5.30（8.09） | 17.92／−4.19（19.77） | 未通過 |
| TensorOps 複測 | 合用 | 7.55／−4.72（8.20） | 11.53／1.06（13.59） | 未通過 |
| 一般 Metal 首輪 | GPU 選字 | −0.88／−24.89（24.08） | −45.06／−20.48（33.54） | 未通過 |
| 一般 Metal 首輪 | 提前編碼 | 2.14／9.28（24.36） | −54.59／13.14（18.32） | 未通過 |
| 一般 Metal 首輪 | 合用 | −5.22／28.36（31.79） | −25.50／−14.32（46.66） | 未通過 |
| 一般 Metal 複測 | GPU 選字 | −9.12／−9.68（6.11） | 2.49／−2.78（31.59） | 未通過 |
| 一般 Metal 複測 | 提前編碼 | 1.31／7.04（27.21） | 18.65／3.50（20.78） | 未通過 |
| 一般 Metal 複測 | 合用 | 23.87／15.71（9.27） | 25.03／22.17（8.35） | 通過 |

下表只列合用兩項優化的結果，單位為 ms。每格為各自八筆中位數。從每一筆總耗時扣除不重疊的 GPU 執行時間，可觀察其餘時間的變化。這個差額包含等待 GPU 開始、完成後返回及主機操作。已經與 GPU 重疊的命令編碼不會再算一次。

| 後端與程序 | 暫定總時間 | 暫定扣除 GPU | 結尾總時間 | 結尾扣除 GPU |
|---|---:|---:|---:|---:|
| TensorOps 首輪 | 180.15 → 176.16 | 8.77 → 4.73 | 402.99 → 393.46 | 20.31 → 10.08 |
| TensorOps 複測 | 207.72 → 211.24 | 9.80 → 5.02 | 460.03 → 456.25 | 22.68 → 11.43 |
| 一般 Metal 首輪 | 342.64 → 344.48 | 11.59 → 5.81 | 643.94 → 645.31 | 28.81 → 12.61 |
| 一般 Metal 複測 | 266.14 → 244.30 | 11.87 → 4.77 | 517.62 → 494.13 | 27.64 → 11.00 |

以 TensorOps 複測的暫定為例，扣除 GPU 後省了約 4.8 ms，整次解碼中位數卻多了約 3.5 ms。保留這組診斷值，仍以總時間判斷。

## 重跑方式

從專案根目錄執行。實測為 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依[完整版手冊](../blackbear.md)準備 FP32 模型 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。沿用 [D115 的錄音與雜湊](2026-12-19-blackbear-stages.md#重跑方式)。`.local/ice-speech/reference.json` 的 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。模型在 `.local/blackbear-full-fb9e3fb/`。每段錄音按清單核對樣本數與 SHA-256。混講案例 `mixed-03` 有 13 個 640 ms 完整包和 528 個尾端樣本。國語、臺語和混講共 30 段 16 kHz 單聲道 PCM16，合計 144.91 秒，無熱詞。

```sh
(
  set -e
  for test in host_costs tensor_ops metal host_costs tensor_ops metal corpus_tensor_ops corpus_metal; do
    cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
      "blackbear::decode_bench::selection_bench::$test" -- --ignored --exact --nocapture
  done
)
python3 -B tools/reference/blackbear_selection.py .local/d118/host-*.jsonl .local/d118/screen-*.jsonl
```

每次計時建立新檔。首輪、複測檔名中的時間戳依序為 `host` 的 1797688765351、1797689067265，`screen-m4` 的 1797688920362、1797689133772，以及 `screen-metal` 的 1797689005263、1797689183545。重跑兩次 `host_costs` 都會使用目前的解碼圖。語料核對只輸出計數。音訊、模型及原始計時資料留在本機。

```sh
cargo test --release --locked --offline -p openformosa-rs-runtime --lib -- \
  --ignored --exact --nocapture --test-threads=1 ops::metal::selection::scores \
  blackbear::decode_bench::prefix_bench::checkpoint_state graph::batch::tests::metal_packed_decode \
  bluemagpie_v2::tests::mixed_prefixes
cargo build --release --locked --offline --example blackbear_stream --bin openformosa-rs
(
  set -e
  dir=".local/d118/cli-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  set -- blackbear --model .local/blackbear-full-fb9e3fb \
    --input docs/demos/bluemagpie-v2.wav --device metal --stream
  target/release/openformosa-rs "$@" > "$dir/control"
  target/release/openformosa-rs "$@" --reuse-prefix > "$dir/prefix"
  target/release/openformosa-rs "$@" --tensor-ops > "$dir/m4"
  target/release/openformosa-rs "$@" --tensor-ops --reuse-prefix > "$dir/m4-prefix"
  for setting in prefix m4 m4-prefix; do cmp "$dir/control" "$dir/$setting"; done
  wc -l "$dir/control"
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

另兩款共用解碼圖的實機測試需要 `.local/barbet-sft-75c13b1` 與 `.local/barbet-sft-25f6d3f`。本次 CLI 結果在 `.local/d118/cli-1797689488/`，另以 `cmp` 對照 D117 的 `.local/d117/cli-1797688237/control`。

## 驗收與限制

| 案例 | 預期 | 實測 | 判定 |
|---|---|---|---|
| V06 選字邊界 | 同分取最小有效 ID，非有限值報錯 | 跨群組同分、正負零、補齊高分、EOS、首尾及補齊項 NaN 和正負無限值、提前準備失敗後等候完成，均符合預期 | 通過 |
| V06 停止與步數 | 無額外提交，保留原停止行為 | 1、3 步與正常上限逐步相符。另以合成 ID 驗證重複週期 1、2、3、4、64 及 EOS | 通過 |
| V06 語料 | 每步 ID、首組有效分數位元、暫定、已確認及最後文字一致 | 兩個後端各 30 段、210 次暫定、30 次結尾、2,009 步。合用組各丟棄 240 個未提交命令，實際提交各 2,009 次 | 通過 |
| V09 固定解碼 | 兩種事件、兩方向均超過控制組波動，獨立複測仍成立 | 兩個後端都沒有任何方案能在兩個程序持續達標 | 未通過 |
| 共用圖回歸 | 既有實機結果不變 | D117 每個後端各 46 個狀態、Barbet 混合批次、BlueMagpie V2 前綴及 CLI 四組五筆字幕通過 | 通過 |

語料檢查由一般增量串流擷取每次實際預填輸入，再用另一份圖從頭推論。在 GPU 選字以外，每步保留 CPU 比對，核對生成序列並重建累積字幕，結尾對照上游文字雜湊。此測試同時持有兩份圖，僅驗證正確性。沒有量測此原型的 30 段完整串流速度或原速交付，也未驗證其他機型。

常規 Rust 測試 255 項通過、72 項略過。Python 69 項通過，含 [4 項分析測試](../../tools/test_blackbear_selection.py)。Clippy 仍有 [batch.rs 既有警告](../../crates/runtime/src/graph/batch.rs#L171)。

## 留給下一位

先照 [D116](2026-12-19-blackbear-quant.md#重跑方式) 和 [D117](2026-12-19-blackbear-prefix.md#完整串流) 的回放方式，把 `--trial sweep` 換為 `--trial paced`。先單獨比較每組 32 個權重的 INT8 和 FP32，再測前綴重用。分開交給 [D114 工具](../../tools/reference/blackbear_profile.py)核對字幕、步數、640 ms 逾時次數、交付 P95 和結尾等待。若重啟 D118，先在 GPU 負載可記錄的環境重做兩個程序的固定對照。總耗時過關後再接入完整串流驗收。
