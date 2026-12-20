# 2026-12-19．I13 BlackBear 單步 GPU 分析與 K/V 預取

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D115](../decisions.md)

## 對照與目的

從 `346779e` 接續 [D114](2026-12-19-blackbear-profile.md)。上一輪最慢的 5% 暫定字幕，有七成以上的處理時間用在預填之後的逐步解碼。先確認單步哪一段值得改，再測實際串流是否受益。使用同一台 Apple M5 Max、128 GiB、macOS 26.7.3，Rust 1.100.1，Python 3.15.3。測試期間沒有同時啟動第二組模型測速。

## 實作與選擇

1. [解碼實驗](../../crates/runtime/src/blackbear/decode_bench.rs)使用 D114 的 FP32 快照與 33 ms 末包案例。輸入及參考檔由 SHA-256 固定。先跑原版，擷取最後暫定和結尾的音訊向量、文字前綴、參考分數與 ID。每次重設工作階段，讓模型自行生成。第一組分數逐位元比對，生成 ID、步數及文字逐筆核對。暫定與結尾分別預填一次，再跑 13 和 34 次單一 token 前向運算。
2. [測試用 Metal 後端](../../crates/runtime/src/ops/decode_probe.rs)只包裝解碼器，共用一份常駐權重。預填用原版。只有定位算子時才用 [Metal 時間戳](../../crates/runtime/src/ops/counters.rs)分開記錄每次派送，並以形狀識別投影。原先預估 466 次，首次檢核失敗。核對 [第 0、3、28 層的狀態複製](../../crates/runtime/src/graph.rs#L240)後，改驗 19 類共 469 次。該次未完成的檔案排除。一般建置沿用原來的 260 個 Flow 計數器位置，測試版容納 512 個。
3. 測速關閉計數器。[單列投影](../../crates/runtime/src/ops/decode_probe.metal)每個 SIMD 群組處理 1、2、4 個輸出欄，每欄維持原來的 FP32 點積與歸約順序。另一組測 [K/V 預取](../../crates/runtime/src/ops/kv_prefetch.metal)，先算 4、8、16 個位置的獨立分數，再依原順序逐筆更新線上 softmax。尾端不足整組按原方法處理。這兩組測試彼此獨立。
4. 選出每組八個位置的實作，加入 [Metal 派送](../../crates/runtime/src/ops/metal.rs)、[BlackBear Rust API](../../crates/runtime/src/blackbear/mod.rs) 及 [CLI](../../crates/cli/src/blackbear.rs)。僅 `Model::metal_prefetch` 建置額外的 Metal 管線，編譯失敗直接回報。一般 Barbet、MCP、OCR、語音合成、CPU 和原版 BlackBear 都不會選到。保留原有 KV 配置，沒有跨音訊事件重用。Rust 的 `Timing` 新增 `prefetch_calls`，逐欄建構者須補值或使用 `..Default::default()`。此欄位略過序列化，只有回放範例另行寫入，CLI 的 JSONL 格式不變。

## 算子計時

四輪正反序，共 52 次暫定與 136 次結尾單步。以各類派送的 GPU 時間總和除以全部派送時間，未計入派送之間的空檔。分段會改變命令編碼方式，單步 GPU 中位數由原路徑的 10.73 ms 變為 12.86 ms，以下占比僅供定位。

| 運算 | 每步平均 | 占派送時間 |
|---|---:|---:|
| MLP 的 gate、up、down 投影 | 5.485 ms | 47.82% |
| 注意力的 Q、K、V、輸出投影 | 1.569 ms | 13.68% |
| Mamba 輸入與輸出投影 | 0.963 ms | 8.40% |
| 詞表輸出 | 1.266 ms | 11.03% |
| 注意力與旋轉位置編碼 | 1.320 ms | 11.51% |
| Mamba 卷積與狀態更新 | 0.098 ms | 0.86% |
| 正規化、殘差、嵌入、複製與 SwiGLU | 0.769 ms | 6.71% |

前四項共 218 次 GEMV，約占 80.9%。按矩陣尺寸計算，每步涵蓋 4,474,257,408 位元組的 FP32 投影權重，其中 2,736,783,360 位元組屬於 MLP。這是邏輯資料量，沒有量到快取命中或實際記憶體頻寬。

## 候選初篩

每組先依序暖機，再跑八輪。原版包住三種候選，隔輪反轉中間三種的順序。每種事件與方向各四個配對。下表單位為 ms，正數代表整次解碼主機時間縮短。先逐輪以兩次原版的平均減去候選，再取中位數。波動為各輪兩次原版絕對差的中位數。同方向的改善須超過波動，兩種事件和兩個方向都要通過。

| 實驗 | 暫定正序 | 暫定反序 | 結尾正序 | 結尾反序 |
|---|---:|---:|---:|---:|
| GEMV 原版波動 | 2.77 | 0.73 | 6.78 | 2.22 |
| 1 欄特化 | −1.51 | −2.10 | −7.36 | −0.95 |
| 共用輸入算 2 欄 | −5.98 | −5.89 | −22.90 | −20.32 |
| 共用輸入算 4 欄 | −3.19 | −6.80 | −17.55 | −21.65 |
| 注意力原版波動 | 0.96 | 0.64 | 0.45 | 1.64 |
| 預取 4 筆 | 9.81 | 9.13 | 23.10 | 22.03 |
| 預取 8 筆 | 10.86 | 9.66 | 24.72 | 23.17 |
| 預取 16 筆 | 9.07 | 7.88 | 22.50 | 18.41 |
| 注意力獨立重跑的原版波動 | 0.71 | 1.50 | 2.71 | 7.17 |
| 獨立重跑預取 8 筆 | 10.45 | 11.00 | 24.59 | 27.10 |

GEMV 三個候選皆未採用，僅保留在測試建置。預取八筆在兩輪的四個欄位都最快。獨立重跑的原版解碼中位數約 181–182 ms 及 404–408 ms。這兩個事件來自同一段錄音，須再驗證包含其他步驟的總處理時間。

分開加總每次解碼的單一 token GPU 時間，預取八筆在初篩四欄各省 10.95、9.98、24.27、23.48 ms，重跑各省 10.15、10.18、24.64、23.74 ms。此處未加上預填或 CPU 選字。

### 整合後複驗

初篩在加入正式路徑前完成。整合時發現，只憑管線表中有無 `ahead_8` 來啟用預取，會讓一次載入所有候選的測試也自動選用它。改為由模型建構時明確指定，並在每次實驗強制檢查沒有自動啟用預取或 Split-K。正式串流每個程序只建置指定版本，另核對實際的派送數。

再次跑 188 個單步，GEMV 占 78.73%，MLP 占 45.28%。原版與計數器組的單步 GPU 中位數為 11.33 和 13.13 ms。這輪機器波動較大，按相同門檻獨立解讀。

| 整合後的解碼時間節省量，ms | 暫定正序 | 暫定反序 | 結尾正序 | 結尾反序 |
|---|---:|---:|---:|---:|
| GEMV 原版波動 | 11.89 | 10.12 | 21.29 | 7.85 |
| 1 欄特化 | 8.22 | 0.85 | 20.22 | 5.72 |
| 共用輸入算 2 欄 | 8.77 | 2.04 | 26.03 | 8.34 |
| 共用輸入算 4 欄 | 11.09 | −2.25 | 30.16 | 20.17 |
| 注意力原版波動 | 1.80 | 1.95 | 9.86 | 19.53 |
| 預取 4 筆 | 17.12 | 8.28 | 46.14 | −3.96 |
| 預取 8 筆 | 17.40 | 26.15 | 30.14 | 32.27 |
| 預取 16 筆 | 9.02 | 17.38 | 16.10 | 28.73 |

GEMV 在兩個暫定次序的改善都未超過波動。預取八筆的四個欄位都通過，逐 token GPU 合計分別省 17.79、21.22、29.46、31.74 ms。預取四筆在結尾正序節省最多，反序卻變慢。

## 完整串流

[串流回放](../../crates/cli/examples/blackbear_stream.rs)每次啟動載入一次模型，依檔名順序連送 30 段共 144.91 秒音訊，包含第一段。每組依序執行原版 A1、預取 B1、預取 B2、原版 A2。只比較同一組內的 A1−B1 與 A2−B2。兩者都須超過兩次原版的絕對差。[分析工具](../../tools/reference/blackbear_stages.py)加總 210 次暫定及 30 次結尾的主機處理時間，含聲學和解碼，排除模型載入、檔案讀取和事件記錄。沒有等待音訊到達，這裡不能推論原速交付延遲或逾時改善。

| 設定 | A1 / B1 / B2 / A2 總秒數 | 原版波動 | 正序節省、勝出段數 | 反序節省、勝出段數 | 兩方向達標 |
|---|---|---:|---|---|---|
| TensorOps 初測 | 31.323 / 30.578 / 30.404 / 34.528 | 3.204 s | 2.38%，18/30 | 11.94%，30/30 | 否 |
| 一般 Metal 初測 | 42.863 / 40.450 / 40.944 / 41.311 | 1.551 s | 5.63%，24/30 | 0.89%，7/30 | 否 |
| TensorOps 再測 | 33.918 / 32.160 / 32.764 / 34.732 | 0.815 s | 5.18%，17/30 | 5.67%，30/30 | 是 |
| TensorOps 整合後 | 31.433 / 30.538 / 33.370 / 37.830 | 6.398 s | 2.84%，23/30 | 11.79%，29/30 | 否 |
| 一般 Metal 整合後 | 45.543 / 43.863 / 43.468 / 49.061 | 3.518 s | 3.69%，25/30 | 11.40%，25/30 | 否 |

同一順序的各次處理時間 P95，單位 ms。每次的暫定與結尾各自排序，取第 200 和第 29 筆。

| 設定 | 暫定 A1 / B1 / B2 / A2 | 結尾 A1 / B1 / B2 / A2 |
|---|---|---|
| TensorOps 初測 | 227.9 / 220.0 / 218.4 / 254.5 | 453.2 / 428.3 / 427.0 / 516.3 |
| 一般 Metal 初測 | 300.8 / 266.8 / 269.7 / 282.8 | 574.9 / 514.1 / 534.8 / 554.6 |
| TensorOps 再測 | 250.6 / 236.0 / 235.5 / 249.8 | 519.1 / 441.2 / 440.7 / 521.7 |
| TensorOps 整合後 | 233.3 / 220.7 / 243.5 / 287.9 | 470.3 / 430.4 / 451.5 / 556.6 |
| 一般 Metal 整合後 | 314.4 / 304.9 / 293.3 / 365.1 | 596.2 / 543.2 / 526.1 / 641.8 |

五組共 20 次，逐一核對 D114 四輪原速基準。每次均有 240 個事件、2,009 步，暫定、確認及最終文字雜湊與音訊列數相符。扣掉 240 次預填後有 1,769 次單步，每次各有 22 層注意力。原版預取派送為 0，候選為 38,918。TensorOps 組每次的聲學及解碼 TensorOps 派送分別為 10,800 和 50,400，一般 Metal 兩者皆為 0。未回退 CPU。程序內的權重驗證、建模與建立工作階段合計 2.33–3.44 秒，未清空系統檔案快取。程序實體記憶體峰值為 6,990.6–6,995.9 MiB。

只有 TensorOps 再測的兩個方向都達標。整合後觀察到兩種干擾。

- TensorOps 的聲學 GPU 合計由 A1 的 5.158 秒增加至 A2 的 6.786 秒，兩次都用相同聲學程式。整體 11.79% 差距包含這個變動。
- 一般 Metal 反序中，原版 A2 主機耗時 49.061 秒，編碼與解碼的 GPU 合計 40.821 秒。候選 B2 主機耗時 43.468 秒，GPU 合計 41.073 秒。原版的命令編碼合計 1.857 秒，候選 0.591 秒。等待完成分別為 45.585 和 42.073 秒，包含 GPU 時間。這次主機較快時，GPU 合計反而略慢。缺少同時段其他工作與頻率的量測，保留兩次結果。

三組語音各 10 段，混講、臺語、國語的單步數分別為 1,536、69、164。混講占 86.8%，整合後 TensorOps 正序省下的 894 ms 有 843 ms 來自這組。一般 Metal 初測中，`nan-00`、`nan-02`、`nan-03`、`zh-05`、`zh-06`、`zh-07` 兩個方向都變慢。整合後則是 `nan-01` 和 `zh-04`。語料長度與解碼步數不同，不能歸因於語言本身。

## 重跑方式

從專案根目錄執行。依[完整版說明](../blackbear.md)準備授權的 FP32 快照 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce` 和 [D114](2026-12-19-blackbear-profile.md) 的本機資料。上游程式 `504dd66659859d184ad48d6aa502c74898298830`。暫定上限 160 步，結尾 448 步，沒有熱詞。語音參考檔 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`，`mixed-03.s16le` 為 `44e4d8ed9701c310416aed2a6694072d281146a1a08a3206bc68201617de17d0`。正式整合測試的參考檔 SHA-256 為 `51a779ed8f66652db7143f63a69d69104edfbd57397c4a540a6e101e6f92cdce`。權重、錄音、參考檔與原始數據均留在 `.local/`。沒有這批錄音時，固定解碼測試無法重跑，無權重的單元測試仍可執行。

先在支援 Metal 4 與分段時間戳的 Mac 逐項執行。解碼實驗把帶有時間的檔名印到畫面，重跑時請替換下列三個檔名。計數器需要 469 個派送的前後時間戳，缺少任何一個就不出報告。

```sh
cargo build --release --locked --offline --example blackbear_stream --bin openformosa-rs
cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  ops::metal::decode_probe::prefetch_matches_online_softmax -- --ignored --exact --nocapture
cargo test --release --locked --offline -p openformosa-rs-runtime --lib -- \
  --ignored --exact --test-threads=1 --nocapture blackbear::decode_bench::decoder_stages \
  blackbear::decode_bench::single_row blackbear::decode_bench::attention
python3 -B tools/reference/blackbear_stages.py .local/d115/decode-1797684118376.jsonl
python3 -B tools/reference/blackbear_stages.py .local/d115/gemv-1797684132046.jsonl
python3 -B tools/reference/blackbear_stages.py .local/d115/attn-1797684084262.jsonl
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" \
  cargo test --release --locked --offline -p openformosa-rs-runtime --lib \
  blackbear::tests::prefetch_parity -- --ignored --exact --nocapture
```

第一次計時與候選初篩原始紀錄分別為 `decode-1797683168317`、`gemv-1797683250860`、`attn-1797683344499` 和 `attn-1797683398437`，皆為同一目錄的 JSONL。完整串流的首三組檔名前綴為 `m4`、`metal`、`repeat`，整合後為 `final-m4` 與 `final-metal`。使用以下指令產生新組別，避免覆蓋前次數據。若沒有 D114 的四輪原速基準，可省略 `--baseline` 和其路徑，僅核對組內四次執行。

```sh
(
  set -e
  dir=".local/d115/recheck-$(date +%s)"
  mkdir -p "$dir"
  for backend in m4 metal; do
    for run in a1 b1 b2 a2; do
      set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
        --reference .local/ice-speech/reference.json --trial sweep
      if [ "$backend" = m4 ]; then set -- "$@" --tensor-ops; fi
      case "$run" in b*) set -- "$@" --prefetch-kv ;; esac
      target/release/examples/blackbear_stream "$@" --output "$dir/$backend-$run.jsonl"
    done
    python3 -B tools/reference/blackbear_stages.py --baseline .local/d114/baseline.jsonl \
      "$dir/$backend-a1.jsonl" "$dir/$backend-b1.jsonl" \
      "$dir/$backend-b2.jsonl" "$dir/$backend-a2.jsonl"
  done
)
```

## 驗收

| 案例 | 預期 | 實際 | 判定 |
|---|---|---|---|
| V06 注意力數值 | 保留原始累加順序與尾端處理 | 一般 Metal 抽測 1 至 8,192 共 30 種長度，每次 2,048 個 FP32 值逐位元相同 | 通過 |
| V06 正式整合 | 國語、臺語、混講、提示、安靜及邊界案例與上游相符 | 兩種 Metal 設定 × 9 案 × 整段、增量、重算共 54 組，另有 2 組長音檔。最大絕對誤差 0.000563 以下，RMSE 低於 0.000015。214 次事件與原版的步數和字幕相符 | 通過 |
| V09 解碼初篩 | 同樣的 ID 和文字，正反次序都超過波動 | 三種 GEMV 均不符。預取八筆在初篩、重跑、整合後均達標 | 僅採用預取候選 |
| V09 連送實驗 | 兩個次序都勝過原版波動 | 5 組中的 1 組達標，其餘 4 組未達標，未驗證預取版原速交付 | 維持原預設 |
| V06 CLI 示範 | 開關與 TensorOps 四種組合輸出一致 | 隨附的 V2 語音各產生 4 筆暫定和 1 筆結尾，5 行 JSONL 完全一致 | 通過 |

正式整合紀錄在 `.local/ice-release-v2/prefetch-{native,long}-1797684405.jsonl`，對照 D114 的 `{native,long}-1797682754.jsonl`。一般工作區 252 項通過、54 項略過。上列五個需裝置或權重的測試另行通過。Python 53 項通過。Clippy 仍提示 [batch.rs 的既有切片寫法](../../crates/runtime/src/graph/batch.rs#L171)，未改動該處。

另以專案內的示範語音測試 CLI，核對每次 JSONL 輸出，以及常規的無權重檢查。

```sh
(
  set -e
  dir=".local/d115/cli-$(date +%s)"
  mkdir -p "$dir"
  set -- blackbear --model .local/blackbear-full-fb9e3fb \
    --input docs/demos/bluemagpie-v2.wav --device metal --stream
  target/release/openformosa-rs "$@" > "$dir/control"
  target/release/openformosa-rs "$@" --prefetch-kv > "$dir/prefetch"
  target/release/openformosa-rs "$@" --tensor-ops > "$dir/m4"
  target/release/openformosa-rs "$@" --tensor-ops --prefetch-kv > "$dir/m4-prefetch"
  for variant in prefetch m4 m4-prefetch; do cmp "$dir/control" "$dir/$variant"; done
)
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --check
```

## 留給下一位

保留 CLI 的實驗開關，移除 `--prefetch-kv` 即可回到原路徑。只有 M5 Max 的測量。變更預設值之前仍需原速回放、不同機型與更多次序對照。先將短句與長輸出分開，看每一類是否都能超過重跑波動。

下一個實驗從 MLP 投影開始。將預填與其他算子維持在 FP32，先以 `single_row` 的事件和對照順序測試僅在單一步驟讀取 INT8 權重。分開記錄轉換和解量化成本、實際常駐空間，以及生成 ID、字幕與分數的差異。若保留兩份權重，記憶體必須兩份都計。驗證後再決定是否測試 4 位元。跨事件重用狀態與非同步選字另案處理。
