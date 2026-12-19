# 2026-12-19．I13 BlackBear-ASR 即時字幕的解碼與積壓

[R06、R09](../requirements.md) · [S06](../spec.md#s06-blackbear-完整版) · [S09](../spec.md#s09-實驗報告) · [I09、I13](../implementation.md) · [V06、V09](../validation.md) · [D114](../decisions.md)

## 對照與目的

[D17](../history/recognition.md#d17) 的原速回放有 605 / 840 次暫定字幕落後超過 640 ms。[首頁的 2.34×](../benchmarks.md)只比較 2.68 秒示範的常駐運算時間，不含音訊到達與跨錄音等待。這一輪要判斷舊現象能否重現、時間花在哪裡，以及前一段錄音尚未完成會如何影響下一段字幕。

驗收先比對每個事件的暫定與已確認文字雜湊、音訊列數、解碼步數、TensorOps 派送次數和每段最後的參考雜湊。每次解碼的預填與逐 token 計數器須加回原有總數。兩個相反次序皆支持的趨勢才用來決定下次實驗，不用不同日期的差距宣稱加速。

## 實作與選擇

從 `1c6f33a` 未修改的 release 範例先跑原速基準。診斷變更限於下列工作。

- [BlackBear Session](../../crates/runtime/src/blackbear/mod.rs) 可用 `set_profiling(true)` 啟用，每次只保留最近事件的 [EventProfile](../../crates/runtime/src/blackbear/profile.rs)。呼叫端每次最多送一個 640 ms 區塊，在下一次送件及結尾前讀取 `last_profile()`。預設關閉，沒有改變 Event JSON、解碼選字或工作區重設。
- [文字解碼](../../crates/runtime/src/blackbear/text.rs)在原有同步邊界讀取主機時鐘、位置和 Metal 累計值。預填輸入含指令、聲學向量與文字前綴，首組分數已能選出第一個 ID。解碼 N 步含一次預填及 N−1 次單一 token 前向運算，EOS 也算一步。首 ID 時間從解碼器重設算到第一次選字，不能當作使用者看到第一個非空字幕的時間。
- [回放範例](../../crates/cli/examples/blackbear_stream.rs)維持一個工作者、同款模型、兩個語言工作階段。每段開始都重設解碼狀態。原本的 `paced` 四輪共用時鐘，每輪把首段往後移七筆。新增 `paired` 每輪都重新起算，依序連續、隔離、隔離、連續。第一對從原順序開始，第二對移七筆。連續組以錄音總長決定下一段起點，隔離組在前段結束後才開始下一段，段內均維持原速。末包剛好滿 640 ms 時，暫定字幕和最後重解碼同時到期，分開計時。
- [分析工具](../../tools/reference/blackbear_profile.py)只印彙總。每次的交付延遲為完成減應到，處理時間為完成減開始，開始前等待包含排隊與喚醒。前一事件完成晚於本次應到的差額可證明有多少等待來自積壓。用原時間戳推算隔離結果時，保留每筆處理時間及扣除前一事件占用後的剩餘等待，只在錄音邊界將累積等待歸零。這項推算假設改變送件間隔後每次執行成本不變。P95 取排序後第 `ceil(0.95 × N)` 筆。
- Metal 的 `wait_ms` 從提交計到主機等到完成，包含 GPU 執行。不能把兩者相加。GPU 起訖時間也無法分辨獨占運算、資源競爭或降頻。所有正式計時都不新增 GPU 同步。

## 重跑方式

在專案根目錄使用 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依[模型手冊](../blackbear.md)準備 FP32 快照 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`。上游程式 `504dd66659859d184ad48d6aa502c74898298830`。強制 Metal 4 TensorOps，不允許 CPU 回退。暫定與最後輸出上限分別為 160、448 步，無熱詞。模型每個程序載入一次，啟動另記，不做額外暖機，包含第一段。

使用 D17 本機的 30 段語音，16 kHz、單聲道 PCM16，每輪 144.91 秒。其餘 10 段辭典例句只用於早期文字驗證。參考 JSON 的 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。這批原始音訊和逐筆結果不隨專案發行。自備語料須另建 30 個案例的參考檔，根欄位含 `source`、`revision`、`max_new_tokens` 和 `cases`。每個案例對應同名 `.s16le`，指定 `language`、`samples`、`pcm_sha256` 和上游轉錄的 `text_sha256`。案例名稱以兩位數結尾，限 ASCII 字母、數字和連字號。更換語料須重建整組基準。

```sh
cargo build --release --locked --offline --example blackbear_stream
speech=.local/ice-speech
out=.local/d114
mkdir -p "$out"
blackbear_run() {
  target/release/examples/blackbear_stream --model .local/blackbear-full-fb9e3fb \
    --audio "$speech/audio-check" --reference "$speech/reference.json" --tensor-ops "$@"
}
blackbear_run --trial paced --output "$out/baseline.jsonl"
blackbear_run --trial paired --profile --output "$out/paired.jsonl"
python3 -B tools/reference/blackbear_profile.py --reference "$speech/reference.json" \
  "$speech/paced.jsonl" "$out/baseline.jsonl" "$out/paired.jsonl"
```

範例只建立新檔。重跑請換空目錄。沒有 D17 的舊紀錄時，從分析命令省略 `"$speech/paced.jsonl"`。當次基準在加入診斷前執行，後續重跑可以用同一版範例關閉分段計時取得基準。

### 競爭對照

同一段 3.48 秒錄音不等待音訊到達，沿用 `compare` 的七輪增量與重算交替。單程序前測和後測各一次，中間同時啟動兩個獨立程序。先核對四份紀錄的所有事件，再只取增量暫定字幕，且兩個程序的同位置事件都必須完整落在兩者推論區間的交集內。單程序對照也只保留這些位置。程序間以系統時鐘對齊起點，程序內耗時取單調時鐘。這個交集只證明兩程序的工作期間重疊。

```sh
blackbear_compare() {
  blackbear_run --trial compare --profile --output "$out/$1.jsonl"
}
blackbear_compare solo-before
blackbear_compare pair-a & a=$!
blackbear_compare pair-b & b=$!
wait "$a"
wait "$b"
blackbear_compare solo-after
python3 -B tools/reference/blackbear_profile.py --concurrent --reference "$speech/reference.json" \
  "$out/solo-before.jsonl" "$out/pair-a.jsonl" "$out/pair-b.jsonl" "$out/solo-after.jsonl"
```

## 實測結果

### 原速回放

兩次的音訊、輸出與工作量逐事件相符。每輪 210 次暫定字幕、30 次結尾，分別選字 1,592 和 417 步。每個事件各觀察到聲學 45 次、解碼 210 次 TensorOps 派送。表中的單次處理從開始服務算起，交付從音訊應到算起，單位為 ms。640 ms 是下一個字幕更新間距，檔尾也列出同一時間界線供比較。

| 紀錄 | 事件 | 處理 P95 | 交付 P95 | 處理超過 640 ms | 交付超過 640 ms |
|---|---|---:|---:|---:|---:|
| D17 | 暫定 | 1,591.0 | 32,070.3 | 210 / 840 | 605 / 840 |
| 本次基準 | 暫定 | 262.3 | 264.1 | 0 / 840 | 0 / 840 |
| D17 | 結尾 | 2,850.5 | 33,490.5 | 37 / 120 | 89 / 120 |
| 本次基準 | 結尾 | 482.6 | 554.1 | 0 / 120 | 2 / 120 |

- D17 的 605 次遲到中，210 次本身就處理不完，其中 161 次單看解碼器 GPU 就超時。其餘 395 次只要加上前一事件尚未完成的時間就會超時。若固定每次處理成本、只切斷跨錄音積壓，推算有 239 次仍遲到，其中 29 次來自同段內的積壓。366 次差額是舊紀錄的推算，沒有變更服務行為。
- 每次開始處理時計算後方已到期的事件，包含結尾。D17 峰值 63 筆，本次 1 筆。本次兩次較慢的結尾來自同一段錄音，距上一次暫定字幕應到時間都只有 33 ms。開始前分別等了 199.7、196.9 ms，處理又花了 449.7、451.8 ms，合計 649.4、648.7 ms。
- 暫定字幕的解碼器 GPU 累計時間，D17 依輪為 43.70、89.27、74.09、95.25 秒，本次為 19.64、20.12、20.63、20.45 秒。各取只做一次預填就停止的 128 次事件，GPU P95 分別是 197.6 與 33.4 ms。舊紀錄的慢速現象在沒有後續 token 時也看得到。兩次缺少共同的硬體頻率、溫度、系統負載及原始二進位檔對照，不能把差異歸給某次修改。
- 本次啟動的權重驗證、建模、工作階段建立分別為 4,515.8、669.2、18.1 ms，程序 `ri_lifetime_max_phys_footprint` 峰值 7,000.45 MiB。共用服務與麥克風沒有參與這次量測。

### 逐步計時與時鐘對照

四輪共 840 次暫定與 120 次結尾。所有已確認、暫定和結尾文字雜湊、解碼步數、聲學列數與兩端派送次數均和基準相符。含 D17 舊檔，分析工具共核對三份各 960 個事件。分段計時的程序峰值為 6,998.90 MiB。

| 次序 | 時鐘 | 暫定交付 P95 | 結尾交付 P95 | 暫定逾時 | 結尾超過 640 ms |
|---|---|---:|---:|---:|---:|
| 1 | 連續 | 255.9 ms | 567.8 ms | 0 / 210 | 0 / 30 |
| 2 | 隔離 | 275.7 ms | 581.3 ms | 0 / 210 | 1 / 30 |
| 3 | 隔離 | 274.0 ms | 543.3 ms | 0 / 210 | 1 / 30 |
| 4 | 連續 | 264.8 ms | 578.8 ms | 0 / 210 | 0 / 30 |

兩種時鐘都沒有重現 D17 的跨錄音積壓。隔離組兩次較慢的結尾仍是 33 ms 末包，交付耗時 685.7、650.4 ms。這組對照無法證明隔離時鐘能改善字幕。兩種送件間距也會改變裝置閒置時間。

下表把四輪的主機時間按實際呼叫加總。其餘時間包含建構輸入、選字、字串處理與量測邊界。首 ID 已含預填。GPU 計時和主機等待不另加進總計。

| 處理階段 | 暫定 840 次 | 占比 | 結尾 120 次 | 占比 |
|---|---:|---:|---:|---:|
| 聲學前端、編碼與投影 | 32.823 s | 26.6% | 3.827 s | 15.2% |
| 預填 | 28.367 s | 23.0% | 3.876 s | 15.4% |
| 後續單一 token 前向運算 | 60.994 s | 49.4% | 17.249 s | 68.3% |
| 其餘時間 | 1.288 s | 1.0% | 0.291 s | 1.2% |
| 實際總處理時間 | 123.472 s | 100% | 25.243 s | 100% |

- 暫定字幕有 5,528 次單一 token 前向運算。連續與隔離兩組的單步中位數分別是 10.85、11.03 ms，P95 是 11.80、11.99 ms。解碼器首 ID 中位數分別是 31.28、31.88 ms。
- 每種時鐘各自按處理時間取最慢的 5% 暫定字幕，每組 21 筆，單一 token 前向運算合計占這些事件的 73.6%、70.7%。同樣取最慢的結尾，每組僅 3 筆，分別為 84.4%、84.5%。
- 暫定的單步 GPU 累計 56.074 秒，占單步主機時間的 91.9%。結尾為 15.976 秒，占 92.6%。本次只量到每次前向運算的邊界，還不能把全部耗時歸到某個 Metal 核心。

### 同時執行兩個程序

四份連送紀錄各 14 次請求，輸出與工作量一致。兩個程序的推論區間重疊 9.387 秒，四組各保留 32 個相同位置的增量暫定字幕，共 113 個解碼步驟。下表後三欄均為這些事件的累計時間。

| 條件 | 單次處理 P95 | 總處理 | 解碼器 GPU | 解碼器主機等待 |
|---|---:|---:|---:|---:|
| 單程序前測 | 101.1 ms | 2,395.3 ms | 1,586.9 ms | 1,619.2 ms |
| 同時執行 A | 130.4 ms | 3,239.8 ms | 2,053.6 ms | 2,101.8 ms |
| 同時執行 B | 149.7 ms | 3,340.4 ms | 2,101.0 ms | 2,152.0 ms |
| 單程序後測 | 102.2 ms | 2,404.8 ms | 1,590.3 ms | 1,621.2 ms |

相對單程序前後測平均，A、B 的解碼 GPU 累計時間增加 29.3%、32.3%。主機等待扣除 GPU 區間後的差額由約 31–32 ms 增加至 48–51 ms。這組差異主要出現在 GPU 起訖區間內。只測一次雙程序重疊，沒有重現 D17 相同幅度的波動，也無法確認當時是否有其他推論在跑。回放途中 `pmset -g therm` 未列出警告，沒有逐時脈或功耗追蹤。

## 驗證與限制

```sh
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" cargo test --release --locked --offline \
  -p openformosa-rs-runtime --lib blackbear::tests::full_parity -- --ignored --exact --nocapture
cargo clippy --release --locked --offline -p openformosa-rs-runtime -p openformosa-rs --all-targets
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

回放、分項、競爭與彙總資料留在 `.local/d114/`。完整一致性測試另需 [capture_blackbear.py](../../tools/reference/capture_blackbear.py) 的正式權重參考資料，結果寫入該本機資料夾。

| 項目 | 結果 |
|---|---|
| V06 正式權重 | CPU、一般 Metal、Metal 4 各 9 案例 × 3 模式，81 組通過。三個後端的長音檔結果均通過。另核對預設不追蹤、啟用後輸出一致、重設及空音訊不殘留追蹤。 |
| V09 計時檢核 | 舊檔、基準與分段回放逐事件核對通過，競爭組四份工作量與輸出相符。 |
| 回歸 | Rust 預設功能全工作區 250 項通過、49 項忽略，另單獨執行上述正式權重測試。Python 49 項通過，含 8 項[分析測試](../../tools/test_blackbear_profile.py)。 |
| 發行 | rustfmt、文件對照、178 個 Cargo 套件授權、360 個公開檔案與 38 項排除規則通過。 |
| Clippy | 一般檢查完成。加上 `-- -D warnings` 時，[既有批次解碼](../../crates/runtime/src/graph/batch.rs#L171)的 `chunks_exact_to_as_chunks` 警告會使檢查失敗，這次未修改該路徑。 |

## 留給下一位

先固定 33 ms 末包案例，保存最後一次暫定和結尾的兩份追蹤，分開比對 14 步與 35 步。對 1 列輸入，先按 [派送條件](../../crates/runtime/src/ops/metal.rs#L421)確認哪些投影進入 [gemv](../../crates/runtime/src/ops/barbet.metal#L26)，再用獨立的計數器實驗拆出投影、注意力、Mamba 和詞表輸出的時間。若改善落在相同設定的重測波動內，保留原實作。

仍需在另一個時間或機型重跑，若再次出現 D17 的大幅波動，同步記錄 GPU 頻率、負載與溫度。只有確認共同前綴、聲學向量和遞迴狀態一致，才評估跨事件重用。不得直接沿用含舊音訊的整段 KV 或 Mamba 狀態。本輪未改推論預設值。
