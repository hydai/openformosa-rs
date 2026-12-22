# 2026-12-18．I16 共用模型與 Barbet 批次解碼

## 對照與目的

[R12](../requirements.md) · [S12](../spec.md#s12-共用推論) · [I16](../implementation.md) · [V12](../validation.md#v12-共用推論) · [D112](../decisions.md)

從 `8fd4d11` 開始。[I15](2026-12-18-native-mcp.md) 的兩個 stdio 程序會各自載入模型。這次要驗證多個 Agent 只載入一份權重時，能否在同一台 Mac 同時處理請求，並量測排程對延遲和吞吐量的影響。先比對輸出，再讀效能數字。

## 實作與選擇

解碼器與 CPU、Metal 逐步比對見 `a0b3acb`。服務、快取、排程和橋接測試見 `47cadee`。

- [服務與橋接](../../crates/mcp/src/daemon.rs)用 Unix socket 傳遞相同的 MCP 訊息。每條連線建立一份 rmcp 服務，各有請求 ID、取消和結束流程。啟動時先綁定位址，避免重複啟動時先分配第二份權重。只清除自己綁定的 socket。父目錄權限、兩端使用者 ID 和共同的讀檔範圍見[使用手冊](../mcp.md#多個-agent-共用模型)。不同帳號與遠端連線不在範圍內。
- [模型管理器](../../crates/mcp/src/manager.rs)讓每個模型的執行緒負責建立、使用與銷毀原生物件。新模型逐一載入，既有工作可繼續執行。先檢查並讀取輸入，再決定是否回收舊模型。以工作結束通知保護尚有請求的模型，包含已排入工作執行緒的請求。載入和共用目錄的輸入準備可能暫時延後新工作的派送。
- [Barbet 排程](../../crates/mcp/src/batching.rs)逐筆處理提示詞。[解碼器](../../crates/runtime/src/graph/batch.rs)保留各筆的 KV、旋轉位置、卷積與 SSM 狀態，合併當步的矩陣投影和輸出層。[Metal 核心](../../crates/runtime/src/ops/barbet.metal)重用一列權重處理 2 至 4 筆，[CPU 路徑](../../crates/runtime/src/ops/cpu.rs)用矩陣乘法。只剩一筆時走原本的單列解碼。結束、取消或補位不繼承上一筆的狀態。
- 要關閉批次可切回 `--batch-mode serial`。只想逐款推論可設 `--parallelism 1`。要完全回到 I15 的部署方式，去掉 `--listen` 和新增參數，讓各 Agent 使用獨立 stdio 設定。

## 重跑與結果

Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、OpenCV 5.1.0。從專案根目錄執行，先依[來源清單](../sources.md)與[模型手冊](../mcp.md)準備固定權重和轉檔。輸入音訊、圖片和兩款輸出 WAV 使用[花蓮示範](2026-12-17-demos.md)，SHA-256 見[發行檢查](../../tools/check_release.py)。所有服務端實驗指定 `--device metal`，每次推論皆檢查實際後端。Python 僅驅動 MCP 和計時。

```sh
cargo fetch --locked --offline
cargo fmt --all -- --check
cargo clippy --release --locked --offline -p openformosa-mcp --all-features --all-targets --no-deps -- -D warnings
cargo test --release --locked --offline --workspace --all-targets
cargo test --release --locked --offline --workspace --all-targets --all-features
cargo test --release --locked --offline -p openformosa-rs-runtime --lib packed_decode -- --ignored --nocapture --test-threads=1
cargo test --release --locked --offline -p openformosa-rs-runtime --lib sessions -- --ignored --nocapture --test-threads=1
cargo test --release --locked --offline -p openformosa-mcp --features ocr -- --include-ignored --nocapture --test-threads=1
cargo build --release --locked --offline -p openformosa-mcp --features ocr
mkdir -p .local/phase8
python3 -B tools/bench_shared.py --raw .local/phase8/replay.jsonl
python3 -B tools/check_plan.py
python3 -B -m unittest discover -s tools
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

[實驗腳本](../../tools/bench_shared.py)用獨立 `connect` 程序、MCP `2025-11-25` 初始化、同一工作區的執行檔與示範輸入。可用 `--case` 單獨重跑下列案例。`--raw` 僅建立新檔，重跑請換檔名。原始資料在本機 `.local/phase8/verified.jsonl`，另以 `idle.jsonl` 重跑更新後的 `lifecycle`、`overlap.jsonl` 補測六款並行。原始時間與本機路徑不隨原始碼散布。

### 共用與記憶體

以 `ps -o rss=` 讀取服務程序的 KiB，再換算成 MiB。每款單獨啟動，分別在交握後與一次推論完成後取樣。`footprint` 的數字包含程序本身，未量測載入或推論期間的峰值。RSS 可能重複計入共享頁，也無法代表所有 Metal 配置或整機記憶體壓力。

| 模型 | 單獨預載 MiB | 推論後 MiB | 預留 MiB |
|---|---:|---:|---:|
| Flash | 248.8 | 250.2 | 768 |
| Barbet | 7,241.8 | 7,243.8 | 9,216 |
| BlackBear | 10,154.3 | 10,157.0 | 11,264 |
| SikaDeer | 8,179.9 | 8,184.3 | 9,216 |
| V1 | 7,741.0 | 7,836.3 | 9,216 |
| V2 | 6,869.3 | 6,914.5 | 10,240 |

四個獨立 stdio 服務同時冷啟 Barbet，共載入四次，程序 RSS 合計 28,982.2 MiB。四個橋接程序同時對尚未載入 Barbet 的服務送出相同請求，只有一筆未命中，服務記錄一次成功載入。服務 RSS 7,244.3 MiB，四個橋接程序合計 60.5 MiB，總計 7,304.8 MiB。兩組共八筆續寫均與八個 token 的示範相同。這項比較只適用於程序 RSS 加總。

六款預載時自動預算 54,209 MiB，預留 49,920 MiB。服務交握後 RSS 37,636.8 MiB，兩輪推論後 37,753.4 MiB。預留量用於啟動和派送判斷，不會限制系統配置器，也不會隨其他程序的記憶體壓力即時調整。

#### 四個用戶端讀同一張花蓮海報

2026-12-19 在 Apple M5 Max（128 GiB、Metal）補測 V12，使用 openformosa-rs `1c6f33a` 和 [SikaDeer](../sources.md) `e6c04dc`。四個 MCP 測試用戶端各讀一次[花蓮海報](../demos/hualien.png)，兩種設定各跑一輪，均未預載模型。八次都讀出「花蓮海線小旅行」、「集合時間 上午九點」、「集合地點 花蓮車站」三行。

| 啟動方式 | SikaDeer 載入次數 | 服務 RSS 合計 | 四個 `connect` 的 RSS 合計 | 服務與橋接程序的 RSS 加總 |
|---|---:|---:|---:|---:|
| 四個獨立 stdio 服務 | 4 | 32,751.23 MiB | 無橋接程序 | 32.0 GiB |
| 一個共用服務 | 1 | 8,200.88 MiB | 60.36 MiB | 8.1 GiB |

重跑時依上方命令建置含 OCR 的服務，指定 `--models-dir .local --models sikadeer --device metal`，用 `--input-dir` 指向放有 `hualien.png` 的專用目錄。第一輪讓四個用戶端各啟動一個服務，結束後關閉服務。第二輪依[共用模式](../mcp.md#多個-agent-共用模型)改成一個服務加四個橋接程序，省略 `--preload`。

每輪用[測試用戶端](../../tools/bench_shared.py)先送完四筆 `ocr_image` 請求，參數都是 `{"filename":"hualien.png"}`。收齊回覆後用 `ps -o rss=` 取樣服務與橋接程序，總和除以 1,048,576 將 KiB 換成 GiB。透過 `list_models` 核對各服務的 `cache.loads`。

兩輪都完成了四次 OCR。RSS 可能重複計入共享頁，無法由此推算整台 Mac 省下多少實體記憶體。`--case sharing` 測的是上方的 Barbet 續寫，換算後約為 28.3 GiB 與 7.1 GiB。

### 延遲和吞吐量

每組先預載、交握、每個 client 暖機一筆。計時範圍由 client 送出請求至讀完回應，包含 stdio 橋接、排隊、提示詞處理與解碼。每個設定正序和反序各跑一次，分開啟動服務。每輪 24 筆，表中每列 48 筆。吞吐量用總完成筆數除以兩輪時間和，每輪從第一筆送出量到最後一筆回來。P50、P95 將兩輪單筆延遲合併排序，取向上取整的百分位次序。對照相同的 client 與呼叫順序逐筆核對輸出文字 SHA-256，所有 240 筆皆符合各自的基準。

**四個 Agent 續寫同一款 Barbet**。每個 client 各送六次，前一筆收到結果就送下一筆。四個提示詞分別是「搭上開往花蓮的火車，窗外的」、「早安，」、「台北的天氣」及「Traveling by train」。新 token 上限依 client 和輪次在 12、6、9、4 之間輪換。批次最多四筆，首批等候上限 2 ms。

| `text` 排程 | 筆／秒 | 相對逐筆 | P50 ms | P95 ms | 中途補入 |
|---|---:|---:|---:|---:|---:|
| 逐筆 `serial` | 10.886 | 1.00× | 366.96 | 474.48 | 0 |
| 固定成員 `dynamic` | 17.901 | 1.64× | 168.05 | 312.95 | 0 |
| 連續補位 `continuous` | 20.266 | 1.86× | 188.18 | 299.27 | 40 |

兩款批次排程的最大寬度都是 4。將每筆參與合併解碼的步數加總，固定成員為 288，連續補位為 316。同一步可能含多筆，這項計數與服務的 `packed_steps` 不同。這組負載下連續補位的吞吐量最高，P95 比逐筆低 36.9%，固定成員的 P50 則較短。樣本只有兩輪短提示詞，保留逐筆預設。

**Flash 和 Barbet 各一個 Agent**。每輪同步送出 12 對請求，一對完成才開始下一對。Flash 使用 V2 示範 WAV，Barbet 續寫第一個提示詞，最多八個新 token。

| `mixed` 並行上限 | 筆／秒 | 整體 P95 ms | Flash P50 / P95 ms | Barbet P50 / P95 ms |
|---|---:|---:|---:|---:|
| 1 | 17.447 | 115.02 | 6.84 / 115.30 | 108.95 / 114.98 |
| 2 | 18.215 | 111.17 | 13.46 / 20.93 | 109.45 / 112.07 |

總吞吐量增加 4.4%。逐筆時若 Flash 排在 Barbet 之後，需等候整段續寫。允許兩款同時工作後，Flash 的尾端延遲明顯縮短，P50 卻變長。兩款共用相同 GPU，這組數據不能用來預測六款同時工作的加速比。

### 功能驗收

| 案例 | 預期 | 實際 | 判定 | 證據 |
|---|---|---|---|---|
| V12 共用 | 同一服務只載入一份 | 四個冷請求共載入一次，三筆命中 | 通過 | `sharing` |
| V12 六款常駐 | 預載後交叉呼叫兩輪 | 六個 client 每次同送兩筆，第二輪各換一款。六次載入，12 筆都命中，文字逐字一致，兩款 WAV 的 SHA-256 符合示範，V2 回報 AudioSeal | 通過 | `six` |
| V12 六款並行 | 六款各有一筆工作且結果各自正確 | 設 `--parallelism 6`，先啟動兩款語音合成，再送四款請求。第七條連線觀察到 `in_flight=6`，共六次載入，六筆結果符合示範 | 通過 | `overlap` |
| V12 預算與回收 | 不正確的輸入不驅逐模型，按最近使用時間回收 | 設 9,984 MiB，Flash、Barbet、Flash 後傳入不存在的圖檔，載入次數仍為 2。送有效圖片才卸載 Barbet。Flash 仍命中，總載入 3 次 | 通過 | `lifecycle` |
| V12 閒置與拒絕 | 預載全數就緒後才算閒置，超預算直接拒絕 | 1 秒期限下兩款預載均先可見，後來全部回收，再用 Flash 觸發第三次載入。另設 767 MiB 時拒絕 Flash，零次載入 | 通過 | `lifecycle` |
| V12 取消 | 同 ID 跨連線不互相取消 | 兩個 Barbet 請求實際合併後取消其中一筆，另一筆完成 32 token 對照。限一款常駐時 Flash 等兩筆都離開才載入，原連線仍可用 | 通過 | `isolation` |
| V12 壓力 | 排隊達上限時明確回報並可恢復 | 一筆逐筆續寫執行中，四筆等待，第六筆回報忙碌。取消排隊的一筆，其餘正確，原連線可再命中 | 通過 | `pressure` |
| V12 解碼 | 不同位置和請求替換仍與單筆相符 | CPU 和 Metal 各通過一組逐 token 測試，實際涵蓋 1 至 4 列、順序變換、無效位置、容量限制、超過 256 token 的提示詞中途補位 | 通過 | [解碼測試](../../crates/runtime/src/graph/batch.rs) |
| V11、V12 回歸 | 獨立模式繼續運作，路徑、預載及連線權限受控 | CPU 和 Metal 原有 session 測試 2 項通過，MCP 含實機 9 項通過，工作區預設 249 通過、49 略過，完整功能 259 通過、58 略過 | 通過 | [整合測試](../../crates/mcp/tests/stdio.rs)與上方命令 |

`in_flight` 表示已派送且尚未完成的工作。六款並行測試每款各一筆，能確認服務同時持有並處理六個請求，沒有量測 GPU kernel 的實際重疊程度。

### 實驗中發現的問題

1. Metal 首輪在 Mamba 的 `dt` 複製遇到派送寬度斷言。這列只有 24 個值，複製核心不需 SIMD 歸約，改為只派送 24 個執行緒後重新比對。
2. 初版以固定 50 ms 等待取消，可能還在處理提示詞，觀察到最大寬度 1。現在等服務回報完成第一步多人解碼再取消，該輪共觀察到兩個合併步驟。
3. 初版要求 Mach 回傳整份 Rust 結構的長度，導致預算使用退回值 49,152 MiB。改成清零緩衝並驗證所讀欄位的長度。初版 Barbet、BlackBear、SikaDeer 預留分別為 6,144、7,168、6,144 MiB，單款 RSS 均高於初估，已增至上表數值並重測。另讓各款預載的閒置期限從全部就緒起算。
4. 發行清單先加入工作紀錄時，檔案還未寫入，發行測試指出缺檔。補上本紀錄後，42 份文件的對照與連結、41 項 Python 測試、178 個 Cargo 套件授權與 353 個公開檔案檢查均通過。

## 留給下一位

I16 的單機驗證完成。小記憶體機型、不同 Metal 世代、長時間壓力與混合長提示詞尚未量測。下一次先在目標 Mac 以 `--case footprint` 檢查單款需求，再以 `--case text` 及長提示詞變體量測首 token 等待、尾端延遲與記憶體峰值。若快取預算不夠，先降低預載組合。保留本機原始紀錄並更新 [I16](../implementation.md)，完成跨裝置和負載驗收後再評估預設值。
