# openformosa-rs 交接

2026-12-22。先讀[首頁](../README.md)、[實作表](implementation.md)和[授權索引](../THIRD_PARTY_NOTICES.md)。I00–I11 已完成，I12 已在 M5 Max 驗證 V2 整句效能，本輪只以這台 Mac 作決策。I13 已依 [Flash GPU 延遲診斷](records/2026-12-17-flash-gpu.md)完成[第一輪優化](records/2026-12-17-flash-optimizations.md)，更新 `asr` 預設值，並依 [OCR CPU 和語音合成 GPU 的分項診斷](records/2026-12-17-resident-gaps.md)完成[三項常駐優化](records/2026-12-17-resident-optimizations.md)。I14 以 [GitHub](https://github.com/hydai/openformosa-rs) 的 `main` 分支公開原始碼，Rust API 與完整 C ABI 尚未定版。

## 目前重點

[D134 長時間推論](records/2026-12-22-m5-soak.md)已在這台 M5 Max 依序完成四組實驗。單一用戶端與四個 Agent 混用各一小時，前後十分鐘的吞吐和 P95 變化均在門檻內。BlackBear 原速回放超過一小時，5,250 次暫定均在 640 ms 內，750 次結尾中有 15 次超過 640 ms，集中在同一段錄音。MCP 八小時常駐的 48 輪閒置回收、重載、取消及斷線恢復皆成功。四組的 Swap 取樣均為零。沒有遇到整機睡眠，依使用者決定保留喚醒未測。

建議先暫緩核心優化，維持正式預設。四條連線持續送件時，V2 的 P95 從單獨測量的 219 ms 增至 1,277 ms。若實際工作頻繁遇到這類等待，優先測排程和並行上限。下列 D114 至 D133 是先前的診斷與候選方案。

I13 的 [D114 完整版 BlackBear 字幕實驗](records/2026-12-19-blackbear-profile.md)已完成第一輪診斷。原速重跑四輪的 840 次暫定字幕沒有超過 640 ms，交付 P95 為 264.1 ms。D17 曾有 605 次逾時，當時的 395 次可歸因於前一筆尚未結束。兩次的字幕、步數和派送均相符，歷史 GPU 變慢的原因仍未確認。兩程序同時連送能造成部分減速。

[D115 單步計時與預取](records/2026-12-19-blackbear-stages.md)沿用 33 ms 末包。218 次單列投影占計時派送的 78.7%–80.9%，三款 FP32 投影核心都沒有勝出。注意力改為每組預讀八個位置後，固定解碼案例較快，30 段連送的改善有時小於原版重跑差。CLI 以 `--device metal --prefetch-kv` 選用，預設和 MCP 維持原設定。

[D116 單步 MLP 量化](records/2026-12-19-blackbear-quant.md)保留每組 32 個權重的 `--device metal --int8-mlp`，可加 `--tensor-ops`。FP32 預填保留原權重，多用約 734 MiB。30 段連送核對 240 次字幕和 2,009 步。首輪兩種 Metal 設定都達標，TensorOps 獨立複測省下的時間小於 FP32 重跑差 8.563 秒。另兩個候選讓最終文字改變，僅供實驗。預設值及 MCP 不變。

[D117 增量字幕的前綴重用](records/2026-12-19-blackbear-prefix.md)完成 P3。30 段資料的 210 次暫定中有 180 次能重用指令及舊聲學向量，少算 10,640／14,984 列。22 層 K/V 和 7 層 Mamba 的邊界狀態已逐位核對。結尾的指令從第二列就不同，一律完整重算。一般 Metal 連送省 8.12%／4.85%，TensorOps 的節省小於原版波動。僅以 `--device metal --stream --reuse-prefix` 手動選用，不與前述核心合併。

[D118 選字與等待](records/2026-12-19-blackbear-selection.md)完成 P4。兩次各 376 個單列步驟，GPU 執行占 94.27% 與 95.44%，回讀、有限值檢查及 CPU 選字合計占 1.76% 與 1.43%。GPU 選字合併提前編碼，在一般 Metal 和 TensorOps 上各核對 30 段、240 次更新、2,009 步。固定解碼的總時間沒有在同一後端連續兩次達標，原型只放在測試建置。

[D119 原速交付](records/2026-12-19-blackbear-paced.md)完成 M5 Max 的 TensorOps 對照。六趟各 30 段，所有字幕與步數均相符，1,260 筆暫定都在 640 ms 內。INT8 的暫定交付 P95 正反向各減少 52.56、45.54 ms，結尾減少 123.41、158.85 ms。程序峰值多 736–740 MiB。前綴重用兩趟都少算 10,640 列，反向暫定交付 P95 仍慢 4.50 ms。兩項維持手動選用。

[D120 一般 Metal 原速交付](records/2026-12-19-blackbear-metal-paced.md)使用同一份執行檔，六趟共 1,440 次輸出與 D114 相符。INT8 暫定交付 P95 下降 19.4%／22.1%，結尾下降 23.0%／26.0%，程序峰值多約 735 MiB。前綴重用的暫定交付下降 2.8%／6.4%，結尾未超過重跑波動。CLI 維持分開選用，MCP 不變。

[D121 TensorOps 延後保存](records/2026-12-19-blackbear-tile-prefix.md)已實測。滿 64 列才保存能從 210 次降至 98 次，保留 81 次能少算矩陣區塊的重用。與每次保存相比，暫定交付 P95 一趟慢 33.09 ms，另一趟快 16.59 ms，未達雙向改善門檻。只保留在測試及 `blackbear-validation` 建置。

[D122 INT8 解碼分項](records/2026-12-20-blackbear-int8-stages.md)重放 D121 的 17 個慢更新。MLP 平均每步派送從 5.22 降至 1.80 ms。其餘 FP32 投影占 INT8 派送時間的 49.96%。完整 30 段原速回放的暫定交付 P95 兩方向省 67.14 和 59.41 ms，程序峰值多 736–742 MiB。INT8 維持手動選用。

[D123 詞表輸出](records/2026-12-20-blackbear-half-head.md)只在 INT8 單列解碼時讀取額外的 FP16 權重。30 段逐步選字相符，原速回放四趟共 960 筆字幕與步數相符。暫定交付 P95 分別下降 8.33% 和 3.79%，結尾未達雙向門檻，程序峰值多 331–336 MiB。只保留在測試與 `blackbear-validation` 建置。

[D124 詞表副本與命令計時](records/2026-12-20-blackbear-head-windows.md)完成兩輪各六趟。額外保留 336.75 MiB 副本未穩定增加命令耗時。同一模型從 FP32 切換到 FP16 讀取，17 個位置的單步 GPU 各快 7.77%–9.18%。1 ms 末包的 GPU 四次都改善，交付卻有兩次變慢。一次多花時間編碼命令和等待 GPU 啟動，另一次多等前一筆。FP16 詞表仍只供驗證。

[D125 單列間隔](records/2026-12-20-blackbear-int8-idle.md)固定八段的首兩包。首包只做預填時，加長首包前等待會增加第二包第一次單列的 Metal 排程時間。首包也有單列時沒有穩定增加。對照 D122、D123 的四趟完整原速紀錄，每趟 24 筆前一包只預填、本包有單列的暫定字幕，都未達該趟交付 P95。

[D126 FP16 注意力投影](records/2026-12-20-blackbear-half-attention.md)通過 17 筆慢更新、30 段逐步選字、整合與長音檔比對。固定位置的單列 GPU 每步省 7.95%–8.15%，原速暫定交付 P95 降低 5.06% 和 2.30%。結尾兩方向都未超過對照波動，程序峰值多約 289–297 MiB。保留驗證範例的 `--half-attention`，不與 `--half-head` 混用。

[D127 短末包命令編碼](records/2026-12-20-blackbear-host-encode.md)在兩段錄音各重跑 24 趟。1 ms 末包共用同一模型改讀 FP16 時，解碼 GPU 省 16.16–20.65 ms，主機命令編碼差值為 −1.26 至 +0.13 ms，沒有重現 D126 的 +13.53 ms。未使用 FP16 的兩筆慢案例中，每個解碼步驟都變慢，開啟分項的那筆 29 層都增加。尚無證據指向某一層。保留原設定。

[D128 單列 INT8 MLP 合併派送](records/2026-12-20-blackbear-fused-mlp.md)將 gate、up 和 SwiGLU 合成一個 Metal 核心。每步派送 469 次降至 411 次，17 筆慢更新的單列 GPU 各省 2.51% 和 2.10%。30 段選字、字幕和整合案例相符，沒有新增權重副本。暫定交付 P95 正序省 16.65 ms，反序慢 0.94 ms。結尾反序只省 1.57 ms，低於對照波動。僅在驗證範例提供 `--fused-mlp`。

[D129 INT8 與 K/V 預取](records/2026-12-20-blackbear-int8-prefetch.md)的單列解碼每步替換 22 次注意力，總派送維持 469 次。30 段逐步選字一致，四趟原速共 960 筆皆相符且無逾時。結尾交付 P95 正反序各省 24.79、41.58 ms，暫定反序只省 3.54 ms，低於對照重跑差 5.77 ms。保留驗證範例的 `--int8-prefetch`，正式 CLI 的 INT8 與預取仍互斥。

[D130 FP16 注意力投影與 K/V 預取](records/2026-12-20-blackbear-attention-prefetch.md)交叉驗證四組。八趟原速共 1,920 筆字幕均相符且無逾時。相對僅開 INT8 MLP，兩項都開時，暫定交付 P95 降低 11.79%／11.89%，結尾降低 11.77%／16.89%，程序峰值多 287–291 MiB。相對任一單開組，僅結尾穩定超過重跑差。暫時只在驗證範例允許同開。

[D131 回放順序](records/2026-12-20-blackbear-playback-order.md)讓雙開組在首尾，INT8 對照在中間，另把起點移七段。四對結尾交付 P95 省 51.93–97.98 ms。原順序暫定省 19.13／14.44 ms，小於對照重跑差 24.58 ms。左移後兩項都通過。八趟 1,920 筆選字與字幕均相符且無逾時。D130 的 8 筆短結尾沒有一筆四對都變慢。程序峰值多 295–304 MiB，維持驗證選項。

[D132 交錯解碼](records/2026-12-20-blackbear-interleaved.md)在同一份常駐權重上核對 210 筆暫定，2,120 次重播都相符。雙開組單列 GPU 省 14.80%–15.75%，平均整筆解碼省 1.74%–6.53%。插入兩次對照後，178／178 筆第一個單列命令啟動等待都增加。兩批補測在 1,920 ms 間隔都觀察到中間沿用 FP16 投影時等待較短。1,280 ms 的預取單開未穩定重現。這輪只測解碼，保留驗證選項。

[D133 固定設定與字幕草稿](records/2026-12-20-blackbear-draft.md)已依序跑完 P0–P4。D131 固定 23 個位置的 92 次原速觀察沒有一次首步等待達 7 ms。上一包暫定字幕扣除強制前文後，每次最多驗證八個 ID。210 筆固定輸入實際送驗 129 批，109 批接受、20 批退回，平均解碼由 76.18 降至 60.96 ms，所有選字一致。退回的每筆多花約 11 ms。INT8 加聲學前綴重用、預取改配 FP16 詞表均未通過原速交付。FP16 Mamba X、Z 及輸出投影多用 189 MiB，固定 23 筆解碼快 3.10%–5.22%。

[若重啟字幕優化](records/2026-12-20-blackbear-draft.md#留給下一位)，先驗證草稿在實際串流的交付 P95，另測 FP16 Mamba。兩者只有定點結果，不能合併計算或直接調整預設值。正式 CLI、MCP 不變。

Phase 8 在 [Phase 7 獨立 stdio](records/2026-12-18-native-mcp.md) 上加入可選的[本機共用模式](mcp.md#多個-agent-共用模型)。I16 的 [D112 實驗](records/2026-12-18-shared-inference.md)涵蓋六款預載、四個 Agent 共用同一個 Barbet、預算與閒置回收、跨模型並行、取消和批次續寫。單獨啟動的 stdio 程序仍預設只留一款模型。服務限同一帳號，沒有容器或對外網路介面。

四個用戶端各讀一次[花蓮海報](records/2026-12-18-shared-inference.md#四個用戶端讀同一張花蓮海報)時，SikaDeer 從載入四次降為一次，服務與橋接程序的 RSS 加總從 32.0 GiB 降為 8.1 GiB。另一次 Barbet 續寫測得 28.3 GiB 和 7.1 GiB，引用時需標明模型與工作內容。

先建置 `cargo build --release --locked -p openformosa-mcp`，從根目錄執行 `target/release/openformosa-mcp --models-dir .local --input-dir docs/demos --print-config`。測 OCR 時建置加上 `--features ocr`。輸出包含本機絕對路徑，請勿提交。修改模型 ID 或目錄布局時一併檢查 [catalog](../crates/mcp/src/catalog.rs) 和[整合測試](../crates/mcp/tests/stdio.rs)。

共用模式從 [daemon](../crates/mcp/src/daemon.rs) 進入，每條連線共用同一個[模型管理器](../crates/mcp/src/manager.rs)。修改 Barbet 時核對[排程](../crates/mcp/src/batching.rs)和[逐步解碼](../crates/runtime/src/graph/batch.rs)。備妥六款資產與 OCR 建置後，從根目錄執行 `python3 -B tools/bench_shared.py`。只測 Barbet 時可加 `--case sharing` 或 `--case text`。實驗必須能使用 Metal。原始逐筆時間留在忽略目錄。

## 查找開發與實驗歷史

從[提交對照表](records/2026-12-17-history.md)查找 Phase 0–5 的程式碼、測試數量與來源限制。`git log --first-parent --oneline` 可依序閱讀主線。D82 起有十次決策保留了實驗分支，可從第二父提交檢出當時測試的版本。量測解讀見[技術決策索引](decisions.md)。

若本機仍是首次公開的 `6f522ba`，請保留原目錄，在新目錄重新 clone。兩段歷史沒有共同祖先。有自己的修改時，先在原目錄另存分支或備份未提交的檔案，再逐筆移植需要的變更。

## 從乾淨的工作區驗證

依 [AGENTS.md](../AGENTS.md) 選擇與變更相關的檢查。[D113](records/2026-12-18-agent-guidance-ci.md) 將公開檔案、授權、文件、工具與格式檢查放在 [Repository checks](../.github/workflows/checks.yml)。[macOS tests](../.github/workflows/macos.yml) 涵蓋預設功能、OCR 與 MCP。兩者都會在 PR 或推送至 `main` 時執行，若只改 Markdown 和發行清單則略過 macOS。可從 Actions 手動執行任一流程。

需要 Git、Python 3.11 以上與[指定 Rust 工具鏈](../rust-toolchain.toml)。以下從工作區根目錄執行。首次下載依賴後即可離線驗證，不需要模型或登入。

```sh
cargo fetch --locked
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
python3 -B tools/check_plan.py
python3 -B -m unittest discover -s tools
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

若最小工具鏈缺少 rustfmt，先執行 `rustup component add rustfmt`。安裝 OpenCV 5 與 pkg-config 後，在上述測試命令加 `--all-features`。CI 不會執行 `--ignored` 案例。實機驗證依[模型清單](sources.md)下載後按各手冊選跑，不宜一次全部啟用。

## 提交與推送前的檢查

1. 原始模型、轉檔、私人錄音及實驗追蹤保留在 `.local/` 等忽略目錄。[示範素材](records/2026-12-17-demos.md)僅放行兩份 AI 合成語音及一張自製 PNG。更換前先重跑對照，逐檔核對內容和來源，再更新 `tools/check_release.py` 中的雜湊。提交前另檢閱新增文字的來源與個資。
2. 逐檔審核[發行清單](../tools/release-files.txt)，維持路徑排序。工具以空白 Git 索引和專案的忽略規則檢查實際檔案，任何新增或缺漏都會使檢查失敗。這項檢查不會掃描既有 Git 歷史，也無法辨識所有私人內容。
3. 更新依賴後以 `cargo fetch --locked` 取得鎖定套件，再執行 `python3 -B tools/cargo_notices.py` 重建授權並檢閱差異。更換上游時核對原文和模型使用限制，同步更新 `licenses/` 下兩份來源清單。
4. 只暫存已審核的變更。比對實際 Git 索引，包含可能被強制加入的忽略檔案。確認沒有非預期的變更後，使用 Conventional Commits 格式提交。

```sh
python3 -B tools/check_release.py
git diff --cached --stat
git diff --cached
git ls-files | LC_ALL=C sort | diff -u tools/release-files.txt -
```

推送後可在新的目錄驗證 GitHub 上的版本。依本頁開頭的步驟執行完整測試。

```sh
git clone https://github.com/hydai/openformosa-rs.git
cd openformosa-rs
git rev-parse HEAD
python3 -B tools/check_release.py
```

發行單位是整個原始碼工作區。編譯期會引用根目錄的 `references/` 與 `tests/fixtures/`。目前沒有單獨上傳 crates.io 的套件，也沒有隨附模型或執行檔。

## 維護雙語首頁

[繁體中文](../README.md)是 GitHub 預設首頁，[英文版](../README.en.md)提供同一套指令和示範。修改模型、下載檔案、輸出或倍率時同步更新兩版。保留原始中文的示範輸出。用 `python3 -B -m unittest tools.test_readme` 核對兩版、Barbet 固定版本和[效能報告](benchmarks.md)。窄螢幕驗收方式見 [D110](records/2026-12-18-readme.md)。

## 更新首頁的效能表

依[效能報告](benchmarks.md#重跑方式)選擇命令，再按[六個模型與上游對照](records/2026-12-17-performance.md)準備獨立的上游副本和兩個 Python 環境。測速用的 PyTorch 只在參考程序中執行。每次都重新量兩邊，並記下實際裝置、輸出差異及波動。不要把新程序的啟動時間或不同長度的輸出混入同一組倍率。

## 後續工作

I15、I16 的共用服務已測長短提示交替時的完整回覆，首 token 等待仍未測。取消進行中的續寫時，優先送 MCP 取消通知。D134 的排程清空時間 P50 為 13.35 ms，直接斷線則為 1,334.60 ms。保留獨立 stdio 的單模型預設。

若 Flash 在長錄音出現延遲，依 [D103](records/2026-12-17-flash-optimizations.md) 逐段量測擴容及首批選字耗時。各實驗副本需分開設定 Cargo 的建置與輸出目錄。

[D105–D107](records/2026-12-17-resident-optimizations.md) 已將 V2 和 V1 的自動後端選擇、AudioVAE 與 SikaDeer CPU 優化整合至正式程式。測首頁的 V1、V2 GPU 要在 `compare_demos.py` 指定 `--tts-auto`，只測語音模型。省略會走一般 Metal，方便對照。D104 補丁只適用於整合前的 `c227de6`。

[D108 自然時長對照](records/2026-12-17-speech-lengths.md)已用雙向重播確認首頁兩款 TTS 的差異來源。Rust 在 CPU 和 Metal 預設都沿用 CPU 的亂數序列，V1 影響聲學回饋與停止機率，V2 影響音色及時長計畫。`tts_draws.patch` 只用於 `9c48546` 的獨立副本。新增案例先核對噪音，再檢查量化及時長取整。[效能報告](benchmarks.md)分開列出原始耗時和等量測試。

[D109 MPS 相容取樣](records/2026-12-17-mps-rng.md)已加入 `tts` 和 `tts-v2`。`--rng mps` 對應 V1 的 PyTorch 2.15.0 和 V2 的 2.11.0。批次逐行用 `options.rng`，未指定時一律使用 `cpu`。手動初始化 Rust 兩款 `Options` 的呼叫端需補 `rng: TtsRng::Cpu` 或沿用 `..Default::default()`。CPU 相容的兩份示範 WAV 保持不變。

重測首頁自然生成時，先跑 `python3 -B tools/reference/tts_rng.py --speech` 和紀錄內的三個 Metal 測試，再以 `--models v1 v2 --backends gpu --tts-auto --tts-mps-rng` 配對。此機實測 V1 為 1.26×，V2 為 1.47×。若更換 PyTorch 或系統版本，先核對雜湊。種子 42 的 V2 還差 1 幀，請沿 D108 的取整實驗往下追。

其他機型的記憶體用量、缺少 Metal 4 時的自動回退不列為本次決策條件。不同解析度的 OCR、長文合成的音質與自然停止仍須獨立驗收。

發行操作與限制見[D98 紀錄](records/2026-12-17-open-source.md)。每次變更按[範本](records/template.md)留下對照、重跑方式與驗證結果。
