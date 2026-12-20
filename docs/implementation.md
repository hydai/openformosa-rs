# 實作進度

[交接](handoff.md) · [需求](requirements.md) · [驗收](validation.md)

「完成」表示已完成該項實作或實驗，仍受紀錄中的限制。I14 已建立 [GitHub 原始碼倉庫](https://github.com/hydai/openformosa-rs)，產品介面穩定化仍須等前置工作完成。

| 工作 | 階段 | 狀態 | 前置 | 範圍 | 紀錄 |
|---|---|---|---|---|---|
| I00 | 0 | 完成 | — | 建立追蹤表、來源清單、裝置盤點和文件檢查工具 | [階段 0](records/milestones.md#phase-0) |
| I01 | 0 | 完成 | I00 | 固定 Barbet 與 SFT，建立 PyTorch 和 MLX 比較基準 | [階段 0](records/milestones.md#phase-0) |
| I02 | 0 | 完成 | I01 | 固定輸入雜湊、token IDs 與分層摘要，建立可重跑的測試樣本 | [階段 0](records/milestones.md#phase-0) |
| I03 | 1 | 完成 | I02 | 建 Cargo workspace、Rust library、CLI、inspect、設定驗證、唯讀 safetensors、tokenizer 與資源估算 | [階段 1](records/milestones.md#phase-1) |
| I04 | 1 | 完成 | I03 | CPU 參考算子、GQA、Mamba2、MLP、KV 和 session。先逐層，再整段與分段 greedy 解碼 | [階段 1](records/milestones.md#phase-1) |
| I05 | 1 | 完成 | I04 | 建 Metal 裝置與 pipeline cache、共用 buffer、基礎矩陣和 attention / Mamba kernel。先完成文字端到端，再測 TensorOps 特化 | [階段 1](records/milestones.md#phase-1) |
| I06 | 2 | 完成 | I03 | 取得 Flash 授權後固定版本，建立語音 fixture。開發 CPU 音訊前端、編碼器、CTC 和串流狀態 | [階段 2](records/milestones.md#phase-2) |
| I07 | 2 | 完成 | I05 I06 | Flash Metal 編碼器和必要遮罩。量測整段與串流的 GPU 基準，重用 buffer | [階段 2](records/milestones.md#phase-2) |
| I08 | 2 | 完成 | I07 | 固定形狀的 Flash 子圖離線轉 Core ML，測 CPU、CPU + ANE、全部可用單元與 Metal。保留實際分配報告 | [階段 2](records/milestones.md#phase-2) |
| I09 | 3 | 完成 | I05 I07 | BlackBear 18 區塊聲學網路、任務條件、bridge、任務版 Barbet 載入、增量字幕和整段 final。完成語音品質、增量與重算比較及佇列量測 | [階段 3](records/milestones.md#phase-3) |
| I10 | 4 | 完成 | I05 | SikaDeer 圖片前處理、視覺編碼器、投影、任務版 Barbet、CTC、欄位與整頁路徑 | [階段 4](records/milestones.md#phase-4) |
| I11 | 5 | 完成 | I05 | V1 獨立轉檔工具、28 層滑窗變體、聲學迴圈、語者閘門、停止判斷和 AudioVAE，已核對兩種亂數的首頁自然停止 | [階段 5](records/milestones.md#phase-5) · [時長診斷](records/2026-12-17-speech-lengths.md) · [MPS 取樣](records/2026-12-17-mps-rng.md) |
| I12 | 5 | 進行中 | I05 | V2 文字前端、聲學網路及浮水印可原生執行。已驗證自動選擇、九種分段及長度條件，以及 MPS 音色與聲學取樣。待驗收跨裝置表現 | [階段 5](records/milestones.md#phase-5) · [V2 自動選擇](records/2026-12-17-resident-optimizations.md) · [時長診斷](records/2026-12-17-speech-lengths.md) · [MPS 取樣](records/2026-12-17-mps-rng.md) |
| I13 | 6 | 進行中 | I05 I08 | 分開試驗融合投影、量化、KV 分頁、非同步取樣及多裝置排程。每個變體保存可停用開關和 A/B 結果。Flash 已實作 TensorOps 自動選擇、重用工作區、GPU 選字及並行載入。已加入 V1、V2 GPU 自動選擇、V1 AudioVAE 逐列平行化與 OCR CPU 遮罩和向量指數運算。已完成相同 MPS 亂數的自然合成對照。完整版 BlackBear 已量測逐步解碼的投影、注意力和狀態更新，保留選用的 Metal K/V 預取，已加入每組 32 個權重的 INT8 逐步解碼，並驗證相鄰字幕的指令、聲學向量和 KV、Mamba 狀態重用。GPU 選字與提前編碼未能穩定縮短總時間，保留測試原型。兩種後端的原速暫定與結尾交付均以 INT8 通過雙向門檻。前綴重用只在一般 Metal 暫定達標。TensorOps 延後保存沒有穩定改善交付，保留實驗建置。已驗證 INT8 單步派送與交付。FP16 詞表輸出只有暫定達標。已分開量測額外副本、切換投影及末包等待。已驗證單列間隔對排程的影響。FP16 單列注意力投影通過暫定交付，結尾未達標。短末包命令編碼未穩定增加。INT8 MLP 合併派送減少 58 次，原速交付未穩定改善。INT8 搭配 K/V 預取只通過結尾交付。FP16 注意力投影與預取同開通過初次原速對照。調換程序後結尾兩輪皆通過，原順序暫定未超過重跑差。固定輸入交錯測試通過解碼門檻，雙開的首個單列命令在切換後等待增加。接著以固定設定重播 23 筆原速慢更新，跨裝置另測 | [交錯解碼](records/2026-12-20-blackbear-interleaved.md) · [回放順序](records/2026-12-20-blackbear-playback-order.md) · [注意力交叉驗證](records/2026-12-20-blackbear-attention-prefetch.md) · [INT8 預取](records/2026-12-20-blackbear-int8-prefetch.md) · [INT8 MLP 合併](records/2026-12-20-blackbear-fused-mlp.md) · [短末包命令編碼](records/2026-12-20-blackbear-host-encode.md) · [FP16 注意力投影](records/2026-12-20-blackbear-half-attention.md) · [INT8 間隔](records/2026-12-20-blackbear-int8-idle.md) · [解碼命令計時](records/2026-12-20-blackbear-head-windows.md) · [詞表輸出實驗](records/2026-12-20-blackbear-half-head.md) · [INT8 解碼分項](records/2026-12-20-blackbear-int8-stages.md) · [延後保存前綴](records/2026-12-19-blackbear-tile-prefix.md) · [一般 Metal 原速](records/2026-12-19-blackbear-metal-paced.md) · [TensorOps 原速](records/2026-12-19-blackbear-paced.md) · [選字與等待](records/2026-12-19-blackbear-selection.md) · [增量前綴重用](records/2026-12-19-blackbear-prefix.md) · [MLP 量化](records/2026-12-19-blackbear-quant.md) · [單步計時與預取](records/2026-12-19-blackbear-stages.md) · [完整版字幕診斷](records/2026-12-19-blackbear-profile.md) · [Flash GPU 診斷](records/2026-12-17-flash-gpu.md) · [Flash 優化](records/2026-12-17-flash-optimizations.md) · [OCR 與語音合成](records/2026-12-17-resident-gaps.md) · [常駐優化](records/2026-12-17-resident-optimizations.md) · [時長診斷](records/2026-12-17-speech-lengths.md) · [MPS 取樣](records/2026-12-17-mps-rng.md) |
| I14 | 6 | 部分完成 | I09 I10 I11 I12 I13 | 穩定 CLI、Rust API、C ABI、打包和使用範例。已提供雙語首頁、示範和效能摘要，並加入開發指引與無權重 CI。持續補充模型限制與故障排查 | [原始碼發行](records/2026-12-17-open-source.md) · [歷史重建](records/2026-12-17-history.md) · [六款示範](records/2026-12-17-demos.md) · [上游效能對照](records/2026-12-17-performance.md) · [雙語首頁](records/2026-12-18-readme.md) · [開發指引與 CI](records/2026-12-18-agent-guidance-ci.md) |
| I15 | 7 | 部分完成 | I04 I07 I09 I10 I11 I12 | 原生 MCP stdio、模型常駐與 Agent 設定。已在 M5 Max 通過六款模型的工具呼叫與輸出比對，驗證雙用戶端各自載入與重用。待測小記憶體機型與長時間切換 | [原生 MCP](records/2026-12-18-native-mcp.md) |
| I16 | 8 | 部分完成 | I05 I15 | 原生 MCP 共用服務、模型預載、預算與閒置回收、跨模型並行、Barbet 動態與連續批次。M5 Max 已完成六款模型及多用戶端對照。待驗證小記憶體機型與長提示詞負載 | [共用推論實驗](records/2026-12-18-shared-inference.md) |
