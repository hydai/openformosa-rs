# 驗收方法

[需求](requirements.md) · [實作](implementation.md) · [決策](decisions.md)

## V01 離線與生命週期

先在沒有本機資產的解壓目錄建置並執行 `--help`。使用本機模型時檢查缺檔、錯誤參數、停止條件與檔案寫入失敗。跨語言取消及 ABI 穩定性仍待驗。

## V02 模型和檔案

用 `python3 -B tools/check_plan.py --snapshot .local/barbet-sft-75c13b1` 檢查 Barbet。以小型測試檔覆蓋錯誤長度、雜湊、設定及額外分片。其他模型按[版本](sources.md)逐一驗證。

## V03 實際裝置分派

在目標 Mac 記錄硬體、OS、實際後端與錯誤原因。使用 `swift tools/probe.swift` 盤點能力。Core ML 計畫中的偏好裝置無法單獨證明 ANE 使用率。

## V04 Barbet

跑 [1024 + 128 基準](native.md)，逐 ID 比對 CPU 和 Metal，分別核對分段、重設與近似算子誤差。首 token 計時從斷詞後算起。

## V05 BlackBear-Flash

用[合成及語音樣本](flash.md)對照頻譜低能量區、分幀、logits、CTC token、尾段與最後文字。另測逐字稿編輯距離與每區塊 p95。固定視窗不能與整段互相比對。

[Flash GPU 診斷](records/2026-12-17-flash-gpu.md)逐事件核對五次文字，Rust 各組再比對逐幀及 CTC ID。採平衡的執行順序，分開統計首段、後續和整句耗時，確認 TensorOps 實際派送。

[Flash 優化驗收](records/2026-12-17-flash-optimizations.md)以相同輸入和新 session 比對一般 Metal、TensorOps、工作區重用和 GPU 選字。另測平手、無效分數、交錯串流、切換語言、跨越 17.92 秒視窗和載入失敗。以合成權重及授權語音分別核對各後端。CLI 連同啟動的時間獨立列出。

## V06 BlackBear 完整版

在[完整模型](blackbear.md)比對國語、臺語、混講與提示詞。串流逐事件比對已確認、暫定和最後結果。維持原速送件，計算落後 640 ms 的次數及佇列峰值。

## V07 SikaDeer

在[SikaDeer](sikadeer.md)核對橫排、直排、手寫與表單。全圖和切行分別計算編輯數與時間，原圖座標、行序、兩路分歧均納入檢查。

## V08 BlueMagpie

依 [V1](bluemagpie.md) 和 [V2](bluemagpie-v2.md) 分開核對轉換資料、停止或時間條件、取樣率、加印和回讀。固定版本、種子、步數、CFG 及後端後才比較 WAV 雜湊。單句相同僅證明該案例。

[時長差異驗證](records/2026-12-17-speech-lengths.md)固定運算裝置，分別以 CPU 與 MPS 抽樣，雙向核對共用的 FP32 位元組。V1 驗證第一個可停止的命中位置。V2 分開加總音素、停頓與偶數對齊。辨識逐字稿只用來篩查漏字和尾音，音質另驗。

[MPS 相容取樣](records/2026-12-17-mps-rng.md)需比對上游原始 FP32 雜湊。涵蓋 V1 連續抽樣與轉置、V2 音色與溫度係數、跨 32 位元進位及帶前綴的 Flow。批次交替使用不同亂數設定後，核對同設定 WAV。省略選項需重現既有兩段首頁示範。

## V09 端到端對照

配對記錄相同輸出與端到端耗時，在單段、多段和間歇負載分別重跑。若改善小於同設定重跑差異或反向次序退步，維持預設值。歷史數據見[里程碑](records/milestones.md)。

[首頁效能對照](records/2026-12-17-performance.md)用同一台 Mac 上的兩個常駐程序，按相同的輸入、模型版本和解碼設定配對。CPU 對 CPU，MPS 設定對 Metal 設定。分開核對文字、串流事件、生成步數及音訊長度。只有整組正式回合的對照欄位相符才列出倍率。

[分項對照](records/2026-12-17-resident-gaps.md)另核對 OCR 的前綴 token 數、V1 的 18 次聲學區塊、V2 的 134 個 Flow 幀、TensorOps 派送與音訊長度。以未插入同步點的配對結果判讀整句倍率。V2 的選用組合要獨立重測，不能用不同程序的單邊時間自行組成倍率。

[常駐優化驗收](records/2026-12-17-resident-optimizations.md)以 V2 九種長度和分段條件、兩種送件間隔核對音訊與實際派送。V1 比對六種輸入的停止機率、WAV 及派送次數，另核對四組 AudioVAE 浮點輸出。OCR 要區分文字、CTC 和浮點張量誤差。

[自然長度對照](records/2026-12-17-mps-rng.md)在獨立執行中記錄上游實際的取樣輸入，再用一般執行庫和上游模型配對。V1 核對自然停止區塊數及樣本數。V2 核對聲學幀與音訊樣本的對應，保留音色先驗及 AudioSeal。任一正式配對工作量不符時，整組省略倍率。

## V10 交接演練

按[交接流程](handoff.md)重跑文件對照、授權與檔案檢查、解壓後全工作區測試。對照 `Cargo.lock` 的原始授權需要先填好 Cargo 快取。明列忽略的裝置及外部模型案例。
