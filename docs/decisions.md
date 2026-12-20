# 技術決策索引

保留 2026-12-12 至 2026-12-17 的決策編號。表列當次結論，後續決策可取代早期的混合執行方式。依據與限制見[里程碑](records/milestones.md)及[驗收](validation.md)。

點選 D01–D97 查看當時的理由、量測與限制。要檢出相關程式碼，請查[提交對照表](records/2026-12-17-history.md)。

## 裝置、資料格式與文字基準

- [D01](history/barbet.md#d01)　Rust 管理狀態，Metal 執行 GPU 工作
- [D02](history/barbet.md#d02)　先固定公開 SFT，逐版本支援 Barbet
- [D03](history/barbet.md#d03)　ANE 先用 Core ML，優先試驗 Flash
- [D04](history/barbet.md#d04)　先讀 safetensors，後決定量化封裝
- [D05](history/barbet.md#d05)　每次效能決策要有對照
- [D06](history/barbet.md#d06)　原生版本沿用 I02 的計時定義
- [D07](history/barbet.md#d07)　CPU 與 Metal 共用一份 Barbet 計算順序
- [D08](history/barbet.md#d08)　單算子和完整網路分別驗證
- [D09](history/barbet.md#d09)　保留可分開測試的 Metal 優化

## Flash、完整版語音辨識與 OCR

- [D10](history/recognition.md#d10)　分開驗證 Flash 網路與語音辨識
- [D11](history/recognition.md#d11)　暫不在 Flash 自動模式選用 Core ML
- [D12](history/recognition.md#d12)　macOS 的 Flash 前端對齊官方 FFT
- [D13](history/recognition.md#d13)　正式語音驗證後維持 D11
- [D14](history/recognition.md#d14)　分開測試完整版的結構與正式推論
- [D15](history/recognition.md#d15)　音訊提示的矩陣投影補齊列數
- [D16](history/recognition.md#d16)　使用完整版權重內的前端係數
- [D17](history/recognition.md#d17)　分開驗證字幕文字、譯文差異和交付延遲
- [D18](history/recognition.md#d18)　OCR 的雙重判準與正規化精度

## 合成、時序與聲學推論

- [D19](history/speech.md#d19)　V1 分離語者檔案，區分聲學回饋與解碼誤差
- [D20](history/speech.md#d20)　V2 另釘編碼器版本並保留兩種精度對照
- [D21](history/speech.md#d21)　先固定 V2 聲學輸入，保留官方輸出流程
- [D22](history/speech.md#d22)　時長預測與整數分配分開替換
- [D23](history/speech.md#d23)　依發布權重選擇確定式時長網路
- [D24](history/speech.md#d24)　V2 混合精度文字模型先保留為選項
- [D25](history/speech.md#d25)　固定版短句逐位驗證，分開檢查長度與因果性
- [D26](history/speech.md#d26)　音色先驗獨立選擇後端
- [D27](history/speech.md#d27)　保留固定訊息，原生加印放在整句編輯之後
- [D28](history/speech.md#d28)　讓 Rust 保管整句波形，保留官方時間窗分配
- [D29](history/speech.md#d29)　由聲學單元直接產生 Rust 取樣輸入
- [D30](history/text.md#d30)　在常駐 Rust 子程序內分配 V2 時間窗

## 文字處理與跨段狀態

- [D31](history/text.md#d31)　在正規化後的字元座標上切段
- [D32](history/text.md#d32)　分開掃描 V2 標記與換算正規化座標
- [D33](history/text.md#d33)　在數字讀法與英文查詞之間執行 V2 純文字正規化
- [D34](history/text.md#d34)　讓數字格式與標記共用一次掃描請求
- [D35](history/text.md#d35)　在 Rust 執行整數判讀並保留可共用的 Barbet 狀態
- [D36](history/text.md#d36)　在渲染器共用英文讀音與切詞的查詢結果
- [D37](history/text.md#d37)　讓兩次規劃共用 Rust 內的文字狀態
- [D38](history/text.md#d38)　在加印程序內完成 PCM16 編碼與寫檔
- [D39](history/text.md#d39)　讓先驗音色從首段沿用至整句結束
- [D40](history/text.md#d40)　將中英詞界與讀音覆寫移入 Rust
- [D41](history/text.md#d41)　固定分詞後由 Rust 選擇國語讀音
- [D42](history/text.md#d42)　國語整數的讀法由 Rust 產生，沿用發布版 G2P
- [D43](history/text.md#d43)　Rust 依原詞重建國語詞界

## 分詞及轉音素

- [D44](history/language.md#d44)　先在 Rust 重現 PKU 分詞前後處理與一般詞查詢
- [D45](history/language.md#d45)　在主程序借用 PKU 權重，以 Rust 解碼分詞與詞性
- [D46](history/language.md#d46)　將 PKU 特徵擷取和解碼合併為一次 Rust 呼叫
- [D47](history/language.md#d47)　讓 Rust 工作程序完成 PKU 分詞、詞性和查表
- [D48](history/language.md#d48)　按輸入標籤預先排序私有的國語轉音素模型
- [D49](history/language.md#d49)　Rust 依固定版符號表建立國語轉音素輸入圖
- [D50](history/language.md#d50)　按整數請求欄位選用 Rust 帶調拼音
- [D51](history/language.md#d51)　在私有讀取器按狀態編號搜尋兩個不同候選
- [D52](history/language.md#d52)　按狀態編號移除空邊，保留兩次連通性清理
- [D53](history/language.md#d53)　用 Rust 解析已搜尋的國語音素路徑，保留手動選用
- [D54](history/language.md#d54)　保留預排序的邊次序，以 Rust 載入規則並交回 Pynini 對照
- [D55](history/language.md#d55)　Rust 直接組合拼寫與規則，投影後交回 Pynini
- [D56](history/language.md#d56)　Rust 移除空邊，搜尋仍交給 Pynini
- [D57](history/language.md#d57)　Rust 搜尋兩種不同讀音，直接回傳有序候選與分數
- [D58](history/language.md#d58)　整數和表外詞直接取音，按需載入指定音節
- [D59](history/language.md#d59)　將指定音節投票與同音字查詢移到離線表及 Rust

## 啟動成本與原生合成

- [D60](history/native.md#d60)　先完整核對模型，再重疊兩端的啟動
- [D61](history/native.md#d61)　背景開啟文字快照，原執行緒建立運算圖
- [D62](history/native.md#d62)　匯入 PyTorch 時以獨立程序查核模型
- [D63](history/native.md#d63)　將已驗證的 BF16 文字矩陣直接複製到 Metal
- [D64](history/native.md#d64)　載入聲學模型時同步查核 FP32 解碼器
- [D65](history/native.md#d65)　提前計算 Barbet 權重雜湊
- [D66](history/native.md#d66)　V2 單程序原生合成

## Metal 排程與整句效能

- [D67](history/native.md#d67)　縮小 V2 Flow 的 TensorOps 前饋投影
- [D68](history/native.md#d68)　合併 V2 前饋投影、偏置與 SiLU
- [D69](history/native.md#d69)　V2 音色取樣與文字編碼並行
- [D70](history/metal.md#d70)　分開觀察 V2 文字命令的等待與執行
- [D71](history/metal.md#d71)　V2 請求間隔與整句延遲分開驗證
- [D72](history/metal.md#d72)　V2 第二次前饋投影維持 16×32
- [D73](history/metal.md#d73)　對齊的第二次投影也維持 16×32
- [D74](history/metal.md#d74)　V2 保留原有第二次投影權重排列
- [D75](history/metal.md#d75)　長矩陣採單次派發進入語音測試
- [D76](history/metal.md#d76)　長句第二次投影保留明選
- [D77](history/metal.md#d77)　兩種負載都用同一模型交錯比較
- [D78](history/metal.md#d78)　連續長句可明選，停頓與混合負載保留原設定
- [D79](history/metal.md#d79)　自然長句維持明選，填充量不足以決定排程
- [D80](history/metal.md#d80)　先區分 Metal 排程與執行，保留現有提交方式
- [D81](history/metal.md#d81)　直接量測跨句 Metal 間隔
- [D82](history/experiments.md#d82)　Barbet 首層同步拆分未通過，保留單命令

## 浮水印、記憶體與跨長度驗證

- [D83](history/experiments.md#d83)　整句 AudioSeal 增加選用計時和八條執行緒，預設保留四條
- [D84](history/experiments.md#d84)　AudioSeal 並行更新保留在實驗版
- [D85](history/experiments.md#d85)　第一次長投影先選整張 16×32
- [D86](history/experiments.md#d86)　長句沿用原排程，另驗權重儲存
- [D87](history/experiments.md#d87)　前饋權重可無損減半，保留隔離版
- [D88](history/experiments.md#d88)　單份權重的峰值記憶體下降，三項整句未通過
- [D89](history/experiments.md#d89)　同格式重跑未重現加印尖峰，維持四條執行緒
- [D90](history/experiments.md#d90)　合併殘差輸入準備可縮短導覽加印，正式版維持原式
- [D91](history/experiments.md#d91)　停一秒再送相同導覽可選八條加印執行緒，預設仍為四條
- [D92](history/experiments.md#d92)　停頓後才切換執行緒未穩定省時，維持四條預設
- [D93](history/experiments.md#d93)　固定四條未重現尖峰，接著查首個文字命令的等待
- [D94](history/experiments.md#d94)　逐層合併減少文字命令綁定的獨立資源，維持逐矩陣配置
- [D95](history/experiments.md#d95)　重用文字工作區縮短連送規劃，正式版維持逐段新建
- [D96](history/experiments.md#d96)　逐列計算並直寫 Flow 輸入通過連送導覽，擴大負載驗證
- [D97](history/experiments.md#d97)　逐列與直寫未穩定縮短跨長度整句，維持原式

## D98　2026-12-17，公開原始碼與模型、實驗資料分開管理

統一專案、CLI 與套件前綴為 `openformosa-rs`，維持既有測試環境變數和版本化 FFI 名稱。沿用六個上游程式庫的 Apache-2.0，保留元件原文與獨立的資產使用條件。採用逐檔清單產生發行包，避免本機目錄或實驗附件被意外收錄。完整過程見[發行紀錄](records/2026-12-17-open-source.md)。

## D99　2026-12-17，按開發階段與實驗分支重建歷史

首次公開只有一筆提交，難以對照重要實作與後續實驗。依保留的修改、快照和決策重建主線，逐筆標示依據。實驗分支保留可比較的程式碼，判定結果和當時的預設值留在主線。早期缺少完整快照的版本明列重組範圍。[開發與實驗歷史](records/2026-12-17-history.md)列出每筆提交、測試及限制。

## D100　2026-12-17，公開六個模型的輸入與實際結果

讓讀者在下載權重前就能試聽、看圖和比對逐字稿。兩個辨識模型共用 V2 的合成音檔，保留漏字及標點差異。語音合成使用 V1 空語者標記與 V2 音色先驗。依 [S10](spec.md#s10-可接手性) 只放行逐檔核對的示範素材，繼續排除其他影像和錄音。選例與重跑方式見[示範紀錄](records/2026-12-17-demos.md)。

## D101　2026-12-17，首頁以同一工作負載比較原生與上游效能

[D100](records/2026-12-17-demos.md) 的範例提供兩邊都能重跑的輸入。既有里程碑包含不同版本、後端或計時起訖點，直接相除容易把載入、音訊長度或不同任務的成本算成加速。改用固定版上游 PyTorch 和 Rust 各自常駐，暖機後交錯執行。每組同時報告耗時與輸出核對結果。工作量不同時省略倍率，另以明確設定的控制組比對。完整條件見[實測紀錄](records/2026-12-17-performance.md)。

## D102　2026-12-17，分開比較 Flash 的首段成本與 TensorOps

[D101 的短語音對照](records/2026-12-17-performance.md)每句重建 session。重用同語言 session 可省去重算提示與首次使用工作區的成本，TensorOps 主要加快符合矩陣形狀的後續區塊。兩者分列為[獨立實驗](records/2026-12-17-flash-gpu.md)，首頁仍保留一般 Metal 的結果。縮小固定容量會排除長音訊，單一晶片的結果也不足以決定所有裝置的預設後端。

## D103　2026-12-17，縮短 Flash 的首段與整句時間

[D102](records/2026-12-17-flash-gpu.md) 找到重建工作區的成本，也發現 TensorOps 只加速部分區塊。[分項測試](records/2026-12-17-flash-optimizations.md)在每次建立新 session 的條件下驗證兩者可疊加。Flash CLI 優先試用相容的 TensorOps，保留一般 Metal 回退和強制選項。固定語言的投影可共享，使用中的聲學緩衝區、尾幀與解碼狀態各自獨立。GPU 僅回傳選出的幀 ID。CLI 另將權重驗證與管線準備重疊，兩者完成後才上傳。每項改動都可停用，其他模型維持各自的後端策略。

## D104　2026-12-17，分開診斷 OCR 視覺編碼和語音合成的聲學運算

對 [D101](records/2026-12-17-performance.md) 仍落後的三組以相同工作量重跑。[分項紀錄](records/2026-12-17-resident-gaps.md)將額外同步、算子計時與未插入同步點的整句配對分開。SikaDeer 的 CPU 差距來自視覺編碼，兩版 BlueMagpie 的一般 Metal 差距主要來自 Flow。V2 的既有選項可在這段輸入反超 MPS。V1 的小矩陣運算與 OCR 的逐列平行化先保留為隔離補丁。V1 在 24 對中皆較快，OCR 僅 8 對較快。依 D97 的多句長與間隔驗證經驗，維持目前產品預設，另外列出選用設定、WAV 雜湊及適用範圍。

## D105　2026-12-17，V2 自動選擇文字與聲學管線

[九組輸入](records/2026-12-17-resident-optimizations.md)在連續和間歇請求下，自動模式對一般 Metal 共 72 對均改善，加印音訊符合 D79。V2 CLI 預設先試 TensorOps、短分塊及 CPU 音色並行。明確指定 CPU、Metal 或 TensorOps 時保留手動控制。僅在建立管線失敗時回退，模型載入與推論失敗均保留錯誤。

## D106　2026-12-17，V1 僅縮小 DiT 分塊，AudioVAE 按列分工

[六組對照](records/2026-12-17-resident-optimizations.md)涵蓋不同步數、截斷和長句。DiT 把 22 列補到 32 列，保留其餘矩陣、KV 寫入與停止條件。AudioVAE 將深度卷積權重預先排列，互不相依的列可以平行處理。每個樣本仍以原順序累加，四組參考音訊逐位元相同。

## D107　2026-12-17，SikaDeer 的 CPU 注意力分列計算，在 macOS 使用向量指數

[D104 的第一版平行化](records/2026-12-17-resident-gaps.md)對首頁告示只在 24 對中的 8 對較快。這次移除逐元素的遮罩座標換算，分開計算有效區域與補邊。其餘改動固定時，向量指數讓視覺編碼中位數從 1,086.2 降到 985.1 ms，8 對均改善。CPU、Metal 和 TensorOps 的[七組版面](records/2026-12-17-resident-optimizations.md)均通過文字與數值檢查。保留 `--scalar-exp` 供精度對照，空白與直排小圖的單次時間較長，常駐複測則各有 23/24 對較快。

## D108　2026-12-17，保留 CPU 相容取樣並分開驗證語音長度

[雙向交換噪音](records/2026-12-17-speech-lengths.md)重現了首頁兩組 GPU 的長度差異。V1 的聲學噪音會改變後續停止機率，V2 的音色先驗會改變音素與停頓時間。Rust 原始抽樣符合 PyTorch CPU。種子 42 另顯示，即使抽樣相同，量化或整數時長的邊界仍可能改變結果。保留既有種子行為及首頁兩個「—」，只在隔離副本重播外部噪音。修改停止門檻或強制時長會掩蓋這些差異。

## D109　2026-12-17，依模型版本選用 MPS 亂數，推論裝置與抽樣分開指定

[上游的兩個環境](records/2026-12-17-mps-rng.md)即使同種子、同形狀也會抽到不同的值。V1 以 Metal 一次準備一段的連續亂數，V2 用 MPSGraph 分開產生音色及各段 Flow 的輸入。明確要求 `mps` 時保留此語意，遇錯回報。`cpu` 仍為預設，以保留既有示範和跨平台行為。首頁在核對實際抽樣與生成量後列出自然合成倍率，另留預設取樣的兩筆原始耗時。此決策不改變停止機率或時長取整。

## D110　2026-12-18，首頁預設繁體中文，兩種語言共用一份效能報告

[原首頁](records/2026-12-18-readme.md)在 390 px 視窗中需要橫向捲動才看得到 GPU 倍率。改用三欄六列，將固定長度、歷史數據與實驗條件移到[效能報告](benchmarks.md)。兩版都先讓讀者找到模型和快速開始，再提供花蓮示範。英文版保留模型產出的中文，方便直接比對。

## D111　2026-12-18，Agent 介面優先採用 macOS 原生 MCP stdio

本專案的 [Metal 後端](../crates/runtime/Cargo.toml)僅在 macOS 編譯。一般 Linux 容器無法直接載入它。[Docker Desktop 的 GPU 直通說明](https://docs.docker.com/desktop/features/gpu/)與 [Model Runner 的宿主執行方式](https://docs.docker.com/ai/model-runner/)也區分了這兩種能力。依本階段的選擇，移除容器映像與容器發行規劃。由 Agent 直接啟動[原生 MCP](mcp.md)，保留現有硬體路徑，不需要管理網路埠或另一個常駐服務。

每個程序先限制為一個常駐模型，避免六組權重同時占用統一記憶體。代價是交替呼叫要重新載入，多個 Agent 也會各自占用資源。先量測真實負載，再決定是否值得擴充快取或共用程序。[實測](records/2026-12-18-native-mcp.md)保留了重複呼叫和切換的差異。

## D112　2026-12-18，同一帳號的 Agent 可共用本機模型

[D111](records/2026-12-18-native-mcp.md) 驗證了獨立程序會重複載入。這次以 `--listen` 與 `connect` 保留 Agent 的 stdio 設定方式，讓每款模型由一個執行緒持有。選擇同帳號的 Unix socket，避免開放網路與新增遠端登入。所有連線共用讀檔範圍，不能用於彼此不信任的租戶。

[實驗](records/2026-12-18-shared-inference.md)以單款程序 RSS 校正預留量，啟動時估算預算並允許覆寫。工作中的模型不能卸載，等待依序安排，代價是前面的請求可能拖慢後面已有常駐模型的工作。Barbet 的連續批次改善這組短提示詞的吞吐量，尚未驗證長文和小記憶體機型。保留單筆預設，批次合併解碼投影，避免在請求之間共用可變狀態。

## D113　2026-12-18，開發指引按任務分流，檢查交給 CI

依 [AAIF 的撰寫建議](https://aaif.io/blog/writing-an-effective-agents-md)，根目錄維持一份 [AGENTS.md](../AGENTS.md)，指出會改變開發方式的限制。例如一般 Cargo 測試預設漏掉 MCP，只有特定實驗要求 Metal，公開檔案還要檢查實際 Git 索引。歷史決策與逐步重跑方式留在[交接文件](handoff.md)。

[兩份工作流程](records/2026-12-18-agent-guidance-ci.md)沿用現有檢查工具。每次 PR 和推送至 `main` 都核對文件、授權、格式和發行清單。純 Markdown 和清單變更可略過 macOS 編譯。macOS 先測預設功能再安裝 OpenCV，以便發現一般建置意外依賴 OCR 的問題。CI 不接觸本機權重或私人輸入，效能與硬體相容性仍需實機驗證。

## D114　2026-12-19，先量完整版 BlackBear 的逐步解碼

[D17](history/recognition.md#d17) 的 605 次暫定字幕逾時中，有 395 次單次處理能趕上期限，前一事件的積壓已足以造成遲到。[原速回放與分段計時](records/2026-12-19-blackbear-profile.md)核對了相同工作量，本次四輪基準的 840 次暫定字幕都在 640 ms 內交付。雙程序對照能量到 GPU 變慢，但缺少舊環境的同時負載與頻率紀錄，保留兩次結果。

最慢的 5% 暫定事件中，連續和隔離組都有七成以上的處理時間用於預填之後的單一 token 前向運算。下一步先拆解這條路徑。保留 [D14](history/recognition.md#d14) 的解碼狀態重設，跨事件重用 KV 和 Mamba 狀態須先證明輸入前綴完全相同。這次沒有跳過字幕更新、改變裝置選擇或啟用新的快取策略。

## D115　2026-12-19，BlackBear 單列注意力預取八筆，預設關閉

[單步計時與預取](records/2026-12-19-blackbear-stages.md)接續 D114。兩輪各量 188 個單步，單列投影占 GPU 派送時間的 78.7%–80.9%。每個 SIMD 群組共用輸入計算更多欄，沒有穩定縮短整次解碼。保留原有的 FP32 投影，三種候選只供測試。

注意力先算八個位置的分數並讀取對應的值，再依原順序更新線上 softmax。在固定案例的正反次序都能節省時間，30 段音訊連送時有些組別的改善小於原版重跑差異。原版聲學編碼的時間也有變化，無法把整段差距全歸給注意力。僅完整 BlackBear 明示 Metal 時可以選用 `--prefetch-kv`，MCP 與 CLI 預設不變。下一輪優先量測 MLP 權重讀取，短句與長輸出分開判讀。

## D116　2026-12-19，逐 token MLP 可選用每組 32 個權重的 INT8

[三種量化對照](records/2026-12-19-blackbear-quant.md)固定預填、激活值、快取與選字。每組 128 個權重的 INT8 在 D115 的短測試能保留輸出，擴至 30 段後有三筆 ID 變動，其中一段最終文字不同。INT4 更有五段最終文字改變。這兩種方法只留在測試建置。

每組 32 個權重的 INT8 通過這批語料的逐步核對。首輪連送時，兩種 Metal 設定在正反兩個次序省下的時間都超過原版重跑差。獨立複測時，短暫定案例與 TensorOps 連送的改善都小於原版波動。只在完整版 BlackBear 明示 Metal 時提供 `--int8-mlp`，保留原 FP32 權重供預填，常駐空間多約 734 MiB。未證明其他音訊也會選到相同的字，預設和 MCP 保留 FP32。不與預取或 Split-K 疊加，以便分別驗收。

## D117　2026-12-19，只在音訊末列保存完整 BlackBear 的增量狀態

[前綴對照](records/2026-12-19-blackbear-prefix.md)確認相鄰暫定字幕的指令與既有聲學向量逐位相同。新音訊出現在舊回答之前，因此只保留到音訊邊界的 K/V、卷積歷史與 SSM。每筆先檢查所有已存輸入，內容變動就從零開始。整段結尾使用不同指令，保留最後一次暫定字幕並完整重算。

一般 Metal 連送的正反次序分別節省 8.12% 與 4.85%，較小的差距只比原版重跑差多 86 ms。TensorOps 每 64 列補齊，本批 180 次重用只有 81 次減少矩陣區塊數，完整連送的改善未超過波動。提供 `--reuse-prefix` 作為明示 Metal 增量串流的獨立選項。各工作階段分開保存，不變更預設及 MCP。

## D118　2026-12-19，BlackBear GPU 選字與提前編碼只留在測試建置

[單步回讀與等待](records/2026-12-19-blackbear-selection.md)量到主機等待占單列耗時近 97%，其中大部分是 GPU 在執行模型。保留每步完成後檢查停止條件的機會，只提前綁定下一步命令。GPU 檢查完整詞表並選字後，主機每步只讀 4 位元組。結束時捨棄尚未提交的命令，不多執行一次前向運算。

兩種 Metal 設定各自重播的 2,009 步都選到相同 ID。兩項合用能減少 GPU 執行以外的時間，但固定事件的總耗時在 TensorOps 只有首輪通過，一般 Metal 只有複測通過。單獨使用任一項也沒有同時通過暫定與結尾。依 V06 保留現有同步解碼，不新增 CLI、MCP 或公開 Rust 開關。後續優先量已開放選用的 D116、D117 在原速串流的效果。

## D119　2026-12-19，BlackBear 原速字幕優先選測 INT8，保留 FP32 預設

[六趟原速回放](records/2026-12-19-blackbear-paced.md)在 M5 Max 上各自開啟 TensorOps，使用相同錄音與到達時刻。按正反方向，INT8 暫定交付 P95 改善 20.0% 與 17.4%，結尾改善 22.4% 與 27.9%。每趟 82 筆生成至少 9 步的暫定字幕中各有 79 筆處理較快。兩趟程序記憶體峰值多 736–740 MiB，現有語料無法保證量化對其他輸入的選字影響，繼續明示選用。

前綴重用的暫定交付 P95 一趟改善 13.33 ms，另一趟退步 4.50 ms。兩次都重用了相同的列數。保留 D117 的獨立開關，先量一般 Metal 的原速交付，再決定是否依補齊後的計算量決定何時重用。一般 CLI 和 MCP 維持原設定。

## D120　2026-12-19，BlackBear 一般 Metal 保留兩種選項，TensorOps 優先試驗延後保存

[一般 Metal 六趟原速對照](records/2026-12-19-blackbear-metal-paced.md)共有 1,260 筆暫定字幕，全部在 640 ms 內。INT8 的暫定與結尾交付 P95 在正反兩個次序都達標，程序峰值增加約 735 MiB。前綴重用的暫定交付省 8.22／19.14 ms，高於控制組差距 5.93 ms。結尾正序省 8.00 ms，未超過 26.96 ms 的波動。仍由使用者按記憶體與用途選用。

兩種後端都命中 180 次重用，一般 Metal 每次都減少了補齊後的矩陣區塊，TensorOps 只有 81 次。依 D117 的輸入順序模擬，從完整預填達 64 列起保存，可保留這 81 次機會。若等到超過 64 列才保存，會有 11 次缺少前一個保存點。下一輪以此決定試驗對象。模擬沒有量到實際加速，維持現有推論路徑。

## D121　2026-12-19，TensorOps 延後保存前綴只保留在實驗建置

[滿 64 列才保存](records/2026-12-19-blackbear-tile-prefix.md)將每趟保存次數從 210 降至 98，保留全部 81 次可縮小矩陣區塊的重用。相較每次保存，暫定交付 P95 正序慢 33.09 ms、反序快 16.59 ms，後者小於對照波動 20.69 ms。對完整預填也只有反序改善。兩組對照都未達標，不更動 CLI、MCP 或每次保存的策略。

六趟達到或超過 P95 的 66 筆紀錄中，65 筆位於兩種策略重用相同前綴的階段。去重後的 17 個位置都需要 15–24 步解碼，沒有一筆因前次更新受阻。下一輪優先拆解 INT8 逐步解碼的成本。這 17 個位置只作診斷，速度仍以整批原速交付驗收。

## D122　2026-12-20，BlackBear INT8 維持選用，下一輪獨立驗證詞表輸出

[慢更新的逐步計時](records/2026-12-20-blackbear-int8-stages.md)顯示，INT8 把每步 MLP 投影從 5.22 降至 1.80 ms。關閉派送計數器時，GPU 仍占單列呼叫的 91.5%–93.4%。30 段原速回放的暫定和結尾交付 P95 都超過雙向改善門檻，程序峰值多 736–742 MiB。保留原本的 FP32 預設。

注意力投影占 INT8 派送時間的 20.43%，詞表輸出占 16.70%。後者只有一個矩陣，可以在不變更嵌入或預填的前提下單獨替換最後一次投影。這兩組權重都不能無損轉成 FP16 或 BF16。先在測試建置檢查詞表輸出，任何選字差異都必須先定位，不能只靠解碼變快就採用。

## D123　2026-12-20，BlackBear FP16 詞表輸出只留在驗證建置

[FP16 詞表輸出](records/2026-12-20-blackbear-half-head.md)保留原始 FP32 嵌入與預填。以 INT8 MLP 作為對照，30 段的首組分數、選字和字幕一致。兩趟暫定交付 P95 分別省 17.57 和 7.95 ms。結尾一趟慢 24.00 ms、另一趟快 21.53 ms，皆小於對照重跑差 29.92 ms。程序峰值再增加約 331–336 MiB，暫不加入正式 CLI 或 MCP。

四趟的結尾 P95 都在同一個 1 ms 末包。正序時解碼 GPU 省 14.42 ms，命令編碼及提交至返回扣掉 GPU 合計多 26.59 ms。反序沒有重現。先用載入副本但保留 FP32 投影的第三組對照定位差異，分開觀察前一筆字幕阻塞與本次解碼的成本。

## D124　2026-12-20，保留 FP16 驗證路徑，分開追蹤兩種 GPU 啟動延遲

[解碼命令計時](records/2026-12-20-blackbear-head-windows.md)加入只保留 FP16 副本的對照。單純保留副本時，命令耗時沒有穩定增加。共用同一模型切換投影後，17 個慢更新的單步 GPU 省 0.52–0.62 ms。1 ms 末包的 GPU 省 14.35–19.00 ms，但一次多花時間編碼與等候 GPU，另一次多等前一筆暫定，交付沒有穩定改善。沿用 D123 的實驗範圍。

第二輪首趟末包的額外等待主要出現在 Metal 回報排程結束後。另一組四段首包只有預填的錄音，第二包的第一個單列命令卻在排程中耗時較久，三種設定都有。這是事後觀察，尚未分離錄音內容、位置與等待間隔。下一輪先固定輸入、改變實際間隔，驗證能否重現。

## D125　2026-12-20，長間隔會增加 Metal 排程時間，交付優化優先處理連續解碼

[單列間隔實驗](records/2026-12-20-blackbear-int8-idle.md)在同一段錄音的前兩包固定相隔 640 ms，調整首包前等待。若首包僅有完整預填，延長等待會讓第二包第一個單列命令多等數毫秒。若首包也有單列，未見穩定增加。兩包拉開至 1,280 ms 時，預填本身也會多等。保留測試工具，現有證據無法判明驅動程式或緩衝區的行為。

回查 D122 與 D123 的四趟 INT8 對照，每趟 24 筆符合「前一包僅預填、本包有單列」的暫定都低於交付 P95。最慢 11 筆暫定的單列步數中位數為 18–19。結尾達到 P95 的兩筆固定是 33 ms 和 1 ms 末包，均受到上一筆阻塞。先驗證 D122 中每一步都要執行的注意力投影，保留 FP32 詞表作為對照。暫不加入背景保活或改動服務的權重配置。

## D126　2026-12-20，FP16 注意力投影保留在驗證建置

[單列注意力投影](records/2026-12-20-blackbear-half-attention.md)只替換 22 層的 Q、K、V、O 權重讀取，維持 INT8 MLP、FP32 預填與詞表。30 段共 2,009 步選字一致。原速暫定交付 P95 兩方向分別省 11.38、5.09 ms，超過對照波動 3.77 ms。結尾只省 6.44、10.96 ms，低於波動 15.53 ms。峰值多 289.19、296.86 MiB。保留 `blackbear-validation` 離線範例，不更改正式 CLI 與 MCP。

反序 1 ms 末包的解碼 GPU 少用 18.75 ms，主機編碼命令卻多用 13.53 ms。末包處理多花 0.84 ms，交付改善來自少等上一筆。下一步先分離保留矩陣與切換讀取的成本，核對兩個短末包的命令編碼和前筆阻塞。

## D127　2026-12-20，保留逐層計時，暫不改注意力命令編碼

[短末包對照](records/2026-12-20-blackbear-host-encode.md)分開驗證多持有 297 MiB 與切換 FP16 注意力投影。1 ms 末包的同模型四對命令編碼差值為 −0.247、−0.645、−1.260、+0.126 ms，未能穩定重現 D126 反序時增加的 13.53 ms。兩個沒有讀取 FP16 的慢案例，差異遍及所有步驟。解碼 GPU 的節省未能在同模型對照中穩定縮短交付。保留測試探針，維持 D126 的預設與實驗界線。接續單獨驗證 INT8 MLP 的 gate、up 與 SwiGLU 合併派送。

## D128　2026-12-20，單列 INT8 MLP 合併派送只供驗證

[合併 gate、up 與 SwiGLU](records/2026-12-20-blackbear-fused-mlp.md)沿用同一份 INT8 權重，5,120 個合成輸出逐位元相同，30 段選字與字幕一致。實測每步省 58 次派送，固定案例的單列 GPU 約快 2.1% 至 2.5%。原速反序暫定交付 P95 慢 0.94 ms，結尾只快 1.57 ms。兩項皆未通過雙向門檻。只在 `blackbear-validation` 範例提供 `--fused-mlp`，不更動正式 CLI、MCP 或 INT8 預設行為。下一輪分開驗證 INT8 和既有 K/V 預取的組合。

## D129　2026-12-20，INT8 逐步解碼搭配 K/V 預取只通過結尾交付

[單列 INT8 與 K/V 預取](records/2026-12-20-blackbear-int8-prefetch.md)沿用原注意力的加總順序。30 種長度逐位元相符，30 段逐步選字與整合案例皆通過。原速結尾交付 P95 兩方向都縮短，超過對照重跑差。暫定反序縮短 3.54 ms，低於對照重跑差 5.77 ms。連送複測的單步 GPU 約快 8%，不足以判定暫定交付達標。只開放驗證範例的 `--int8-prefetch`，正式 CLI 和 MCP 不變。D126 的 FP16 注意力投影只通過暫定，下一輪量測兩者組合。

## D130　2026-12-20，單列 FP16 注意力投影與 K/V 預取同開通過原速對照

[四組交叉驗證](records/2026-12-20-blackbear-attention-prefetch.md)固定 INT8 MLP、FP32 詞表與完整預填。雙開相對 INT8 對照的暫定交付 P95 正反序省 23.71、24.11 ms，結尾省 47.05、69.58 ms，超過各自重跑差。程序峰值多 286.56、291.11 MiB。相對只開其中一項，只有結尾通過雙向門檻。八趟結尾 P95 落在同一個末包，主機編碼時間也有波動。只在 `blackbear-validation` 範例允許同開 `--half-attention --int8-prefetch`，保留正式介面，先調換程序與錄音順序驗證。

## D131　2026-12-20，調換回放順序後結尾改善重現，暫定未通過兩輪

[回放順序](records/2026-12-20-blackbear-playback-order.md)改由雙開組在首尾、INT8 MLP 對照在中間。先測原順序，再把起點移七段。結尾交付 P95 四對都超過重跑差。原順序暫定只省 19.13／14.44 ms，低於對照重跑差 24.58 ms。左移後省 20.89／13.44 ms，皆高於重跑差 11.54 ms。依事前門檻維持驗證選項。原順序兩趟對照的 210 筆暫定有 158 筆第一趟較慢，下一輪先交錯重播相同輸入，拆開主機等待與 GPU 時間。
