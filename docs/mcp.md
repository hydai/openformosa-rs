# 在 Mac 上把 OpenFormosa 接到 Agent

`openformosa-mcp` 是一個獨立的 Rust 執行檔。支援 [MCP stdio](https://modelcontextprotocol.io/specification/latest/basic/transports/stdio) 的用戶端負責啟動與關閉程序。它直接呼叫和 CLI 相同的 [runtime](../crates/runtime/src/lib.rs)，不開網路埠，不下載權重，也不要求常駐的背景服務。

## 第一次連線

先按[首頁](../README.md#快速開始)準備一個模型。Barbet 可直接用快速開始的目錄。要試聽寫，請按 [Flash 手冊](flash.md) 準備 `.local/blackbear-flash-fp32`。每款模型的權限與首次轉檔需求見[來源清單](sources.md)。

從專案根目錄產生設定。

```sh
cargo build --release --locked -p openformosa-mcp
target/release/openformosa-mcp --models-dir .local --input-dir docs/demos --print-config
```

1. 把輸出的 `openformosa` 項目合併到用戶端的 `mcpServers`。若用戶端有自己的格式，分別填入 `command` 和 `args`，傳輸選 stdio。保留其他伺服器的設定。
2. 讓用戶端重新連線，確認工具清單有 `list_models`。請 Agent 呼叫它，核對允許使用的模型。
3. 若有 `flash`，可以說「用 OpenFormosa 的 transcribe_audio 辨識 bluemagpie-v2.wav，原樣列出逐字稿」。這段[合成語音](demos/bluemagpie-v2.wav)的 Flash 結果為「早安今天一起去花蓮看海」。若只有 `barbet`，可請它用 `generate_text` 續寫「搭上開往花蓮的火車，窗外的」，限制 8 個 token。

`--print-config` 印出絕對路徑和當前模型清單，隨即結束。它不會修改用戶端，也不會載入權重。模型目錄或執行檔搬家、增加模型、改變讀取範圍後，請重新產生設定。輸出含本機路徑，請留在本機。直接執行服務時要去掉 `--print-config`，等待 stdin 訊息時畫面會是空白。

### 只開放特定工具

只想提供語音辨識時可用下列設定。專案隨附的示範目錄可換成專給 Agent 讀取的資料夾。

```sh
target/release/openformosa-mcp --models-dir .local --input-dir docs/demos \
  --models flash --device auto --idle-seconds 300 --print-config
```

如果只想提供續寫或合成，省略 `--input-dir` 即可關閉所有讀檔工具。要辨識圖片，先裝 [OpenCV 5 與 pkg-config](sikadeer.md)，再用 `cargo build --release --locked -p openformosa-mcp --features ocr` 建置並重新產生設定。原本的 CLI 建置不會引入 MCP 服務。

## 工具與模型

`--models-dir` 指向下表各目錄的共同上層。`--models` 可用逗號列出允許的模型 ID。省略時按本機檔案、編譯功能與讀檔權限選擇。服務在啟動時檢查代表檔案是否存在，第一次呼叫或預載時執行完整版本與內容驗證。明確指定缺少的模型會使啟動失敗。

| 工具 | 模型 ID 與資產 | 呼叫參數範例 |
|---|---|---|
| `list_models` | 列出服務已設定的模型 ID 和快取統計 | `{}` |
| `transcribe_audio` | [flash](flash.md) · `blackbear-flash-fp32` | `{"filename":"bluemagpie-v2.wav","language":"zh"}` |
| `transcribe_audio` | [blackbear](blackbear.md) · `blackbear-full-fb9e3fb` | `{"filename":"bluemagpie-v2.wav","model":"blackbear"}` |
| `synthesize_speech` | [v2](bluemagpie-v2.md) · 共用上層的 V2 資產組 | `{"text":"早安，今天我們一起去花蓮看海。","model":"v2"}` |
| `synthesize_speech` | [v1](bluemagpie.md) · `magpie-fp32` | `{"text":"早安。","model":"v1"}` |
| `generate_text` | [barbet](native.md) · `barbet-sft-75c13b1` | `{"prompt":"搭上開往花蓮的火車，窗外的","max_new_tokens":8}` |
| `ocr_image` | [sikadeer](sikadeer.md) · `sikadeer-e6c04dc` | `{"filename":"hualien.png"}` |

- **辨識**接受最長 300 秒、16 kHz、單聲道 PCM16 WAV，回傳最後逐字稿。預設優先用 `flash`。語言可選 `zh`（預設）、`nan`、`hak`、`en`、`ja`、`auto`。需要即時字幕時仍可用 CLI 的 `--stream`。
- **合成**每次 1 到 80 個字元，優先用 `v2`。回傳 MCP 的 `audio/wav` 音訊區塊，資料為 Base64。用戶端須能接收音訊。服務不寫出檔案。V2 以 16 kHz 輸出並保留 AudioSeal，V1 以 48 kHz 輸出且不使用研究語者。兩者均採 CLI 預設的 CPU 亂數。公開使用前請看[授權說明](../THIRD_PARTY_NOTICES.md)。
- **續寫**輸入最多 4,096 個字元，採 greedy 解碼。新 token 預設 64，上限 256，仍受模型上下文長度限制。
- **圖片**採整張文字模式，上限 96 個新 token。輸入限 JPEG 或 PNG，最多 32 MiB、2,400 萬像素。
- **檔案範圍**由啟動服務的人選擇。用戶端只提供該目錄第一層的普通檔名。禁止子目錄、絕對路徑、隱藏檔和符號連結。請使用專用目錄。推論留在 Mac，連接的 Agent 仍能取得工具回傳的內容。

## 看懂回應與資源用量

`structuredContent` 的 `model`、`backend`、`cache_hit` 分別表示本次模型、主推論後端及是否重用常駐模型。文字結果在 `text`。同一份 JSON 也以文字區塊回傳。工具失敗時檢查 `isError` 和說明，詳細診斷留在 stderr。

多數情況下可沿用預設的 `--device auto`。服務優先選用 Metal，支援的模型可依裝置選擇 TensorOps，初始化失敗時依既有模型規則回退。另可指定 `cpu` 或 `metal`。指定 `metal` 時不會自動改為 CPU 推論。前後處理、V2 音色和浮水印仍可在 CPU 執行。

## 多個 Agent 共用模型

若只有一個 Agent，沿用上面的 stdio 設定即可。每個程序預設只留一款模型，切換時會重載。若多個 Agent 各自使用這份設定，就會分別載入同一份權重。

要讓它們共用，請用**同一個 macOS 帳號**啟動一個服務。以下只開放快速開始的 Barbet，在四個位置間連續補入新請求。先在第一個終端機從專案根目錄執行，等 stderr 顯示 `OpenFormosa listening`。

```sh
mkdir -p -m 700 .local/mcp
target/release/openformosa-mcp --models-dir .local --models barbet \
  --listen .local/mcp/agent.sock --preload barbet --batch-mode continuous
```

另一個終端機從同一目錄產生 Agent 設定。

```sh
target/release/openformosa-mcp --models-dir .local --models barbet \
  --listen .local/mcp/agent.sock --print-config
```

將輸出的同一個 `openformosa` 項目交給各 Agent。每個 Agent 執行 `openformosa-mcp connect <socket 絕對路徑>`，仍透過 stdio 交握。它們各有一條獨立的 MCP 連線。關閉其中一個 Agent 不會停止服務。用 Ctrl-C 或 SIGTERM 結束服務。若上次因強制終止留下 socket，先確認服務已停止，再處理舊檔或選另一個名稱。路徑過長時請縮短目錄或檔名。

**權限範圍**由啟動服務的人決定。socket 的父目錄須由目前帳號持有且不開放群組或其他人。兩端檢查對方的使用者 ID，服務最多同時接受 32 條連線。這些 Agent 都能呼叫相同的模型、讀取相同的輸入目錄並查詢快取統計。請只連接受信任的 Agent。不同權限的工作應分開啟動服務，使用不同 socket 與輸入目錄。服務沒有網路埠或跨帳號登入功能。

### 預載和記憶體

例如要同時預載 Flash 和 Barbet，可把第一個終端機的啟動命令換成下列設定。相同 socket 的 Agent 可沿用橋接命令並重新連線。

```sh
target/release/openformosa-mcp --models-dir .local --input-dir docs/demos \
  --listen .local/mcp/agent.sock --models flash,barbet --preload flash,barbet \
  --max-resident 2 --parallelism 2 --batch-mode continuous
```

- `--models` 控制哪些模型可以使用。`--preload` 選擇啟動時先驗證並載入的子集，省略則按需載入。預載會延後第一次交握，之後照常參與回收。預載失敗或超出限制時服務不會開始接單。
- `--max-resident` 限制常駐款數，範圍 1 到 6。共用模式預設 6，獨立 stdio 預設 1。預設閒置 300 秒自動釋放，`--idle-seconds` 可設 1 到 86,400。
- `--budget-mib` 限制各模型的預留量總和。Mac 上共用模式或多模型快取在啟動時取實體記憶體的 60% 與 free 加 inactive 的 75% 兩者較小值。取不到可回收頁數時採實體記憶體的 37.5%。單模型 stdio 預設不加此限制。這是啟動時的估計，無法限制實際 RSS 或保證不會換頁。
- 缺空間時優先卸載最久沒用的閒置模型。執行中或已有工作交給它的模型會保留。無法騰出空間時依序等候，單款就超出預算則回報錯誤。模型切換若因權重損壞而失敗，被卸載的模型下次需重載。

| 模型 | Flash | Barbet | BlackBear | SikaDeer | V1 | V2 |
|---|---:|---:|---:|---:|---:|---:|
| 預留 MiB | 768 | 9,216 | 11,264 | 9,216 | 9,216 | 10,240 |

六款合計 49,920 MiB。機器資源不足時，請先減少預載款數。用 `list_models` 查看 `cache.resident`、累計成功載入次數 `loads`、`budget_mib` 與 `reserved_mib`。`in_flight` 含已交給模型執行緒的所有工作，`pending` 是排程器內尚未交付的工作。這兩個數字不代表 GPU 同時執行的筆數。

### 並行與批次

`--parallelism` 控制同時處理請求的不同模型數，預設 2，可設 1 到 6，仍受預算和常駐上限約束。每款模型只有一份實例。辨識、OCR 和語音合成各自逐筆執行。不同模型可同時工作，共用同一顆 GPU 時仍會競爭資源。

Barbet 可用 `--batch-mode` 選擇續寫排程。每筆提示詞先單獨處理，解碼時合併矩陣投影。各自保有位置、注意力快取和 Mamba 狀態。

| 模式 | 行為 |
|---|---|
| `serial`（預設） | 每次完成一筆。單一請求不等候湊批 |
| `dynamic` | 一起開始的一批全部結束後，再接下一批 |
| `continuous` | 每步解碼前可將排隊請求補入空位，適合長短交錯的請求 |

後兩者的 `--batch-size` 為 2 到 4，預設 4。開始一批時最多等 `--batch-wait-ms` 毫秒，預設 2，可設 0 到 50。回應會附上該筆最大解碼寬度 `batch_peak`、參與多人解碼步數 `batched_steps`、是否中途補入 `refilled`。服務的 `cache.packed_steps` 每次合併解碼只計一次。

所有連線合計最多四筆等候工作。收到 `Queue full` 時請稍後重試。取消只影響該連線的對應請求。可跳過排隊工作，批次解碼會在下一次檢查時釋放位置，無法立即中斷已提交的運算或模型載入。

[共用服務實測與限制](records/2026-12-18-shared-inference.md) · [獨立 stdio 驗證](records/2026-12-18-native-mcp.md) · [開發交接](handoff.md)
