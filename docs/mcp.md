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

`--models-dir` 指向下表各目錄的共同上層。`--models` 可用逗號列出允許的模型 ID。省略時按本機檔案、編譯功能與讀檔權限選擇。服務只在啟動時檢查代表檔案是否存在，第一次呼叫才執行完整版本與內容驗證。明確指定缺少的模型會使啟動失敗。

| 工具 | 模型 ID 與資產 | 呼叫參數範例 |
|---|---|---|
| `list_models` | 列出本程序已設定的模型 ID | `{}` |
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

### 多個 Agent 會共用模型嗎？

快取以服務程序為單位。兩個 Agent 各自啟動 `openformosa-mcp` 時，即使指定同一個權重目錄，仍會各自載入、初始化模型。兩個程序可以同時接收請求，實際吞吐量取決於裝置和負載。

同一程序可以同時接收多筆請求，推論逐筆執行。連續呼叫同一模型只需載入一次，每筆有獨立的推論狀態。切換模型時會釋放上一個，因此依序呼叫 Flash、V2、Flash 會載入三次。閒置預設 300 秒後釋放，可設定 1 到 86,400 秒。

執行中的工作之外最多等候四筆。收到 `Queue full` 時請稍後重試。取消可跳過排隊工作，載入和單次硬體運算期間可能仍要等到下一個檢查點。關閉 stdin 可結束服務。

[實機驗證與限制](records/2026-12-18-native-mcp.md) · [開發交接](handoff.md)
