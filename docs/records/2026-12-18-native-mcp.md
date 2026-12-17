# 2026-12-18．I15 原生 MCP 與常駐推論

## 對照與目的

[R11](../requirements.md)、[S11](../spec.md#s11-原生-mcp)、[I15](../implementation.md)、[V11](../validation.md#v11-原生-mcp)、[D111](../decisions.md)。在 `fd24637` 上開始。目標是讓 Agent 啟動一個本機程序，沿用六款模型的已驗證資產和原生加速。範圍限 stdio，沒有容器、網路監聽或對外發行作業。

## 實作與選擇

- [獨立套件](../../crates/mcp/Cargo.toml)使用官方 [Rust SDK](https://github.com/modelcontextprotocol/rust-sdk) `rmcp 3.15.0` 的 server 與 transport-io，沿用原本的 CLI 預設建置範圍。非同步通訊和推論分開，避免將持有 Metal 物件的模型跨執行緒搬移。
- [工具清單](../../crates/mcp/src/catalog.rs)由實際目錄、啟用的功能與允許清單決定。列舉只讀代表檔案的中繼資料。呼叫時先檢查參數與輸入，第一次使用模型才載入。模型切換先卸載再驗證下一款，降低同時持有兩組權重的機會。若新模型載入失敗，舊模型下次也需重載。
- [服務](../../crates/mcp/src/main.rs)接受一筆處理中和四筆等待中的工作。隊滿立即回報，列舉工具和查詢模型不用排隊。取消時關閉回應通道。工作執行緒跳過已取消的工作，另在載入前後和 Flash 長音檔各區塊間檢查。無法中斷已提交的 GPU 工作。
- [推論](../../crates/mcp/src/engine.rs)以開啟的目錄描述符配合 `openat`、`NOFOLLOW` 和單一檔名讀取普通檔案。先開檔，再交給[圖片解碼器](../../crates/runtime/src/sikadeer/image.rs)和[共用 WAV 模組](../../crates/runtime/src/wav.rs)。這保留 CLI 的 ASR 縮放、兩種 TTS 取整及 V2 浮水印檢查。文字、音訊都經 stdio 回傳，沒有模型下載或任意寫檔工具。
- [使用方式](../mcp.md)包含設定輸出和五個工具。`--print-config` 只列印 JSON，明列啟用模型，日後新增權重不會自動擴大該設定的範圍。保護 `.mcp.json` 和 `mcp.json`，發行清單不收錄設定輸出。回退時可繼續單獨建置和使用 `openformosa-rs`。

## 重跑與結果

Apple M5 Max、macOS 26.7.3、Rust 1.100.1、OpenCV 5.1.0。從工作區根目錄執行。下列命令中只有指定 `--include-ignored` 的測試需要本機模型。實機案例依[來源](../sources.md)和[模型手冊](../mcp.md)準備固定版本，輸入、輸出和 SHA-256 採用 [D100 花蓮示範](2026-12-17-demos.md)及[發行清單檢查器](../../tools/check_release.py)的三個檔案。測試直接啟動執行檔，透過 stdin、stdout 通訊，另看 stderr 診斷。

```sh
cargo fetch --locked
cargo fmt --all -- --check
cargo test --release --locked --offline --workspace --all-targets
cargo test --release --locked --offline --workspace --all-targets --all-features
cargo clippy --release --locked --offline -p openformosa-mcp --all-features --all-targets --no-deps -- -D warnings
cargo test --release --locked --offline -p openformosa-mcp --features ocr -- --include-ignored --nocapture --test-threads=1
python3 -B tools/check_plan.py
python3 -B -m unittest discover -s tools
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

| 案例 | 預期 | 實際 | 判定 | 證據 |
|---|---|---|---|---|
| V11 交握 | 舊版和新版均可列舉及呼叫工具 | `2025-11-25` 初始化及 `2026-07-28` 探索均成功，EOF 正常結束 | 通過 | [stdio 測試](../../crates/mcp/tests/stdio.rs) |
| V11 輸入範圍 | 禁止目錄外讀取和無效快照 | 路徑、符號連結、隱藏檔、錯誤音訊、損壞快照與越權參數均拒絕，之後仍可查詢模型 | 通過 | [目錄測試](../../crates/mcp/src/engine.rs)及 stdio 測試 |
| V11 常駐 | 重用 Flash，再於閒置後釋放 | CPU 設 1 秒閒置，三筆快取命中為 false、true、false，最後一筆前等待 1.3 秒。切換到完整版再切回 Flash 也重新載入 | 通過 | `cpu_cache_and_idle_expiry` 與 `native_demos` |
| V03、V11 原生輸出 | 六款在 Metal 上重現示範 | 兩款辨識、續寫、OCR 逐字符合。V1 48 kHz 與 V2 16 kHz 音訊區塊解碼後，兩份 WAV 的 SHA-256 均等於示範檔。V2 回報 AudioSeal | 通過 | `native_demos` |
| V11 雙用戶端 | 各程序獨立載入 Flash，後續請求重用 | 兩個 stdio 程序各送兩筆，送完四筆才讀回應。兩個程序各記錄一次 Metal 載入、一次快取命中，四份逐字稿都符合示範 | 通過 | `concurrent_clients_have_separate_model_caches` |
| V11 工作區 | 預設及完整建置不破壞原有功能 | 預設 247 通過、47 略過。完整 257 通過、56 略過。另跑 MCP 含實機 7 通過 | 通過 | 上方 Cargo 命令 |

雙用戶端測試核對兩個程序各自的請求 ID、後端、逐字稿和命中次數，允許回覆順序不同。這能確認模型實例的重用範圍，沒有量測兩程序在 GPU 上的執行重疊，也無法據此推算實體記憶體消耗倍數。

首輪新版探索測試誤讀舊版的 `serverInfo`。檢視實際 JSON 後改核對 `result._meta["io.modelcontextprotocol/serverInfo"]`，兩種流程分開驗收。這項修正只涉及測試。

發行檢查先擋下尚未列入清單的新檔，補登後又指出工作區名稱不符。已審核八個新檔，改為比對五個本機套件的完整集合，並在測試中確認未知套件會遭拒。41 項 Python 測試、177 個 Cargo 套件的授權和 347 個公開檔案均通過檢查。

### Flash 跨視窗和取消

把 2.68 秒的 V2 示範接續八次，使用 CPU 比對 CLI 和 MCP。21.44 秒超過 Flash 的 17.92 秒視窗，兩邊的 90 字逐字稿完全相同。第二次傳入相同音檔後要求取消，stderr 顯示取消，隨後只收到第三次的結果，快取命中且逐字稿相同。這只驗證該次取消和後續狀態，沒有量測取消延遲上限。

```sh
cargo build --release --locked -p openformosa-rs -p openformosa-mcp
python3 -B - <<'PY'
import json, subprocess, tempfile, time, wave
from pathlib import Path

with tempfile.TemporaryDirectory(dir=".local") as folder:
    clip = Path(folder) / "long.wav"
    with wave.open("docs/demos/bluemagpie-v2.wav", "rb") as src, wave.open(str(clip), "wb") as out:
        out.setparams(src.getparams())
        out.writeframes(src.readframes(src.getnframes()) * 8)
    expected = subprocess.check_output([
        "target/release/openformosa-rs", "asr", "--device", "cpu",
        "--model", ".local/blackbear-flash-fp32", "--input", clip
    ], text=True, timeout=60).strip()
    command = ["target/release/openformosa-mcp", "--models-dir", ".local", "--input-dir", folder,
               "--models", "flash", "--device", "cpu"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as server:
        def send(method, params, seq=None):
            msg = {"jsonrpc": "2.0", "method": method, "params": params}
            if seq is not None:
                msg["id"] = seq
            print(json.dumps(msg), file=server.stdin, flush=True)

        send("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                            "clientInfo": {"name": "long-audio", "version": "1"}}, 1)
        assert json.loads(server.stdout.readline())["id"] == 1
        send("notifications/initialized", {})
        args = {"name": "transcribe_audio", "arguments": {"filename": clip.name}}
        send("tools/call", args, 2)
        assert json.loads(server.stdout.readline())["result"]["structuredContent"]["text"] == expected
        send("tools/call", args, 3)
        time.sleep(0.04)
        send("notifications/cancelled", {"requestId": 3, "reason": "stop"})
        send("tools/call", args, 4)
        reply = json.loads(server.stdout.readline())
        data = reply["result"]["structuredContent"]
        assert reply["id"] == 4 and data["cache_hit"] and data["text"] == expected
        print(len(expected), data["cache_hit"])
        server.stdin.close()
        assert server.wait(timeout=5) == 0
PY
```

### 獨立用戶端

另以 Node.js 24.13.1 和 `@modelcontextprotocol/sdk` 1.31.0 讀取服務產生的設定，用 CPU 送出 Flash 請求。第一次逐字稿為「早安今天一起去花蓮看海」。一次並送 12 筆時，5 筆完成、7 筆回報忙碌，後續請求仍命中快取。這是一次觀察，比例會受送件時序影響。用戶端測試工具不屬於服務依賴。

以下為可從根目錄重跑的方式。已有該版 SDK 可直接在其安裝目錄執行 Node.js 部分。

```sh
cargo build --release --locked -p openformosa-mcp
root="$PWD"
work=$(mktemp -d .local/mcp-client.XXXXXXXX)
(
  cd "$work" || exit 1
  npm install --ignore-scripts --no-audit --no-fund @modelcontextprotocol/sdk@1.31.0
  node --input-type=module - "$root" <<'JS'
import { Client } from "@modelcontextprotocol/sdk/client/index.js"
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js"
import { execFileSync } from "node:child_process"
const root = process.argv[2]
const config = JSON.parse(execFileSync(root + "/target/release/openformosa-mcp",
  ["--models-dir", root + "/.local", "--input-dir", root + "/docs/demos",
   "--models", "flash", "--device", "cpu", "--print-config"], {encoding: "utf8"}))
const client = new Client({name: "openformosa-smoke", version: "1.0.0"})
await client.connect(new StdioClientTransport(config.mcpServers.openformosa))
try {
  console.log((await client.listTools()).tools.map(t => t.name))
  const run = () => client.callTool({name: "transcribe_audio", arguments: {filename: "bluemagpie-v2.wav"}})
  console.log((await run()).structuredContent)
  const batch = await Promise.all(Array.from({length: 12}, run))
  console.log(batch.filter(r => !r.isError).length, batch.filter(r => r.isError).map(r => r.content[0].text))
  console.log((await run()).structuredContent)
} finally {
  await client.close()
}
JS
)
```

## 留給下一位

本次沒有比較跨裝置效能，也沒有量測小記憶體 Mac 在長時間切換後的常駐集。快取命中和卸載表示模型物件的生命週期，不能證明系統已歸還所有記憶體。下一步依[交接](../handoff.md)對照小記憶體 Mac，補測完整版辨識、合成期間的取消與不同 Agent 的音訊播放。完成前 I15 維持部分完成。
