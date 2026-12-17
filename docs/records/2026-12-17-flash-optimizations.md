# 2026-12-17．I13 BlackBear-Flash 的 Metal 串流與載入優化

## 對照與目的

[R03、R05、R09](../requirements.md) · [S03、S05、S09](../spec.md) · [I07、I13](../implementation.md) · [V05、V09](../validation.md) · [D103](../decisions.md)

[D101](2026-12-17-performance.md) 的短語音測試中，MPS 為 33.5 ms，Rust 一般 Metal 為 35.4 ms。[D102](2026-12-17-flash-gpu.md) 指出首段初始化和後續矩陣運算影響不同。這次要求每句仍可建立新 session，保留 FP32、輸入長度上限、逐幀與事件結果。重跑時須勝過同批舊路徑、正反順序皆有改善，並把程序啟動與常駐推論拆開。

## 實作與選擇

- `db06ab9` 的 [MetalOptions](../../crates/runtime/src/flash/session.rs) 讓 `asr` 的 auto 和 metal 優先嘗試 TensorOps。macOS 26 與 Metal 4 都符合時，合適的矩陣才派送 FP32 TensorOps。準備失敗會附理由改試一般 Metal。舊 API `Model::metal` 的布林值仍明確指定是否使用 TensorOps。強制與停用方式見[使用手冊](../flash.md)。
- [模型工作區](../../crates/runtime/src/flash/network.rs)按六種語言模式分別保存唯讀提示投影。[Stage](../../crates/runtime/src/flash/stack.rs) 的增量歷史獨立。使用中的 session 各自持有緩衝區，結束並釋放後最多保留一份最大的閒置工作區，重新綁定語言。第一次編碼至少配置 192 列，容納 6 個完整區塊。超過時按需加倍或直接滿足當次補齊的列數，最多 896 列。對應聲學與 CTC 緩衝區約 11.9 至 55.6 MiB，為配置量估算，未含權重、提示、驅動程式或其他 session。長音訊仍可滑動視窗。
- [flash_greedy](../../crates/runtime/src/flash/encoder.metal) 與投影共用同一批命令。每個 SIMD 群組 32 個執行緒，對未提交的幀加上偏差，取最高分並用最小 ID 解決平手。任一值非有限就回傳無效標記，由 Rust 拒絕該批。這句含重算尾幀共取回 138 列，每列從 8,192 個 FP32 分數改成 1 個可精確表示的 FP32 ID。主機讀回量由 4,521,984 降為 552 bytes。仍計算完整 CTC 投影，Apple 統一記憶體的實際匯流排流量未測。CPU 繼續處理尾幀、跨段重複與文字解碼。
- `ba726c2` 的 [CLI](../../crates/cli/src/asr.rs) 在主執行緒準備 Metal，另開一條執行緒做原有的本機權重與 tokenizer 驗證。若無法開執行緒就循序執行。驗證錯誤仍優先以代碼 3 回報，成功後才上傳權重。CPU 路徑保持循序。
- `1abd6e4` 更新[測速範例](../../crates/cli/examples/readme_bench.rs)與[分項工具](../../tools/reference/flash_profile.py)。保留 D102 原有的對照組。一般測速使用目前預設，每次都從空白音訊狀態開始，未保存示範答案。

## 重跑與結果

M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1。上游 `093daca8`、PyTorch 2.15.0、[FP32 權重](../../references/blackbear-flash.json) `a5e204d6`，SHA-256 為 `c8944f84ce501e1e2b9d0f37476bdf5a7b8be193da90cb24e82e3a403f6de33f`。[輸入 WAV](../demos/bluemagpie-v2.wav) SHA-256 為 `a94bcb2106b9cd7217cec76089b33a6a0883621cabf92390d11db52cfa689b57`。16 kHz 國語、greedy CTC、batch 1。兩邊收到相同的 4 包 10,240 樣本及末包 1,920 樣本。沿用 D101 的 4 執行緒設定。常駐組排除讀檔、載入與等待音訊的時間。首段代表收到 640 ms 語音後至取得第一次輸出的運算時間。

### 配對測速

前兩列各重啟程序三次，每次暖機 6 對，再交錯先後順序 48 對。每對都核對四個新增文字與最後逐字稿。列出所有正式回合的中位數，兩組使用不同程序，時間不能跨列相減。

| 比較條件 | 對照，ms | 新版，ms | 新版較快 | 逐對節省時間中位數，ms |
|---|---:|---:|---:|---:|
| 原版 PyTorch MPS 對 Rust 預設 | 33.106 | 25.022 | 144/144 | 8.122 |
| Rust `6f74440` 一般 Metal 對新版預設 | 34.811 | 25.296 | 144/144 | 9.229 |
| 舊版對新版，每次連做三句的合計 | 101.461 | 74.616 | 16/16 | 26.870 |
| 舊版對新版，每次送件前閒置 100 ms | 73.816 | 55.707 | 16/24 | 17.728 |

對上游的三批倍率依序為 1.318×、1.325×、1.341×。對舊版，舊版先跑的 72 對與新版先跑的 72 對分別節省 9.149 和 9.237 ms。後兩列各先暖機 4 對，計算請求內耗時，不含刻意等待的 100 ms。間歇測試兩種順序各有 8/12 對較快，波動較大。

[首頁](../../README.md)另按 D101 方法重跑 CPU 和 GPU 兩組，各暖機 2 對、測 8 對。MPS 33.7（32.6–34.7）ms，Rust Metal 25.3（25.1–26.3）ms，**1.33×**。CPU 依序為 218.5（214.0–234.2）和 118.6（116.4–122.1）ms，**1.84×**。每組 8/8 輸出相同，Rust 均較快。CPU 實作未套用本次 GPU 優化，與 D101 的 CPU 數值差異不能當成改動效果。

### 首段與各項貢獻

分項測試中，每條路徑各用一個常駐程序。五組用十種排列，一般 Metal 的三組對照用六種排列。各先暖機一輪排列，再實測 60 回合，獨立重啟三次，共 180 回合。各欄分別取中位數或 p95，單位為 ms。工具多記錄了逐事件時間與幀 ID，故以下數字與配對測速分列。

| 五組輪替 | 首段 | 後續 | 整句 | 整句 p95 | 快過同輪 MPS |
|---|---:|---:|---:|---:|---:|
| 原版 MPS | 6.747 | 27.078 | 33.777 | 39.410 | — |
| `fresh` 一般 Metal，原始配置與 CPU 選字 | 8.144 | 25.961 | 34.115 | 42.679 | 56/180 |
| `tensor` 加入 TensorOps | 7.891 | 20.199 | 28.105 | 35.846 | 177/180 |
| `tensor_pool` 再重用投影與工作區 | 6.080 | 20.092 | 26.164 | 33.425 | 178/180 |
| `tensor_auto` 預設，另加 GPU 選字 | 5.802 | 19.256 | 25.061 | 31.065 | 178/180 |

逐輪相減再取中位數，三步各節省 5.971、1.941、1.097 ms。TensorOps 在五次事件的實際派送為 `[0, 46, 0, 46, 0]`。重用讓第一段少 1.812 ms。改由 GPU 選字後，GPU 時間中位數從 21.483 增到 21.760 ms，但整句縮短。各組五次文字一致，各 Rust 組的逐事件幀 ID、CTC ID 也完全一致。

關閉 TensorOps 的獨立三組對照中，MPS、原始配置與新版一般 Metal 的整句中位數為 33.770、34.198、30.868 ms。新版首段為 5.820 ms，整句 p95 為 32.175 ms，快過另外兩組各 180/180 回合。這是同一台 M5 Max 強制停用 TensorOps 的結果。

### CLI 啟動與驗收

第一次試作只改善推論，連續重新啟動程序時舊版和新版的中位數為 183.6 和 189.1 ms。切換執行檔後的首輪受順序影響，在另一批切回並行載入版本時，首輪約 221.0 ms，緊接三次啟動約 160.9 ms。為隔離載入方式的影響，最後固定同一支執行檔、相同 GPU 及輸入，只切換 `--serial-load`。每次從建立程序前計到退出，含讀檔、權重驗證、GPU 初始化、推論與 JSON 輸出。暖機 4 對後跑 32 對，循序 187.0 ms、並行 161.2 ms，正反順序各 16/16 對較快。檔案及系統快取未清空，未測重開機後首次啟動。

| 案例 | 預期 | 實際 | 判定 | 證據 |
|---|---|---|---|---|
| V05 合成資料 | 同分取小 ID，拒絕非有限分數，跨語言不殘留狀態 | CPU、Metal、TensorOps 通過，含 307,591 個樣本的滑窗 | 通過 | [緩衝與選字](../../crates/runtime/src/flash/network.rs)、[串流](../../crates/runtime/src/flash/tests.rs) |
| V05 授權資料 | 逐幀、CTC、文字一致，logits 在容差內 | 30 段國語、臺語及混講共 144.91 秒，三後端整段與串流均無錯幀，最大絕對差小於 0.00040，最大 RMSE 小於 0.000025 | 通過 | [驗收程式](../../crates/runtime/src/flash/tests/release.rs) |
| V03、V05 CLI | 預設和可停用選項保持輸出與錯誤碼 | 16 種開關組合的五次事件與舊版逐位元組相同，六種語言模式的整段及串流也逐一相同，缺模型回傳 3 | 通過 | [CLI](../../crates/cli/src/asr.rs) |
| V06 共用聲學層 | 完整版維持增量與整段一致性 | BlackBear 的合成權重 `full_parity` 通過 | 通過 | [完整版測試](../../crates/runtime/src/blackbear/tests.rs) |
| V09 效能 | 相同工作量與輸出，兩種順序都改善 | 常駐及載入分開配對，結果如上 | 通過 | [測速程式](../../tools/reference/compare_demos.py) |

授權資料沿用 session，每段只測一次。210 個完整區塊的 p95 為一般 Metal 9.900 ms、TensorOps 9.314 ms。前一版試作在同一批音訊分別量到 13.655 和 14.469 ms。這批以正確性為主，長語音尾延遲仍需更多重複量測，沒有同時量測上游 MPS。

### 重跑命令

在專案根目錄按 [D101](2026-12-17-performance.md#準備上游環境) 準備 Barbet 的 Python 環境、固定版 Flash 原始碼及 [Flash 權重](../flash.md)。範例編譯需要 OpenCV 5 和 pkg-config。先建立獨立的 Cargo 目錄，再依序執行。無 Metal 4 時略過 `--optimizations`，保留 `--ordinary-metal`。重跑 D102 的新建與重設對照，可直接省略模式選項，支援 Metal 4 時也可改用 `--tensor-ops`。

```sh
out=$(mktemp -d .local/flash-optimized.XXXXXXXX)
export CARGO_BUILD_BUILD_DIR="$PWD/$out/build" CARGO_TARGET_DIR="$PWD/$out/target"
export RUSTC_WRAPPER=''
cargo build --release --locked -p openformosa-rs --features ocr \
  --bin openformosa-rs --example readme_bench
for run in 1 2 3; do
  python3 -B tools/reference/flash_profile.py --optimizations --cycles 6 \
    > "$out/five-$run.jsonl" || break
  python3 -B tools/reference/compare_demos.py --models flash --backends gpu \
    --warmup 6 --rounds 48 > "$out/paired-$run.jsonl" || break
  python3 -B tools/reference/flash_profile.py --ordinary-metal --cycles 10 \
    > "$out/metal-$run.jsonl" || break
done
python3 -B tools/reference/compare_demos.py --models flash --backends gpu cpu \
  --warmup 2 --rounds 8 > "$out/demo.jsonl"
python3 -B - "$out" <<'PY'
import json, sys
from pathlib import Path
from tools.reference.flash_profile import summary
for label in ("five", "metal"):
    rows = []
    for path in sorted(Path(sys.argv[1]).glob(label + "-*.jsonl")):
        data = [json.loads(line) for line in path.read_text().splitlines()]
        assert data[-1]["summary"]["rounds"] == 60
        rows.extend(r["paths"] for r in data[:-1] if r["round"] >= 0)
    if rows:
        assert len(rows) == 180
        print(label, summary(rows))
PY
```

以下用同一個 CLI 比較載入策略。兩種設定都要求實際就緒的 TensorOps，輸出須逐位元組一致。

```sh
python3 -B - <<'PY' > "$out/serial.log"
import json, os, statistics, subprocess, time
from pathlib import Path

binary = Path(os.environ["CARGO_TARGET_DIR"]) / "release/openformosa-rs"
args = [str(binary), "asr", "--device", "metal", "--stream", "--language", "zh",
        "--input", "docs/demos/bluemagpie-v2.wav", "--model", ".local/blackbear-flash-fp32"]
ref = None
rows = []
for i in range(-4, 32):
    pair = {}
    for serial in ([True, False] if i % 2 == 0 else [False, True]):
        cmd = args + (["--serial-load"] if serial else [])
        start = time.perf_counter_ns()
        r = subprocess.run(cmd, check=True, capture_output=True)
        pair["serial" if serial else "parallel"] = (time.perf_counter_ns() - start) / 1e6
        if ref is None:
            ref = r.stdout
        assert len(r.stdout.splitlines()) == 5 and ref == r.stdout and b"tensor_ops=true" in r.stderr
    print(json.dumps({"round": i, **pair}), flush=True)
    if i >= 0:
        rows.append(pair)
print({k: statistics.median(x[k] for x in rows) for k in rows[0]})
print(sum(x["parallel"] < x["serial"] for x in rows), len(rows))
PY
tail -2 "$out/serial.log"
```

要和舊執行檔直接配對，可在同一個 shell 以 `6f74440` 另建測速範例。每個程序只載入一次模型，正反向輪流，依序執行三批單句、三句連跑與間歇組。此段需要含開發歷史的 Git 工作區。

```sh
git worktree add --detach "$out/before" 6f74440
CARGO_BUILD_BUILD_DIR="$PWD/$out/old-build" CARGO_TARGET_DIR="$PWD/$out/old-target" \
  cargo build --manifest-path "$out/before/Cargo.toml" --release --locked \
  -p openformosa-rs --features ocr --example readme_bench
python3 -B - "$PWD/$out/old-target/release/examples/readme_bench" <<'PY' > "$out/ab.jsonl"
import json, sys, time
from tools.reference import compare_demos as d
for batch in range(4):
    with d.resident([sys.argv[1], "flash", "metal"]) as old, d.resident([d.RUST, "flash", "metal"]) as new:
        cases = [(0, 1, 6, 48)] if batch < 3 else [(0, 3, 4, 16), (0.1, 1, 4, 24)]
        for gap, n, warmup, count in cases:
            for i in range(-warmup, count):
                pair = dict(batch=batch, round=i, gap=gap, n=n)
                order = [("base", old), ("opt", new)]
                for tag, call in (order if i % 2 == 0 else order[::-1]):
                    if gap:
                        time.sleep(gap)
                    samples = [call() for _ in range(n)]
                    pair[tag] = dict(ms=sum(r["ms"] for r in samples), result=[r["result"] for r in samples])
                assert pair["base"]["result"] == pair["opt"]["result"]
                print(json.dumps(pair), flush=True)
PY
```

先依 [Flash 手冊](../flash.md)準備合成與授權語音參考，並依 [BlackBear 手冊](../blackbear.md)準備完整版合成權重。再另跑下列測試。

```sh
cargo test --release --locked --offline -p openformosa-rs-runtime --features flash-validation \
  --lib flash:: -- --test-threads=1 --ignored --skip bench_ --nocapture
cargo test --release --locked --offline -p openformosa-rs-runtime --features flash-validation \
  --lib blackbear::tests::full_parity -- --ignored --exact --nocapture
```

[交接清單](../handoff.md)的 Rust 測試在預設功能下 236 項通過、42 項忽略，全部功能下 245 項通過、50 項忽略。上述 8 項 Flash 與 1 項完整版測試另行執行通過。格式、runtime 函式庫與 CLI 及範例的 Clippy、22 項 Python 測試、文件對照、授權和 319 個公開檔案檢查通過。原始資料留在本機 `.local/flash-opt/test2/`、`.local/flash-real/official/` 和 `.local/ice-v2/`。啟動試作的兩批資料在 `.local/flash-opt/` 下的 `start1.jsonl` 與 `start2.jsonl`。

## 留給下一位

I13 仍在進行中。先在不支援 Metal 4 的 Mac 比較自動回退和 `--no-tensor-ops`，再跑 `--ordinary-metal`。對長音訊要分開記錄工作區擴容時的區塊和穩態 p95。這次沒有改動 ANE 路徑，也沒有驗證不同 GPU、併發伺服器或真實麥克風下的延遲。後續變體仍需在同一工作量、輸出驗收與雙向配對下有穩定改善，才能採用。
