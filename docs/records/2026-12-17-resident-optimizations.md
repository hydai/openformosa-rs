# 2026-12-17．I12、I13 語音合成 GPU 與整圖辨識 CPU 優化

## 對照與目的

[R03、R07、R08、R09](../requirements.md) · [S03、S07、S08、S09](../spec.md) · [I10–I13](../implementation.md) · [V03、V07、V08、V09](../validation.md) · [D105–D107](../decisions.md)

[D104](2026-12-17-resident-gaps.md) 的三組落後項目已在 `c227de6` 留下基準及隔離實驗。這輪先驗證 V2 的現有選項能否作為常用設定，再把 V1 分塊與 AudioVAE 分開驗收，最後確認 OCR 整圖辨識能否穩定快過上游。首頁只用同一批上游與 Rust 配對請求的中位耗時。常駐服務時間不含啟動與權重驗證。

比較時要求兩邊的工作量一致，逐對核對輸出與派送，在連續與間隔請求中檢查 V2。保留明確指定後端或純量指數的選項。V1、V2 的停止條件或原始 WAV 改變，或 OCR 的文字和數值對照超出原門檻，都必須另查原因。

## 實作與選擇

### D105 V2 自動選擇

`a355546` 的 [Synthesizer::load_auto](../../crates/runtime/src/bluemagpie_v2/synthesis.rs) 在載入模型時嘗試建立聲學與文字兩組管線，沿用已驗證的 BF16 文字矩陣直接上傳。兩組都成功才用 TensorOps。選擇 16×32 的投影仍受原本矩陣大小限制，超過 512 列保留原有分塊。CPU 音色取樣與文字規劃並行。音色指定 Metal 時維持循序，AudioSeal 仍使用 CPU。

[tts-v2](../../crates/cli/src/tts_v2.rs) 預設從 CPU 改成 `auto`。TensorOps 初始化失敗才改試一般 Metal，再失敗回 CPU。權重讀取、上傳及推論都在重試範圍外。指定 `--device cpu` 可回到原本預設，`--device metal` 和 `--device tensor` 保留原有設定及失敗語意。詳見[V2 用法](../bluemagpie-v2.md)。

### D106 V1 小矩陣與 AudioVAE

1. `6628dd9` 在 [V1 聲學網路](../../crates/runtime/src/bluemagpie/mini.rs) 單獨設定 DiT 的列數。正負條件合計 22 列，補到 32 列後重用 [16×32 核心](../../crates/runtime/src/bluemagpie_v2/flow.metal)。只處理零偏移、32 列、輸出欄數為 32 倍數的投影。語意模型、局部編碼、帶偏移的 KV 寫入維持原配置。`tts` 的 `auto` 使用與 V2 相同的[管線回退順序](../../crates/runtime/src/ops/mod.rs)。`--device metal --tensor-ops` 仍選原有通用分塊。
2. `d6f23bc` 在 [AudioVAE](../../crates/runtime/src/bluemagpie/vae.rs) 將 19 組深度卷積權重從每通道 7 個係數排成每個位置連續存放所有通道。各通道仍依原順序累加。Snake、偏差、深度卷積及最終輸出分配獨立時間列，重疊相加的轉置卷積維持原順序。純 CPU 與 GPU 合成都會使用這套 CPU 解碼器。

V1 與 OCR 共用[逐列運算](../../crates/runtime/src/ops/cpu.rs)。少於 32,768 個浮點數或 Rayon 只有一條工作執行緒時循序執行。較大的矩陣以 8,192 個元素為最小分割單位的目標，依列寬向上取整。`RAYON_NUM_THREADS=1` 可單獨停用平行化。這些切點用來降低小張量的排程成本，尚未針對各晶片調整。

### D107 SikaDeer CPU

`ac25017` 的[視覺編碼](../../crates/runtime/src/sikadeer/ops.rs)把每批 128 個查詢的 softmax 分列處理。直接將下方補列的分數設為零，正規化只計算有效高度內的列，右側補欄在算最大值前設為負無限。原本每一個分數都要做整數除法及取餘數判斷。深度卷積、正規化、偏差與 GELU 也按獨立列分工。

macOS 上，至少 64 個值時用 Accelerate 的 `vvexpf`，每次最多計算 1,024 個 FP32 值。輸入與輸出分開，尾段依實際長度送入。分母仍依序累加。其他平台及 `ocr --device cpu --scalar-exp` 使用純量指數。Metal 的注意力派送沒有變更。此處容許浮點末位差異，必須另外核對中間張量、停止條件及輸出文字。

## 重跑與結果

在 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1，以 [D101](2026-12-17-performance.md#準備上游環境) 的原版與 [D104](2026-12-17-resident-gaps.md#實作與選擇) 的同一批權重、輸入和參數測量。除特別註明，兩邊都限制四條 CPU 執行緒。原始結果留在本機 `.local/opt105/`。V2 的兩批為 `v2-first.jsonl` 和 `v2-replay.log`，V1 為 `v1-check*.jsonl`，OCR 為 `ocr-real.log` 和 `ocr-vector-compare.log`。首頁配對保留在 `tts-gpu.log`、`tts-cpu.log`、`ocr-demo.log`，OCR 加長複測為 `ocr-24.log`。在專案根目錄依序執行下列命令，需先準備[固定版本的權重](../sources.md)、轉檔、OpenCV 5 和上游 Python 環境。`a955a97` 整理了測速工具。配對測速與檢查 CLI 可各自執行。V1 的四組浮點參考與 OCR 七組版面的原始捕捉檔僅存於本機，公開儲存庫未附。

```sh
set -eu
out=$(mktemp -d .local/optimized.XXXXXXXX)
export CARGO_TARGET_DIR="$PWD/$out/target" CARGO_BUILD_BUILD_DIR="$PWD/$out/build"
export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 RAYON_NUM_THREADS=4
cargo build --release --offline --locked -p openformosa-rs --features ocr
cargo build --release --offline --locked -p openformosa-rs --features ocr --example readme_bench
bin="$CARGO_TARGET_DIR/release/openformosa-rs"
```

### V2 跨長度與間隔

保留 [D97](../history/experiments.md#d97) 的五句單段、四句雙段。九組[輸入與 D79 參考雜湊](../../tests/fixtures/bluemagpie-v2-routes.json)包含 93、287、288、289、530 幀的單段，以及有無延續的列車、導覽。每條路徑各一個 `tts-v2 --batch` 程序，先跑完每句一次暖機，每次只讓一個程序推論。0 表示連續送件，500 表示每次送件前再等待 500 ms。先以三種明確設定做 6 輪輪換，再用正式版自動設定和一般 Metal 配對 4 輪。計時用 `timing.synthesis_ms`，包含加印，排除寫檔。下表倍率先算每對的「基準 ÷ 快速設定」，再對九種負載的所有配對取中位數。

| 比較 | 間隔 | 一般或通用版合計，ms | 快速設定合計，ms | 配對倍率中位數 | 快速設定較快 |
|---|---:|---:|---:|---:|---:|
| 一般 Metal → 手動三項 | 0 ms | 43,019.1 | 27,845.5 | 1.54× | 54/54 |
| 一般 Metal → 手動三項 | 500 ms | 42,458.8 | 27,782.6 | 1.54× | 54/54 |
| 通用 TensorOps → 手動三項 | 0 ms | 30,140.2 | 27,845.5 | 1.08× | 48/54 |
| 通用 TensorOps → 手動三項 | 500 ms | 30,665.4 | 27,782.6 | 1.10× | 54/54 |
| 一般 Metal → 自動 | 0 ms | 26,223.0 | 17,040.7 | 1.51× | 36/36 |
| 一般 Metal → 自動 | 500 ms | 28,961.7 | 18,684.7 | 1.56× | 36/36 |

表中的手動三項為 TensorOps、16×32 及並行音色。第一批的兩組基準共用同一份手動結果。相較通用 TensorOps，個別連續請求有變慢的情況，保留手動選項。第二批自動設定的每句配對中位數均優於一般 Metal。最大程序 RSS 分別為 7,675.7 與 7,673.4 MiB。兩批含暖機共 378 + 180 份 WAV 均符合參考。530 幀的長句實際小分塊派送數為 0，短句為 576。音訊幀數、是否延續、音色並行、浮水印及矩陣派送分開核對。

```sh
python3 -B tools/reference/check_v2_routes.py --binary "$bin" \
  --explicit --generic --rounds 6 --gap-ms 0 500 > "$out/v2-explicit.jsonl"
python3 -B tools/reference/check_v2_routes.py --binary "$bin" \
  --rounds 4 --gap-ms 0 500 > "$out/v2-default.jsonl"
grep '"median_paired_ratio"' "$out"/v2-*.jsonl
```

### V1 停止與波形

分別執行原本一般 Metal、套用小分塊、再加 AudioVAE 調整的三個 CLI。空語者、種子 314159、CFG 2，通常 10 步。下表每格來自單次請求，載入時間另計。這些樣本用於拆開改動與檢查輸出，首頁採用獨立常駐測試。

| 案例 | 生成區塊 | 原版 Rust，ms | 加小分塊，ms | 再調整 VAE，ms | 其中 VAE 調整前 → 後，ms |
|---|---:|---:|---:|---:|---:|
| 首頁自然停止 | 18 | 3,602 | 1,471 | 1,321 | 316 → 137 |
| 上限 2 | 2 | 536 | 292 | 258 | 53 → 27 |
| 短句，2 步 | 18 | 1,331 | 863 | 685 | 315 → 136 |
| 長句 | 57 | 11,024 | 4,437 | 3,827 | 1,031 → 428 |
| 分段 | 19 + 25 | 8,610 | 3,471 | 3,099 | 792 → 329 |
| 32 步，上限 3 | 3 | 1,803 | 624 | 594 | 67 → 39 |

末欄僅比較小分塊版和再調整 VAE 的版本。每個案例三版的 WAV 雜湊、停止機率、停止原因、樣本數與分段停頓都相同，沒有削波。兩個上限案例如預期截斷。另跑 [V1 參考測試](../../crates/runtime/src/bluemagpie/tests.rs) 的四組資料，核對語意、局部表徵、速度、潛變量與輸出容差。切換 VAE 前後四組原始 FP32 音訊都逐位元相同。研究語者相關輸出只留在本機。

[六組 CLI 對照](../../tools/reference/check_v1_routes.py)預設使用目前版本的手動 Metal 與自動設定。若要分開重現上表，可傳入 `--baseline` 指向 `c227de6` 的執行檔，`--tiled` 指向 `6628dd9` 的執行檔。不同版本須各自設定 Cargo 建置與輸出目錄。下方第一行只需空語者模型。第二項測試另需 `.local/magpie-run` 的參考捕捉和研究語者權限，測試產物留在該目錄。

```sh
python3 -B tools/reference/check_v1_routes.py --binary "$bin" > "$out/v1-routes.jsonl"
MAGPIE_DEVICES=tiled,auto cargo test --release --offline --locked \
  -p openformosa-rs-runtime --features ocr --lib bluemagpie::tests::parity \
  -- --ignored --exact --nocapture
```

### SikaDeer 不同版面與向量指數

[SikaDeer 手冊](../sikadeer.md)提供權重準備方式。這一節的[完整一致性測試](../../crates/runtime/src/sikadeer/tests.rs)需另備 `.local/sikadeer-ocr/examples` 和 `.local/deer-v1` 的 `reference.json`、RGB 與中間張量。七組輸入各跑 CPU、一般 Metal 與 TensorOps，文字及數值檢查共 21/21 通過。CPU 各層最大絕對差為 0.000947，最高均方根誤差為 0.000071，低於既有的 0.001、0.0001 門檻。下表為原版與這一版各次執行該測試的 CPU 時間，含測試追蹤。每格只有一筆，不能當作穩定倍率或其他資料集的準確率。

| 輸入 | 原高 × 寬 | 原版 Rust，ms | 本次 Rust，ms |
|---|---:|---:|---:|
| 手寫單行 | 84 × 852 | 925 | 765 |
| 手寫電話 | 95 × 704 | 748 | 618 |
| 表單 | 700 × 1,000 | 15,361 | 10,739 |
| 印刷頁 | 700 × 900 | 12,303 | 8,580 |
| 空白 | 32 × 97 | 273 | 278 |
| 直排 | 131 × 41 | 249 | 258 |
| 長直欄 | 384 × 64 | 380 | 353 |

小圖的兩筆結果多花 5 和 9 ms。下節另以多次常駐請求複測。上表的原版是 [D104](2026-12-17-resident-gaps.md) 的 Rust 實作，與下方 PyTorch 配對測試的基準不同。

另取[首頁告示](../demos/hualien.png)以兩個常駐程序隔離向量指數的效果。其餘平行化、矩形遮罩、輸入及四條執行緒設定一致。暖機 2 對、正式 8 對，純量與向量的視覺中位數為 1,086.2 → 985.1 ms，整張中位數為 2,885.9 → 2,796.9 ms。兩項都是 8 對改善，509 個前綴 token、18 個生成 token、EOS 與三行文字相同。

```sh
cargo test --release --locked --offline -p openformosa-rs-runtime --features ocr \
  --lib sikadeer::tests::full_parity -- --ignored --exact --nocapture
python3 -B - <<'PY' > "$out/exp.jsonl"
from contextlib import ExitStack
import json, sys
sys.path.insert(0, "tools/reference")
import compare_demos as d
with ExitStack() as stack:
    modes = {"scalar": "stages-scalar-exp", "vector": "stages"}
    workers = {k: stack.enter_context(d.resident([d.RUST, "sikadeer", "cpu", m]))
               for k, m in modes.items()}
    for i in range(-2, 8):
        pair = {k: workers[k]() for k in list(workers)[::1 if i % 2 == 0 else -1]}
        assert pair["scalar"]["result"] == pair["vector"]["result"]
        assert pair["vector"]["result"][1:] == [18, "eos"]
        assert all(x["profile"]["prefix_tokens"] == 509 for x in pair.values())
        print(json.dumps(dict(round=i, **pair)), flush=True)
PY
```

### 小圖常駐複測

為確認上表的兩個例外，將相同的 [CPU 測速程式](../../crates/cli/examples/sikadeer_bench.rs)分別連結到 `c227de6` 與本次的執行庫。每張圖開兩個常駐程序，各暖機 2 次後交替先後順序跑 24 對。計時從已解碼的 RGB 開始，包含前處理、辨識和必要的 CTC。每次在計時之外核對文字、標記、CTC 文字、token 數、上限與停止原因，輸入 RGB 雜湊需符合本機參考。原始紀錄為 `small-24.log`。

| 輸入 | 上版 Rust 中位數，ms | 本次 Rust 中位數，ms | 本次較快 |
|---|---:|---:|---:|
| 空白 | 275.4 | 260.0 | 23/24 |
| 直排 | 255.2 | 237.7 | 23/24 |
| 長直欄 | 396.3 | 350.0 | 24/24 |

前兩項單次看到的退步沒有出現在常駐中位數。兩個測試的程序生命週期、追蹤及取樣次數不同，不能單憑這組結果判定單次差異的成因。

這項測試需要上文的本機參考資料。以下在新的暫存目錄編譯上版，僅將測速範例更新至本次版本。`prev` 也供下方記憶體核對使用。

```sh
cargo build --release --offline --locked -p openformosa-rs --features ocr --example sikadeer_bench
prev=$(mktemp -d "$out/old.XXXXXXXX")
git archive c227de6 Cargo.toml Cargo.lock rust-toolchain.toml crates references tests | tar -x -C "$prev"
cp crates/cli/examples/sikadeer_bench.rs "$prev/crates/cli/examples/"
CARGO_TARGET_DIR="$PWD/$prev/target" CARGO_BUILD_BUILD_DIR="$PWD/$prev/build" \
  cargo build --manifest-path "$prev/Cargo.toml" --locked --offline --release \
  -p openformosa-rs --features ocr --example sikadeer_bench --bin openformosa-rs
python3 -B - "$prev/target/release/examples/sikadeer_bench" \
  "$CARGO_TARGET_DIR/release/examples/sikadeer_bench" > "$out/small-24.log" <<'PY'
from contextlib import ExitStack
from statistics import median
import json, sys
sys.path.insert(0, "tools/reference")
from compare_demos import resident
for name in ["blank", "vertical", "column"]:
    with ExitStack() as stack:
        args = ["cpu-case", ".local/sikadeer-e6c04dc", ".local/deer-v1", name]
        workers = [stack.enter_context(resident([exe, *args])) for exe in sys.argv[1:]]
        pairs = []
        for i in range(-2, 24):
            order = [0, 1] if i % 2 == 0 else [1, 0]
            row = {k: workers[k]() for k in order}
            assert row[0]["result"] == row[1]["result"]
            times = [row[k]["ms"] for k in [0, 1]]
            print(json.dumps(dict(name=name, round=i, ms=times)), flush=True)
            if i >= 0:
                pairs.append(times)
        print(json.dumps(dict(name=name, median_ms=list(map(median, zip(*pairs))),
                              faster=sum(a > b for a, b in pairs))), flush=True)
PY
grep median_ms "$out/small-24.log"
```

### 與上游重新配對

[測速工具](../../tools/reference/compare_demos.py)使用 `--tts-auto` 要求 V1 和 V2 走實際的自動選擇，並驗證 TensorOps、分塊與 V2 音色並行。這個測試在回退時會明確失敗，避免把不同後端的數字寫入同一欄。未指定 `--tts-auto` 時，語音的 GPU 對照仍使用一般 Metal。V1 的 CPU 和 GPU 共用 AudioVAE，因此兩組都重測。V2 明確指定 CPU 的運算路徑未改，沿用 D101 的 CPU 數字。

```sh
python3 -B tools/reference/compare_demos.py --models v1-capped v2-fixed v1 v2 \
  --backends gpu --tts-auto --warmup 2 --rounds 8 > "$out/gpu.jsonl"
python3 -B tools/reference/compare_demos.py --models v1 v1-capped \
  --backends cpu --warmup 2 --rounds 8 > "$out/cpu.jsonl"
python3 -B tools/reference/compare_demos.py --models sikadeer \
  --backends cpu --warmup 2 --rounds 8 > "$out/ocr.jsonl"
python3 -B tools/reference/compare_demos.py --models sikadeer \
  --backends cpu --warmup 4 --rounds 24 > "$out/ocr-long.jsonl"
grep '"summary"' "$out"/{gpu,cpu,ocr,ocr-long}.jsonl
```

每組各暖機 2 次，獨立複測則暖機 4 次。時間為每次請求的毫秒中位數，括號內為最小至最大值。倍率為本批上游中位數除以 Rust 中位數。每對交替先跑的程序，正式 8 對。最後一列是獨立複測，未混入首頁數字。

| 模型及設定 | 上游，ms | Rust，ms | 倍率 | Rust 較快 |
|---|---:|---:|---:|---:|
| V1 GPU，上限 18 | 1,609.7（1,547.8–1,650.2） | 1,255.8（1,207.0–1,294.5） | 1.28× | 8/8 |
| V2 GPU，固定 2.68 秒 | 279.4（275.0–282.7） | 186.8（183.1–188.1） | 1.50× | 8/8 |
| V1 GPU，自然停止 | 2,064.1（1,992.9–2,109.9） | 1,235.5（1,201.0–1,257.5） | — | — |
| V2 GPU，自然時長 | 410.1（377.4–468.4） | 296.8（284.6–352.7） | — | — |
| V1 CPU，自然停止 | 5,871.7（5,688.8–6,089.9） | 4,949.7（4,833.8–4,978.2） | 1.19× | 8/8 |
| V1 CPU，上限 18 | 5,839.7（5,760.4–6,041.3） | 4,947.8（4,853.6–5,150.1） | 1.18× | 8/8 |
| OCR CPU，整圖 | 3,049.6（2,948.3–3,156.7） | 2,766.7（2,728.9–2,861.8） | 1.10× | 8/8 |
| OCR CPU，整圖複測 | 3,009.8（2,929.2–4,082.2） | 2,771.7（2,731.2–2,922.6） | 1.09× | 24/24 |

V1 以 18 區塊比對 138,240 個樣本，V2 以 134 幀比對 42,880 個樣本。兩項等量測試各 8 對均為 Rust 較快。V1 指定上限可能截短語音。GPU 自然停止時 V1 的 MPS 產生 24 個區塊、Rust 產生 18 個，V2 分別為 2.58、2.68 秒。這兩列不算倍率。比對新舊 Rust 的 WAV 能檢查實作變更是否改變輸出，與上游對齊工作量無法證明音質相同。

[首頁](../../README.md)共有 16 組裝置與負載組合。本次更新其中 7 組，其餘沿用 [D101](2026-12-17-performance.md) 和 [D103](2026-12-17-flash-optimizations.md)。表內 14 組工作量一致的中位耗時都低於對應上游。各組來自不同批次，涵蓋一台 M5 Max 與指定範例，無法推論所有尺寸、硬體或啟動速度。

### 記憶體與回歸測試

峰值取 macOS 程序的最大常駐記憶體（RSS），包含權重驗證與載入。V1 六組流程的 `peak_rss_bytes` 最大值依序為 15,362.6、15,354.5、15,363.0 MiB。V2 九組批次的峰值列於上方。OCR 以首頁告示分別啟動一次 CLI，上版與新版為 7,348.8、7,347.6 MiB。這些數值不能用來推估獨占的 GPU 記憶體、最低可用記憶體或微小的用量差異。

```sh
for exe in "$prev/target/release/openformosa-rs" "$bin"; do
  /usr/bin/time -l "$exe" ocr --model .local/sikadeer-e6c04dc \
    --input docs/demos/hualien.png --device cpu --task text --max-new-tokens 96
done
cargo fmt --all -- --check
cargo clippy --release --offline --locked -p openformosa-rs-runtime -p openformosa-rs \
  --all-features --lib --bin openformosa-rs --example readme_bench \
  --example sikadeer_bench --no-deps -- -D warnings
cargo test --release --locked --offline --workspace --all-targets
cargo test --release --locked --offline --workspace --all-targets --all-features
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
```

預設功能 240 項通過、42 項忽略，全功能 250 項通過、50 項忽略。另依上方指令選跑需要模型或裝置的案例。Python 33 項通過。格式與 Clippy、文件對照、138 個套件授權、326 個公開檔案與 36 項排除規則均通過。重建正式 CLI 後，不限制執行緒數重跑首頁兩段語音，`cmp` 與公開的 V1、V2 WAV 均相同。OCR 的純量及向量選項都讀出相同三行、18 個 token 與 EOS。

## 留給下一位

1. 在沒有 Metal 4 的 Mac 用[首頁語音範例](../../README.md)測 `--device auto`，檢查後端、回退原因、派送次數與 WAV。管線回退順序已有單元測試，實機只覆蓋 TensorOps 成功的情況。較小記憶體機型還要分開量測載入與常駐峰值。
2. 用不同解析度、字型與旋轉方向擴充 OCR 的成對測試。最大絕對差 0.000947 已接近 0.001 門檻。若新案例超標，先以 `--device cpu --scalar-exp` 重跑，定位第一層差異，保留原門檻。
3. V1、V2 的長文自然停止、語音品質及跨機一致性仍需獨立驗收。以上結果僅支持本輪三項常駐效能改動，I12、I13 持續追蹤。
