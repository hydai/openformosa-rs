# 2026-12-20．I13 BlackBear 固定輸入交錯解碼

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D132](../decisions.md)

## 對照與目的

從 `b84b396` 接續。[D131](2026-12-20-blackbear-playback-order.md) 原順序的暫定交付 P95 省 19.13／14.44 ms，低於對照重跑差 24.58 ms。9 步以上的 82 筆暫定，兩次對照的解碼 GPU 平均差 8.27 ms，輪替錄音起點後變成 −2.35 ms。這次縮短相同輸入的兩次執行間隔，檢查對照本身的波動，再量單列 FP16 注意力投影與 K/V 預取一起啟用時，能省下多少解碼時間。

## 實作與選擇

- [交錯重播](../../crates/runtime/src/blackbear/interleaved.rs)只在 macOS 的 Rust 測試建置啟用。沿用 [D124](2026-12-20-blackbear-head-windows.md) 的 Metal 命令時間及 [D127](2026-12-20-blackbear-host-encode.md) 的常駐模型切換。兩組都持有同一份 297 MiB 的 FP16 注意力權重，以及原始 FP32 和 INT8 權重。冷啟動、聲學網路和重建前文皆在計時前完成。
- [測試用開關](../../crates/runtime/src/ops/half_head.rs)控制[單列注意力預取](../../crates/runtime/src/ops/metal.rs)。A 固定 TensorOps、完整 FP32 預填、單列 INT8 MLP、FP32 注意力投影與詞表。B 只在單列解碼改讀 FP16 注意力投影並預取八個 K/V 位置。停用前綴重用、Split-K、合併派送和 CPU 回退。未修改正式 CLI、MCP 或預設值。
- 用 30 段錄音逐包還原聲學向量、上一筆暫定與已提交字幕。A 擷取時比對 D117，接著以 B 重播 210 筆驗證選字。每次重播都由原本的指令、前文和聲學向量重建輸入，重設 K/V 與 Mamba 狀態，核對輸入、第一步分數、完整選字序列（含停止 ID）、字幕和派送。原始聲學向量、分數與 ID 序列只留在記憶體。
- 先重播 D131 兩趟原順序對照的 P95 位置，`mixed-02` 第 9 號包與 `mixed-00` 第 14 號包（從 0 起算），再依 D131 的原順序跑全部 210 筆暫定。兩筆試跑只供檢視，正式統計各計一次。每筆依序跑 AA、ABBA、BAAB，奇數位置調換後兩組，兩種組序各 105 筆。全程共用同一條時鐘，每 640 ms 排定一次解碼。雜湊、比對、寫檔都在該次解碼計時結束後。
- [分析工具](../../tools/reference/blackbear_interleaved.py)按錄音及包序核對 D117 與實際重播。每組依出現順序配對 A1 減 B1、A2 減 B2。正值表示 B 較快。全體的解碼時間取每筆平均，單列 GPU 時間取所有單列 GPU 總和除以單列步數。只做預填的樣本加入前者，不會稀釋後者。

## 判定方式

依[事前門檻](../validation.md)，每項依組別分開比較。門檻取 AA 首尾平均差的絕對值、組內兩次 A 平均差的絕對值兩者較大者。兩次節省都必須嚴格大於門檻。兩項在 ABBA 和 BAAB 均通過，且所有重播都在下次預定啟動前完成，才視為本次固定輸入的解碼改善。分組、試跑與 P95 只用來找原因。

解碼時間取 `EventProfile.decoder_ms`，自建構輸入起算，包含重設狀態、預填、逐步選字及轉回文字。命令的 GPU 起訖由 Metal 提供。主機從提交至返回的等待已包含 GPU 執行。把命令時間拆成編碼、提交至 GPU 開始、GPU 執行、GPU 結束至主機返回四項，剩餘時間含命令外工作和計時差。提交呼叫和驅動排程可與 GPU 重疊，不再相加。

## 主實驗結果

**固定輸入通過兩種順序的解碼門檻。9 步以上改善較大，2–8 步會受啟動等待影響。** 此次只重播暫定解碼器，沒有聲學網路與排隊效應，也沒有測結尾交付。正式選項仍依 D131 判定，保留在驗證建置。

- 主測在 Apple M5 Max 使用 Metal 和 TensorOps。驗證快照 1,775.42 ms、建模 600.55 ms、建立重播解碼工作階段 0.35 ms，另行重建並驗證 210 筆輸入。
- 先試跑 20 次，再測 2,100 次。所有選字、字幕和派送符合預期。最大啟動落後 10.07 ms，沒有一次跨過下個 640 ms 時段。
- 正式樣本按每個重播位置分組，每組有 210 次預填及 1,382 步單列。十輪合計 15,920 次解碼命令，單列共 6,481,580 次派送、1,202,340 次 INT8 投影。B 的 5,528 步單列共 486,464 次 FP16 投影及 121,616 次預取，A 兩項皆為零。

### 主要門檻

時間均為 ms，斜線左、右為同組第一、二次配對。門檻和節省都用未四捨五入的數值判定。

| 指標 | 順序 | A | B | 節省 | 節省比例 | 門檻 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| 每筆解碼 | ABBA | 99.574／97.965 | 96.493／91.572 | 3.080／6.394 | 3.09%／6.53% | 1.608 | 通過 |
| 每筆解碼 | BAAB | 98.145／99.596 | 95.759／97.861 | 2.386／1.735 | 2.43%／1.74% | 1.451 | 通過 |
| 每步單列 GPU | ABBA | 7.126／7.041 | 6.014／5.998 | 1.111／1.042 | 15.60%／14.80% | 0.198 | 通過 |
| 每步單列 GPU | BAAB | 7.043／7.165 | 5.934／6.042 | 1.110／1.123 | 15.75%／15.67% | 0.198 | 通過 |

### 對照波動

AA 的兩次平均解碼時間為 99.338、99.340 ms，平均只差 0.002 ms。但逐筆取絕對值再平均為 10.64 ms，絕對差 P95 為 44.52 ms。兩次平均接近，不能推論每筆都很穩定。下表只看 82 筆解碼 9 步以上的相同輸入。各欄為 A1 減 A2 的平均差／絕對差平均，單位 ms。GPU 包含預填及單列。

| 對照 | 解碼 GPU | 命令編碼 | 命令等待扣 GPU |
|---|---:|---:|---:|
| D131 原順序 | +8.27／10.42 | +2.08／2.14 | +1.79／1.89 |
| D131 左移七段 | −2.35／4.87 | −1.39／1.44 | −0.92／1.13 |
| D132 相鄰 AA | −3.08／10.70 | −0.18／1.14 | −0.61／2.75 |

縮短兩次重播的間隔後，主機編碼的絕對差平均較小，GPU 和其餘等待仍有波動。D131 的程序彼此獨立，D132 的權重常駐且每筆會重播十次。兩輪的間隔、前一筆工作和計時開銷都不相同，無法只由這個比較歸因。

### 時間花在哪裡

每筆先算組內兩次 A 的平均減兩次 B 的平均，再分組統計。表內正值表示 B 節省，負值表示多花時間，單位 ms。啟動等待是每筆所有解碼命令提交至 GPU 開始的合計。其餘含 GPU 結束至返回和命令外工作。

| 順序 | 步數 | B 較快筆數 | 解碼平均 | 解碼中位數 | 預填 GPU | 單列 GPU | 編碼 | 啟動等待 | 其餘 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ABBA | 全部 | 132／210 | 4.74 | 1.04 | 1.00 | 7.09 | −0.18 | −3.04 | −0.13 |
| BAAB | 全部 | 110／210 | 2.06 | 0.42 | 0.68 | 7.35 | −0.06 | −5.84 | −0.06 |
| ABBA | 1 | 19／32 | 1.44 | 0.22 | 1.49 | 0 | −0.03 | 0.01 | −0.03 |
| BAAB | 1 | 13／32 | 2.11 | −0.04 | 2.24 | 0 | −0.07 | −0.03 | −0.03 |
| ABBA | 2–8 | 42／96 | 0.01 | −0.31 | 0.02 | 3.46 | −0.09 | −3.26 | −0.13 |
| BAAB | 2–8 | 32／96 | −1.87 | −2.99 | 0.32 | 3.99 | 0.08 | −6.19 | −0.06 |
| ABBA | 9 以上 | 71／82 | 11.56 | 9.04 | 1.96 | 14.10 | −0.34 | −3.98 | −0.18 |
| BAAB | 9 以上 | 65／82 | 6.64 | 5.91 | 0.49 | 14.14 | −0.23 | −7.70 | −0.07 |

1 步的 32 筆只有預填，兩組執行相同運算。這一組的差距反映背景波動，無法算成 FP16 與預取的收益。以 2–8 步的 BAAB 為例，單列 GPU 省下 3.99 ms，啟動等待卻增加 6.19 ms。長輸入累積的單列節省則足以抵銷平均等待增加。解碼步數取決於選字結果，不能在送入前直接用這些分組作路由。

### 第一個單列命令的啟動等待

試跑 `mixed-02` 第 9 號包的 ABBA 第一對，單列 GPU 合計少 17.24 ms，全部命令的啟動等待增加 14.72 ms，解碼只省 2.96 ms。以下事後分析回看 178 筆有單列的正式輸入。每筆跳過 A、B 各自的首次出現，計算同設定之間插入幾次另一設定的重播。只取預填之後的首個單列命令。單位為 ms，排程欄只取 Metal 回報排程與啟動等待的交集。

| 設定 | 中間插入次數 | 命令數 | 啟動等待中位數 | P95 | 排程中位數 |
|---|---:|---:|---:|---:|---:|
| A | 0 | 444 | 0.289 | 1.224 | 0.158 |
| A | 1 | 268 | 0.285 | 1.244 | 0.156 |
| A | 2 | 178 | 0.291 | 1.208 | 0.158 |
| B | 0 | 178 | 0.299 | 1.312 | 0.168 |
| B | 1 | 178 | 6.882 | 8.380 | 6.776 |
| B | 2 | 178 | 7.189 | 8.706 | 7.063 |

每筆 B 各有一次連續、一次插入一個 A、一次插入兩個 A 的比較。相對同筆連續 B，插入一次有 160／178 筆更久，配對增量中位數 6.42 ms。插入兩次有 178／178 筆更久，增量中位數 6.67 ms。這裡設定切換和距上次使用 B 的時間同時變動。

### 固定間隔補測

交錯實驗期間注意到雙開組切換後才出現的等待，另記入 [D132 補測規格](../spec.md)與[判定](../validation.md)。保留原本的主要門檻。以下只用前述兩個試跑位置，固定同一輸入，首尾皆用 B，最後一次 B 的第一個單列命令為觀察對象。首尾啟動時間差固定 1,280 或 1,920 ms。中間的一或兩個時段一律用同一種安排。

| 記號 | 中間的安排 | 單列 FP16 注意力投影 | 單列 K/V 預取 |
|---|---|---|---|
| − | 留空 | 無工作 | 無工作 |
| A | INT8 MLP 對照 | 關 | 關 |
| H | 只加 FP16 投影 | 開 | 關 |
| P | 只加預取 | 關 | 開 |
| B | 持續雙開 | 開 | 開 |

依間隔、輸入、安排跑完 20 組，再完整反序重跑。逐筆計算相同方向相對 B 的啟動等待增量，兩次均高於 B 自身重跑差才列為持續增加。比較的間隔為兩次解碼的預定開始時間差，期間可能有其他 GPU 工作，無法直接得知個別權重最後一次被讀取的時刻。

補測驗檔 1,814.66 ms、建模 620.56 ms、建立重播工作階段 0.51 ms。兩組 210 筆前置驗證和 H、P 各兩筆驗證均通過。實測 40 組共 128 次重播、2,048 次解碼命令。首尾實際起點相隔 1,275.75–1,284.62 ms 或 1,915.04–1,923.20 ms。表內時間是兩筆輸入、兩個方向共四次觀察的中位數。最右欄對每筆分別套用兩方向門檻。

| 預定間隔 ms | 中間安排 | 末次 B 啟動等待 ms | 排程交集 ms | 持續增加的輸入 |
|---:|---|---:|---:|---:|
| 1,280 | 留空 | 7.615 | 7.494 | 1／2 |
| 1,280 | A | 8.279 | 8.143 | 1／2 |
| 1,280 | H | 0.308 | 0.190 | 0／2 |
| 1,280 | P | 6.965 | 6.838 | 2／2 |
| 1,280 | B | 1.034 | 0.263 | 對照 |
| 1,920 | 留空 | 7.863 | 7.765 | 2／2 |
| 1,920 | A | 7.338 | 7.213 | 2／2 |
| 1,920 | H | 0.234 | 0.135 | 0／2 |
| 1,920 | P | 7.451 | 7.325 | 2／2 |
| 1,920 | B | 0.648 | 0.274 | 對照 |

在這兩筆輸入上，間隔中持續用 FP16 投影的 H 和 B 都沒有持續增加。只保留預取的 P 在兩種間隔、兩筆輸入都增加。A 和留空在較短間隔各有一筆未重現，例如 `mixed-00` 留空的兩次等待分別為 0.24 和 23.08 ms。為確認這個現象能否重現，另啟動一個程序重跑相同順序。複驗 40 組、128 次重播也全數相符。兩批的門檻分開計算。

| 預定間隔 ms | 中間安排 | 複驗啟動等待中位數 ms | 複驗排程中位數 ms | 複驗持續增加的輸入 |
|---:|---|---:|---:|---:|
| 1,280 | 留空 | 9.912 | 9.819 | 2／2 |
| 1,280 | A | 4.306 | 4.202 | 2／2 |
| 1,280 | H | 1.194 | 0.296 | 0／2 |
| 1,280 | P | 0.650 | 0.182 | 1／2 |
| 1,280 | B | 0.242 | 0.139 | 對照 |
| 1,920 | 留空 | 8.264 | 8.151 | 2／2 |
| 1,920 | A | 5.199 | 4.818 | 2／2 |
| 1,920 | H | 0.317 | 0.194 | 0／2 |
| 1,920 | P | 6.345 | 6.222 | 2／2 |
| 1,920 | B | 0.705 | 0.199 | 對照 |

**可重現的差異在 1,920 ms。** 兩批中，沒有使用 FP16 投影的留空、A、P 都比持續雙開等得更久，H 沒有持續增加。1,280 ms 的 P 從 6.965 ms 降到 0.650 ms，未能重現全部輸入。這兩筆只支持繼續追查 FP16 投影的使用間隔，無法由時間戳推斷驅動程式如何管理權重，也不能把交錯重播的代價直接套到固定設定的服務。

### 和原速交付的關係

回查 D131 八趟，每趟都有 24 筆在同段上一包只做預填、本包有單列的暫定字幕。沒有一筆達到該趟交付 P95。八趟各取第 200–210 名，合計 88 次觀察落在 23 個位置，全部是混講、12–24 步。原始位置採 0 起算，固定如下。

| 錄音 | 包序 |
|---|---|
| mixed-00 | 6、7、13、14 |
| mixed-01 | 3、5、6、7、13 |
| mixed-02 | 5、9、12 |
| mixed-03 | 4、5、6、7、8、11 |
| mixed-08 | 4、5 |
| mixed-09 | 7、8、9 |

在 D132 找回這 23 個位置，ABBA、BAAB 各自的單列 GPU 都是 23／23 較快，平均各省 18.55、17.40 ms。命令啟動等待合計卻各增加 4.33、8.28 ms。整筆解碼分別有 21／23、19／23 較快，平均省 14.58、8.43 ms。這是以舊紀錄選出的事後分組，不參與主驗收。

## 重跑方式

實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。由專案根目錄依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 準備已授權的 BlackBear 完整快照、D114 語音及 D117 完整預填紀錄。沿用 16 kHz 單聲道 PCM16，暫定上限 160 步，無熱詞和自訂提示。模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| 交錯測試執行檔 | `ffd38911f4157f2cb94916b6bbefb297dcd4c43298b91e9b2268e3c544690866` |
| 補測執行檔 | `630a4b3ca25bdaf7b0cf5a711e8bcfd5e9d558a9e59ba6a302c2178d6ce542c8` |
| 補測複驗執行檔 | `1edb2804d6179b47cb6ad44f3a45138a35745c3ca6788d17307baa4ab7b4f523` |

補測增加 H、P 兩種中間設定和獨立測試，共用的計時區間維持原樣。主測使用加入 H、P 前的建置，沒有在最後一版重跑整套 2,120 次計時。複驗有重新擷取 A 並重播 B 的 210 筆輸入。複驗依 Clippy 建議將完整分包迭代由 `chunks_exact(CHUNK)` 改為 `as_chunks::<CHUNK>().0.iter()`，仍跳過結尾殘包。上表保留主測當時的執行檔摘要。依序獨立執行，主測約 24 分鐘，補測約 2 分鐘。程式會在兩組的完整輸入都驗證通過後列印檔名。任何選字或工作量不一致會停止測試，不採用不完整的紀錄。以下指令沿用同一個 shell 的 Cargo 參數。

```sh
mkdir -p .local/d132
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d132/build\"" \
  --target-dir .local/d132/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  cargo test "$@" -p openformosa-rs-runtime --features blackbear-validation --lib \
    blackbear::decode_bench::interleaved::partials -- --ignored --exact --nocapture
  cargo test "$@" -p openformosa-rs-runtime --features blackbear-validation --lib \
    blackbear::decode_bench::interleaved::first_token -- --ignored --exact --nocapture
)
```

請將帶時間的路徑換成本次輸出。實驗檔案留在忽略目錄。

```sh
trace=.local/d132/interleaved-1797755599465.jsonl
onset=.local/d132/onset-1797757003636.jsonl
python3 -B tools/reference/blackbear_interleaved.py \
  --reference .local/ice-speech/reference.json \
  --baseline .local/d117/prefix-m4-false-1797693196373.jsonl \
  "$trace" --onset "$onset" > .local/d132/comparison.json
```

### 由原始重播獨立重算

先排除兩筆試跑，再依實際順序對齊。每筆平均解碼時間的分母為 210，單列 GPU 時間為 1,382 步。各組另外報告每筆兩次 A 平均減兩次 B 平均的正值筆數、平均與中位數。

```sh
python3 -B - "$trace" .local/d132/comparison.json <<'PY'
import json, math, sys
from pathlib import Path
from statistics import fmean, median
header,*rows = map(json.loads,Path(sys.argv[1]).read_bytes().splitlines())
report = json.loads(Path(sys.argv[2]).read_bytes())
assert len(rows)==212 and [r["pilot"] for r in rows]==[True,True]+[False]*210
assert all(len(r["runs"])==10 for r in rows)
flat = [e for r in rows for e in r["runs"]]
assert all(e["due_ns"]==i*640_000_000 and e["due_ns"]<=e["start_ns"]<e["end_ns"]
           for i,e in enumerate(flat,1))
missed = sum(e["end_ns"]>e["due_ns"]+640_000_000 for e in flat)
assert missed==report["missed_intervals"]
print("runs, missed, max start lag ms",len(flat),missed,
      max(e["start_ns"]-e["due_ns"] for e in flat)/1e6)
for r in rows[:2]:
    print(r["name"],r["index"],[(e["variant"],round(e["profile"]["decoder_ms"],3))
                                for e in r["runs"]])
rows = rows[2:]
assert len({(r["name"],r["index"]) for r in rows})==210
assert sum(len(e["windows"]) for r in rows for e in r["runs"])==15920
def extract(r,order):
    seq = "".join(e["variant"] for e in r["runs"])
    assert seq in ("AAABBABAAB","AABAABABBA")
    i = 2 if seq[2:6]==order else 6
    block = r["runs"][i:i+4]
    return [e for v in "AB" for e in block if e["variant"]==v]
def metric(e,key):
    if key=="decode":
        return e["profile"]["decoder_ms"]
    return math.fsum(c["gpu_ms"] for c in e["profile"]["calls"][1:])
passed = not missed
for order in ("ABBA","BAAB"):
    aligned = [r["runs"][:2]+extract(r,order) for r in rows]
    for key,weight in (("decode",210),("gpu_per_token",1382)):
        x,y,a,b,c,d = [math.fsum(metric(e,key) for e in col)/weight
                       for col in zip(*aligned,strict=True)]
        threshold = max(abs(x-y),abs(a-b))
        saved = [a-c,b-d]
        gate = report["gates"][key][order]
        assert all(math.isclose(u,v,abs_tol=1e-9) for u,v in zip(saved,gate["saved_ms"],strict=True))
        assert gate["passed"] == (min(saved)>threshold)
        passed &= gate["passed"]
        print(order,key,"AA,A1,A2,B1,B2",*[round(z,5) for z in (x,y,a,b,c,d)])
        print("saved ms, %, threshold",*[round(z,5) for z in (*saved,100*(a-c)/a,100*(b-d)/b,threshold)])
    for lo,hi in ((1,160),(1,1),(2,8),(9,160)):
        group = [s for s in aligned if lo<=len(s[0]["windows"])<=hi]
        ds = [fmean(metric(e,"decode") for e in s[2:4])-fmean(metric(e,"decode") for e in s[4:])
              for s in group]
        print(lo,hi,len(ds),"faster",sum(z>0 for z in ds),"mean / median",round(fmean(ds),3),
              round(median(ds),3))
assert passed == report["passed"]
print("fixed-input gates",passed)
PY
```

### 比對 D131 的重跑差

沿用 [D131 的凍結分組和原速紀錄](2026-12-20-blackbear-playback-order.md#重跑方式)。對同一輸入取 A1 減 A2，依序印出平均差、差的絕對值平均及其 P95。D132 的對應欄位是 `comparison.json` 各組的 `control_delta_ms`，其中 `gpu` 包含預填和單列。

```sh
PYTHONPATH=tools python3 -B - .local/d131/paced-1797753810 <<'PY'
import json, sys
from pathlib import Path
from statistics import fmean
from reference import blackbear_order as d
from reference.blackbear_stages import p95
root=Path(sys.argv[1])
plan=json.loads(Path(".local/d131/plan.json").read_bytes())
card=json.loads(Path(".local/ice-speech/reference.json").read_bytes())
for offset in (0,7):
    traces = []
    for tag in ("a1","a2"):
        rows, _, _ = d.verify(root/f"offset-{offset}"/f"{tag}.jsonl",plan,card,offset,tag)
        traces.append({(c["name"],i): e for c in rows for i,e in enumerate(c["events"][:-1])})
    a,b = traces
    assert a.keys()==b.keys() and len(a)==210
    print("D131",offset)
    for lo,hi in ((1,160),(1,1),(2,8),(9,160)):
        keys = [k for k in a if lo<=a[k]["steps"]<=hi]
        print(lo,hi,len(keys))
        for field in ("gpu_ms","encode_ms","wait_minus_gpu"):
            def ms(e):
                t=e["decoder"]
                return t[field] if field!="wait_minus_gpu" else t["wait_ms"]-t["gpu_ms"]
            ds=[ms(a[k])-ms(b[k]) for k in keys]
            print(field,*(round(q,3) for q in (fmean(ds),fmean(map(abs,ds)),p95(list(map(abs,ds))))))
PY
```

### 回查交付 P95 位置

下列輸出依序為起點、程序、前一包只有預填的筆數、其中達交付 P95 的筆數、步數至少 9 且達交付 P95 的筆數、交付 P95 與該組最大值。最後逐項列出 D132 的平均節省和改善筆數。若自行重建的 D131 時間有變，這段會列出當次選到的位置。要重現上述固定分組，沿用表內 23 筆位置。

```sh
PYTHONPATH=tools python3 -B - .local/d131/paced-1797753810 "$trace" <<'PY'
import sys,json
from pathlib import Path
from reference import blackbear_order as d
from reference.blackbear_stages import p95
root=Path(sys.argv[1])
plan=json.loads(Path(".local/d131/plan.json").read_bytes())
card=json.loads(Path(".local/ice-speech/reference.json").read_bytes())
positions=set()
for offset in (0,7):
    for tag in ("b1","a1","a2","b2"):
        rows, _, _ = d.verify(root/f"offset-{offset}"/f"{tag}.jsonl",plan,card,offset,tag)
        all_times=[]
        selected=[]
        longer=[]
        for c in rows:
            prev=None
            for e in c["events"][:-1]:
                all_times.append(d.delivery(e))
                if e["steps"]>=9:
                    longer.append(d.delivery(e))
                if prev==1 and e["steps"]>1:
                    selected.append(d.delivery(e))
                prev=e["steps"]
        q=p95(all_times)
        positions.update((c["name"],i) for c in rows for i,e in enumerate(c["events"][:-1])
                         if d.delivery(e)>=q)
        print(offset,tag,len(selected),sum(t>=q for t in selected),sum(t>=q for t in longer),round(q/1e6,3),round(max(selected)/1e6,3))
print("unique",len(positions),sorted(positions))
from reference import blackbear_interleaved as study
main=Path(sys.argv[2])
_,raw=d.read(main)
_,reference=study.hw.control(card,Path(".local/d117/prefix-m4-false-1797693196373.jsonl"))
_,events,_=study.verify(raw,reference,study.positions(card,reference))
top=[e for e in events if (e["name"],e["index"]) in positions]
assert len(top)==len(positions)
print("steps",min(e["steps"] for e in top),max(e["steps"] for e in top))
for order in study.ORDERS:
    for key in ("decode","token_gpu","prefill_gpu","encode","before_gpu","after_gpu","other"):
        ds=[sum((.5 if v=="A" else -.5)*t[key] for v,t in zip(order,e["slots"][order],strict=True))
            for e in top]
        print(order,key,round(sum(ds)/len(ds),3),sum(d>0 for d in ds))
PY
```

### 核對補測的時間與比較方向

```sh
python3 -B - "$onset" .local/d132/comparison.json <<'PY'
import sys,json
from pathlib import Path
from statistics import median
_,*rows=map(json.loads,Path(sys.argv[1]).read_bytes().splitlines())
data=json.loads(Path(sys.argv[2]).read_bytes())["onset"]
assert len(rows)==40 and sum(len(r["runs"]) for r in rows)==128
assert len(data["comparisons"])==20
times={}
for row in rows:
    key=(row["name"],row["index"],row["gap"],row["fill"])
    sequence="".join(r["variant"] for r in row["runs"])
    assert sequence=="B"+row["fill"].strip("-")*row["gap"]+"B"
    first=row["runs"][-1]["windows"][1]
    times.setdefault(key,[]).append(first["gpu_start_ms"])
print("min/max actual spacing")
for gap in (1,2):
    intervals=[(r["runs"][-1]["start_ns"]-r["runs"][0]["start_ns"])/1e6
               for r in rows if r["gap"]==gap]
    print(gap,min(intervals),max(intervals))
for c in data["comparisons"]:
    key=(c["name"],c["index"],c["gap"])
    pair=times[(*key,c["fill"])]
    ref=times[(*key,"B")]
    delta=[x-y for x,y in zip(pair,ref,strict=True)]
    assert c["added_ms"]==delta and c["increased"]==(min(delta)>abs(ref[0]-ref[1]))
    print(*key,c["fill"],*[round(t,3) for t in pair],c["increased"])
for gap in (1,2):
    for fill in "-AHPB":
        items=[c for c in data["comparisons"] if c["gap"]==gap and c["fill"]==fill]
        targets=[e for c in items for e in c["targets"]]
        summaries=[[e[k] for e in targets] for k in ("before_gpu_ms","scheduling_ms","decode_ms")]
        print(gap,fill,sum(c["increased"] for c in items),
              *[None if None in col else round(median(col),3) for col in summaries])
PY
```

### 獨立複驗補測

再執行一次上方的 `interleaved::first_token` 測試，換用第二份輸出。兩批的門檻各自計算，分別留存。沿用主實驗的 `$trace`，重跑時以當次檔名替換。

```sh
onset=.local/d132/onset-1797757229726.jsonl
python3 -B tools/reference/blackbear_interleaved.py \
  --reference .local/ice-speech/reference.json \
  --baseline .local/d117/prefix-m4-false-1797693196373.jsonl \
  "$trace" --onset "$onset" > .local/d132/repeat.json
python3 -B - <<'PY'
import json
from pathlib import Path
from statistics import median
for path in ("comparison.json","repeat.json"):
    data=json.loads((Path(".local/d132")/path).read_bytes())["onset"]["comparisons"]
    for gap in (1,2):
        for fill in "-AHPB":
            items=[c for c in data if c["gap"]==gap and c["fill"]==fill]
            totals=[e["before_gpu_ms"] for c in items for e in c["targets"]]
            print(path,gap,fill,round(median(totals),3),sum(c["increased"] for c in items))
PY
```

### 回歸檢查

待計時完成後另跑下列命令。D124 的切換測試也會用到本機模型和 Metal。

```sh
(
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  cargo test "$@" -p openformosa-rs-runtime --features blackbear-validation --lib \
    blackbear::decode_bench::head_windows::head_switch -- --ignored --exact --nocapture
)
cargo fmt --all -- --check
cargo test "$@" --workspace --all-targets
cargo test "$@" --workspace --all-targets --features blackbear-validation
cargo test "$@" --workspace --all-targets --all-features
cargo clippy "$@" -p openformosa-rs-runtime -p openformosa-rs --all-targets \
  --features blackbear-validation --message-format short
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --check
```

## 驗證摘要

| 案例 | 驗證結果 | 判定 |
|---|---|---|
| V06 固定輸入與工作量 | 主實驗 2,120 次、補測與複驗共 256 次。每次輸入、首步分數、選字、字幕和派送都符合預期 | 通過 |
| V09 固定輸入解碼 | 四對平均解碼與單列 GPU 皆高於改善門檻，零次錯過間隔。獨立重算與報表一致 | 通過 |
| V09 首步等待 | 兩批 1,920 ms 的對照差異重現，1,280 ms 的 P 有一筆未重現 | 部分重現 |
| V09 原速交付 | 僅回查 D131，這次未重跑含聲學、結尾和記憶體峰值的全程測試 | 未測 |
| Rust 與 Metal | 預設、驗證建置各 263 通過、100 忽略。全功能 273 通過、109 忽略。D124 詞表切換和兩項 D132 實機測試另行執行。格式通過，Clippy 僅有既存的 `crates/runtime/src/graph/batch.rs:171` 分塊建議 | 通過 |
| 工具與發行 | Python 138 項通過，D118 至 D131 既有報表重算一致。62 份文件編號與連結、178 個 Cargo 套件、423 個公開檔案及 38 項排除規則均已核對 | 通過 |

## 留給下一位

D132 只驗證單台 M5 Max、同一批輸入的解碼。下一輪先用上表 23 個固定位置，在同一個程序內維持同一設定，重建每段從首包開始的聲學與字幕歷史。兩組各自連續執行，再調換程序順序。記錄第一個單列命令的啟動等待、後續步驟與 GPU 時間，對照真實交付 P95，另標示前一包只有預填的事件。若固定設定下沒有重現首步等待，優先追長解碼中的 GPU 波動，避免因交錯測試的額外等待就加入背景工作。

正式變更仍要通過 D131 的兩輪原速驗收，另需量測記憶體、長串流與其他裝置。這次沒有改正式推論路徑，省略這兩個需手動啟用的測試即可。
