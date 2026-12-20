# 2026-12-20．I13 BlackBear 詞表副本與 Metal 解碼命令時間

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D124](../decisions.md)

## 對照與目的

接續 `256bfd8`。[D123](2026-12-20-blackbear-half-head.md) 的四趟原速交付，結尾 P95 都落在同一段的 1 ms 末包。正序換用 FP16 詞表後，解碼 GPU 快了 14.42 ms，命令編碼與提交至返回扣掉 GPU 卻多出 26.59 ms。這一輪加入載入副本但不讀取的對照，區分保留額外權重及切換投影的影響。

## 實作與選擇

所有測試都開啟 TensorOps 和每 32 個權重共用一個尺度的 INT8 MLP。聲學編碼、文字嵌入、預填與點積維持 FP32。不使用前綴重用、Split-K、K/V 預取或 GPU 選字。正式 CLI、MCP 及既有離線範例不變。

| 組別 | 額外詞表緩衝區 | 單列詞表投影讀取 | 用途 |
|---|---:|---|---|
| A | 無 | FP32 | D122 的 INT8 MLP 對照 |
| C | 336.75 MiB | FP32 | 與 A 比較額外持有矩陣的影響 |
| B | 336.75 MiB | FP16 | 與 C 比較在相同緩衝區上切換投影的影響 |

- [模型與回放](../../crates/runtime/src/blackbear/head_windows.rs)直接使用既有聲學與解碼運算圖。在完成 INT8 和選配 FP16 打包後，才在解碼器掛上[測試用計時](../../crates/runtime/src/ops/half_head.rs)。A 不建立副本。實際檢查 B、C 的同一個 Metal 緩衝區長度為 353,107,968 位元組，這個數字不代表程序峰值或每一頁的實體駐留情形。
- 兩個程序各跑六趟。第一輪依 `A | C B B C | A`，第二輪依 `B C | A A | C B`。直線表示釋放上一份模型並重新載入。每對 B、C 共用模型和工作階段，在同一份預先轉好的權重之間切換讀取方式。A 不與 B、C 同時存在。每趟先連送第一段的八包暖機並核對，暖機不列入時間。無 CPU 回退。
- 每趟依 D121 清單從八段混講的第一包開始重建。每段獨立從零計時，每 640 ms 推入一包。選定 17 個位置共 320 步，分開計算 17 次預填與 303 次單列解碼。`mixed-04` 繼續到最後一筆暫定與結尾，兩筆分別有 11 步與 30 步。最後 16 個樣本距上一包只有 1 ms。結尾計時包含推入末包和完成轉錄。每段回放結束後才計算摘要，避免在這兩筆之間雜湊或寫檔。
- [D123 共用核對](../../crates/runtime/src/blackbear/half_head_bench.rs)比對 D117 的輸入、首組分數、ID 序列、文字、聲學列數、預填列數和派送。每個預填都須有 210 次 TensorOps、零次 INT8 與 FP16 替換，單列須有 87 次 INT8 替換，只有 B 的單列另有一次 FP16 詞表投影。聲學編碼器每筆有 45 次 TensorOps。
- [報表](../../tools/reference/blackbear_head_windows.py)再次檢查每筆輸入與工作量、載入順序、命令數和音訊時鐘。依 [D118](2026-12-19-blackbear-selection.md) 的同一組[時間邊界](../../tools/reference/blackbear_selection.py)分開主機編碼、從進入 `commit()` 到 GPU 啟動、GPU 執行、GPU 結束至主機返回及呼叫內其餘時間。另列 `commit()` 本身的時間，它可能和 GPU 重疊，不能再加進總和。
- 比較值一律為候選減對照。同一輪各取每組第一次出現配對，再取第二次出現配對。兩個方向的差都必須同號，絕對值都要大於該輪兩次對照的差，且兩輪方向相同，才列為穩定。這是事先設定的工程門檻，沒有估計統計顯著性。

## 重跑結果

### 逐步選字與單列時間

每趟 78 筆更新、881 步，扣除預填後有 803 次單列解碼、69,861 次 INT8 投影。只有 B 每趟另有 803 次 FP16 詞表投影。兩輪 12 趟合計 936 筆與 10,572 步，全部符合 D117。以下不含暖機。

表內為選定 17 個位置的 303 次單列解碼平均時間，單位為 ms。每組後面的 1、2 表示該輪第一次、第二次出現。GPU 前從進入提交量到 GPU 開始，GPU 後從 GPU 結束量到主機返回。前五個時間欄相加是一次解碼呼叫。最後一欄另按 D123 公式計算，為命令編碼加上提交至返回扣除 GPU 的時間，包含排程和等待。

| 輪次 | 組別 | 編碼 | GPU 前 | GPU | GPU 後 | 其餘 | 呼叫合計 | 命令扣掉 GPU |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | A1 | 0.1693 | 0.2095 | 6.8282 | 0.0775 | 0.0422 | 7.3268 | 0.4566 |
| 1 | C1 | 0.1649 | 0.2098 | 6.7255 | 0.0754 | 0.0398 | 7.2154 | 0.4503 |
| 1 | B1 | 0.1611 | 0.2126 | 6.1083 | 0.0760 | 0.0391 | 6.5971 | 0.4500 |
| 1 | B2 | 0.1647 | 0.2126 | 6.1711 | 0.0755 | 0.0423 | 6.6663 | 0.4531 |
| 1 | C2 | 0.1706 | 0.2105 | 6.6908 | 0.0811 | 0.0424 | 7.1954 | 0.4624 |
| 1 | A2 | 0.1829 | 0.2166 | 6.7272 | 0.0797 | 0.0440 | 7.2504 | 0.4794 |
| 2 | B1 | 0.2697 | 0.2012 | 6.1751 | 0.0806 | 0.0657 | 6.7922 | 0.5518 |
| 2 | C1 | 0.2092 | 0.2097 | 6.7372 | 0.0784 | 0.0509 | 7.2855 | 0.4976 |
| 2 | A1 | 0.2713 | 0.2343 | 6.7248 | 0.0802 | 0.0621 | 7.3727 | 0.5862 |
| 2 | A2 | 0.1864 | 0.1639 | 6.8888 | 0.0705 | 0.0499 | 7.3595 | 0.4211 |
| 2 | C2 | 0.1748 | 0.1769 | 6.8827 | 0.0733 | 0.0433 | 7.3510 | 0.4252 |
| 2 | B2 | 0.2938 | 0.2363 | 6.3015 | 0.0799 | 0.0657 | 6.9771 | 0.6103 |

- A 與 C 都讀取原本的 FP32 詞表。單步命令扣掉 GPU 後，C 減 A 依序為 −0.0063、−0.0169、−0.0885、+0.0041 ms。單獨保留副本沒有穩定增加耗時，也不能由此推論它在小記憶體機型沒有代價。
- 在同一模型從 C 切到 B，單列 GPU 四次各省 0.6172、0.5196、0.5622、0.5812 ms（7.77%–9.18%）。兩輪的 C 重跑差為 0.0347 和 0.1455 ms。單列呼叫總時間各省 0.6183、0.5290、0.4933、0.3739 ms。GPU 和呼叫平均時間都通過四次門檻。
- 主機端的命令耗時（編碼加等待扣掉 GPU）沒有穩定增加。B 減 C 第一輪為 −0.0003、−0.0094 ms，第二輪為 +0.0542、+0.1850 ms。D123 同位置含預填時，四趟命令耗時平均每步 0.683–0.958 ms，本次 0.431–0.630 ms。即使取相同位置，兩種回放也不能直接互當對照。
- 六次載入的快照驗證為 1,860–2,320 ms，模型建立 555–760 ms，工作階段建立 6.3–7.9 ms。各階段分開計時，未清除系統快取。

### 1 ms 末包

以下是同一位置的 30 步合計時間，包含預填。前筆阻塞從末包到期量到上一筆暫定結束。處理時間另含聲學編碼與命令外的工作，交付再計入前筆阻塞及其餘喚醒延遲。單位為 ms。這裡只比較指定的一筆，沒有重算整批結尾 P95。

| 輪次 | 組別 | 前筆阻塞 | 編碼 | GPU 前 | GPU | GPU 後 | 處理 | 交付 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | A1 | 148.86 | 4.88 | 6.42 | 231.30 | 2.29 | 253.07 | 401.93 |
| 1 | C1 | 189.92 | 4.92 | 6.19 | 231.83 | 2.15 | 253.30 | 443.22 |
| 1 | B1 | 138.58 | 4.90 | 6.37 | 212.82 | 2.48 | 234.64 | 373.22 |
| 1 | B2 | 145.53 | 4.88 | 6.35 | 213.40 | 2.56 | 235.74 | 381.27 |
| 1 | C2 | 149.86 | 5.01 | 6.41 | 231.02 | 2.31 | 252.74 | 402.60 |
| 1 | A2 | 168.22 | 6.05 | 6.25 | 234.26 | 2.41 | 257.22 | 425.45 |
| 2 | B1 | 152.34 | 19.55 | 20.55 | 215.71 | 2.98 | 274.53 | 426.87 |
| 2 | C1 | 149.03 | 4.89 | 5.79 | 231.13 | 1.97 | 251.90 | 400.93 |
| 2 | A1 | 147.28 | 4.95 | 6.06 | 232.43 | 2.15 | 253.74 | 401.02 |
| 2 | A2 | 146.57 | 6.35 | 4.62 | 233.78 | 2.38 | 255.48 | 402.05 |
| 2 | C2 | 171.90 | 5.24 | 3.91 | 233.09 | 2.00 | 252.46 | 424.36 |
| 2 | B2 | 190.64 | 5.61 | 6.94 | 218.74 | 2.34 | 242.06 | 432.71 |

B 相較 C 的結尾 GPU 省 14.35–19.00 ms，從 GPU 完成到主機返回的總時間多 0.25–1.00 ms。這兩項都通過四次同向門檻。交付時間則從第一輪快 70.01、21.33 ms，變為第二輪慢 25.93、8.35 ms。兩次變慢有不同的來源。

- 第二輪 B1 相較同一模型的 C1，GPU 省了 15.42 ms。命令編碼多 14.66 ms，從進入提交到 GPU 開始又多了 14.76 ms。B1 的 30 次 `commit()` 呼叫合計只有 0.57 ms，無法解釋這段差距。
- 進一步把 Metal 回報的排程時間與 GPU 開始前的區間取交集。B1 的 20.55 ms 可分為排程開始前 1.35 ms、排程中 5.46 ms、排程結束至 GPU 開始 13.74 ms。C1 同三項為 0.37、3.33、2.09 ms。此處以驅動程式回報的時間邊界定位，無法判定系統排程、記憶體壓力或其他負載的因果關係。
- 第二輪 B2 的結尾本身比 C2 快 10.40 ms，卻多等前一筆 18.74 ms。第一輪 C1 與 A1 相比也有類似現象，結尾本身只差 0.24 ms，前筆阻塞卻多出 41.06 ms。只看最後 30 步的 GPU 時間會漏掉這項成本。

### 哪些暫定字幕的第一個單列步驟會等較久？

這是檢視計時後增加的分組，未參與前述驗收。從所有 640 ms 暫定更新取出每筆預填之後的第一個單列命令，略過沒有單列的更新，另外排除 1 ms 結尾。表內是從進入提交到 GPU 開始的中位數，括號內為其中排程區間的中位數，單位均為 ms。兩項各自取中位數。

| 本筆之前的狀態 | 每輪觀察數 | 第一輪 | 第二輪 |
|---|---:|---:|---:|
| 錄音首包，本包已有單列 | 24 | 0.194（0.101） | 0.205（0.109） |
| 前一包只有預填 | 24 | 5.343（5.245） | 6.506（6.387） |
| 前一包也有單列 | 390 | 0.205（0.108） | 0.206（0.109） |

前一包只有預填的 48 次觀察均來自同四段錄音的第二包，最短等 3.59 ms。同一批中，前一包也有單列的 780 次觀察最長等 1.34 ms。三種詞表設定都能觀察到這個差異。這一組等待主要落在排程區間，與第二輪 B1 末包在排程結束後的等待不同。錄音、位置和離上次單列運算的間隔都可能影響結果，重播 12 次並未增加獨立錄音數。

## 重跑方式

本機為 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。從根目錄執行，先依 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權的快照、16 kHz 單聲道 PCM16、D117 完整預填與 D121 位置清單。暫定上限 160 步，結尾 448 步。語言 `zh`，無自訂提示或熱詞。模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| Metal 計時測試執行檔 | `adfdb70dea1be5d8cf3faf7edce3a1e7e8e1ddac621cbd09704c84909170b1d1` |

兩個程序依序單獨執行。測試可能超過五分鐘。只在下列命令的子程序設定環境變數。資料、計時和報告留在忽略目錄。

```sh
mkdir -p .local/d124
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d124/build\"" \
  --target-dir .local/d124/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  for order in A B; do
    BLACKBEAR_HEAD_ORDER="$order" cargo test "$@" -p openformosa-rs-runtime --lib \
      blackbear::decode_bench::head_windows::paced -- --ignored --exact --nocapture
  done
)
```

使用兩次測試列印的檔名替換下列本機路徑，A 開頭的實驗在前。分析程式只輸出彙總數據。

```sh
python3 -B tools/reference/blackbear_head_windows.py \
  --reference .local/ice-speech/reference.json \
  --positions .local/d121/paced-1797693636/tail-positions.json \
  --baseline .local/d117/prefix-m4-false-1797693196373.jsonl \
  .local/d124/windows-A-1797742005881.jsonl .local/d124/windows-B-1797742328290.jsonl
```

### 比對 D123 同一批位置

D123 只保留逐筆總計。連同預填計算這 17 筆的 320 步，印出每步命令編碼加等待扣掉 GPU 的平均毫秒數。兩輪使用的回放程序、記錄細節和輸入時鐘不同，只用來確認現象能否重現。

```sh
python3 -B - <<'PY'
import json
from pathlib import Path

positions = json.loads(Path('.local/d121/paced-1797693636/tail-positions.json').read_bytes())
def matched(clips):
    events = {r["name"]: r["events"] for r in clips}
    selected = [events[n][i] for n, i in positions]
    assert sum(e.get("signature", e)["steps"] for e in selected) == 320
    commands = [e["decoder"] for e in selected]
    return sum(r["encode_ms"] + r["wait_ms"] - r["gpu_ms"] for r in commands) / 320

for key in ("a1", "b1", "b2", "a2"):
    _, *clips = map(json.loads, Path(f".local/d123/paced-1797740801/{key}.jsonl").read_bytes().splitlines())
    print("D123", key, round(matched(clips), 4))
for name in (".local/d124/windows-A-1797742005881.jsonl", ".local/d124/windows-B-1797742328290.jsonl"):
    header, *passes = map(json.loads, Path(name).read_bytes().splitlines())
    for row in passes:
        print("D124", header["order"][0][0], row["slot"], row["variant"], round(matched(row["clips"]), 4))
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。另以 D118 的六個本機輸入驗證共用的時間切分，D119 至 D123 依各自紀錄重算。

```sh
BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl" \
BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json" \
  cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::half_head_bench::partials -- --ignored --exact --nocapture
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

## 驗收與限制

兩個 [D124 原速測試](../../crates/runtime/src/blackbear/head_windows.rs)與 D123 的四趟慢更新回歸另行執行。回歸紀錄為 `.local/d123/head-partials-1797742651141.jsonl`，296 筆全部相符。一般與開啟 `blackbear-validation` 的 Rust 工作區測試各 260 項通過、80 項略過，完整功能含 OCR 為 270 項通過、89 項略過。Python 104 項通過，包含 [D124 合成測試](../../tools/test_blackbear_head_windows.py)。D118 至 D123 的分析輸出逐位元組相符。格式、54 份文件追蹤與連結、178 個套件授權及 403 個公開檔案檢查通過。Clippy 只報告 [batch.rs 的既有警告](../../crates/runtime/src/graph/batch.rs#L171)。

只在一台 M5 Max 的 TensorOps 路徑量測。所有試次均重用八段相同的混講輸入。D121 挑出的位置與 D123 的末包屬於定位案例，每段重新起算音訊時鐘，且帶有計時、選字與輸入核對的成本。這一輪沒有移除額外計時重跑完整 30 段、測量程序峰值、麥克風、其他晶片或多使用者。正式 CLI 與 MCP 保留原設定。離線範例不指定 `--half-head` 且啟用 `--tensor-ops --int8-mlp` 時，MLP 用 INT8，詞表投影維持 FP32。

## 留給下一位

先隔離前一包僅預填後出現的等待。從固定的八段混講重建首兩包，保留四段首包僅預填與四段首包也有單列解碼的案例。保持輸入、首組分數、每步 ID 及派送相同，只改變上一個單列命令結束到下一個單列命令之間的時間。先在 A 組測量，分開記錄「最後一次使用 INT8 權重到下一次使用」和「第一包結束到第二包開始」兩個實際間隔。可在固定暖機後調整首包與第二包的等待，並顛倒順序複測。

比較第一個單列命令的編碼、提交到排程開始、排程本身、排程結束到 GPU 啟動及 GPU 完成到返回。先確認相同錄音是否隨間隔改變，再考慮緩衝區管理的實驗。另將 1 ms 末包的偶發波動保留為獨立案例。任何正式優化仍須回到關閉額外計時的完整 30 段，通過逐筆核對與雙向交付門檻。
