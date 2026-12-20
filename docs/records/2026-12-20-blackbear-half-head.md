# 2026-12-20．I13 BlackBear 詞表輸出改讀 FP16 權重

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D123](../decisions.md)

## 對照與目的

從 `38d3c21` 接續。[D122](2026-12-20-blackbear-int8-stages.md) 啟用 INT8 MLP 後，詞表輸出只派送一次就占每步派送時間的 16.70%。單步要讀取 114,944 × 1,536 個 FP32 權重。能否縮小這次投影的讀取量，同時保留每一步選字，讓使用者更早看到字幕？

兩組都開啟 TensorOps 和每 32 個權重共用一個尺度的 INT8 MLP。A 沿用 FP32 詞表輸出，B 只有單列解碼的詞表投影讀取 FP16。沒有啟用前綴重用、注意力預取、Split-K 或 GPU 選字。其他模型、正式 CLI 和 MCP 都維持原設定。

## 實作與選擇

- [原始運算圖](../../crates/runtime/src/graph.rs)的詞表輸出和文字嵌入共用矩陣。若直接更換這份權重，會同時改變嵌入和預填。B 在[模型載入](../../crates/runtime/src/ops/half_head.rs)時另存 353,107,968 位元組，也就是 336.75 MiB。先檢查 GPU 建議工作集，再在 GPU 轉換。若轉換為 FP16 後有非有限值就拒絕這份矩陣。
- [Metal 派送](../../crates/runtime/src/ops/metal.rs)只在單一 ID 的嵌入啟動 INT8 路徑後、完成 87 次 INT8 MLP 投影、形狀為 1,536 × 114,944 且輸出位移為零時改用[新核心](../../crates/runtime/src/ops/half_head.metal)。核對原始權重緩衝區的身分。每個 SIMD 群組算一個分數，每次讀取四個半精度權重，先轉回 FP32，再按原來順序做點積與歸約。預填儘管也只取最後一列計算詞表輸出，仍使用 FP32。
- [品質測試](../../crates/runtime/src/blackbear/half_head_bench.rs)由第一包開始，分別讓兩個模型自己選字。用 [D117](2026-12-19-blackbear-prefix.md) 完整預填的輸入、首組分數、生成 ID、聲學列數、步數、字幕與派送摘要作為第三份對照。測試程序只在記憶體保留 A 的 ID 序列，若結果有別就記下第一個不同位置並停止比較。每次更新都驗證 B 的 FP16 投影次數等於步數減一，A 必須為零。
- 在測試建置通過後，只讓 `blackbear-validation` 的[離線回放範例](../../crates/cli/examples/blackbear_stream.rs)使用 `--half-head`。它要求 `--tensor-ops --int8-mlp --trial paced-once`，不允許分項計時。兩組使用同一份執行檔，只有 B 配置第二份詞表矩陣。[分析程式](../../tools/reference/blackbear_paced.py)另用 `--half-head` 指定比較對象，避免把 A 當成全 FP32 對照。

## 正確性

| 驗收 | 輸入 | 觀察 | 判定 |
|---|---|---|---|
| V06 合成矩陣 | 捨入中點、正負值、零、最小正規值與最大有限值 | 與先捨入再展成 FP32 的投影一致，溢位、無窮與 NaN 均拒絕 | 通過 |
| V06 慢更新 | 8 段混講的 17 個位置，包含先前的每一包 | 每趟 74 筆、821 步完全相符，兩組各有 64,989 次 INT8 投影，B 另有 747 次 FP16 詞表投影 | 通過 |
| V06 完整語料 | 每段直到結尾，國語、臺語、混講共 30 段 | 每趟 240 筆、2,009 步，153,903 次 INT8 投影，B 另有 1,769 次 FP16 詞表投影。輸入、首組分數、ID、字幕與 D117 相符 | 通過 |
| V06 整合 | 9 案各跑整段、增量及重播，再驗證長音檔 | [整合測試](../../crates/runtime/src/blackbear/tests.rs)共 27 組、107 次更新、67,860 次 INT8 投影和 780 次 FP16 詞表投影，與 D114 和 D122 紀錄的字幕與步數相符，長音檔分窗及文字也相符 | 通過 |

D122 檢查出詞表權重中有 176,527,087 個值轉成 FP16 再還原時會改變。這裡驗證的是這批輸入的首組分數和隨後每步選字。後續每一步的完整分數未作逐位比對，其他錄音仍可能出現選字差異。

## 固定位置的逐步解碼

重建 17 個慢更新，先比較處理相同輸入所需的時間。依 A1、B1、B2、A2 重新載入模型，保留呼叫邊界計時，未啟動逐項派送計數器。每趟只統計選定位置的 17 次預填與 303 次單列解碼，表內均為每次呼叫的平均毫秒數。

| 次序 | 預填 GPU | 單列 GPU | 單列呼叫總時間 | 單列 FP16 詞表派送次數 |
|---|---:|---:|---:|---:|
| A1 | 30.022 | 6.693 | 7.089 | 0 |
| B1 | 30.085 | 6.047 | 6.403 | 303 |
| B2 | 30.067 | 6.054 | 6.417 | 303 |
| A2 | 30.147 | 6.807 | 7.328 | 0 |

單列 GPU 每步分別少 0.645 和 0.753 ms，呼叫總時間包含 GPU。這一組只用來定位。以下回到原速回放，移除逐步計時。

## 原速字幕交付

每趟使用獨立程序，量測 210 次暫定和 30 次結尾。四趟共 960 筆字幕和 8,036 步，逐筆與 D114 相符。每次更新的聲學編碼器與解碼器分別有 45 和 210 次 TensorOps 派送。每趟各有 153,903 次 INT8 投影。A 沒有 FP16 詞表投影，B 有 1,769 次。

| 次序 | 暫定 P95（ms） | 結尾 P95（ms） | 峰值（MiB） | 快照驗證（ms） | 載入模型（ms） | 建立工作階段（ms） |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 210.93 | 390.90 | 7,734.40 | 1,765.33 | 751.75 | 15.64 |
| B1 | 193.36 | 414.91 | 8,070.15 | 1,781.98 | 608.66 | 13.46 |
| B2 | 201.59 | 399.29 | 8,066.45 | 1,814.79 | 617.92 | 13.70 |
| A2 | 209.54 | 420.83 | 7,735.46 | 1,836.06 | 593.50 | 13.14 |

依 [V06 和 V09](../validation.md) 比較 A1 減 B1 和 A2 減 B2，使用未捨入的奈秒值。兩個方向都須快過兩次 A 的差距。程序峰值各多 335.75 和 330.99 MiB。啟動沒有清除系統快取，表中最後三欄只列成本，未比較冷啟動速度。

| 驗收 | 正序 | 反序 | 對照重跑差 | 判定 |
|---|---:|---:|---:|---|
| 暫定交付 P95 | 快 17.57 ms（8.33%） | 快 7.95 ms（3.79%） | 1.40 ms | 通過，四趟 840 次均未超過 640 ms |
| 結尾交付 P95 | 慢 24.00 ms（6.14%） | 快 21.53 ms（5.12%） | 29.92 ms | 未通過 |

### 為何結尾交付沒有穩定改善

分析程式的 `at_p95` 取交付時間等於 P95 的所有更新。同值時列筆數與平均分項，並檢查兩組是否落在相同位置。暫定的四趟分別落在 21、8、17、21 步的四筆不同更新，只能比較整體分布。按相同位置配對時，至少九步的 82 筆暫定總處理時間省下 713.39 和 206.89 ms。只預填的 32 筆完全沒換詞表投影，仍出現一趟快 115.07 ms、一趟慢 147.74 ms 的波動。

30 次結尾的 P95 是第二慢的一筆。四趟都落在 `mixed-04`，最後一包只有 1 ms，前一筆暫定還在解碼，接著結尾要走 30 步。下表各欄單位為 ms，加總等於該次交付時間。從提交到返回的時間已扣掉 GPU 執行。其餘包含聲學編碼、喚醒延遲與命令外的處理。

| 次序 | 等前一筆結束 | 解碼 GPU | 解碼命令編碼 | 解碼提交至返回扣掉 GPU | 其餘 |
|---|---:|---:|---:|---:|---:|
| A1 | 144.04 | 229.14 | 4.60 | 4.95 | 8.17 |
| B1 | 151.44 | 214.73 | 17.62 | 18.53 | 12.60 |
| B2 | 168.36 | 211.64 | 4.46 | 5.56 | 9.27 |
| A2 | 168.28 | 233.38 | 5.44 | 5.71 | 8.01 |

正序的 GPU 省了 14.42 ms，但多等前一筆 7.40 ms，解碼命令編碼多 13.02 ms，提交到返回扣掉 GPU 又多 13.57 ms，其餘多 4.43 ms。反序沒有重現同樣的額外延遲，GPU 省下的 21.74 ms 大多反映在交付上。

再把每趟 240 次更新的實際處理時間加總，排除等待音訊和等候前一筆的時間。解碼 GPU 合計省 1,585.79 和 1,075.44 ms，命令編碼和提交至返回扣掉 GPU 合計多 596.32 和 737.63 ms。整批處理時間正序省 921.32 ms，反序多 327.94 ms。可由報告中兩類更新的 `totals_ms` 重算，分別取 `decoder_gpu`、`decoder_encode + decoder_wait - decoder_gpu` 與 `service`。這些差額包含排程與等待，現有資料無法確定是否由額外的常駐矩陣或派送方式造成。

## 重跑方式

從專案根目錄執行。測試機為 Apple M5 Max、128 GiB、macOS 26.7.3，Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 準備授權快照、D114 原速紀錄、D117 完整預填檔和 D121 位置清單。語料為 144.91 秒、16 kHz 單聲道 PCM16，暫定上限 160 步、結尾 448 步，未給熱詞或自訂提示。

- 模型 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。
- 參考清單 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。本次使用 D122 相同位置清單，SHA-256 為 `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe`。
- 四趟原速共用執行檔的 SHA-256 為 `ebf1d1f23d405f13c8ee8686b30045a47730f8a81add44107fb187c9be701dc5`。下列檔名來自本機，各次重跑請替換成當次輸出。逐筆紀錄、模型與語音只放在 `.local/`。

### 正確性與固定位置計時

依序執行。測試會在第一處不一致時停止。以測試輸出的檔名分析，若未通過驗證就停止後續速度比較。

```sh
mkdir -p .local/d123
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d123/build\"" \
  --target-dir .local/d123/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in ops::metal::half_head::half_head_matches_rounded_fp32 \
              blackbear::decode_bench::half_head_bench::partials \
              blackbear::decode_bench::half_head_bench::corpus \
              blackbear::tests::half_head_parity; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
)
```

首輪先在測試建置核對 A、B，紀錄為 `.local/d123/head-partials-1797740598858.jsonl` 和 `.local/d123/head-corpus-1797740676844.jsonl`。整合輸出在 `.local/ice-release-v2/half-head-{native,long}-1797740734.jsonl`。另核對 D114 的 `{native,long}-1797682754.jsonl` 和 D122 的 `int8-mlp-{native,long}-1797739894.jsonl` 中的 `metal4` 結果。下列腳本讀取加入反序複測後的四趟位置紀錄，輸出次序、歷史筆數、選中筆數、單列步數、選中位置的 FP16 派送次數、平均預填 GPU 及單列 GPU 與主機時間。

```sh
python3 -B - .local/d123/head-partials-1797741406897.jsonl <<'PY'
import json
import sys
from pathlib import Path
from statistics import mean

header, *rows = map(json.loads, Path(sys.argv[1]).read_bytes().splitlines())
assert header["order"] == [False, True, True, False]
positions = list(map(tuple, header["positions"]))
for slot, half in enumerate(header["order"]):
    history = [r for r in rows if r["slot"] == slot]
    assert all(r["half_head"] == half and not r["differences"] and
               r["first_changed_id_index"] is None for r in history)
    chosen = [r for r in history if "calls" in r]
    assert [(r["name"], r["index"]) for r in chosen] == positions
    tokens = [c for r in chosen for c in r["calls"][1:]]
    print(slot, len(history), len(chosen), len(tokens), sum(r["head_calls"] for r in chosen),
          round(mean(r["calls"][0]["gpu_ms"] for r in chosen), 4),
          round(mean(c["gpu_ms"] for c in tokens), 4),
          round(mean(c["wall_ms"] for c in tokens), 4))
PY
```

### 原速交付

沿用上方的 Cargo 參數。啟動四個獨立程序，依序執行。本次輸出目錄為 `.local/d123/paced-1797740801`。每趟 30 段共用連續時鐘，從音訊應到時間量到字幕可用，包含上筆仍在處理的等待。快照驗證、模型和工作階段建立另計。

```sh
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
(
  set -e
  dir=".local/d123/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops --int8-mlp
    case "$pass" in
      b*) set -- "$@" --half-head ;;
    esac
    echo "$pass"
    .local/d123/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
  python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
    --baseline .local/d114/baseline.jsonl --half-head "$dir" > "$dir/comparison.json"
  cat "$dir/comparison.json"
)
```

### 回歸驗證

```sh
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

D123 的四項 Metal 測試另行執行，均通過。加入反序計時欄位後重跑完整語料，兩組共 480 筆的選字、字幕、工作量和首輪一致，見 `.local/d123/head-corpus-1797741611914.jsonl`。另以 `.local/ice-release-v2/half-head-{native,long}-1797741677.jsonl` 複核 27 組整合及長音檔，仍與 D114、D122 相符。

預設與開啟 `blackbear-validation` 的 Rust 工作區測試各 260 項通過、79 項略過。全功能含 OCR 的測試 270 項通過、88 項略過。Python 98 項通過。D119 至 D123 的原速報告及 D122 兩次分項報告重算後與原檔逐位元組相同。格式、53 份文件的連結與追蹤、178 個 Cargo 套件授權與 399 個公開檔案檢查通過。Clippy 只報告 [batch.rs 的既有警告](../../crates/runtime/src/graph/batch.rs#L171)。

只在一台 M5 Max 的 TensorOps 路徑測量。17 個位置來自同一批語料，反序重跑也沒有增加獨立樣本數。長音檔只驗證分窗轉錄。未測其他晶片、一般 Metal、多使用者或長時間連續麥克風輸入。

暫定交付達標，結尾未達標，還要額外保存詞表權重。依 [D123](../decisions.md) 只保留驗證建置。在離線範例移除 `--half-head` 即回到 A，不會建立 FP16 副本。正式 CLI 與 MCP 的預設值和可用選項都不變。

## 留給下一位

在測試建置增加 C，載入與 B 相同的 FP16 副本，但繼續使用 A 的 FP32 詞表投影。依 [D118](2026-12-19-blackbear-selection.md) 的時間邊界分開量命令編碼、提交、GPU 開始與結束、主機返回。先重建同一批 17 個位置，再檢查 `mixed-04` 的最後一筆暫定與 1 ms 末包。回放從第一包開始，另外記錄前一筆尚未結束的時間。

以 A 和 C 比較保留額外權重的成本。再讓相同常駐權重輪流走 C 和 B，檢查切換投影時編碼及返回時間是否也隨之改變。先核對各組派送和選字，再看反序能否重現。先不加入注意力投影或 K/V 預取，以免改變多個條件。若要採用任何修改，仍須關閉額外計時，重跑完整原速交付並通過暫定和結尾門檻。
