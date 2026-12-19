# 2026-12-19．I13 BlackBear TensorOps 滿 64 列才保存前綴

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D121](../decisions.md)

## 對照與目的

從 `c64ee41` 接續。[D120](2026-12-19-blackbear-metal-paced.md#從幾列開始保存前綴)模擬了三種保存條件。TensorOps 的密集投影按 64 列補齊。30 段錄音的第二筆暫定字幕都可以從 40 列縮到 14 列，投影仍須處理一個區塊。若一開始就省去保存狀態的成本，能否提早交付字幕？

每段從空狀態開始，完整預填 A 每次重算，每次保存 B 使用 [D117](2026-12-19-blackbear-prefix.md) 的前綴重用，延後保存 C 從完整預填達 64 列開始保存。這批語音有 11 次從 64 列跨過第一個區塊。若從 65 列才開始保存，這 11 次就沒有前一個狀態可用。

## 實作與選擇

- [模型與串流](../../crates/runtime/src/blackbear/mod.rs)保留完整預填與每次保存。測試和 `blackbear-validation` 建置另可使用 `Model::metal_tile_prefix`，限 TensorOps，初始化失敗不回退。只有增量暫定字幕可建立保存點。正式 CLI 與 MCP 沒有新增選項。
- [文字解碼器](../../crates/runtime/src/blackbear/text.rs)以指令、聲學向量及文字後綴的總列數判斷。未達門檻就重設工作區。達到門檻時按原規則[逐位核對](../../crates/runtime/src/graph/prefix.rs)，只保存指令及音訊邊界前的狀態。若剩餘輸入與完整後綴超過 256 列，沿用完整重算。
- [工作階段](../../crates/runtime/src/lib.rs)回報能否建立保存點，成功完成推論後才更新該次統計。第一次保存時沿用的列數為零。實驗版[離線回放](../../crates/cli/examples/blackbear_stream.rs)在三種設定都記錄 `full_rows`、`checkpointed` 與 `reused_rows`。只有 C 加上 `--tile-prefix`，需要 `--tensor-ops --reuse-prefix --trial paced-once`，不能同時啟用量化、預取或分段計時。
- [診斷](../../crates/runtime/src/blackbear/prefix_bench.rs)與[原速回放](../../tools/reference/blackbear_paced.py)分開執行。先核對同一筆輸入、首組分數、全部生成 ID 與字幕，再依錄音代號與事件序號對照六趟原速的列數、保存位置、步數、字幕和實際派送。診斷的時間不參與速度比較。

## 輸出與狀態

合成音訊每次增加 640 ms，連續更新 46 次。一般 Metal 與 TensorOps 每次保存各驗證 46 個保存點，TensorOps 延後保存驗證 42 個。每個保存點都與另一個工作階段從頭算到音訊末列的結果逐位比對，包含 44 份 K/V、7 份卷積與 7 份 SSM。共 7,772 份緩衝區相符。特別核對第 4、5、6 次更新的首組分數，另測長短交替、跨越 256 列、同時使用兩條串流、一次推送多包、取消、重設、結尾與重播。

30 段錄音每組各 240 次更新、2,009 步。三組輸入、首組分數、生成 ID、暫定文字及已確認文字的雜湊與 D117 相符，最後文字都符合上游參考。下表只看 210 筆暫定字幕。

| TensorOps 策略 | 保存次數 | 重用次數 | 跳過列數 | 實算列數 | 密集投影補齊後列數 | 減少區塊的事件數 |
|---|---:|---:|---:|---:|---:|---:|
| A 完整預填 | 0 | 0 | 0 | 14,984 | 20,224 | 0 |
| B 每次保存 | 210 | 180 | 10,640 | 4,344 | 13,440 | 81 |
| C 滿 64 列 | 98 | 81 | 7,050 | 7,934 | 13,440 | 81 |

C 符合 D120 的預測。比 B 少保存 112 次，同時多算了 3,590 列。兩者補齊後都比 A 少 6,784 列。補齊只影響部分密集投影，其他運算仍可能隨實際列數增加。

正式模型另用 [9 個參考案例](../../crates/runtime/src/blackbear/tests.rs)驗證整段、增量及重播，覆蓋語言、熱詞、自訂提示、靜音等。27 組共 107 筆更新的字幕與步數符合 D114，另有一個超過 30 秒的檔案通過分窗與整段轉錄比對。長檔測的是分窗辨識，沒有量長時間串流的交付延遲。

## 原速交付

以同一份 release 執行檔跑六個獨立程序，依 A1、B1、C1、C2、B2、A2 的次序執行。每趟連續播放相同的 30 段錄音，換段不重設時鐘。每 640 ms 一次暫定更新，最後一筆暫定和結尾即使同時到期也不合併。所有組別都用 TensorOps FP32，保留第一筆推論，關閉 K/V 預取、Split-K、量化及分段計時。

處理時間從呼叫開始算到字幕可用。交付延遲從音訊應到時刻算起，包含等待。下表為各自的 P95，單位 ms。超時為交付超過 640 ms 的筆數，結尾沒有下一包期限，僅列供參考。

| 設定 | 暫定處理 | 暫定交付 | 暫定超時 | 結尾處理 | 結尾交付 | 結尾超時 |
|---|---:|---:|---:|---:|---:|---:|
| A1 完整預填 | 254.2 | 257.4 | 0 | 457.9 | 524.9 | 0 |
| B1 每次保存 | 239.9 | 243.6 | 0 | 462.0 | 520.9 | 0 |
| C1 滿 64 列 | 274.1 | 276.7 | 0 | 480.0 | 526.2 | 1 |
| C2 滿 64 列 | 242.7 | 247.7 | 0 | 491.9 | 532.3 | 1 |
| B2 每次保存 | 260.2 | 264.3 | 0 | 479.9 | 552.6 | 0 |
| A2 完整預填 | 271.6 | 273.8 | 0 | 487.8 | 555.4 | 1 |

按 [V06](../validation.md#v06-blackbear-完整版)，每趟各取 210 筆暫定的第 200 筆及 30 筆結尾的第 29 筆。正序節省為同方向的對照減候選，例如 C 對 B 為 B1 減 C1，反序為 B2 減 C2。兩方向節省都須大於兩趟對照 P95 的絕對差。暫定另要求兩方向各自的逾時筆數不得增加。判定用奈秒，下表換算為 ms。負值表示變慢。

| 候選對照 | 事件 | 正序節省 | 反序節省 | 對照波動 | 判定 |
|---|---|---:|---:|---:|---|
| B 對 A | 暫定 | 13.74 | 9.55 | 16.49 | 未通過 |
| B 對 A | 結尾 | 4.04 | 2.79 | 30.44 | 未通過 |
| C 對 A | 暫定 | −19.35 | 26.14 | 16.49 | 未通過 |
| C 對 A | 結尾 | −1.24 | 23.05 | 30.44 | 未通過 |
| C 對 B | 暫定 | −33.09 | 16.59 | 20.69 | 未通過 |
| C 對 B | 結尾 | −5.28 | 20.26 | 31.68 | 未通過 |

延後保存與每次保存相比，暫定交付 P95 正序慢 33.09 ms，反序快 16.59 ms。反序的改善小於 B 的重跑差 20.69 ms。與完整預填相比，同樣是一趟較慢、一趟較快。結尾全部完整重算，三組都沒有穩定縮短結尾的交付延遲。

### 等待與積壓

受阻為音訊應到時前一筆尚未完成的次數。等待還包括執行緒喚醒。後方峰值是開始處理時，排在自己後面且已到期的事件數最大值。

| 設定 | 暫定受阻 | 暫定等待 P95（ms） | 結尾受阻 | 結尾等待 P95（ms） | 後方峰值 |
|---|---:|---:|---:|---:|---:|
| A1 完整預填 | 0 | 5.0 | 3 | 178.6 | 1 |
| B1 每次保存 | 0 | 5.0 | 4 | 170.4 | 1 |
| C1 滿 64 列 | 1 | 5.0 | 3 | 166.3 | 1 |
| C2 滿 64 列 | 1 | 5.0 | 3 | 181.7 | 1 |
| B2 每次保存 | 0 | 5.0 | 3 | 198.3 | 1 |
| A2 完整預填 | 1 | 5.0 | 4 | 192.8 | 1 |

六趟共 1,260 筆暫定字幕，最慢一筆為 348.9 ms，沒有超過 640 ms。180 筆結尾中有 3 筆超過 640 ms，都是 `mixed-03`。最後一筆暫定和結尾只差 33 ms，C1、C2、A2 的結尾分別等了 192.4、191.4、217.9 ms 才能開始處理。

## 哪些更新受影響

以下依 C 的實際保存決定把同一批 210 筆暫定分組，比較 B 和 C。每組分別加總處理時間與解碼 GPU 時間，下表按正序／反序列出 B 減 C 的差以及 C 較快的次數。波動是 B1 和 B2 同組總和的絕對差。時間為 ms，解碼 GPU 已包含在處理時間內。

| C 的處理方式 | 筆數 | 處理節省 | 處理波動 | 勝出 | 解碼 GPU 節省 | GPU 波動 | 勝出 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 不保存 | 112 | −613.00／226.79 | 422.32 | 39／59 | 82.83／17.92 | 178.34 | 56／44 |
| 首次保存 | 17 | −61.41／−41.70 | 62.98 | 7／7 | 22.61／−55.54 | 107.39 | 9／5 |
| 重用 | 81 | −1440.93／465.53 | 1487.90 | 13／53 | −244.95／236.52 | 261.66 | 35／52 |

省略保存的 112 筆裡，C 的解碼 GPU 加總分別少了 82.83／17.92 ms，均低於 B 的重跑差 178.34 ms。實際處理時間一趟增加、一趟縮短。另外 81 筆在 B 和 C 中重用完全相同的列數，處理時間的波動反而最大。

### 交付最慢的暫定字幕

量到第一趟 C 的差距後，再查看每趟交付延遲達到或高於該趟 P95 的事件。前三個數量欄以同一段、同一筆在 C 的保存方式分類，步數與受阻也只看這批事件。最後四欄為整趟 210 筆暫定字幕的時間加總，單位秒。其餘時間為實際處理減去兩段 GPU 時間，含主機工作、排程及同步等。Metal 的等待計時包含 GPU 執行，不能額外相加。

| 趟次 | 不保存 | 首次保存 | 重用 | 步數 | 受阻 | 處理 | 聲學 GPU | 解碼 GPU | 其餘 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 0 | 0 | 11 | 17–24 | 0 | 29.14 | 6.59 | 20.73 | 1.83 |
| B1 | 0 | 0 | 11 | 17–24 | 0 | 28.49 | 6.70 | 19.84 | 1.95 |
| C1 | 0 | 0 | 11 | 15–24 | 0 | 30.60 | 7.08 | 19.97 | 3.54 |
| C2 | 0 | 1 | 10 | 16–24 | 0 | 29.68 | 6.87 | 19.61 | 3.20 |
| B2 | 0 | 0 | 11 | 16–24 | 0 | 30.33 | 7.00 | 19.81 | 3.52 |
| A2 | 0 | 0 | 11 | 15–24 | 0 | 30.97 | 7.02 | 20.95 | 3.00 |

六趟各有 11 筆達到或超過 P95。66 筆紀錄中有 65 筆落在 B 和 C 都重用相同前綴的階段，1 筆在 C 首次保存。沒有一筆落在省略保存的 112 個位置，也沒有一筆因前一個更新還在處理而受阻。依錄音和事件序號去重後共 17 個位置，全是混講，生成 15–24 步。

這次調整主要改到較短的輸入，對交付最慢的事件幫助有限。C1 的暫定處理合計比 B1 多 2.12 秒，兩端 GPU 執行合計只多約 0.52 秒。B2 和 A2 的其餘時間也比 B1 和 A1 高。這批紀錄無法分辨其他程序負載、頻率、主機排程與各自的同步成本，不能把整個差距歸因於保存門檻。

## 程序啟動與記憶體

啟動分為快照核對、建模及建立兩個語言工作階段，沒有清除系統檔案快取。峰值取自 `ri_lifetime_max_phys_footprint`，包含啟動及推論。最後兩欄加總實際處理時間，排除等待音訊與啟動。

| 設定 | 核對（ms） | 模型（ms） | 工作階段（ms） | 峰值（MiB） | 暫定（s） | 結尾（s） |
|---|---:|---:|---:|---:|---:|---:|
| A1 完整預填 | 1842.7 | 666.8 | 19.1 | 6993.7 | 29.14 | 5.99 |
| B1 每次保存 | 1904.7 | 518.7 | 18.0 | 7005.0 | 28.49 | 6.12 |
| C1 滿 64 列 | 1841.3 | 517.4 | 21.2 | 7008.8 | 30.60 | 6.41 |
| C2 滿 64 列 | 1778.4 | 503.8 | 18.0 | 7007.8 | 29.68 | 6.37 |
| B2 每次保存 | 1792.6 | 521.3 | 18.5 | 7012.4 | 30.33 | 6.46 |
| A2 完整預填 | 1900.0 | 569.1 | 20.6 | 7001.9 | 30.97 | 6.27 |

C 相較 B 的程序峰值分別多 3.8 MiB 和少 4.6 MiB。只要曾經保存，工作區仍會保留已配置的緩衝區。減少保存次數沒有帶來一致的峰值下降。

## 重跑方式

從根目錄執行。測試機為 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D117](2026-12-19-blackbear-prefix.md#重跑方式)準備正式模型、語音清單、整合參考與 [D114 原速基準](2026-12-19-blackbear-profile.md#重跑方式)。模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式 `504dd66659859d184ad48d6aa502c74898298830`。測速清單為國語、臺語和混講共 144.91 秒的 16 kHz 單聲道 PCM16，無熱詞或自訂提示。暫定上限 160 步，結尾上限 448 步。

- 參考清單 SHA-256 為 `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763`。
- 六趟回放共用的執行檔 SHA-256 為 `b91475c00fe66cf175267a1632ffce3d77889d01c615c633f7dfb56687f9509d`。
- 逐筆紀錄只存於 `.local/`。下列指令使用本機此次產生的檔名。重跑時以實際輸出的新檔名替換。沒有 D114 原速基準時可略去 `--baseline` 及其路徑，仍須提供三組診斷檔。

### 狀態與品質

```sh
mkdir -p .local/d121
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d121/build\"" \
  --target-dir .local/d121/target
cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::prefix_bench::checkpoint_state -- --ignored --exact --nocapture
cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::decode_bench::prefix_bench::tensor -- --ignored --nocapture --test-threads=1
BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2" cargo test "$@" -p openformosa-rs-runtime --lib \
  blackbear::tests::tile_prefix_parity -- --ignored --exact --nocapture
python3 -B tools/reference/blackbear_prefix.py --baseline .local/d114/baseline.jsonl \
  .local/d117/prefix-m4-false-1797693196373.jsonl .local/d117/prefix-m4-true-1797693230157.jsonl
python3 -B tools/reference/blackbear_prefix.py --baseline .local/d114/baseline.jsonl \
  .local/d117/prefix-m4-false-1797693196373.jsonl .local/d121/prefix-m4-true-1797693263264.jsonl
```

本次整合測試產出 `.local/ice-release-v2/tile-prefix-{native,long}-1797693322.jsonl`，比對 D114 同一目錄的 `{native,long}-1797682754.jsonl` 中的 `metal4` 結果。A、B 的診斷檔沿用 `.local/d117/`，C 使用 `.local/d121/`。

### 原速交付

```sh
cargo build --release --locked --offline -p openformosa-rs --example blackbear_stream \
  --features blackbear-validation \
  --config "build.build-dir=\"$PWD/.local/d121/build\"" --target-dir .local/d121/target
(
  set -e
  dir=".local/d121/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 c1 c2 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops
    case "$pass" in
      b*) set -- "$@" --reuse-prefix ;;
      c*) set -- "$@" --reuse-prefix --tile-prefix ;;
    esac
    echo "$pass"
    .local/d121/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
)
python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
  --baseline .local/d114/baseline.jsonl \
  --tile-trials .local/d117/prefix-m4-false-1797693196373.jsonl \
    .local/d117/prefix-m4-true-1797693230157.jsonl \
    .local/d121/prefix-m4-true-1797693263264.jsonl \
  .local/d121/paced-1797693636
```

### 取出慢更新的位置

先用上方分析程式核對六趟。以下將每趟達到或超過暫定交付 P95 的位置聯集寫入同一個忽略目錄，序號從零開始。這批資料另存了 17 個位置。重跑時位置和筆數都可能改變。檔案以新建方式開啟，以免覆寫前一次結果。

```sh
python3 -B - .local/d121/paced-1797693636 <<'PY'
import json
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from reference.blackbear_paced import ORDER, read, p95

folder = Path(sys.argv[1])
positions = set()
for tag in ORDER:
    _, rows = read(folder / f"{tag}.jsonl")
    delay = {(r["name"], i): e["end_ns"] - e["due_ns"]
             for r in rows for i, e in enumerate(r["events"][:-1])}
    threshold = p95(list(delay.values()))
    positions.update(key for key, value in delay.items() if value >= threshold)
with (folder / "tail-positions.json").open("x", encoding="utf-8") as out:
    json.dump(sorted(positions), out)
print(len(positions))
PY
```

### 回歸檢查

```sh
cargo fmt --all -- --check
set -- --release --locked --offline --workspace --all-targets \
  --config "build.build-dir=\"$PWD/.local/d121/build\"" --target-dir .local/d121/target
cargo test "$@"
cargo test "$@" --features blackbear-validation
cargo test "$@" --all-features
cargo clippy --release --locked --offline -p openformosa-rs-runtime -p openformosa-rs \
  --all-targets --features blackbear-validation --message-format short \
  --config "build.build-dir=\"$PWD/.local/d121/build\"" --target-dir .local/d121/target
python3 -B -m unittest discover -s tools
python3 -B tools/check_plan.py
python3 -B tools/cargo_notices.py --check
python3 -B tools/check_release.py
git diff --check
```

## 驗收與限制

| 案例 | 預期 | 實際 | 判定 |
|---|---|---|---|
| V06 門檻與狀態 | 保存及重用與模擬相符，舊狀態不跨串流 | C 每趟 98 次保存、81 次重用，合成測試 134 個保存點逐位相同 | 通過 |
| V06 原速輸出 | 每趟 240 筆更新、2,009 步，與 D114 逐筆一致 | 六趟共 1,440 筆、12,054 步，每筆 45 次聲學、210 次解碼 TensorOps 派送，沒有 CPU 回退 | 通過 |
| V06 暫定交付 | C 在正反兩方向都超過各自的控制組波動，不增加逾時 | C 正序比 A 慢 19.35 ms、比 B 慢 33.09 ms | 未通過 |
| V09 結尾交付 | 雙向節省都超過各自的波動 | C 正序比 A 慢 1.24 ms、比 B 慢 5.28 ms | 未通過 |

預設與 `blackbear-validation` 兩種建置各 257 項 Rust 測試通過、74 項略過。加上 OCR 的全功能建置 267 項通過、83 項略過。前述模型與 Metal 測試另行執行。Clippy 只有 [batch.rs 的既有警告](../../crates/runtime/src/graph/batch.rs#L171)。Python 通過 88 項，舊版 D119 及 D120 兩種後端的報表逐位元組相符。格式、追蹤表、178 個 Cargo 套件授權與 391 個公開檔案檢查通過。

限同一台 M5 Max 和固定順序的 30 段錄音。原速交付從音訊應到算到結果可用，未測麥克風、MCP、顯示、多用戶或跨裝置延遲。分組是觀察到交付差距後做的診斷。重複測到同一筆錄音不等於增加獨立樣本。

## 留給下一位

保留原本的完整預填預設與每次保存選項。移除實驗版範例的 `--tile-prefix` 就會回到 B，另移除 `--reuse-prefix` 回到 A。暫不調整保存門檻。

下一輪優先量測 [D116 每組 32 權重的 INT8](2026-12-19-blackbear-quant.md) 啟用後，各段逐步解碼的時間占比。從上方 17 個位置重放該段自第一包到目標事件的輸入，先核對選字、步數和字幕。延伸 [D115 的逐步計時](2026-12-19-blackbear-stages.md)，分開量 MLP、其他投影、注意力、狀態更新和提交等待。檢查每個單列步驟確實替換 87 次 MLP 投影。這些位置只用來定位成本，正式比較仍須回到關閉額外計時的 30 段原速雙向對照。
