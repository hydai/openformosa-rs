# 2026-12-20．I13 BlackBear 短末包的主機編碼時間

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D127](../decisions.md)

## 對照與目的

從 `ad8efc7` 接續。[D126](2026-12-20-blackbear-half-attention.md) 反序時，1 ms 末包的解碼 GPU 省了 18.75 ms，主機編碼 Metal 命令卻多用 13.53 ms，末包本身慢了 0.84 ms。這次固定相同歷史，比較多持有 297 MiB 權重和切換投影兩種改變，也把計時對結果的影響分開看。

## 實作與選擇

[回放程式](../../crates/runtime/src/blackbear/host_encode.rs)沿用 [D124 的解碼器與事件計時](../../crates/runtime/src/blackbear/head_windows.rs)，只有單元測試可啟用。固定 TensorOps、INT8 MLP、完整 FP32 預填、FP32 詞表。停用前綴重用、K/V 預取、Split-K 和 GPU 選字。聲學模型不變。

| 設定 | 常駐的 FP16 注意力副本 | 單列 Q、K、V、O 讀取 | 比較目的 |
|---|---:|---|---|
| A | 0 | FP32 | 只有 INT8 MLP 的對照 |
| C | 297 MiB | FP32 | C 減 A，量多一份副本的影響 |
| B | 297 MiB | FP16 | B 減 C，量切換讀取和派送的影響。B 減 A 為合併差異 |

- 程序一按 `A / CBBC / A`，程序二按 `BC / AA / CB`。斜線代表卸載再建立模型。同一區塊的 B、C 共用同一份 [Metal 權重](../../crates/runtime/src/ops/half_attention.rs)與工作階段。每個設定在每個程序出現兩次，兩次都跑關閉和開啟分項計時各一趟。程序一前三個位置先關後開，後三個位置先開後關。程序二反轉開關順序。
- 每趟先用 `mixed-03` 前兩包暖機，不計入結果。程序一依序播 `mixed-04` 和 `mixed-03`，程序二反序。兩段各自重設工作階段與時鐘，16 kHz PCM16，每 640 ms 到一包。最後一包分別只有 16 和 528 個樣本。從第一包原速重建歷史，保留上一筆阻塞。等整段播完才核對摘要與序列化。
- 關閉分項時仍保留每步解碼的原有計時與派送檢查。開啟時，[測試探針](../../crates/runtime/src/ops/half_head.rs)從同一個 `Instant` 記下 32 個相對時刻，涵蓋建立命令與編碼器、進入[第一層](../../crates/runtime/src/graph.rs)前的準備、29 層各自的編碼、輸出和結束編碼。分組時 22 個注意力層和 7 個 Mamba 層都含該層的 MLP 及其他運算。量到的是 Rust 準備和 Metal API 記錄命令的合計，不能分辨兩者各占多少。
- 同時沿用 [Metal 命令時間窗](../../crates/runtime/src/ops/metal.rs)，在原來的同步點取提交、GPU 起迄和返回時間。沒有額外提交、讀回或等待。提交至完成已包含 GPU，拆分時不再加一次提交呼叫。關閉分項時只看整段等待扣掉 GPU 的餘額。
- [分析程式](../../tools/reference/blackbear_host_encode.py)對所有步驟檢查工作量、時序、分項總和與 D117 摘要。按[事先定下的 V06](../validation.md#v06-blackbear-完整版) 規則，同一程序內各設定按第一次對第一次、第二次對第二次。每個差值都要同號且絕對值大於該程序兩次對照的差距，兩個程序合計四對全過才判定穩定。開啟減關閉也用同一規則。主指標為關閉分項時，1 ms 末包的解碼命令編碼總時間。其餘指標用來定位。

## 回查 D126

把 D126 四趟的 240 筆更新依錄音與位置配對。32 筆只做預填，兩組都沒有單列 INT8 或 FP16 投影。下表是解碼命令編碼時間，單位為 ms。差值中位數取自逐筆相減。

| 次序 | 更新類型 | B 較慢 | A 中位數 | B 中位數 | B 減 A 中位數 | B 減 A 合計 |
|---|---|---:|---:|---:|---:|---:|
| 正序 | 僅預填 | 12 / 32 | 0.431 | 0.217 | −0.029 | −2.93 |
| 正序 | 有單列 | 94 / 208 | 2.385 | 2.120 | −0.044 | −100.63 |
| 反序 | 僅預填 | 21 / 32 | 0.187 | 0.466 | +0.114 | +4.17 |
| 反序 | 有單列 | 127 / 208 | 1.903 | 2.988 | +0.466 | +177.17 |

兩類更新在反序時都變慢。只有預填的事件也會波動，無法把反序整批增加的時間全歸給單列 FP16 派送。

## 結果

24 趟各完整回放兩段。每趟 27 筆、361 步，其中 334 步是單列，實際執行 29,058 次 INT8 MLP 投影。B 的每趟另有 29,392 次 FP16 注意力投影，A 和 C 都為零。沒有替換詞表。

| 驗收 | 預期 | 實測 | 判定 |
|---|---|---|---|
| V06 工作量與輸出 | 從首包開始符合 D117 | 648 筆、8,664 步的輸入、首組分數、ID、字幕摘要、聲學列數和步數相符。共 697,392 次 INT8、235,136 次 FP16 注意力投影 | 通過 |
| V06 分項計時 | 每步可還原編碼時間，停用時沒有額外紀錄 | 開啟的 4,332 步各有 32 個時刻和一個命令時間窗，分項總和符合每步計時。另 4,332 步皆無兩種紀錄 | 通過 |
| V09 重現 D126 編碼變慢 | 1 ms 末包關閉分項，四對差值同向且超過對照波動 | 多持有一份權重、切換讀取、合併差異三項都有正有負 | 未重現穩定增加 |

### 1 ms 末包

以下為關閉分項的 `mixed-04`，最後一次暫定 11 步、末包 30 步。每列四個差值依序是第一程序的兩次配對、第二程序的兩次配對。單位為 ms，負值表示變快。波動欄為各程序兩次對照的絕對差。

| 比較 | 指標 | 程序一第 1 對 | 程序一第 2 對 | 程序二第 1 對 | 程序二第 2 對 | 波動一 / 二 | 判定 |
|---|---|---:|---:|---:|---:|---:|---|
| C 減 A | 命令編碼 | −3.146 | +0.968 | +0.841 | +0.569 | 3.213 / 0.220 | 不穩定 |
| B 減 C | 命令編碼 | −0.247 | −0.645 | −1.260 | +0.126 | 0.900 / 0.492 | 不穩定 |
| B 減 A | 命令編碼 | −3.392 | +0.323 | −0.419 | +0.695 | 3.213 / 0.220 | 不穩定 |
| B 減 C | 解碼 GPU | −16.437 | −17.150 | −20.645 | −16.164 | 2.365 / 4.088 | 縮短 |
| B 減 C | 末包處理 | −16.932 | −17.983 | −22.701 | −16.341 | 3.300 / 4.298 | 縮短 |
| B 減 C | 等待上筆 | −4.278 | −37.826 | −2.180 | −6.927 | 25.795 / 0.324 | 不穩定 |
| B 減 C | 末包交付 | −21.210 | −55.809 | −24.882 | −23.268 | 29.095 / 3.973 | 不穩定 |
| B 減 A | 解碼 GPU | −14.159 | −15.658 | −14.826 | −16.778 | 3.151 / 2.346 | 縮短 |
| B 減 A | 末包處理 | −20.499 | −16.155 | −15.957 | −12.802 | 2.094 / 1.092 | 縮短 |
| B 減 A | 末包交付 | −28.117 | −21.462 | −15.527 | −14.064 | 12.159 / 3.823 | 縮短 |

同一份權重切換到 FP16，解碼 GPU 從 231.55–236.40 ms 降至 215.11–216.76 ms，逐對省 6.96%–8.73%。但第一程序 C 兩次交付相差 29.10 ms，其中 25.80 ms 來自等待前一筆。B 第一次省下的 21.21 ms 沒有超過此波動。與不保留副本的 A 比，這一筆交付四對都通過，逐對省 3.56%–6.77%。兩種對照的波動不同。

### 兩次慢下來的情況

這兩例依結果挑出，用來檢視時間分布，不加入預先定義的驗收。

- **沒有 FP16 副本也能出現長時間編碼。** 第一程序的 A，33 ms 末包關閉分項時，第一次命令編碼 18.756 ms，第二次 4.831 ms。兩次相差 13.925 ms，35 步全都較慢，單步差異最多 0.663 ms。扣掉預填後的單列中位數為 0.583 和 0.134 ms。
- **保留副本但未使用時，變慢也遍及各層。** 第二程序的 C，1 ms 末包開啟分項時，第二次比第一次多用 7.900 ms。30 步全都較慢，單步差異最多 0.575 ms。各層按 30 步加總後，29 層全數增加，每層多 0.202–0.429 ms。

| 第二程序 C 的主機編碼 | 建立命令 | 第一層前 | 22 個注意力層 | 7 個 Mamba 層 | 輸出 | 結束編碼 | 合計 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 第一次 ms | 0.330 | 0.188 | 3.440 | 1.680 | 0.024 | 0.024 | 5.686 |
| 第二次 ms | 0.466 | 0.271 | 8.661 | 4.102 | 0.049 | 0.037 | 13.586 |

### 分項計時與 33 ms 末包

兩個末包及各自最後一筆暫定的命令編碼總時間，在三種設定間和開關計時間都沒有穩定差異。1 ms 末包的 29 層、建立與結束編碼、提交至 GPU 啟動及完成至返回也沒有一項在四對中穩定變慢。分項開關本身的影響仍可能隨趟次變動，例如第二程序 C 的第二次開啟時多用 8.69 ms。不能把開啟計時的單次差值套回 D126。

`mixed-03` 最後一筆暫定 14 步、末包 35 步。關閉分項時，B 相對 C 的末包解碼 GPU 省 17.59–20.45 ms，處理省 17.90–22.01 ms，交付省 10.32–37.87 ms，均超過波動。B 相對 A 只有解碼 GPU 穩定縮短。A 在第一程序兩次交付相差 113.95 ms，其中 90.26 ms 來自等待上筆。開啟分項時，B 相對 C 在這個末包有 6 層編碼時間增加，前一筆暫定有 14 層增加。兩筆的編碼總時間都未過門檻。逐層比較未校正多重比較，只作後續線索。

這兩段錄音的時鐘分開重設，且每步仍有原有的解碼計時。本次無法回溯 D126 當下的 CPU 排程、時脈或驅動程式狀態，也沒有重測 30 段連續原速的結尾 P95。維持 D126 的驗證選項，正式 CLI、MCP 和預設推論均不變。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D126](2026-12-20-blackbear-half-attention.md#重跑方式) 準備已授權的 BlackBear 快照、D114 參考清單和音訊、D117 完整預填，以及回查用的 D126 四趟原速紀錄。模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、音訊與逐筆輸出只留在忽略目錄。

| 輸入或執行檔 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| 兩個程序共用的測試執行檔 | `df6d611df70920d3900d2b9d167065db39cc7ce790c9cb951fbe1f80ceb803e3` |

表中執行檔用於兩個程序的 24 趟實測。之後另加了 D124 詞表切換的回歸測試，重建時執行檔摘要會不同。兩個程序依序執行，重跑時將 A、B 的檔名換成當次輸出。下方回歸檢查沿用同一組 Cargo 參數。

```sh
mkdir -p .local/d127
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d127/build\"" \
  --target-dir .local/d127/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  for order in A B; do
    BLACKBEAR_ENCODE_ORDER="$order" cargo test "$@" -p openformosa-rs-runtime --lib \
      blackbear::decode_bench::host_encode::paced -- --ignored --exact --nocapture
  done
)
python3 -B tools/reference/blackbear_host_encode.py \
  --reference .local/ice-speech/reference.json \
  --baseline .local/d117/prefix-m4-false-1797693196373.jsonl \
  .local/d127/encode-A-1797745714831.jsonl .local/d127/encode-B-1797745928035.jsonl \
  > .local/d127/comparison.json
```

回查 D126 的分組，列出主指標和各項達標的配對差值，再核對兩次變慢的時間分布。

```sh
python3 -B - <<'PY'
import json
from pathlib import Path
from statistics import median

def controls(tag):
    path = Path(".local/d126/paced-1797744387") / f"{tag}.jsonl"
    meta, *rows = map(json.loads, path.read_bytes().splitlines())
    assert meta["half_attention"] is tag.startswith("b") and meta["int8_mlp"]
    assert len(rows) == 30 and all(row["ok"] for row in rows)
    events = {(r["name"], i): e for r in rows for i, e in enumerate(r["events"])}
    assert len(events) == 240 and sum(e["steps"] for e in events.values()) == 2009
    return events

for turn in (1, 2):
    a, b = controls(f"a{turn}"), controls(f"b{turn}")
    assert a.keys() == b.keys()
    assert all(a[k]["steps"] == b[k]["steps"] and a[k]["rows"] == b[k]["rows"] for k in a)
    for single in (True, False):
        keys = [k for k in a if (a[k]["steps"] == 1) == single]
        if single:
            assert len(keys) == 32 and all(not e["half_attention_calls"] and not e["int8_mlp_calls"]
                                           for k in keys for e in (a[k], b[k]))
        x, y = [[items[k]["decoder"]["encode_ms"] for k in keys] for items in (a, b)]
        delta = [j-i for i,j in zip(x,y,strict=True)]
        print(turn, len(keys), sum(d>0 for d in delta),
              *(round(t,4) for t in (median(x), median(y), median(delta), sum(delta))))

report = json.loads(Path(".local/d127/comparison.json").read_bytes())
for mode in ("plain", "detailed", "probe"):
    for comparison, groups in report[mode].items():
        for group, metrics in groups.items():
            for name, stat in metrics.items():
                if name == "encode" or stat["status"] != "inconclusive":
                    print(mode, comparison, group, name, stat["status"],
                          stat["candidate_minus_control_ms"], stat["repeat_ms"])


def pair(path, variant, detailed, name):
    _, *rows = map(json.loads, Path(path).read_bytes().splitlines())
    pair = []
    for row in rows:
        if row["variant"] != variant or row["detailed"] != detailed:
            continue
        clip = next(c for c in row["clips"] if c["name"] == name)
        final = clip["events"][-1]
        durations = [c["encode_ms"] for c in final["profile"]["calls"]]
        print(row["slot"], round(sum(durations),4), round(max(durations),4),
              round(median(durations[1:]),4))
        pair.append(durations)
    slow, fast = sorted(pair, key=sum, reverse=True)
    diff = [a-b for a,b in zip(slow, fast, strict=True)]
    print(name, len(diff), sum(d > 0 for d in diff), round(sum(diff),4), round(max(diff),4))

pair(".local/d127/encode-A-1797745714831.jsonl", "A", False, "mixed-03")
pair(".local/d127/encode-B-1797745928035.jsonl", "C", True, "mixed-04")
p, q = [p["ms"]["mixed-04/final"] for p in report["trials"][1]["passes"]
        if p["detailed"] and p["variant"] == "C"]
for key in ("setup", "input", "attention_layers", "mamba_layers", "output", "close", "encode"):
    print(key, *(round(t,4) for t in (p[key], q[key], q[key]-p[key])))
delta = [q[f"layer_{i}"] - p[f"layer_{i}"] for i in range(29)]
print("layers", sum(d>0 for d in delta), round(min(delta),4), round(max(delta),4))
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。另以 D118 的六個本機輸入驗證共用的時間切分，D119 至 D127 依各自紀錄重算。

```sh
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  for test in ops::metal::half_head::half_head_matches_rounded_fp32 \
              ops::metal::half_attention::projections_and_kv_offsets \
              blackbear::decode_bench::head_windows::head_switch \
              blackbear::decode_bench::half_head_bench::attention_partials; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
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

| 檢查 | 實測 |
|---|---|
| Metal 回歸 | FP16 詞表、注意力投影與 K/V 位移通過。D124 同一模型連續切換 FP32、FP16、FP32，兩包的視窗格式、實際呼叫與選字符合預期。D126 的 17 筆慢更新四趟各 74 筆完整歷史均相符 |
| 工作區離線測試 | 預設與 `blackbear-validation` 各通過 262 項、略過 87 項。全部功能通過 272 項、略過 96 項。指定的 Metal 測試另跑 |
| 工具與既有報表 | 119 項 Python 測試通過，涵蓋時序、漏記、比較方向、對照波動和共用模型。D118 至 D126 的既有本機報表重算逐位元組一致，D127 重算也相同 |
| 交接與發行 | 57 份文件、413 個公開檔案、38 項排除與上游聲明、178 個 Cargo 套件通過。三段 shell 語法、摘要重算、Rust 格式、`git diff --check` 通過 |
| Clippy | 通過。仍有[原有的固定長度分塊提示](../../crates/runtime/src/graph/batch.rs#L171)，本次未改該檔 |

## 留給下一位

若維持 INT8 MLP，下一個可獨立驗證的改動是把單列 gate、up 投影和 SwiGLU 合併。[D122](2026-12-20-blackbear-int8-stages.md) 兩次報表的 `combined.Int8Counters.by_kernel_ms` 顯示，gate 與 up 合計每步約 1.178 ms，SwiGLU 為 0.068 和 0.071 ms。[實際派送](../../crates/runtime/src/ops/decode_probe.rs)為 58 次投影和 29 次 SwiGLU。若每層合成一次派送，單列總數可從 469 減至 411。兩份權重仍須讀完，不能按派送次數換算加速幅度。

先在測試建置沿用現有 INT8 權重、尺度與 FP32 歸約順序，關閉兩種 FP16 變體。以合成矩陣核對分開派送和合併後的輸出，再跑 17 個慢更新、30 段完整選字和雙向原速交付。若有差異就定位首個改變。保留可關閉的對照，沒有穩定縮短交付前維持原路徑。
