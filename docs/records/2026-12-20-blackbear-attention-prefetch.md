# 2026-12-20．I13 BlackBear 單列 FP16 注意力投影與 K/V 預取的交叉實驗

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D130](../decisions.md)

## 對照與目的

從 `f843d8d` 接續。[D126](2026-12-20-blackbear-half-attention.md) 的 FP16 注意力投影通過暫定字幕的原速驗收，[D129](2026-12-20-blackbear-int8-prefetch.md) 的 K/V 預取通過結尾驗收。本輪在同一台 Mac 與同一個執行檔測四組，先看兩項都開是否同時改善兩種交付，再看相對於只開其中一項的差距與記憶體成本。

## 實作與選擇

| 組別 | 驗證範例的額外選項 | 每步單列 FP16 投影 | 每步單列預取 |
|---|---|---:|---:|
| A 僅 INT8 MLP | 無 | 0 | 0 |
| H 改讀 FP16 注意力投影 | `--half-attention` | 88 | 0 |
| P 預取八個 K/V 位置 | `--int8-prefetch` | 0 | 22 |
| B 兩者皆開 | `--half-attention --int8-prefetch` | 88 | 22 |

- [模型入口](../../crates/runtime/src/blackbear/mod.rs)共用 TensorOps 的測試設定。[解碼器](../../crates/runtime/src/lib.rs)讓 B 在 D129 的 Metal 後端打包 D126 的 [88 份投影矩陣](../../crates/runtime/src/ops/half_attention.rs)。單一 ID 解碼時才改讀 FP16 的 Q、K、V、O 權重，以 FP32 累加。K/V 保留 FP32，沿用 [`ahead_8`](../../crates/runtime/src/ops/kv_prefetch.metal) 的線上 softmax 更新順序。
- 四組都開啟 `--tensor-ops --int8-mlp`。維持完整 FP32 預填、FP32 詞表與分開派送的 INT8 MLP，關閉前綴重用、Split-K、GPU 選字及 CPU 回退。每步單列固定 87 次 INT8 投影和 469 次派送。測試建置逐步計算派送次數，原速回放保留各類投影及預取次數。
- [固定位置和完整語料測試](../../crates/runtime/src/blackbear/half_head_bench.rs)逐組重新載入模型。每筆比對 D117 的輸入、首步分數、選字、字幕與工作量，另逐步比對同輪 A 的 ID，記下第一個不同位置。逐步 ID 不寫入實驗報表。
- [原速範例](../../crates/cli/examples/blackbear_stream.rs)只有 `blackbear-validation` 建置允許上述組合，新增 `attention_prefetch` 識別同時啟用的情況。[逐趟檢查](../../tools/reference/blackbear_profile.py)仍拒收缺少標記的舊版混合資料。[配對報表](../../tools/reference/blackbear_paced.py)核對八趟順序、模型、裝置、字幕、工作量與選項，分別用 A、H、P 的重跑差驗收 B。正式 CLI 和 MCP 不變。

## 正確性與工作量

| 驗收 | 對照與方法 | 實測 | 判定 |
|---|---|---|---|
| V06 Metal 合成輸入 | FP16 投影、K/V 寫入偏移、預取核心與原注意力逐位元比對 | 投影與偏移通過，30 種上下文長度的注意力輸出相符，單列聲學預填未啟用預取 | 通過 |
| V06 17 個慢更新 | 8 段混講從首包重建，依 A、H、P、B、B、P、H、A 回放 | 每趟 74 筆、821 步、64,989 次 INT8 投影、350,343 次單列派送，H、B 各 65,736 次 FP16 投影，P、B 各 16,434 次預取。全數相符 | 通過 |
| V06 30 段完整語料 | A、H、P、B 各跑一趟 | 每趟 240 筆、2,009 步，含 1,769 次單列、153,903 次 INT8 投影與 829,661 次單列派送。H、B 各 155,672 次 FP16 投影，P、B 各 38,918 次預取。輸入、首步分數、逐步選字與字幕相符 | 通過 |
| V06 [整合案例](../../crates/runtime/src/blackbear/tests.rs) | 每組 9 案各跑整段、增量、重播，另跑長音檔 | 每組共 107 筆、887 步、67,860 次 INT8 投影與 365,820 次單列派送。H、B 各 68,640 次 FP16 投影，P、B 各 17,160 次預取。與 D114 和當輪 A 比對 ID、字幕、分窗及長音檔文字一致 | 通過 |

完整語料核對首組分數與每步選字，未逐一比對後續所有分數。長音檔的紀錄只含分窗與轉錄結果，沒有逐步派送計數。

## 17 個固定位置的單列解碼

從首包連續送入音訊，以 17 個目標位置的 17 次預填和 303 次單列呼叫分別計算平均毫秒。提交至返回已含 GPU 執行時間，主機呼叫則包含前述各部分。

| 次序 | 預填 GPU | 單列命令編碼 | 單列 GPU | 單列提交至返回 | 單列主機呼叫 |
|---|---:|---:|---:|---:|---:|
| A1 | 29.9138 | 0.1586 | 6.6046 | 6.8611 | 7.0836 |
| H1 | 29.9374 | 0.1415 | 6.0988 | 6.3787 | 6.5813 |
| P1 | 29.9796 | 0.1384 | 6.0582 | 6.3282 | 6.5267 |
| B1 | 30.0362 | 0.1512 | 5.5428 | 5.7814 | 5.9734 |
| B2 | 29.9863 | 0.1453 | 5.5477 | 5.8153 | 6.0124 |
| P2 | 30.0310 | 0.1656 | 6.0888 | 6.3401 | 6.5516 |
| H2 | 29.9987 | 0.1397 | 6.0707 | 6.3374 | 6.5315 |
| A2 | 32.6901 | 0.1477 | 7.1238 | 7.4261 | 7.6284 |

B 比 H 每步 GPU 再省 0.5560、0.5230 ms，比 P 省 0.5154、0.5411 ms。相對 A，正反序分別省 16.08%、22.12%。最後一趟 A2 的單列和未改動的預填都比 A1 慢，後者由 29.91 增至 32.69 ms。反序的全部差距不能都歸給兩項優化。

## 30 段原速交付

**兩項同時開啟，相對原本的 INT8 MLP，暫定與結尾交付 P95 都通過雙向門檻。** 若已啟用其中一項，再加另一項時，只有結尾在兩個方向都超過各自的對照重跑差。

每個程序跑 210 筆暫定、30 筆結尾，共 2,009 步。八趟 1,920 筆的字幕、步數與聲學列數都符合 D114，沒有超過 640 ms 的交付。每趟 153,903 次 INT8 投影，H、B 各有 155,672 次 FP16 投影，P、B 各有 38,918 次預取。每筆聲學和解碼 TensorOps 派送數為 45 和 210。

交付從音訊應到時刻算到字幕可用，含排隊。暫定、結尾各自排序，分別取第 200、29 筆。單位為 ms，以未四捨五入的奈秒判定。下表的節省是對照減候選，正序配第 1 趟，反序配第 2 趟。

| V06、V09 對照 → 候選 | 暫定正序／反序節省 | 暫定對照重跑差 | 暫定 | 結尾正序／反序節省 | 結尾對照重跑差 | 結尾 |
|---|---:|---:|---|---:|---:|---|
| A → B | 23.71／24.11 | 1.74 | 通過 | 47.05／69.58 | 12.32 | 通過 |
| A → H | 13.57／1.15 | 1.74 | 未達 | 18.39／16.17 | 12.32 | 通過 |
| A → P | 17.63／12.43 | 1.74 | 通過 | 7.03／9.16 | 12.32 | 未達 |
| H → B | 10.14／22.96 | 14.16 | 未達 | 28.65／53.41 | 14.55 | 通過 |
| P → B | 6.07／11.68 | 6.94 | 未達 | 40.02／60.42 | 10.19 | 通過 |

B 比 A 的暫定交付 P95 降低 11.79%、11.89%，結尾降低 11.77%、16.89%。單開 H 和 P 通過的項目與 D126、D129 剛好相反。不同時段的單項結果有波動，不能把兩次單項的百分比相加，也不能由本輪推論組合具有額外的協同效應。

### P95 落在哪一筆

時間皆為 ms。八趟暫定交付 P95 各落在不同位置。結尾 P95 全部落在同一個 1 ms 末包，解碼 30 步。等待前一筆與本筆處理之外還有少量喚回時間。解碼 GPU 已包含在處理內。

| 次序 | 暫定交付 P95 | 暫定步數 | 結尾交付 P95 | 等前一筆 | 結尾處理 | 其中解碼 GPU |
|---|---:|---:|---:|---:|---:|---:|
| A1 | 201.00 | 19 | 399.74 | 147.97 | 251.76 | 230.40 |
| H1 | 187.43 | 20 | 381.34 | 145.58 | 235.76 | 214.56 |
| P1 | 183.36 | 10 | 392.71 | 159.49 | 233.21 | 211.02 |
| B1 | 177.29 | 16 | 352.69 | 140.39 | 212.29 | 192.32 |
| B2 | 178.63 | 18 | 342.48 | 133.20 | 209.27 | 192.65 |
| P2 | 190.31 | 17 | 402.90 | 147.42 | 255.47 | 209.57 |
| H2 | 201.60 | 15 | 395.89 | 156.46 | 239.41 | 212.74 |
| A2 | 202.74 | 17 | 412.06 | 156.66 | 255.39 | 229.69 |

這個末包的正序交付縮短 47.05 ms，少等上一筆 7.58 ms，本次處理少 39.47 ms。反序縮短 69.58 ms，少等 23.45 ms，處理少 46.12 ms。兩個方向的解碼 GPU 各省 38.08、37.04 ms。

### 同一個音訊位置的差異

D121 的 17 個慢更新在兩個方向都較早交付，平均各省 26.67、30.66 ms，該批更新的解碼 GPU 平均各省 19.11、17.94 ms。以下擴大到全部位置，分開核算 B 相對 A 的解碼 GPU、處理及交付。每格依序為正序與反序，時間為組內總和 ms。

| 組別 | 每趟筆數 | 每趟單列步數 | 處理較快筆數 | 解碼 GPU 節省 | 處理節省 | 交付節省 |
|---|---:|---:|---:|---:|---:|---:|
| 暫定僅預填 | 32 | 0 | 19／29 | −4.80／11.48 | 49.15／324.90 | 45.34／286.39 |
| 暫定 2–8 步 | 96 | 366 | 75／94 | 431.29／350.14 | 563.88／1,167.32 | 577.49／1,104.53 |
| 暫定至少 9 步 | 82 | 1,016 | 77／81 | 1,176.00／1,057.26 | 1,421.78／2,048.77 | 1,430.66／1,975.04 |
| 結尾 | 30 | 387 | 23／30 | 488.54／482.25 | 494.32／826.84 | 533.51／861.08 |

兩個方向分別有 167、198 筆暫定更新更早交付，配對節省中位數為 7.48、15.40 ms。結尾分別有 22、30 筆更早交付，配對節省中位數為 8.53、12.69 ms。這些值與各趟獨立排序後的 P95 差異回答不同問題。

事後將結尾依解碼步數再分組，正序 8 筆變慢的結尾都在 8 步以內，最慢一筆多 20.12 ms。這 8 筆中有 7 筆的解碼 GPU 已縮短，8 筆聲學 GPU 都增加。20 筆短結尾的解碼 GPU 合計省 61.38 ms，聲學 GPU 合計多 58.75 ms。反序同組解碼 GPU 合計省 70.40 ms，聲學 GPU 多 41.73 ms，20 筆都較早交付。尚未分離錄音內容、執行順序、裝置狀態與兩包間隔的影響。

### 程序峰值、啟動與整趟時間

H、B 都保留原本的 FP32 權重並新增 297 MiB 的 FP16 投影副本。B 相對 A 的實測程序峰值多 286.56、291.11 MiB，相對 P 多 296.14、290.70 MiB，相對 H 少 0.97、8.69 MiB。程序峰值來自 macOS 的 `ri_lifetime_max_phys_footprint`，也包含其他工作區與緩衝區。未觀察到預取需要第二份投影副本。

每趟啟動獨立程序，未清空系統快取。核對權重、建立模型和工作階段發生於原速時鐘啟動前。時間為 ms。解碼其餘等待為提交至返回減 GPU，含排程與返回等成本。

| 趟次 | 核對權重 | 建立模型 | 工作階段 | 峰值 MiB | 聲學 GPU | 解碼 GPU | 解碼命令編碼 | 解碼其餘等待 | 全部處理 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | 1,894.04 | 780.12 | 15.42 | 7,737.81 | 7,368.49 | 18,739.06 | 547.01 | 835.66 | 28,797.47 |
| H1 | 1,868.62 | 590.02 | 14.98 | 8,025.34 | 7,397.94 | 17,802.21 | 337.49 | 766.87 | 27,292.60 |
| P1 | 1,883.22 | 602.01 | 14.80 | 7,728.23 | 7,758.14 | 17,901.05 | 328.07 | 686.26 | 27,656.55 |
| B1 | 1,881.35 | 603.36 | 14.67 | 8,024.37 | 7,662.93 | 16,648.03 | 320.66 | 692.37 | 26,268.35 |
| B2 | 1,876.66 | 608.03 | 14.84 | 8,025.51 | 7,648.45 | 16,634.64 | 325.01 | 702.99 | 26,251.76 |
| P2 | 1,873.79 | 597.29 | 14.50 | 7,734.81 | 7,424.49 | 17,598.69 | 779.58 | 1,032.94 | 28,532.79 |
| H2 | 1,770.71 | 555.61 | 14.33 | 8,034.20 | 7,283.75 | 17,603.13 | 1,177.78 | 1,464.91 | 29,837.38 |
| A2 | 1,764.38 | 560.43 | 14.03 | 7,734.40 | 7,306.49 | 18,535.77 | 1,168.84 | 1,299.76 | 30,619.58 |

A2 的解碼命令編碼比 A1 多 621.83 ms。32 筆完全沒有執行單列優化的暫定更新，反序合計處理仍快 324.90 ms。兩個方向的解碼 GPU 都確實減少，但整趟處理的差距另受主機和裝置等因素影響。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 和 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權快照、D114 參考與原速紀錄、D117 完整預填檔、D121 位置清單及整合測試資料。16 kHz 單聲道 PCM16 共 144.91 秒，暫定上限 160 步，結尾上限 448 步，無熱詞與自訂提示。

模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、原始音訊、逐筆計時及執行檔留在忽略目錄。以下帶時間的路徑為這次輸出，重跑時使用當次列印的檔名。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| 正確性測試執行檔 | `c5490adbdb2c34766b033c7c1acf96d11d6cb2607e28f8174f4711e00d554972` |
| 八趟原速執行檔 | `a38739b8bb2c7cbe71082aa3e5dc689fb01a226c2aa967b50af7e8bbba661726` |

### 先驗證選字與實際派送

依序執行。若有任何差異，查看第一個不同位置，停止後續速度比較。下列 Cargo 參數沿用到最後的回歸檢查。

```sh
mkdir -p .local/d130
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d130/build\"" \
  --target-dir .local/d130/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in ops::metal::half_attention::projections_and_kv_offsets \
              ops::metal::decode_probe::int8_prefetch_matches_online_softmax \
              blackbear::decode_bench::half_head_bench::attention_matrix_partials \
              blackbear::decode_bench::half_head_bench::attention_matrix_corpus \
              blackbear::tests::attention_matrix_parity; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
)
```

以四組選項核對步數、派送、預取及固定位置計時。`null` 表示 A。輸出依序為組別、筆數、總步數、INT8 投影、FP16 投影、預取與單列總派送。時間欄順序與單列解碼表相同。

```sh
python3 -B - .local/d130/attention-matrix-partials-1797751028840.jsonl .local/d130/attention-matrix-corpus-1797751120533.jsonl <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

arms = [None, "Attention", "Prefetch", "AttentionPrefetch"]
for path, order in zip(sys.argv[1:], (arms + arms[::-1], arms), strict=True):
    header, *rows = map(json.loads, Path(path).read_bytes().splitlines())
    assert header["order"] == order and header["int8_mlp"] and header["tensor_ops"]
    targets = set(map(tuple, header["positions"]))
    assert len(targets) == (17 if len(order) == 8 else 0)
    assert len(rows) == len(order) * (74 if targets else 240)
    for slot, arm in enumerate(order):
        half = arm in ("Attention", "AttentionPrefetch")
        ahead = arm in ("Prefetch", "AttentionPrefetch")
        group = [r for r in rows if r["slot"] == slot]
        steps = sum(r["signature"]["steps"] for r in group)
        assert (len(group), steps) == ((74, 821) if targets else (240, 2009))
        for r in group:
            n = r["signature"]["steps"] - 1
            assert not r["differences"] and r["first_changed_id_index"] is None
            assert r["prefetch_kv"] is ahead and r["half_attention"] is half
            assert not r["half_head"] and not r["fused_mlp"]
            assert r["head_calls"] == r["fused_mlp_calls"] == 0
            assert r["int8_calls"] == 87*n and r["attention_calls"] == 88*n*half
            assert r["token_dispatches"] == 469*n and r["prefetch_calls"] == 22*n*ahead
        print(slot, arm, len(group), steps,
              *(sum(r[k] for r in group) for k in ("int8_calls","attention_calls","prefetch_calls","token_dispatches")))
        if targets:
            chosen = [r for r in group if (r["name"], r["index"]) in targets]
            calls = [c for r in chosen for c in r["calls"][1:]]
            assert (len(chosen), len(calls)) == (17, 303)
            print("ms", round(mean(r["calls"][0]["gpu_ms"] for r in chosen), 7),
                  *(round(mean(c[k+"_ms"] for c in calls), 7) for k in ("encode","gpu","wait","wall")))
PY
```

用 D114 的 Metal 4 紀錄與同輪 A 核對當次四組整合結果。

```sh
python3 -B - <<'PY'
import json
from pathlib import Path

folder = Path(".local/ice-release-v2")
def read(tag, kind, stamp):
    rows = map(json.loads, (folder / f"{tag}{kind}-{stamp}.jsonl").read_bytes().splitlines())
    return [r for r in rows if r["device"] == "metal4"]

arms = [("int8-mlp-", 1797751255, False, False), ("half-attention-", 1797751275, True, False),
        ("int8-prefetch-", 1797751294, False, True), ("attention-prefetch-", 1797751313, True, True)]
for name, epoch, half, ahead in arms:
    for kind in ("native", "long"):
        trial = read(name, kind, epoch)
        assert len(trial) == (27 if kind == "native" else 1)
        for tag, stamp in (("", 1797682754), ("int8-mlp-", arms[0][1])):
            for a, b in zip(read(tag, kind, stamp), trial, strict=True):
                keys = ("observed", "text", "pcm_sha256", "spans") if kind == "long" else (
                    "observed", "name", "mode", "text", "ids", "state", "decoder", "captions", "sizes")
                assert a["ok"] and b["ok"] and all(a[k] == b[k] for k in keys)
                for x, y in zip(a.get("events", []), b.get("events", []), strict=True):
                    assert all(x[k] == y[k] for k in ("steps", "committed", "partial"))
        events = [e for r in trial for e in r.get("events", [])]
        for e in events:
            tokens = max(0, e["steps"]-1)
            assert e["int8_mlp_calls"] == 87*tokens and e["prefetch_calls"] == 22*tokens*ahead
            assert e["int8_token_dispatches"] == 469*tokens and e["fused_mlp_calls"] == 0
            assert e["half_head_calls"] == 0 and e["half_attention_calls"] == 88*tokens*half
        print(name, kind, len(trial), len(events), sum(e["steps"] for e in events),
              sum(e["int8_mlp_calls"] for e in events), sum(e["half_attention_calls"] for e in events),
              sum(e["prefetch_calls"] for e in events), sum(e["int8_token_dispatches"] for e in events))
PY
```

### 原速回放

同一個執行檔依序啟動八次，約需 20 分鐘。模型載入後才啟動音訊時鐘，30 段間不重設。每趟完成後先驗證字幕和工作量，再驗證整組順序與參考資料。本次目錄為 `.local/d130/paced-1797751693`。

```sh
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
(
  set -e
  dir=".local/d130/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 h1 p1 b1 b2 p2 h2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops --int8-mlp
    case "$pass" in
      h*) set -- "$@" --half-attention ;;
      p*) set -- "$@" --int8-prefetch ;;
      b*) set -- "$@" --half-attention --int8-prefetch ;;
    esac
    echo "start $pass"
    ".local/d130/target/release/examples/blackbear_stream" "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
    echo "validated $pass"
  done
  python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
    --baseline .local/d114/baseline.jsonl --attention-matrix "$dir" > "$dir/comparison.json"
  cat "$dir/comparison.json"
)
```

從原始事件重新排序交付時間，核對 P95、實際工作量及各對照組的驗收門檻。分組依序列出處理、解碼 GPU、命令編碼、其餘等待、前筆阻塞及交付合計節省。最後另比對 D121 的固定位置。重跑時改用當次原速目錄。

```sh
python3 -B - .local/d130/paced-1797751693 <<'PY'
import json, math, sys
from pathlib import Path

root = Path(sys.argv[1])
report = json.loads((root/"comparison.json").read_bytes())
assert report["checked_d114"] and report["tensor_ops"]
assert list(report["runs"]) == "a1 h1 p1 b1 b2 p2 h2 a2".split()
for tag, run in report["runs"].items():
    h,*clips = map(json.loads,(root/f"{tag}.jsonl").read_bytes().splitlines())
    half, ahead = tag[0] in "hb", tag[0] in "pb"
    assert h["int8_mlp"] and h["half_attention"] is half and h["prefetch_kv"] is ahead
    assert h["attention_prefetch"] is (half and ahead) and len(clips) == 30
    assert run["int8_calls"] == 153903 and run["prefetch_calls"] == 38918*ahead
    assert run["half_attention_calls"] == 155672*half
    assert run["half_head_calls"] == run["reused_rows"] == run["fused_mlp_calls"] == 0
    groups = {"partial": [], "final": []}
    previous = 0
    for clip in clips:
        assert clip["ok"]
        for i,e in enumerate(clip["events"]):
            end,due,start = (e[k+"_ns"] for k in ("end","due","start"))
            assert end > start >= max(due, previous)
            busy = max(0,previous-due)
            name = "final" if i+1 == len(clip["events"]) else "partial"
            groups[name].append((end-due, clip["name"], i, e["steps"], busy/1e6,
                                 (end-start)/1e6, e["decoder"]["gpu_ms"]))
            previous = end
    assert [len(g) for g in groups.values()] == [210,30]
    assert sum(run[k]["steps"] for k in groups) == 2009
    for name,events in groups.items():
        rank = math.ceil(len(events)*.95)-1
        latency,*parts = sorted(events)[rank]
        assert latency == run[name]["p95_ns"]
        assert run[name]["late"] == sum(e[0] > 640_000_000 for e in events)
        print(tag, name, latency/1e6, run[name]["late"], *parts)
    totals = {k: sum(run[g]["totals_ms"][k] for g in groups)
              for k in run["partial"]["totals_ms"]}
    print(tag, run["peak_mib"], *(round(v,2) for v in run["setup_ms"].values()),
          *(round(totals[k],3) for k in ("encoder_gpu","decoder_gpu","decoder_encode")),
          round(totals["decoder_wait"]-totals["decoder_gpu"],3), round(totals["service"],3))

for key, c, t in (("attention_prefetch","a","b"), ("half_attention","a","h"),
                  ("prefetch_kv","a","p"), ("both_vs_half_attention","h","b"),
                  ("both_vs_prefetch","p","b")):
    pair = report["candidates"][key]
    print(key, "peak delta MiB", pair["peak_delta_mib"])
    for kind in ("partial","final"):
        m = pair[kind]
        a,b = ([report["runs"][arm+i][kind]["p95_ns"] for i in "12"] for arm in (c,t))
        delta = [x-y for x,y in zip(a,b,strict=True)]
        noise = abs(a[0]-a[1])
        assert m["saved_ms"] == [ms/1e6 for ms in delta] and m["repeat_delta_ms"] == noise/1e6
        assert m["passed"] == (min(delta) > noise and (kind=="final" or max(m["late_delta"])<=0))
        print(kind, m, [round(d/x*100,3) for d,x in zip(delta,a,strict=True)])
    for name in ("prefill_only","steps_2_to_8","steps_9_plus","final"):
        row = pair["service_by_group"][name]
        parts = row["delivery_parts"]
        print(name, row["events"], row["tokens"], row["wins"])
        for i in (0,1):
            ms = {k: v["saved_ms"][i] for k, v in parts.items()}
            assert abs(sum(ms.values()) - ms["busy"] - ms["other_wait"] - row["saved_ms"][i]) < 1e-6
            print(i+1, *(round(x,3) for x in (row["saved_ms"][i], ms["decoder_gpu"],
                  ms["decoder_encode"], ms["decoder_wait_minus_gpu"], ms["busy"], sum(ms.values()))))
PY

python3 -B - .local/d130/paced-1797751693 <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

positions = json.loads(Path(".local/d121/paced-1797693636/tail-positions.json").read_bytes())
def events(tag):
    _, *clips = map(json.loads, (Path(sys.argv[1])/f"{tag}.jsonl").read_bytes().splitlines())
    clips = {c["name"]: c["events"] for c in clips}
    return [clips[name][i] for name, i in positions]
for turn in (1,2):
    a,b = events(f"a{turn}"),events(f"b{turn}")
    assert len(a) == len(b) == 17 and sum(e["steps"]-1 for e in a) == 303
    assert all(x["steps"] == y["steps"] for x,y in zip(a,b,strict=True))
    for key, value in (("gpu", lambda e: e["decoder"]["gpu_ms"]),
                       ("service", lambda e: (e["end_ns"]-e["start_ns"])/1e6),
                       ("delivery", lambda e: (e["end_ns"]-e["due_ns"])/1e6)):
        saved = [value(x)-value(y) for x,y in zip(a,b,strict=True)]
        print(turn, key, sum(t>0 for t in saved), round(mean(saved),3))
PY

python3 -B - .local/d130/paced-1797751693 <<'PY'
import json, sys
from pathlib import Path
from statistics import median

def events(tag):
    _, *clips = map(json.loads, (Path(sys.argv[1])/f"{tag}.jsonl").read_bytes().splitlines())
    return {(clip["name"], i, i+1==len(clip["events"])): e
            for clip in clips for i,e in enumerate(clip["events"])}

def parts(e):
    wait = (e["start_ns"]-e["due_ns"])/1e6
    gpu = e["decoder"]["gpu_ms"]
    enc = e["encoder"]["gpu_ms"]
    return [wait, gpu, enc, (e["end_ns"]-e["start_ns"])/1e6 - gpu - enc]
for turn in "12":
    a, b = events("a"+turn), events("b"+turn)
    assert a.keys() == b.keys()
    for final in (False,True):
        keys = [k for k in a if k[-1] == final]
        assert all(a[k]["due_ns"] == b[k]["due_ns"] for k in keys)
        savings = [(a[k]["end_ns"]-b[k]["end_ns"])/1e6 for k in keys]
        gpu = [a[k]["decoder"]["gpu_ms"]-b[k]["decoder"]["gpu_ms"] for k in keys]
        print(turn, "final" if final else "partial", len(keys), sum(x>0 for x in savings),
              round(median(savings),3), round(min(savings),3), sum(x>0 for x in gpu))
    for short in (True,False):
        group = [k for k in a if k[-1] and (a[k]["steps"]<=8)==short]
        values = [[x-y for x,y in zip(parts(a[k]),parts(b[k]),strict=True)] for k in group]
        losers = [row for row in values if sum(row)<0]
        print(turn, short, len(values), len(losers), sum(d[1]>0 for d in losers),
              sum(d[2]<0 for d in losers), *(round(sum(v),3) for v in zip(*values,strict=True)),
              round(sum(map(sum, values)),3))
PY
```

### 回歸檢查

沿用上方的 Cargo 參數。D118 的六份本機輸入與原版重算相符，D119 至 D130 的報表按各次紀錄重算。

```sh
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in blackbear::decode_bench::head_windows::head_switch \
              blackbear::decode_bench::half_head_bench::fused_mlp_partials \
              blackbear::decode_bench::half_head_bench::attention_partials \
              blackbear::decode_bench::half_head_bench::int8_prefetch_partials; do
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
| Metal 回歸 | D124 詞表切換通過。D128 合併、D126 FP16 投影、D129 預取各自重跑四趟固定位置，每趟 74 筆都符合參考 |
| 選項限制 | 同時開啟兩項的驗證範例拒絕 `--trial paced`、`--fused-mlp` 及 `--half-head`，都在開啟輸入檔前停止 |
| 驗證工具 | 126 項 Python 測試通過。D118 至 D129 的既有本機報表重算相符，D130 八趟及配對報表亦逐位元組相同。測試另涵蓋分組標記、缺趟、程序重疊、錯誤計數和各對照組的驗收門檻 |
| 交接與發行 | 60 份文件、416 個公開檔案、38 項排除與上游聲明、178 個 Cargo 套件通過檢查。六段 shell 語法、統計重算、Rust 格式與 Git 空白檢查通過 |
| Rust 離線工作區 | 預設及 `blackbear-validation` 各 262 項通過、98 項略過。全部功能 272 項通過、107 項略過。需要 Metal 與授權錄音的上述測試另行執行 |
| Clippy | 僅有[原有的固定長度分塊提示](../../crates/runtime/src/graph/batch.rs#L171)，本輪未修改該檔 |

## 留給下一位

驗證範例保留兩個獨立開關，移除 `--half-attention` 和 `--int8-prefetch` 即回到 A。只量過這台 M5 Max 的 TensorOps 和一組 30 段錄音，未測其他晶片、長時間常駐、麥克風、MCP 多人共用或自訂提示。FP16 投影增加約 297 MiB 權重，且尾端交付 P95 八趟都來自同一段。維持正式 CLI、MCP 和各模型預設行為。

下一輪先重測 A 與 B。這次 A 在首尾，B 在中間，後半段的主機命令編碼也有變化。先用相同錄音與同一份程式，依 B、A、A、B 回放，保留 A 為驗收對照，分開判讀每次量測。再以固定偏移輪替 30 段錄音的播放順序，逐段對照原 ID、更新與步數，避免把錄音前後關係當成優化效果。

在重跑前先固定 8 步以內的 20 筆結尾及其餘 10 筆兩組，記下每筆前一包等待、聲學 GPU、解碼 GPU、命令編碼和其餘等待。優先檢查本輪交付變慢的 8 筆是否重現，並核對全部結尾。暫定、結尾交付和逾時仍按原門檻判定，記憶體另列。若改變執行順序後仍達標，再評估將此組合開放為手動選項。
