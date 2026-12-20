# 2026-12-20．I13 BlackBear 單列 INT8 MLP 合併派送

[R06、R09](../requirements.md) · [S06、S09](../spec.md) · [I13](../implementation.md) · [V06、V09](../validation.md) · [D128](../decisions.md)

## 對照與目的

從 `77dde52` 接續。[D127](2026-12-20-blackbear-host-encode.md) 沒有穩定重現切換注意力投影後的主機編碼變慢。[D122](2026-12-20-blackbear-int8-stages.md) 的分項結果中，單列 gate 和 up 投影共用約 1.178 ms，SwiGLU 另用約 0.07 ms。這次只合併這三個操作，核對少掉的派送能否縮短解碼和原速字幕交付。

## 實作與選擇

- 兩組都用 TensorOps 和每組 32 個權重共用一個 FP32 尺度的 INT8 MLP。A 使用兩次 `gemv_q8` 和一次 `swiglu`。B 在每層改用一次 [`swiglu_q8`](../../crates/runtime/src/ops/mlp_int8.metal)。down 投影、注意力投影、詞表與完整預填不變。停用 FP16、前綴重用、K/V 預取、Split-K 與 GPU 選字，不回退 CPU。
- 每個 SIMD 群組負責一個輸出位置。32 個執行緒分工讀取 1,536 維輸入，沿用每次四個 FP32 元素的點積。gate 和 up 各自讀取既有的 [INT8 矩陣與尺度](../../crates/runtime/src/ops/mlp_int8.rs)，分開累加並依原順序各做一次 SIMD 歸約。第 0 個執行緒寫入 `silu(gate) * up`。保留 5,120 個輸出，省下中間結果寫回與重讀，兩份矩陣仍都要讀取。
- [運算圖](../../crates/runtime/src/graph.rs)只在單一 ID、沒有批次與中間快照的路徑嘗試合併。[Metal 後端](../../crates/runtime/src/ops/metal.rs)還須選用 D128 且已由 ID 嵌入啟動 INT8。聲學預填直接供應向量，即使只有一列也不觸發。合併沿用原有工作區，沒有額外配置權重副本。原本的 INT8 打包成本仍存在。
- 每層仍算三次邏輯投影。B 的 gate 與 up 共用一次派送，down 另一次。每步共有 87 次邏輯投影，29 層各省兩次派送。只有測試建置在 [Metal 的派送入口](../../crates/runtime/src/ops/metal.rs)逐次計數，包含嵌入、三次中間狀態複製和詞表。原速測試關閉這個計數器，另保留每筆的邏輯投影與實際合併次數。
- [選字測試](../../crates/runtime/src/blackbear/half_head_bench.rs)沿用 D123 和 D126 的回放程式。A、B 分別載入模型獨立解碼，逐筆核對 D117 與當次 A 的 ID。逐步 ID 只放記憶體。若不同就記下首個差異位置並停止。原速另由 [`blackbear_stream`](../../crates/cli/examples/blackbear_stream.rs) 的 `blackbear-validation` 建置執行。使用 `--fused-mlp` 需搭配 `--trial paced-once --tensor-ops --int8-mlp`，取消 `--fused-mlp` 即回到 A。正式 CLI 與 MCP 沒有新增旗標。
- [逐筆驗證](../../tools/reference/blackbear_profile.py)拒收混用 FP16、預填誤啟用或次數不符的資料。[配對報表](../../tools/reference/blackbear_paced.py)保留原速交付 P95 的雙向驗收，再依相同位置分組，確認變動出在主機編碼、GPU、其餘等待或命令外的處理。提交到返回已包含 GPU，拆分時僅計一次。

## 正確性與工作量

| 驗收 | 對照 | 實測 | 判定 |
|---|---|---|---|
| V06 合成矩陣 | 同一份 INT8 矩陣分開派送與合併派送 | 含正負值和零尺度，5,120 個輸出全部逐位元相同，末端四個保護值未變動。單列預填未啟用合併 | 通過 |
| V06 慢更新 | 8 段混講從首包重建 D121 的 17 個位置及其歷史，順序 A、B、B、A | 每趟 74 筆、821 步、64,989 次邏輯投影。單列總派送 A 為 350,343，B 為 307,017，含 21,663 次合併。每筆選字與字幕一致 | 通過 |
| V06 全部錄音 | 30 段國語、臺語、混講，A、B 各一趟 | 每趟 240 筆、2,009 步，含 1,769 次單列、153,903 次邏輯投影。單列派送從 829,661 減至 727,059，B 有 51,301 次合併。輸入、首組分數、選字、步數與字幕摘要一致 | 通過 |
| V06 [整合案例](../../crates/runtime/src/blackbear/tests.rs) | 9 案各跑整段、增量、重播，另跑長音檔 | 27 組共 107 筆、887 步，67,860 次邏輯投影、22,620 次合併、320,580 次單列派送。對照 D114 和 D122 的 Metal 4 紀錄，ID、字幕、長音檔分窗與文字一致 | 通過 |

完整 30 段每筆的聲學與解碼 TensorOps 派送數分別維持 45 和 210。每步單列實測 469 次降至 411 次，減少 12.37%。逐位元比對涵蓋合成矩陣的輸出，完整模型核對的是上述 30 段的選字與字幕，未逐一比對後續所有分數。

## 17 個固定位置的解碼時間

每趟統計 17 次預填和 303 次單列呼叫。下表為每次呼叫平均毫秒，主機呼叫涵蓋 GPU 和等待。這裡從首包連續送入，不等待錄音時鐘。

| 次序 | 預填 GPU | 單列命令編碼 | 單列 GPU | 單列提交至返回 | 單列主機呼叫 |
|---|---:|---:|---:|---:|---:|
| A1 | 29.9675 | 0.1520 | 6.6258 | 6.9292 | 7.1436 |
| B1 | 29.9330 | 0.1225 | 6.4593 | 6.7529 | 6.9353 |
| B2 | 29.9678 | 0.1307 | 6.4732 | 6.7763 | 6.9720 |
| A2 | 30.0201 | 0.1467 | 6.6121 | 6.9121 | 7.1201 |

單列 GPU 正反序各省 0.1665 和 0.1388 ms（2.51% 和 2.10%），單列主機呼叫各省 0.2083 和 0.1481 ms（2.92% 和 2.08%）。單列命令編碼各省 19.43% 和 10.90%，換算為每步 0.0295 和 0.0160 ms。此處使用測試建置，原速交付另量。

## 30 段原速交付

四個獨立程序使用同一個執行檔，重建模型後依相同順序播放全部錄音。每趟共 210 筆暫定與 30 筆結尾，錄音之間不重設時鐘。四趟共 960 筆，字幕、聲學列數和解碼步數都符合 D114。A 和 B 每趟各有 153,903 次邏輯投影，只有 B 每趟另計 51,301 次合併。全部暫定都在 640 ms 以內，最多一筆後續事件等候處理。

### V09 驗收

交付從音訊應到時刻算到字幕可用，包含等待上筆。節省為 A 減 B，各以未四捨五入的時間計算，單位為 ms。門檻是兩次節省都大於 A1 和 A2 的絕對差，暫定也不能增加逾時筆數。

| P95 | A1 | B1 | B2 | A2 | 正序節省 | 反序節省 | A 重跑差 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 暫定交付 | 221.53 | 204.88 | 207.94 | 207.00 | 16.65 | −0.94 | 14.53 | 反序變慢 |
| 結尾交付 | 441.59 | 398.93 | 451.46 | 453.02 | 42.65 | 1.57 | 11.44 | 反序未超過波動 |

### 為什麼反序沒有達標

- 暫定正序的 P95 分別是 `mixed-03` 第 8 筆和 `mixed-00` 第 6 筆，工作量不同。反序的 P95 都是 `mixed-04` 第 12 筆，含預填共 11 步。B2 的解碼 GPU 比 A2 少 2.12 ms，聲學 GPU 卻多 5.27 ms（51.89 → 57.16）。這筆處理從 202.13 增至 206.27 ms。開始處理前少等約 3.20 ms，交付仍慢了 0.94 ms。聲學路徑未改，不能把這段差異直接歸因於 MLP。
- 結尾正序的 P95 是 `mixed-04` 的 1 ms 末包。少等前一筆 16.78 ms，末包處理少 25.86 ms，其中主機命令編碼少 14.15 ms，解碼 GPU 少 2.84 ms。反序的 P95 換成 `mixed-03` 的 33 ms 末包，處理少 3.04 ms，卻多等前一筆 1.47 ms。兩次比較落在不同錄音。
- 固定 `mixed-04` 看反序，B2 結尾交付 453.66 ms，A2 為 463.75 ms，兩者都是當趟最慢的結尾。30 筆的 P95 是排序後第 29 筆，所以這一筆不在反序 P95 上。

| 末包 | 次序 | 上筆暫定交付 | 等上筆完成 | 末包處理 | 末包交付 |
|---|---|---:|---:|---:|---:|
| 33 ms | A1 | 194.15 | 161.15 | 338.20 | 499.36 |
| 33 ms | B1 | 178.13 | 145.13 | 319.78 | 464.92 |
| 33 ms | B2 | 174.64 | 141.64 | 309.81 | 451.46 |
| 33 ms | A2 | 173.17 | 140.17 | 312.85 | 453.02 |
| 1 ms | A1 | 166.83 | 165.83 | 275.74 | 441.59 |
| 1 ms | B1 | 150.05 | 149.05 | 249.88 | 398.93 |
| 1 ms | B2 | 207.94 | 206.94 | 246.72 | 453.66 |
| 1 ms | A2 | 207.00 | 206.00 | 257.75 | 463.75 |

表中單位為 ms。交付時間也包含上一筆結束到開始處理的短暫間隔。

### 相同位置的分組

依解碼步數分組，含一次預填。「較快」按該筆處理時間計，節省為整組加總，單位為 ms。只有預填的 32 筆完全不走合併路徑，兩次方向仍相反。這組保留用來觀察重跑波動。

| 分組 | 筆數 | 單列步數 | 正序較快 | 反序較快 | 解碼 GPU 節省（正 / 反） | 處理節省（正 / 反） |
|---|---:|---:|---:|---:|---:|---:|
| 暫定，僅預填 | 32 | 0 | 18 | 10 | 67.76 / −14.00 | 110.33 / −151.97 |
| 暫定，2–8 步 | 96 | 366 | 72 | 55 | 403.79 / 241.23 | 696.40 / 161.24 |
| 暫定，至少 9 步 | 82 | 1,016 | 53 | 48 | 500.07 / 437.66 | 716.31 / 338.43 |
| 結尾 | 30 | 387 | 20 | 19 | 190.35 / 89.90 | 218.74 / 44.62 |

另固定 D121 的 17 筆慢更新。兩方向各有 12 筆解碼 GPU 變快，平均各省 6.18 和 0.46 ms。正序有 10 筆提早交付，平均省 5.19 ms。反序只有 5 筆提早，平均多等 1.51 ms。

### 載入與整批處理

| 次序 | 快照核對 ms | 模型建立 ms | 工作階段 ms | 程序峰值 MiB | 聲學 GPU 秒 | 解碼 GPU 秒 | 處理合計秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | 1823.98 | 672.21 | 14.18 | 7741.10 | 7.812 | 19.780 | 31.264 |
| B1 | 1936.35 | 638.73 | 13.02 | 7738.57 | 7.502 | 18.618 | 29.523 |
| B2 | 1793.58 | 585.11 | 13.78 | 7729.07 | 7.532 | 18.683 | 28.780 |
| A2 | 1908.82 | 618.71 | 13.47 | 7729.20 | 7.583 | 19.438 | 29.173 |

解碼 GPU 合計各省 1.162 和 0.755 秒（5.87% 與 3.88%），處理合計各省 1.742 和 0.392 秒（5.57% 與 1.34%）。處理合計包含聲學與解碼，排除等待音訊。解碼命令編碼合計正序省 97.72 ms，反序多 78.91 ms。原版兩趟處理合計相差 2.092 秒，不能從這四次推論穩定的端到端加速。峰值的兩個差值為 −2.53 和 −0.13 MiB，未觀察到額外常駐矩陣的成本。沒有清空檔案快取，載入時間僅供記錄。

**決策**　保留驗證建置中的 `--fused-mlp`，預設 INT8 繼續分開派送。驗收只涵蓋單台 M5 Max 與這 30 段，未測持續數小時的串流、其他 Apple Silicon 或多使用者爭用。

## 重跑方式

由專案根目錄執行。實測 Apple M5 Max、128 GiB、macOS 26.7.3、Rust 1.100.1、Python 3.15.3。依 [D122](2026-12-20-blackbear-int8-stages.md#重跑方式) 和 [D123](2026-12-20-blackbear-half-head.md#重跑方式) 準備已授權快照、D114 參考與原速紀錄、D117 完整預填檔、D121 位置清單及整合測試資料。16 kHz 單聲道 PCM16 共 144.91 秒，暫定上限 160 步，結尾上限 448 步，無熱詞與自訂提示。

模型版本 `fb9e3fb4b2fa596eb7222d17755205b800ac83ce`，上游程式版本 `504dd66659859d184ad48d6aa502c74898298830`。模型、原始音訊、逐筆計時及執行檔留在忽略目錄。以下帶時間的路徑為這次輸出，重跑時使用當次列印的檔名。

| 本次使用的檔案 | SHA-256 |
|---|---|
| D114 語音參考清單 | `d1d5fac16b4727d0f8749fe3d8f1cb1d02ffc319ce9739feef25d1bde8b95763` |
| D117 完整預填 | `4f98403d84294707314a6bd4f70ab88e8cb7872ff8b189a2cb7ed312d825a7c2` |
| D121 位置清單 | `baaf82806b9e5c49c2e5d7390ea051cbf4c56d43a7255ddb851d1b7a868f9dbe` |
| 正確性測試執行檔 | `181164bacf8225eb76f74051f36f4866d6901d7426a71cb68a0b09e633909d06` |
| 四趟原速執行檔 | `91942b93da4d17181886f878bfafd55e9258818881f958cd111b807ab73ffc30` |

### 先驗證選字與實際派送

依序執行。若有任何差異，查看第一個不同位置，停止後續速度比較。下列 Cargo 參數沿用到最後的回歸檢查。

```sh
mkdir -p .local/d128
set -- --release --locked --offline --config "build.build-dir=\"$PWD/.local/d128/build\"" \
  --target-dir .local/d128/target
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  export BLACKBEAR_TEST_DIR="$PWD/.local/ice-release-v2"
  for test in ops::metal::mlp_int8::fused_matches_separate_projections \
              blackbear::decode_bench::half_head_bench::fused_mlp_partials \
              blackbear::decode_bench::half_head_bench::fused_mlp_corpus \
              blackbear::tests::fused_mlp_parity; do
    cargo test "$@" -p openformosa-rs-runtime --lib "$test" -- --ignored --exact --nocapture
  done
)
```

核對邏輯投影、實際派送、跨步輸出摘要與固定位置計時。

```sh
python3 -B - .local/d128/fused-mlp-partials-1797748314939.jsonl .local/d128/fused-mlp-corpus-1797748364674.jsonl <<'PY'
import json, sys
from pathlib import Path
from statistics import mean

for path, order in zip(sys.argv[1:], ([False, True, True, False], [False, True]), strict=True):
    header, *rows = map(json.loads, Path(path).read_bytes().splitlines())
    assert header["order"] == order and header["int8_mlp"] and header["tensor_ops"]
    targets = set(map(tuple, header["positions"]))
    assert len(targets) == (17 if len(order) == 4 else 0)
    for slot, fused in enumerate(order):
        group = [r for r in rows if r["slot"] == slot]
        steps = sum(r["signature"]["steps"] for r in group)
        assert (len(group), steps) == ((74, 821) if targets else (240, 2009))
        for r in group:
            n = r["signature"]["steps"] - 1
            assert not r["differences"] and r["first_changed_id_index"] is None
            assert r["fused_mlp"] is fused and not r["half_head"] and not r["half_attention"]
            assert r["head_calls"] == r["attention_calls"] == 0
            assert r["int8_calls"] == 87*n and r["fused_mlp_calls"] == 29*n*fused
            assert r["token_dispatches"] == n*(411 if fused else 469)
        print(slot, len(group), steps,
              *(sum(r[k] for r in group) for k in ("int8_calls", "fused_mlp_calls", "token_dispatches")))
        if targets:
            chosen = [r for r in group if (r["name"], r["index"]) in targets]
            calls = [c for r in chosen for c in r["calls"][1:]]
            assert (len(chosen), len(calls)) == (17, 303)
            print("ms", round(mean(r["calls"][0]["gpu_ms"] for r in chosen), 5),
                  *(round(mean(c[k+"_ms"] for c in calls), 5) for k in ("encode", "gpu", "wait", "wall")))
PY
```

另對照 D114、D122 的整合案例和長音檔。長音檔紀錄包含分窗與最終文字，沒有每筆命令計數。

```sh
python3 -B - <<'PY'
import json
from pathlib import Path

folder = Path(".local/ice-release-v2")
def read(tag, kind, stamp):
    rows = map(json.loads, (folder / f"{tag}{kind}-{stamp}.jsonl").read_bytes().splitlines())
    return [r for r in rows if r["device"] == "metal4"]

for kind in ("native", "long"):
    trial = read("fused-mlp-", kind, 1797748421)
    assert len(trial) == (27 if kind == "native" else 1)
    for tag, stamp in (("", 1797682754), ("int8-mlp-", 1797739894)):
        for a, b in zip(read(tag, kind, stamp), trial, strict=True):
            keys = ("observed", "text", "pcm_sha256", "spans") if kind == "long" else (
                "observed", "name", "mode", "text", "ids", "state", "decoder", "captions", "sizes")
            assert a["ok"] and b["ok"] and all(a[k] == b[k] for k in keys)
            for x, y in zip(a.get("events", []), b.get("events", []), strict=True):
                assert all(x[k] == y[k] for k in ("steps", "committed", "partial"))
    events = [e for r in trial for e in r.get("events", [])]
    for e in events:
        tokens = max(0, e["steps"]-1)
        assert e["int8_mlp_calls"] == 87*tokens and e["fused_mlp_calls"] == 29*tokens
        assert e["int8_token_dispatches"] == 411*tokens
        assert e["half_head_calls"] == e["half_attention_calls"] == 0
    print(kind, len(trial), len(events), sum(e["steps"] for e in events),
          sum(e["int8_mlp_calls"] for e in events), sum(e["fused_mlp_calls"] for e in events), sum(e["int8_token_dispatches"] for e in events))
PY
```

### 原速回放

每趟獨立啟動，約需 10 分鐘完成四趟。關閉逐步計時，以連續時鐘涵蓋 30 段。本次目錄為 `.local/d128/paced-1797748503`。

```sh
cargo build "$@" -p openformosa-rs --example blackbear_stream --features blackbear-validation
(
  set -e
  dir=".local/d128/paced-$(date +%s)"
  mkdir "$dir"
  echo "$dir"
  for pass in a1 b1 b2 a2; do
    set -- --model .local/blackbear-full-fb9e3fb --audio .local/ice-speech/audio-check \
      --reference .local/ice-speech/reference.json --trial paced-once --tensor-ops --int8-mlp
    case "$pass" in
      b*) set -- "$@" --fused-mlp ;;
    esac
    .local/d128/target/release/examples/blackbear_stream "$@" --output "$dir/$pass.jsonl"
    python3 -B tools/reference/blackbear_profile.py --reference .local/ice-speech/reference.json \
      "$dir/$pass.jsonl" > "$dir/$pass-report.json"
  done
  python3 -B tools/reference/blackbear_paced.py --reference .local/ice-speech/reference.json \
    --baseline .local/d114/baseline.jsonl --fused-mlp "$dir" > "$dir/comparison.json"
  cat "$dir/comparison.json"
)
```

以下從報表重算各趟交付與分組差異。每個分組的兩列依次列出正反序的處理、解碼 GPU、解碼命令編碼、解碼等待扣除 GPU、前筆阻塞及交付合計節省。另比對 D121 固定位置的勝出筆數與平均節省。重跑時改用當次原速目錄。

```sh
python3 -B - .local/d128/paced-1797748503 <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
data = json.loads((root/"comparison.json").read_bytes())
assert data["checked_d114"]
for tag, row in data["runs"].items():
    partial, final = row["partial"], row["final"]
    assert (partial["events"], final["events"], partial["steps"]+final["steps"]) == (210, 30, 2009)
    assert row["int8_calls"] == 153903 and row["fused_mlp_calls"] == 51301*tag.startswith("b")
    assert row["half_head_calls"] == row["half_attention_calls"] == row["reused_rows"] == 0
    times = {k: partial["totals_ms"][k]+final["totals_ms"][k] for k in partial["totals_ms"]}
    print(tag, "P95 ms, late, peak MiB, setup ms", partial["p95_ns"]/1e6, final["p95_ns"]/1e6,
          partial["late"], final["late"], row["peak_mib"],
          *(round(v, 2) for v in row["setup_ms"].values()))
    print("totals ms", *(round(times[k], 3) for k in ("encoder_gpu","decoder_gpu","decoder_encode")),
          round(times["decoder_wait"]-times["decoder_gpu"], 3), round(times["service"], 3))
    for name in ("mixed_03", "mixed_04"):
        print(name, *(round(row[name][k+"_ms"],3) for k in ("last_partial","busy","service","delivery")))

result = data["candidates"]["fused_mlp"]
for name in ("partial", "final"):
    print(name, result[name], result["at_p95"][name]["same_events"])
    for tag, summary in result["at_p95"][name]["runs"].items():
        print(tag, summary["ties"], {k: round(t, 3) for k,t in summary["mean_ms"].items()})
for name in ("prefill_only","steps_2_to_8","steps_9_plus","final"):
    row = result["service_by_group"][name]
    parts = row["delivery_parts"]
    print(name, row["events"], row["tokens"], row["wins"])
    for i in (0, 1):
        ms = {k: v["saved_ms"][i] for k, v in parts.items()}
        assert abs(sum(ms.values()) - ms["busy"] - ms["other_wait"] - row["saved_ms"][i]) < 1e-6
        print(i+1, *(round(x, 3) for x in (row["saved_ms"][i], ms["decoder_gpu"],
              ms["decoder_encode"], ms["decoder_wait_minus_gpu"], ms["busy"], sum(ms.values()))))
PY
python3 -B - .local/d128/paced-1797748503 <<'PY'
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
```

### 回歸檢查

沿用上方的 Cargo 參數。另以 D118 的六個本機輸入驗證共用的時間切分，D119 至 D128 依各自紀錄重算。

```sh
(
  set -e
  export BLACKBEAR_FULL_PREFILL="$PWD/.local/d117/prefix-m4-false-1797693196373.jsonl"
  export BLACKBEAR_TAIL_POSITIONS="$PWD/.local/d121/paced-1797693636/tail-positions.json"
  for test in ops::metal::mlp_int8::packed_gemv_matches_expanded_weights \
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
| Metal 回歸 | D116 三種打包格式與展開後矩陣一致，D124 詞表切換通過，D126 注意力投影的四趟各 74 筆歷史符合參考 |
| 離線工作區 | 預設與 `blackbear-validation` 各 262 項通過、91 項略過。全部功能 272 項通過、100 項略過。需要硬體與授權錄音的指定測試另跑 |
| 驗證工具 | 122 項 Python 測試通過，包含拒收錯誤合併次數、混用權重、預填差異、低於 P95 的非法計時與重複計入 GPU。D118 至 D127 的既有本機報表重算一致，D128 的四趟及配對報表亦可重現 |
| 交接與發行 | 58 份文件、414 個公開檔案、38 項排除與上游聲明、178 個 Cargo 套件通過檢查。六段 shell 語法、摘要重算、Rust 格式和 Git 空白檢查通過 |
| Clippy | 僅有[既有的固定長度分塊提示](../../crates/runtime/src/graph/batch.rs#L171)，本次未改該檔 |

## 留給下一位

接著獨立測試 INT8 逐步解碼搭配每組八個位置的 K/V 預取。[D115](2026-12-19-blackbear-stages.md) 的 FP32 固定案例有改善，30 段連送時結果不穩定。[D122](2026-12-20-blackbear-int8-stages.md) 兩次 `combined.Int8Counters.by_kernel_ms.attention` 分別為每步 0.832 和 0.885 ms。該數據來自開啟計數器的派送，不能直接當成可省下的時間。

目前原速範例的 `--prefetch-kv` 與 `--int8-mlp` 互斥。先在測試建置讓 INT8 使用[原有的預取核心](../../crates/runtime/src/ops/kv_prefetch.metal)，維持 FP32 預填、注意力投影與詞表，關閉 D128 合併及兩種 FP16 選項。以 D128 的 A 為對照，逐步確認 87 次邏輯投影及 22 次注意力預取，核對不足八個位置的尾組。通過 17 筆慢更新及完整選字後，再比原速交付與相同位置的 GPU 耗時。
